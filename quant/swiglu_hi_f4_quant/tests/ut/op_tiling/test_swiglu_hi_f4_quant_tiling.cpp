/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <cstdint>
#include <iostream>
#include <fstream>
#include <map>
#include <string>
#include <vector>
#include "base/err_mgr.h"
#include "log/log.h"
#include <gtest/gtest.h>
#include "register/op_impl_registry.h"
#include "platform/platform_infos_def.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "../../../op_host/op_tiling/swiglu_hi_f4_quant_tiling.h"
#include "../../../../../common/inc/op_host/op_const_def_nn.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"

using namespace std;

namespace {
class ScopedErrorContext {
public:
    ScopedErrorContext() : savedContext_(error_message::GetErrMgrContext())
    {
        auto context = savedContext_;
        context.work_stream_id = reinterpret_cast<std::uintptr_t>(this);
        error_message::SetErrMgrContext(context);
        (void)error_message::GetErrMgrRawErrorMessages();
    }

    ~ScopedErrorContext()
    {
        (void)error_message::GetErrMgrRawErrorMessages();
        error_message::SetErrMgrContext(savedContext_);
    }

private:
    error_message::ErrorManagerContext savedContext_;
};

struct CapturedError {
    size_t count = 0;
    std::string code;
    std::vector<std::string> keys;
    std::vector<std::string> values;
};

CapturedError CaptureError()
{
    CapturedError captured;
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    captured.count = errors.size();
    if (errors.empty()) {
        return captured;
    }
    const auto& error = errors.back();
    captured.code = error.error_id == nullptr ? "" : error.error_id.get();
    for (const auto& key : error.args_key) {
        captured.keys.emplace_back(key == nullptr ? "" : key.get());
    }
    for (const auto& value : error.args_value) {
        captured.values.emplace_back(value == nullptr ? "" : value.get());
    }
    return captured;
}

std::string ErrorValue(const CapturedError& error, const std::string& key)
{
    for (size_t i = 0; i < error.keys.size() && i < error.values.size(); ++i) {
        if (error.keys[i] == key) {
            return error.values[i];
        }
    }
    return "<missing:" + key + ">";
}

void ExpectSingleFormalError(const CapturedError& error, const std::string& expectedCode,
                             const std::map<std::string, std::string>& expectedFields)
{
    EXPECT_EQ(error.count, 1U) << "actual code=" << error.code;
    EXPECT_EQ(error.code, expectedCode);
    const size_t expectedArgCount = (expectedCode == "EZ1008" || expectedCode == "EZ0004") ? 2U : 4U;
    EXPECT_EQ(error.keys.size(), expectedArgCount);
    EXPECT_EQ(error.values.size(), expectedArgCount);
    const std::string opNameKey = expectedCode == "EZ1008" ? "opName" : "op_name";
    EXPECT_NE(ErrorValue(error, opNameKey), "<missing:" + opNameKey + ">");
    EXPECT_NE(ErrorValue(error, opNameKey), "");
    for (const auto& field : expectedFields) {
        if (field.second == "<present>") {
            EXPECT_NE(ErrorValue(error, field.first), "<missing:" + field.first + ">");
            EXPECT_NE(ErrorValue(error, field.first), "");
        } else {
            EXPECT_EQ(ErrorValue(error, field.first), field.second);
        }
    }
}
} // namespace

class SwigluHiF4QuantTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() { (void)Ops::Base::ToString(ge::DT_FLOAT16); }
    static void TearDownTestCase() { std::cout << "SwigluHiF4QuantTilingTest TearDown" << std::endl; }
};

static void ExecuteTestCase(ge::DataType xDtype, ge::DataType yDtype, ge::DataType scaleDtype,
                            gert::StorageShape xShape, gert::StorageShape yShape, gert::StorageShape scaleShape,
                            int64_t activate_dim, bool activate_left, int64_t swiglu_mode, float clamp_limit,
                            float glu_alpha, float glu_bias, int64_t axis, int64_t scale_alg,
                            ge::graphStatus status = ge::GRAPH_SUCCESS, const std::string& expectedCode = "",
                            const std::map<std::string, std::string>& expectedFields = {}, bool withTilingData = true,
                            bool withWorkspace = true, gert::StorageShape* groupShape = nullptr,
                            ge::DataType groupDtype = ge::DT_INT32, bool withXShape = true)
{
    ScopedErrorContext errorContext;
    string compile_info_string = R"({
         "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                            "Intrinsic_fix_pipe_l0c2out": false,
                            "Intrinsic_data_move_l12ub": true,
                            "Intrinsic_data_move_l0c2ub": true,
                            "Intrinsic_data_move_out_l12nd_l12nz": false,
                            "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                            "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                            "CORE_NUM": 64}
                            })";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    map<string, string> socversions = {{"Short_SoC_version", "Ascend960DT"}, {"NpuArch", "9201"}};
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);

    fe::PlatFormInfos platform;
    platform.Init();

    optiling::SwigluHiF4QuantCompileInfo compile_info;

    string op_type("SwigluHiF4Quant");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    // tiling 实现只在算子声明的芯片上编译，未注册时这里给出明确失败而不是运行期空指针崩溃
    ASSERT_NE(tiling_func, nullptr);
    ASSERT_NE(tiling_parse_func, nullptr);

    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs(
                                 {const_cast<char*>(compile_info_string.c_str()), reinterpret_cast<void*>(&platform)})
                             .Outputs({&compile_info})
                             .Build();

    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreIntrinsicDtype",
                                                                                            intrinsics);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", socversions);

    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holder = gert::ContinuousVector::Create<size_t>(4096);
    auto ws = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holder.get());
    ASSERT_NE(param, nullptr);
    std::vector<gert::StorageShape*> inputShapes = {withXShape ? &xShape : nullptr};
    std::vector<uint32_t> irInstanceNum = {1};
    if (groupShape != nullptr) {
        inputShapes.emplace_back(groupShape);
        irInstanceNum.emplace_back(1);
    }
    auto faker = gert::TilingContextFaker();
    faker.SetOpType(op_type)
        .NodeIoNum(inputShapes.size(), 2)
        .IrInstanceNum(irInstanceNum)
        .InputShapes(inputShapes)
        .OutputShapes({&yShape, &scaleShape})
        .CompileInfo(&compile_info)
        .PlatformInfo(reinterpret_cast<char*>(&platform))
        .NodeInputTd(0, xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, scaleDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeAttrs({{"activate_dim", Ops::NN::AnyValue::CreateFrom<int64_t>(activate_dim)},
                    {"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(activate_left)},
                    {"swiglu_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(swiglu_mode)},
                    {"clamp_limit", Ops::NN::AnyValue::CreateFrom<float>(clamp_limit)},
                    {"glu_alpha", Ops::NN::AnyValue::CreateFrom<float>(glu_alpha)},
                    {"glu_bias", Ops::NN::AnyValue::CreateFrom<float>(glu_bias)},
                    {"axis", Ops::NN::AnyValue::CreateFrom<int64_t>(axis)},
                    {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(scale_alg)}});
    if (groupShape != nullptr) {
        faker.NodeInputTd(1, groupDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    if (withTilingData) {
        faker.TilingData(param.get());
    }
    if (withWorkspace) {
        faker.Workspace(ws);
    }
    auto holder = faker.Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr);
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreIntrinsicDtype", intrinsics);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", socversions);

    EXPECT_EQ(tiling_func(tiling_context), status);
    const auto error = CaptureError();
    if (status == ge::GRAPH_SUCCESS) {
        EXPECT_EQ(error.count, 0U) << "actual code=" << error.code;
        return;
    }
    ASSERT_FALSE(expectedCode.empty());
    ExpectSingleFormalError(error, expectedCode, expectedFields);
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_case_fp16_mode0)
{
    gert::StorageShape xShape = {{8, 128, 8192}, {8, 128, 8192}};
    gert::StorageShape yShape = {{8, 128, 4096}, {8, 128, 4096}};
    gert::StorageShape scaleShape = {{8, 128, 64, 1}, {8, 128, 64, 1}};

    ExecuteTestCase(ge::DT_FLOAT16, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, -1,
                    false, 0, 7.0f, 1.702f, 1.0f, -1, 0, ge::GRAPH_SUCCESS);
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_case_fp16_mode1)
{
    gert::StorageShape xShape = {{4, 256, 4096}, {4, 256, 4096}};
    gert::StorageShape yShape = {{4, 256, 2048}, {4, 256, 2048}};
    gert::StorageShape scaleShape = {{4, 256, 32, 1}, {4, 256, 32, 1}};

    ExecuteTestCase(ge::DT_FLOAT16, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, -1,
                    false, 1, 7.0f, 1.702f, 1.0f, -1, 0, ge::GRAPH_SUCCESS);
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_case_bf16_mode0)
{
    gert::StorageShape xShape = {{4, 64, 2048}, {4, 64, 2048}};
    gert::StorageShape yShape = {{4, 64, 1024}, {4, 64, 1024}};
    gert::StorageShape scaleShape = {{4, 64, 16, 1}, {4, 64, 16, 1}};

    ExecuteTestCase(ge::DT_BF16, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, -1,
                    false, 0, 7.0f, 1.702f, 1.0f, -1, 0, ge::GRAPH_SUCCESS);
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_case_bf16_mode1)
{
    gert::StorageShape xShape = {{2, 128, 2048}, {2, 128, 2048}};
    gert::StorageShape yShape = {{2, 128, 1024}, {2, 128, 1024}};
    gert::StorageShape scaleShape = {{2, 128, 16, 1}, {2, 128, 16, 1}};

    ExecuteTestCase(ge::DT_BF16, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, -1,
                    false, 1, 7.0f, 1.702f, 1.0f, -1, 0, ge::GRAPH_SUCCESS);
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_case_large_shape)
{
    gert::StorageShape xShape = {{8, 1024, 8192}, {8, 1024, 8192}};
    gert::StorageShape yShape = {{8, 1024, 4096}, {8, 1024, 4096}};
    gert::StorageShape scaleShape = {{8, 1024, 64, 1}, {8, 1024, 64, 1}};

    ExecuteTestCase(ge::DT_FLOAT16, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, -1,
                    false, 0, 7.0f, 1.702f, 1.0f, -1, 0, ge::GRAPH_SUCCESS);
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_case_4d_shape)
{
    gert::StorageShape xShape = {{2, 4, 16, 2048}, {2, 4, 16, 2048}};
    gert::StorageShape yShape = {{2, 4, 16, 1024}, {2, 4, 16, 1024}};
    gert::StorageShape scaleShape = {{2, 4, 16, 16, 1}, {2, 4, 16, 16, 1}};

    ExecuteTestCase(ge::DT_BF16, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, -1,
                    false, 0, 7.0f, 1.702f, 1.0f, -1, 0, ge::GRAPH_SUCCESS);
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_case_2d_shape)
{
    gert::StorageShape xShape = {{256, 4096}, {256, 4096}};
    gert::StorageShape yShape = {{256, 2048}, {256, 2048}};
    gert::StorageShape scaleShape = {{256, 32, 1}, {256, 32, 1}};

    ExecuteTestCase(ge::DT_FLOAT16, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, -1,
                    false, 0, 7.0f, 1.702f, 1.0f, -1, 0, ge::GRAPH_SUCCESS);
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_case_activate_left_true)
{
    gert::StorageShape xShape = {{8, 128, 8192}, {8, 128, 8192}};
    gert::StorageShape yShape = {{8, 128, 4096}, {8, 128, 4096}};
    gert::StorageShape scaleShape = {{8, 128, 64, 1}, {8, 128, 64, 1}};

    ExecuteTestCase(ge::DT_FLOAT16, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, -1,
                    true, 0, 7.0f, 1.702f, 1.0f, -1, 0, ge::GRAPH_SUCCESS);
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_error_invalid_axis)
{
    gert::StorageShape xShape = {{4, 256, 4096}, {4, 256, 4096}};
    gert::StorageShape yShape = {{4, 256, 2048}, {4, 256, 2048}};
    gert::StorageShape scaleShape = {{4, 256, 32, 1}, {4, 256, 32, 1}};

    ExecuteTestCase(ge::DT_FLOAT16, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, -1,
                    false, 0, 7.0f, 1.702f, 1.0f, 0, 0, ge::GRAPH_FAILED, "EZ0026",
                    {{"param_name", "axis"},
                     {"incorrect_value", "0"},
                     {"reason", "axis must refer to the last dimension (-1 or 2)"}});
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_error_dim_not_divisible_by_128)
{
    gert::StorageShape xShape = {{4, 64, 1022}, {4, 64, 1022}};
    gert::StorageShape yShape = {{4, 64, 511}, {4, 64, 511}};
    gert::StorageShape scaleShape = {{4, 64, 8, 1}, {4, 64, 8, 1}};

    ExecuteTestCase(ge::DT_FLOAT16, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, -1,
                    false, 0, 7.0f, 1.702f, 1.0f, -1, 0, ge::GRAPH_FAILED, "EZ0009",
                    {{"param_name", "x"},
                     {"incorrect_shape", "[4, 64, 1022]"},
                     {"reason", "last dimension of x must be divisible by 128, but is 1022"}});
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_error_invalid_dtype)
{
    gert::StorageShape xShape = {{4, 64, 2048}, {4, 64, 2048}};
    gert::StorageShape yShape = {{4, 64, 1024}, {4, 64, 1024}};
    gert::StorageShape scaleShape = {{4, 64, 16, 1}, {4, 64, 16, 1}};

    ExecuteTestCase(ge::DT_FLOAT, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, -1,
                    false, 0, 7.0f, 1.702f, 1.0f, -1, 0, ge::GRAPH_FAILED, "EZ0020",
                    {{"param_name", "x"},
                     {"incorrect_dtype", "<present>"},
                     {"reason", "supported dtypes are FLOAT16 and BFLOAT16"}});
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_case_unbiased_scale_alg)
{
    gert::StorageShape xShape = {{8, 128, 8192}, {8, 128, 8192}};
    gert::StorageShape yShape = {{8, 128, 4096}, {8, 128, 4096}};
    gert::StorageShape scaleShape = {{8, 128, 64, 1}, {8, 128, 64, 1}};

    ExecuteTestCase(ge::DT_FLOAT16, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, -1,
                    false, 0, 7.0f, 1.702f, 1.0f, -1, 1, ge::GRAPH_SUCCESS);
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_case_unbiased_scale_alg_bf16)
{
    gert::StorageShape xShape = {{4, 64, 2048}, {4, 64, 2048}};
    gert::StorageShape yShape = {{4, 64, 1024}, {4, 64, 1024}};
    gert::StorageShape scaleShape = {{4, 64, 16, 1}, {4, 64, 16, 1}};

    ExecuteTestCase(ge::DT_BF16, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, -1,
                    false, 1, 7.0f, 1.702f, 1.0f, -1, 1, ge::GRAPH_SUCCESS);
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_error_invalid_scale_alg)
{
    gert::StorageShape xShape = {{4, 256, 4096}, {4, 256, 4096}};
    gert::StorageShape yShape = {{4, 256, 2048}, {4, 256, 2048}};
    gert::StorageShape scaleShape = {{4, 256, 32, 1}, {4, 256, 32, 1}};

    ExecuteTestCase(ge::DT_FLOAT16, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, -1,
                    false, 0, 7.0f, 1.702f, 1.0f, -1, 2, ge::GRAPH_FAILED, "EZ0026",
                    {{"param_name", "scale_alg"},
                     {"incorrect_value", "2"},
                     {"reason", "supported values are 0(mse_first) and 1(unbiased)"}});
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_error_invalid_activate_dim)
{
    gert::StorageShape xShape = {{4, 256, 4096}, {4, 256, 4096}};
    gert::StorageShape yShape = {{4, 256, 2048}, {4, 256, 2048}};
    gert::StorageShape scaleShape = {{4, 256, 32, 1}, {4, 256, 32, 1}};

    ExecuteTestCase(ge::DT_FLOAT16, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, 0,
                    false, 0, 7.0f, 1.702f, 1.0f, -1, 0, ge::GRAPH_FAILED, "EZ0026",
                    {{"param_name", "activate_dim"},
                     {"incorrect_value", "0"},
                     {"reason", "activate_dim must refer to the last dimension (-1 or 2)"}});
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_error_invalid_clamp_limit)
{
    gert::StorageShape xShape = {{4, 256, 4096}, {4, 256, 4096}};
    gert::StorageShape yShape = {{4, 256, 2048}, {4, 256, 2048}};
    gert::StorageShape scaleShape = {{4, 256, 32, 1}, {4, 256, 32, 1}};

    ExecuteTestCase(ge::DT_FLOAT16, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, -1,
                    false, 1, 0.0f, 1.702f, 1.0f, -1, 0, ge::GRAPH_FAILED, "EZ0026",
                    {{"param_name", "clamp_limit"},
                     {"incorrect_value", "0.000000"},
                     {"reason", "clamp_limit must be greater than 0 when swiglu_mode is 1"}});
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_error_invalid_swiglu_mode)
{
    gert::StorageShape xShape = {{4, 256, 4096}, {4, 256, 4096}};
    gert::StorageShape yShape = {{4, 256, 2048}, {4, 256, 2048}};
    gert::StorageShape scaleShape = {{4, 256, 32, 1}, {4, 256, 32, 1}};

    ExecuteTestCase(
        ge::DT_FLOAT16, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, -1, false, 2,
        7.0f, 1.702f, 1.0f, -1, 0, ge::GRAPH_FAILED, "EZ0026",
        {{"param_name", "swiglu_mode"}, {"incorrect_value", "2"}, {"reason", "swiglu_mode must be 0 or 1"}});
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_error_activate_dim_minus_two_rejected)
{
    gert::StorageShape xShape = {{4, 256, 4096}, {4, 256, 4096}};
    gert::StorageShape yShape = {{4, 256, 2048}, {4, 256, 2048}};
    gert::StorageShape scaleShape = {{4, 256, 32, 1}, {4, 256, 32, 1}};

    ExecuteTestCase(ge::DT_FLOAT16, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, -2,
                    false, 0, 7.0f, 1.702f, 1.0f, -1, 0, ge::GRAPH_FAILED, "EZ0026",
                    {{"param_name", "activate_dim"},
                     {"incorrect_value", "-2"},
                     {"reason", "activate_dim must refer to the last dimension (-1 or 2)"}});
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_error_invalid_x_rank)
{
    gert::StorageShape xShape = {{128}, {128}};
    gert::StorageShape yShape = {{64}, {64}};
    gert::StorageShape scaleShape = {{1, 1}, {1, 1}};

    ExecuteTestCase(ge::DT_FLOAT16, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, -1,
                    false, 0, 7.0f, 1.702f, 1.0f, -1, 0, ge::GRAPH_FAILED, "EZ0012",
                    {{"param_name", "x"}, {"incorrect_dim", "1D"}, {"reason", "rank of x must be in [2, 7]"}});
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_error_invalid_y_dtype)
{
    gert::StorageShape xShape = {{4, 64, 2048}, {4, 64, 2048}};
    gert::StorageShape yShape = {{4, 64, 1024}, {4, 64, 1024}};
    gert::StorageShape scaleShape = {{4, 64, 16, 1}, {4, 64, 16, 1}};

    ExecuteTestCase(
        ge::DT_FLOAT16, ge::DT_FLOAT16, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, -1, false, 0, 7.0f,
        1.702f, 1.0f, -1, 0, ge::GRAPH_FAILED, "EZ0020",
        {{"param_name", "y"}, {"incorrect_dtype", "<present>"}, {"reason", "output y dtype must be HIFLOAT4"}});
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_error_invalid_scale_dtype)
{
    gert::StorageShape xShape = {{4, 64, 2048}, {4, 64, 2048}};
    gert::StorageShape yShape = {{4, 64, 1024}, {4, 64, 1024}};
    gert::StorageShape scaleShape = {{4, 64, 16, 1}, {4, 64, 16, 1}};

    ExecuteTestCase(ge::DT_FLOAT16, Ops::NN::DT_HIFLOAT4, ge::DT_FLOAT, xShape, yShape, scaleShape, -1, false, 0, 7.0f,
                    1.702f, 1.0f, -1, 0, ge::GRAPH_FAILED, "EZ0020",
                    {{"param_name", "scale"},
                     {"incorrect_dtype", "<present>"},
                     {"reason", "output scale dtype must be HIFLOAT4_SCALE"}});
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_error_invalid_y_shape)
{
    gert::StorageShape xShape = {{4, 64, 2048}, {4, 64, 2048}};
    gert::StorageShape yShape = {{4, 64, 1023}, {4, 64, 1023}};
    gert::StorageShape scaleShape = {{4, 64, 16, 1}, {4, 64, 16, 1}};

    ExecuteTestCase(ge::DT_FLOAT16, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, -1,
                    false, 0, 7.0f, 1.702f, 1.0f, -1, 0, ge::GRAPH_FAILED, "EZ0010",
                    {{"param_names", "x, y"},
                     {"incorrect_shapes", "[4, 64, 2048], [4, 64, 1023]"},
                     {"reason", "last dimension of x must be twice the last dimension of y"}});
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_error_invalid_scale_shape)
{
    gert::StorageShape xShape = {{4, 64, 2048}, {4, 64, 2048}};
    gert::StorageShape yShape = {{4, 64, 1024}, {4, 64, 1024}};
    gert::StorageShape scaleShape = {{4, 64, 15, 1}, {4, 64, 15, 1}};

    ExecuteTestCase(ge::DT_FLOAT16, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, -1,
                    false, 0, 7.0f, 1.702f, 1.0f, -1, 0, ge::GRAPH_FAILED, "EZ0009",
                    {{"param_name", "scale"},
                     {"incorrect_shape", "[4, 64, 15, 1]"},
                     {"reason", "expected shape is [4, 64, 16, 1] when axis is -1"}});
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_error_invalid_group_dtype)
{
    gert::StorageShape xShape = {{4, 64, 2048}, {4, 64, 2048}};
    gert::StorageShape yShape = {{4, 64, 1024}, {4, 64, 1024}};
    gert::StorageShape scaleShape = {{4, 64, 16, 1}, {4, 64, 16, 1}};
    gert::StorageShape groupShape = {{8}, {8}};

    ExecuteTestCase(ge::DT_FLOAT16, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, -1,
                    false, 0, 7.0f, 1.702f, 1.0f, -1, 0, ge::GRAPH_FAILED, "EZ0020",
                    {{"param_name", "group_index"},
                     {"incorrect_dtype", "<present>"},
                     {"reason", "supported dtypes are INT32 and INT64"}},
                    true, true, &groupShape, ge::DT_FLOAT);
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_error_invalid_group_rank)
{
    gert::StorageShape xShape = {{4, 64, 2048}, {4, 64, 2048}};
    gert::StorageShape yShape = {{4, 64, 1024}, {4, 64, 1024}};
    gert::StorageShape scaleShape = {{4, 64, 16, 1}, {4, 64, 16, 1}};
    gert::StorageShape groupShape = {{2, 4}, {2, 4}};

    ExecuteTestCase(
        ge::DT_FLOAT16, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, -1, false, 0,
        7.0f, 1.702f, 1.0f, -1, 0, ge::GRAPH_FAILED, "EZ0012",
        {{"param_name", "group_index"}, {"incorrect_dim", "2D"}, {"reason", "rank of group_index must be 1"}}, true,
        true, &groupShape);
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_error_invalid_group_size)
{
    gert::StorageShape xShape = {{4, 64, 2048}, {4, 64, 2048}};
    gert::StorageShape yShape = {{4, 64, 1024}, {4, 64, 1024}};
    gert::StorageShape scaleShape = {{4, 64, 16, 1}, {4, 64, 16, 1}};
    gert::StorageShape groupShape = {{513}, {513}};

    ExecuteTestCase(ge::DT_FLOAT16, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, -1,
                    false, 0, 7.0f, 1.702f, 1.0f, -1, 0, ge::GRAPH_FAILED, "EZ0009",
                    {{"param_name", "group_index"},
                     {"incorrect_shape", "[513]"},
                     {"reason", "group_index shape[0] must be in [1, 512]"}},
                    true, true, &groupShape);
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_error_null_tiling_data)
{
    gert::StorageShape xShape = {{4, 64, 2048}, {4, 64, 2048}};
    gert::StorageShape yShape = {{4, 64, 1024}, {4, 64, 1024}};
    gert::StorageShape scaleShape = {{4, 64, 16, 1}, {4, 64, 16, 1}};

    ExecuteTestCase(ge::DT_FLOAT16, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, -1,
                    false, 0, 7.0f, 1.702f, 1.0f, -1, 0, ge::GRAPH_FAILED, "EZ1008",
                    {{"opName", "SwigluHiF4Quant"}, {"reason", "tiling data ptr is null"}}, false, true);
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_error_null_workspace)
{
    gert::StorageShape xShape = {{4, 64, 2048}, {4, 64, 2048}};
    gert::StorageShape yShape = {{4, 64, 1024}, {4, 64, 1024}};
    gert::StorageShape scaleShape = {{4, 64, 16, 1}, {4, 64, 16, 1}};

    ExecuteTestCase(ge::DT_FLOAT16, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, -1,
                    false, 0, 7.0f, 1.702f, 1.0f, -1, 0, ge::GRAPH_FAILED, "EZ1008",
                    {{"opName", "SwigluHiF4Quant"}, {"reason", "workspace sizes ptr is null"}}, true, false);
}

TEST_F(SwigluHiF4QuantTilingTest, tiling_error_missing_x_shape)
{
    gert::StorageShape xShape = {{4, 64, 2048}, {4, 64, 2048}};
    gert::StorageShape yShape = {{4, 64, 1024}, {4, 64, 1024}};
    gert::StorageShape scaleShape = {{4, 64, 16, 1}, {4, 64, 16, 1}};

    ExecuteTestCase(ge::DT_FLOAT16, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, xShape, yShape, scaleShape, -1,
                    false, 0, 7.0f, 1.702f, 1.0f, -1, 0, ge::GRAPH_FAILED, "EZ0004", {{"param_name", "x"}}, true, true,
                    nullptr, ge::DT_INT32, false);
}
