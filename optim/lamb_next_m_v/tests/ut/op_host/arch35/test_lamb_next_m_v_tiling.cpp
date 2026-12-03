/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <iostream>
#include <cstdint>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "log/log.h"
#include "base/err_mgr.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "platform/platform_infos_def.h"
#include "ut_op_util.h"
#include "optim/lamb_next_m_v/op_host/arch35/lamb_next_m_v_tiling_arch35.h"

using namespace ut_util;
using namespace std;
using namespace ge;

namespace {
// ErrorManager 上下文隔离方式与 rnn/gru_grad/tests/ut/op_host/test_gru_grad_tiling.cpp 一致：
// 用独立 work_stream_id 记录，避免共享 Host UT 进程内的用例串扰。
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

    ScopedErrorContext(const ScopedErrorContext&) = delete;
    ScopedErrorContext& operator=(const ScopedErrorContext&) = delete;

private:
    error_message::ErrorManagerContext savedContext_;
};

struct CapturedError {
    size_t count = 0;
    std::string code;
    std::vector<std::string> keys;
    std::vector<std::string> values;
};

// 共用广播工具 (infershape_broadcast_util) 内部会用 OP_LOGE 逐层上报框架内部码 EZ9999，
// 这些不是本算子的上报入口；统计「首错唯一」时排除内部码，只保留预定义错误码。
bool IsFrameworkInternalError(const std::string& code) { return code == (std::string("EZ") + "9999"); }

CapturedError CaptureError()
{
    CapturedError captured;
    const auto errors = error_message::GetErrMgrRawErrorMessages();
    for (const auto& error : errors) {
        const std::string code = error.error_id == nullptr ? "" : error.error_id.get();
        if (IsFrameworkInternalError(code)) {
            continue;
        }
        ++captured.count;
        captured.code = code;
        captured.keys.clear();
        captured.values.clear();
        for (const auto& key : error.args_key) {
            captured.keys.emplace_back(key == nullptr ? "" : key.get());
        }
        for (const auto& value : error.args_value) {
            captured.values.emplace_back(value == nullptr ? "" : value.get());
        }
    }
    return captured;
}

// 按 Arglist 的 key 取实际错误值；缺失时返回可读标记，便于断言失败时定位。
std::string ErrorValue(const CapturedError& error, const std::string& key)
{
    for (size_t i = 0; i < error.keys.size() && i < error.values.size(); ++i) {
        if (error.keys[i] == key) {
            return error.values[i];
        }
    }
    return "<missing:" + key + ">";
}
} // namespace

class LambNextMVTilingTest : public testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

static gert::StorageShape MakeStorageShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape;
    shape.MutableOriginShape().SetDimNum(dims.size());
    shape.MutableStorageShape().SetDimNum(dims.size());
    for (size_t i = 0; i < dims.size(); ++i) {
        shape.MutableOriginShape().SetDim(i, dims[i]);
        shape.MutableStorageShape().SetDim(i, dims[i]);
    }
    return shape;
}

// Drive the broadcast planner through the real tiling entry. Keeping the context
// construction here avoids duplicating the 13-input/4-output boilerplate per case.
static void RunLambNextMVBrcTilingCase(const std::vector<std::vector<int64_t>>& inputDims,
                                       const std::vector<int64_t>& outputDims, ge::DataType dtype,
                                       ge::graphStatus expectedStatus, LambBrcTilingData<13, 4>* planOut = nullptr)
{
    constexpr size_t inputNum = 13;
    constexpr size_t outputNum = 4;
    ASSERT_EQ(inputDims.size(), inputNum);

    std::vector<gert::StorageShape> inputShapes;
    inputShapes.reserve(inputNum);
    for (const auto& dims : inputDims) {
        inputShapes.push_back(MakeStorageShape(dims));
    }
    std::vector<gert::StorageShape> outputShapes;
    outputShapes.reserve(outputNum);
    for (size_t i = 0; i < outputNum; ++i) {
        outputShapes.push_back(MakeStorageShape(outputDims));
    }
    std::vector<gert::StorageShape*> inputPtrs;
    inputPtrs.reserve(inputNum);
    for (auto& shape : inputShapes) {
        inputPtrs.push_back(&shape);
    }
    std::vector<gert::StorageShape*> outputPtrs;
    outputPtrs.reserve(outputNum);
    for (auto& shape : outputShapes) {
        outputPtrs.push_back(&shape);
    }

    string compile_info_string =
        R"({"hardware_info": {"UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::LambNextMVCompileInfo compile_info;
    string op_type("LambNextMV");
    auto opImpl = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str());
    ASSERT_NE(opImpl, nullptr);
    auto tiling_func = opImpl->tiling;
    auto tiling_parse_func = opImpl->tiling_parse;
    ASSERT_NE(tiling_func, nullptr);
    ASSERT_NE(tiling_parse_func, nullptr);

    string parse_str = R"({})";
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(parse_str.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    ASSERT_NE(kernel_holder.GetContext<gert::TilingParseContext>(), nullptr);
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);

    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    ASSERT_NE(ws_size, nullptr);

    std::vector<uint32_t> instanceNum(inputNum, 1);
    gert::TilingContextFaker faker;
    faker.SetOpType(op_type)
        .NodeIoNum(inputNum, outputNum)
        .IrInstanceNum(instanceNum)
        .InputShapes(inputPtrs)
        .OutputShapes(outputPtrs)
        .CompileInfo(&compile_info)
        .PlatformInfo(reinterpret_cast<char*>(&platform_info));
    for (size_t i = 0; i < inputNum; ++i) {
        faker.NodeInputTd(static_cast<int32_t>(i), dtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    for (size_t i = 0; i < outputNum; ++i) {
        faker.NodeOutputTd(static_cast<int32_t>(i), dtype, ge::FORMAT_ND, ge::FORMAT_ND);
    }
    auto holder = faker.TilingData(param.get()).Workspace(ws_size).Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context, nullptr);
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ge::graphStatus status = tiling_func(tiling_context);
    EXPECT_EQ(status, expectedStatus);
    if (status == ge::GRAPH_SUCCESS && planOut != nullptr) {
        auto* rawTilingData = reinterpret_cast<gert::TilingData*>(param.get());
        *planOut = *reinterpret_cast<const LambBrcTilingData<13, 4>*>(rawTilingData->GetData());
    }
}

TEST_F(LambNextMVTilingTest, lamb_next_mv_tiling_test_fp32)
{
    gert::StorageShape in0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in2_shape = {{1}, {1}};
    gert::StorageShape in3_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in4_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in5_shape = {{1}, {1}};
    gert::StorageShape in6_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in7_shape = {{1}, {1}};
    gert::StorageShape in8_shape = {{1}, {1}};
    gert::StorageShape in9_shape = {{1}, {1}};
    gert::StorageShape in10_shape = {{1}, {1}};
    gert::StorageShape in11_shape = {{1}, {1}};
    gert::StorageShape in12_shape = {{1}, {1}};
    gert::StorageShape out0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out2_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out3_shape = {{16, 8, 375}, {16, 8, 375}};
    string compile_info_string =
        R"({"hardware_info": {"UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::LambNextMVCompileInfo compile_info;
    string op_type("LambNextMV");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    string parse_str = R"({})";
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(parse_str.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(13, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&in0_shape, &in1_shape, &in2_shape, &in3_shape, &in4_shape, &in5_shape, &in6_shape,
                                    &in7_shape, &in8_shape, &in9_shape, &in10_shape, &in11_shape, &in12_shape})
                      .OutputShapes({&out0_shape, &out1_shape, &out2_shape, &out3_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(7, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(8, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(9, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(10, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(11, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(12, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}
TEST_F(LambNextMVTilingTest, lamb_next_mv_tiling_test_fp16)
{
    gert::StorageShape in0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in2_shape = {{1}, {1}};
    gert::StorageShape in3_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in4_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in5_shape = {{1}, {1}};
    gert::StorageShape in6_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in7_shape = {{1}, {1}};
    gert::StorageShape in8_shape = {{1}, {1}};
    gert::StorageShape in9_shape = {{1}, {1}};
    gert::StorageShape in10_shape = {{1}, {1}};
    gert::StorageShape in11_shape = {{1}, {1}};
    gert::StorageShape in12_shape = {{1}, {1}};
    gert::StorageShape out0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out2_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out3_shape = {{16, 8, 375}, {16, 8, 375}};
    string compile_info_string =
        R"({"hardware_info": {"UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::LambNextMVCompileInfo compile_info;
    string op_type("LambNextMV");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    string parse_str = R"({})";
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(parse_str.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(13, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&in0_shape, &in1_shape, &in2_shape, &in3_shape, &in4_shape, &in5_shape, &in6_shape,
                                    &in7_shape, &in8_shape, &in9_shape, &in10_shape, &in11_shape, &in12_shape})
                      .OutputShapes({&out0_shape, &out1_shape, &out2_shape, &out3_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(7, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(8, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(9, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(10, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(11, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(12, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_SUCCESS);
}
TEST_F(LambNextMVTilingTest, lamb_next_mv_tiling_test_dtype_mismatch)
{
    gert::StorageShape in0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in2_shape = {{1}, {1}};
    gert::StorageShape in3_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in4_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in5_shape = {{1}, {1}};
    gert::StorageShape in6_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in7_shape = {{1}, {1}};
    gert::StorageShape in8_shape = {{1}, {1}};
    gert::StorageShape in9_shape = {{1}, {1}};
    gert::StorageShape in10_shape = {{1}, {1}};
    gert::StorageShape in11_shape = {{1}, {1}};
    gert::StorageShape in12_shape = {{1}, {1}};
    gert::StorageShape out0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out2_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out3_shape = {{16, 8, 375}, {16, 8, 375}};
    string compile_info_string =
        R"({"hardware_info": {"UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::LambNextMVCompileInfo compile_info;
    string op_type("LambNextMV");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    string parse_str = R"({})";
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(parse_str.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(13, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&in0_shape, &in1_shape, &in2_shape, &in3_shape, &in4_shape, &in5_shape, &in6_shape,
                                    &in7_shape, &in8_shape, &in9_shape, &in10_shape, &in11_shape, &in12_shape})
                      .OutputShapes({&out0_shape, &out1_shape, &out2_shape, &out3_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(7, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(8, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(9, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(10, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(11, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(12, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}
TEST_F(LambNextMVTilingTest, lamb_next_mv_tiling_test_invalid_dtype)
{
    gert::StorageShape in0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in2_shape = {{1}, {1}};
    gert::StorageShape in3_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in4_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in5_shape = {{1}, {1}};
    gert::StorageShape in6_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape in7_shape = {{1}, {1}};
    gert::StorageShape in8_shape = {{1}, {1}};
    gert::StorageShape in9_shape = {{1}, {1}};
    gert::StorageShape in10_shape = {{1}, {1}};
    gert::StorageShape in11_shape = {{1}, {1}};
    gert::StorageShape in12_shape = {{1}, {1}};
    gert::StorageShape out0_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out1_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out2_shape = {{16, 8, 375}, {16, 8, 375}};
    gert::StorageShape out3_shape = {{16, 8, 375}, {16, 8, 375}};
    string compile_info_string =
        R"({"hardware_info": {"UB_SIZE": 245760, "L2_SIZE": 33554432, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072, "CORE_NUM": 64, "socVersion": "Ascend950"}})";
    map<string, string> soc_infos, aicore_spec, intrinsics, soc_version;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics, soc_version);
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::LambNextMVCompileInfo compile_info;
    string op_type("LambNextMV");
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;
    auto tiling_parse_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling_parse;
    string parse_str = R"({})";
    auto kernel_holder = gert::KernelRunContextFaker()
                             .KernelIONum(2, 1)
                             .Inputs({const_cast<char*>(parse_str.c_str()), reinterpret_cast<void*>(&platform_info)})
                             .Outputs({&compile_info})
                             .Build();
    ASSERT_TRUE(kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->Init());
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("version", soc_version);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    kernel_holder.GetContext<gert::TilingParseContext>()->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap",
                                                                                            intrinsics);
    ASSERT_EQ(tiling_parse_func(kernel_holder.GetContext<gert::KernelContext>()), ge::GRAPH_SUCCESS);
    auto param = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(param, nullptr);
    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(13, 4)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1})
                      .InputShapes({&in0_shape, &in1_shape, &in2_shape, &in3_shape, &in4_shape, &in5_shape, &in6_shape,
                                    &in7_shape, &in8_shape, &in9_shape, &in10_shape, &in11_shape, &in12_shape})
                      .OutputShapes({&out0_shape, &out1_shape, &out2_shape, &out3_shape})
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(6, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(7, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(8, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(9, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(10, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(11, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(12, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(1, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(2, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(3, ge::DT_INT32, ge::FORMAT_ND, ge::FORMAT_ND)
                      .TilingData(param.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    EXPECT_EQ(tiling_func(tiling_context), ge::GRAPH_FAILED);
}

// Normal collapse path must produce the expected plan.
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_bounds_success_collapsed_shape)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    for (size_t idx : {0, 1, 3, 4, 6}) {
        inputDims[idx] = {16, 8, 375};
    }
    LambBrcTilingData<13, 4> plan{};
    RunLambNextMVBrcTilingCase(inputDims, {16, 8, 375}, ge::DT_FLOAT, ge::GRAPH_SUCCESS, &plan);
    EXPECT_EQ(plan.totalNum, 16ULL * 8ULL * 375ULL);
    EXPECT_EQ(plan.collapsedRank, 1U);
}

TEST_F(LambNextMVTilingTest, long_broadcast_row_uses_aligned_core_ranges)
{
    const std::vector<int64_t> output{2, 2, 2, 2, 2, 157107};
    std::vector<std::vector<int64_t>> inputs(13, {1});
    for (size_t idx : {0, 1, 3, 6}) {
        inputs[idx] = output;
    }
    inputs[4] = {2, 2, 1, 2, 1, 1};
    LambBrcTilingData<13, 4> plan{};
    RunLambNextMVBrcTilingCase(inputs, output, ge::DT_FLOAT, ge::GRAPH_SUCCESS, &plan);
    ASSERT_EQ(plan.tilingKey, LAMB_BRC_KEY_LONG_ROW);
    EXPECT_EQ(plan.outShape[plan.splitAxis], 2U * 157107U);
    EXPECT_GT(plan.usedCoreNum, 1U);
    EXPECT_GT(plan.perCoreElems, 0U);
    EXPECT_EQ((plan.perCoreElems * sizeof(float)) % LAMB_BRC_GM_BLOCK_BYTES, 0U);
}

TEST_F(LambNextMVTilingTest, short_rows_batch_across_broadcast_patterns)
{
    struct Case {
        std::vector<int64_t> output;
        std::vector<int64_t> broadcastInput;
        ge::DataType dtype;
    };
    const Case cases[] = {
        {{1686685, 2, 2}, {1, 1, 2}, ge::DT_FLOAT},
        {{6, 2, 2, 2, 5386, 2, 2, 2}, {1, 2, 1, 2, 5386, 2, 1, 2}, ge::DT_FLOAT16},
        {{2274076, 1, 3}, {2274076, 1, 1}, ge::DT_FLOAT},
        {{1, 12, 11, 13, 7, 11, 8}, {1, 12, 11, 1, 1, 1, 8}, ge::DT_FLOAT},
        {{132, 1001, 16}, {132, 1, 16}, ge::DT_FLOAT16},
    };
    for (const auto& item : cases) {
        SCOPED_TRACE(::testing::PrintToString(item.output));
        std::vector<std::vector<int64_t>> inputs(13, {1});
        for (size_t idx : {0, 1, 3, 6}) {
            inputs[idx] = item.output;
        }
        inputs[4] = item.broadcastInput;
        LambBrcTilingData<13, 4> plan{};
        RunLambNextMVBrcTilingCase(inputs, item.output, item.dtype, ge::GRAPH_SUCCESS, &plan);
        ASSERT_EQ(plan.tilingKey, LAMB_BRC_KEY_SHORT_ROW);
        ASSERT_GT(plan.usedCoreNum, 1U);
        const size_t elemBytes = item.dtype == ge::DT_FLOAT16 ? sizeof(uint16_t) : sizeof(float);
        EXPECT_EQ(plan.perCoreElems * elemBytes % LAMB_BRC_GM_BLOCK_BYTES, 0U);
        EXPECT_GE(plan.perCoreElems * plan.usedCoreNum, plan.totalNum);
        EXPECT_LT(plan.perCoreElems * (plan.usedCoreNum - 1), plan.totalNum);
        EXPECT_GT(plan.tileLen, item.output.back());
    }
}

TEST_F(LambNextMVTilingTest, two_gm_block_rows_keep_block_tiling)
{
    const std::vector<int64_t> output{132, 1001, 16};
    std::vector<std::vector<int64_t>> inputs(13, {1});
    for (size_t idx : {0, 1, 3, 6}) {
        inputs[idx] = output;
    }
    inputs[4] = {132, 1, 16};
    LambBrcTilingData<13, 4> plan{};
    RunLambNextMVBrcTilingCase(inputs, output, ge::DT_FLOAT, ge::GRAPH_SUCCESS, &plan);
    EXPECT_EQ(plan.tilingKey, LAMB_BRC_KEY_BLOCK);
}

TEST_F(LambNextMVTilingTest, nonempty_output_must_match_input_broadcast)
{
    const std::vector<std::vector<int64_t>> inputs(13, {1, 3});
    RunLambNextMVBrcTilingCase(inputs, {2, 3}, ge::DT_FLOAT, ge::GRAPH_FAILED);
    RunLambNextMVBrcTilingCase(inputs, {1, 3}, ge::DT_FLOAT, ge::GRAPH_SUCCESS);
}

TEST_F(LambNextMVTilingTest, all_scalar_inputs_produce_single_element_vector)
{
    const std::vector<std::vector<int64_t>> scalars(13);
    RunLambNextMVBrcTilingCase(scalars, {1}, ge::DT_FLOAT, ge::GRAPH_SUCCESS);
    RunLambNextMVBrcTilingCase(scalars, {}, ge::DT_FLOAT, ge::GRAPH_FAILED);
}

TEST_F(LambNextMVTilingTest, empty_output_must_match_input_broadcast)
{
    std::vector<std::vector<int64_t>> inputs(13, {1});
    inputs[0] = {2, 3};
    RunLambNextMVBrcTilingCase(inputs, {0, 3}, ge::DT_FLOAT, ge::GRAPH_FAILED);
    inputs[0] = {1, 3};
    RunLambNextMVBrcTilingCase(inputs, {0, 3}, ge::DT_FLOAT, ge::GRAPH_FAILED);

    inputs[0] = {0, 3};
    LambBrcTilingData<13, 4> plan{};
    RunLambNextMVBrcTilingCase(inputs, {0, 3}, ge::DT_FLOAT, ge::GRAPH_SUCCESS, &plan);
    EXPECT_EQ(plan.usedCoreNum, 0);
    RunLambNextMVBrcTilingCase(inputs, {0, 4}, ge::DT_FLOAT, ge::GRAPH_FAILED);

    inputs[1] = {2, 3};
    RunLambNextMVBrcTilingCase(inputs, {0, 3}, ge::DT_FLOAT, ge::GRAPH_FAILED);
    inputs[0] = {0, 1};
    inputs[1] = {1, 3};
    RunLambNextMVBrcTilingCase(inputs, {0, 3}, ge::DT_FLOAT, ge::GRAPH_SUCCESS);
}

TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_bounds_reject_rank_over_limit)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    ScopedErrorContext errorContext;
    RunLambNextMVBrcTilingCase(inputDims, std::vector<int64_t>(9, 2), ge::DT_FLOAT, ge::GRAPH_FAILED);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 1U);
    EXPECT_EQ(error.code, "EZ0012");
    EXPECT_EQ(ErrorValue(error, "param_name"), "y1");
    EXPECT_EQ(ErrorValue(error, "incorrect_dim"), "9D");
}

// A single dim above UINT32_MAX must be rejected.
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_bounds_reject_dim_over_uint32)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    ScopedErrorContext errorContext;
    RunLambNextMVBrcTilingCase(inputDims, {4294967296LL}, ge::DT_FLOAT, ge::GRAPH_FAILED);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 1U);
    EXPECT_EQ(error.code, "EZ0009");
    EXPECT_EQ(ErrorValue(error, "param_name"), "y1");
}

// Collapse multiplication above INT64_MAX must be rejected.
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_bounds_reject_collapse_overflow)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    ScopedErrorContext errorContext;
    RunLambNextMVBrcTilingCase(inputDims, {4294967295LL, 4294967295LL}, ge::DT_FLOAT, ge::GRAPH_FAILED);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 1U);
    EXPECT_EQ(error.code, "EZ0009");
    EXPECT_EQ(ErrorValue(error, "param_name"), "y1");
    EXPECT_EQ(ErrorValue(error, "incorrect_shape"), "collapsed dim product");
}

// Total element count above UINT64_MAX must be rejected
// without collapsing the axes (input 0 broadcasts on the middle axis to keep them separate).
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_bounds_reject_total_overflow)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    inputDims[0] = {4294967295LL, 1, 2};
    ScopedErrorContext errorContext;
    RunLambNextMVBrcTilingCase(inputDims, {4294967295LL, 4294967295LL, 2}, ge::DT_FLOAT, ge::GRAPH_FAILED);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 1U);
    EXPECT_EQ(error.code, "EZ0009");
    EXPECT_EQ(ErrorValue(error, "param_name"), "y1");
    EXPECT_EQ(ErrorValue(error, "incorrect_shape"), "total element count");
}

// Input rank above the output rank must be rejected.
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_bounds_reject_input_rank_over_output)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    inputDims[0] = {2, 3};
    ScopedErrorContext errorContext;
    RunLambNextMVBrcTilingCase(inputDims, {3}, ge::DT_FLOAT, ge::GRAPH_FAILED);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 1U);
    EXPECT_EQ(error.code, "EZ0012");
    EXPECT_EQ(ErrorValue(error, "param_name"), "input0");
    EXPECT_EQ(ErrorValue(error, "incorrect_dim"), "2D");
}

// Collapsed output dim above UINT32_MAX must be rejected.
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_bounds_reject_collapsed_output_over_uint32)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    ScopedErrorContext errorContext;
    RunLambNextMVBrcTilingCase(inputDims, {65536, 65536}, ge::DT_FLOAT, ge::GRAPH_FAILED);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 1U);
    EXPECT_EQ(error.code, "EZ0009");
    EXPECT_EQ(ErrorValue(error, "param_name"), "y1");
    EXPECT_EQ(ErrorValue(error, "incorrect_shape"), "4294967296");
}

// Collapsed input dim above INT64_MAX must be rejected.
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_bounds_reject_collapsed_input_int64_overflow)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    inputDims[0] = {2, 4611686018427387904LL};
    ScopedErrorContext errorContext;
    RunLambNextMVBrcTilingCase(inputDims, {2, 2}, ge::DT_FLOAT, ge::GRAPH_FAILED);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 1U);
    EXPECT_EQ(error.code, "EZ0009");
    EXPECT_EQ(ErrorValue(error, "param_name"), "input0");
    EXPECT_EQ(ErrorValue(error, "incorrect_shape"), "collapsed dim product");
}

// Collapsed input dim above UINT32_MAX must be rejected.
TEST_F(LambNextMVTilingTest, lamb_next_mv_brc_bounds_reject_collapsed_input_over_uint32)
{
    std::vector<std::vector<int64_t>> inputDims(13, std::vector<int64_t>{1});
    inputDims[0] = {2, 2147483648LL};
    ScopedErrorContext errorContext;
    RunLambNextMVBrcTilingCase(inputDims, {2, 2}, ge::DT_FLOAT, ge::GRAPH_FAILED);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 1U);
    EXPECT_EQ(error.code, "EZ0009");
    EXPECT_EQ(ErrorValue(error, "param_name"), "input0");
    EXPECT_EQ(ErrorValue(error, "incorrect_shape"), "4294967296");
}
