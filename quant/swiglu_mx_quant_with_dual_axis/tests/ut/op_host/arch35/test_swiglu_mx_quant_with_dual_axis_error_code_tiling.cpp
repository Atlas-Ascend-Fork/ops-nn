/*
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
#include <map>
#include <memory>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"
#include "tiling_case_executor.h"
#include "base/err_mgr.h"
#include "platform/platform_infos_def.h"
#include "ut_op_common.h"
#include "ut_op_util.h"
#include "test_cube_util.h"
#include "kernel_run_context_facker.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "error_util.h"
#include "../../../../op_host/arch35/swiglu_mx_quant_with_dual_axis_tiling_arch35.h"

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

void ExpectSingleFormalError(const CapturedError& error, const std::string& expectedCode, size_t expectedArgCount)
{
    EXPECT_EQ(error.count, 1U) << "actual code=" << error.code;
    EXPECT_EQ(error.code, expectedCode);
    EXPECT_EQ(error.keys.size(), expectedArgCount);
    EXPECT_EQ(error.values.size(), expectedArgCount);
}

constexpr const char* kOpName = "SwigluMxQuantWithDualAxis";
static optiling::SwigluMxQuantWithDualAxisCompileInfo g_compileInfo{};
using TensorDesc = gert::TilingContextPara::TensorDescription;
using OpAttr = gert::TilingContextPara::OpAttr;

gert::StorageShape MakeShape(const std::vector<int64_t>& dims)
{
    gert::StorageShape shape{};
    for (const int64_t dim : dims) {
        shape.MutableOriginShape().AppendDim(dim);
        shape.MutableStorageShape().AppendDim(dim);
    }
    return shape;
}

struct DualAxisParams {
    ge::DataType xDtype = ge::DT_FLOAT16;
    ge::DataType yDtype = ge::DT_FLOAT8_E4M3FN;
    ge::DataType scaleDtype = ge::DT_FLOAT8_E8M0;
    std::vector<int64_t> xDims = {2, 512};
    std::vector<int64_t> yDims = {2, 256};
    std::vector<int64_t> scale1Dims = {2, 4, 2};
    std::vector<int64_t> scale2Dims = {1, 256, 2};
    bool activateLeft = true;
    std::string roundMode = "rint";
    int64_t scaleAlg = 0;
    int64_t dstType = 36;
    uint64_t coreNum = 64U;
    uint64_t ubSize = 262144U;
};

std::vector<OpAttr> MakeAttrs(const DualAxisParams& p)
{
    return {
        {"activate_left", Ops::NN::AnyValue::CreateFrom<bool>(p.activateLeft)},
        {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>(p.roundMode)},
        {"scale_alg", Ops::NN::AnyValue::CreateFrom<int64_t>(p.scaleAlg)},
        {"dst_type", Ops::NN::AnyValue::CreateFrom<int64_t>(p.dstType)},
    };
}

gert::TilingContextPara MakePara(const DualAxisParams& p)
{
    const std::vector<TensorDesc> inputs = {{MakeShape(p.xDims), p.xDtype, ge::FORMAT_ND}};
    const std::vector<TensorDesc> outputs = {
        {MakeShape(p.yDims), p.yDtype, ge::FORMAT_ND},
        {MakeShape(p.scale1Dims), p.scaleDtype, ge::FORMAT_ND},
        {MakeShape(p.yDims), p.yDtype, ge::FORMAT_ND},
        {MakeShape(p.scale2Dims), p.scaleDtype, ge::FORMAT_ND},
    };
    return gert::TilingContextPara(kOpName, inputs, outputs, MakeAttrs(p), &g_compileInfo, p.coreNum, p.ubSize);
}

const char* kRawCompileInfo = R"({
     "hardware_info": {"BT_SIZE": 0, "load3d_constraints": "1",
                       "Intrinsic_fix_pipe_l0c2out": false,
                       "Intrinsic_data_move_l12ub": true,
                       "Intrinsic_data_move_l0c2ub": true,
                       "Intrinsic_data_move_out2l1_nd2nz": false,
                       "UB_SIZE": 253952, "L2_SIZE": 33554432, "L1_SIZE": 524288,
                       "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 131072,
                       "CORE_NUM": 64}
                       })";

struct RawContext {
    gert::KernelRunContextHolder holder;
    gert::StorageShape xShape;
    gert::StorageShape yShape;
    gert::StorageShape scale1Shape;
    gert::StorageShape scale2Shape;
    fe::PlatFormInfos platformInfo;
    std::unique_ptr<uint8_t[]> tilingData;
    std::unique_ptr<uint8_t[]> workspace;
};

std::unique_ptr<RawContext> BuildRawContext(const DualAxisParams& p, bool withTilingData = true,
                                            bool withWorkspace = true)
{
    auto raw = std::make_unique<RawContext>();
    raw->xShape = MakeShape(p.xDims);
    raw->yShape = MakeShape(p.yDims);
    raw->scale1Shape = MakeShape(p.scale1Dims);
    raw->scale2Shape = MakeShape(p.scale2Dims);
    std::map<std::string, std::string> socInfos;
    std::map<std::string, std::string> aicoreSpec;
    std::map<std::string, std::string> intrinsics;
    std::map<std::string, std::string> socVersions = {{"Short_SoC_version", "Ascend950"}, {"NpuArch", "3510"}};
    GetPlatFormInfos(kRawCompileInfo, socInfos, aicoreSpec, intrinsics);
    raw->platformInfo.Init();
    auto faker = gert::TilingContextFaker();
    faker.SetOpType(kOpName)
        .NodeIoNum(1, 4)
        .IrInstanceNum({1})
        .InputShapes({&raw->xShape})
        .OutputShapes({&raw->yShape, &raw->scale1Shape, &raw->yShape, &raw->scale2Shape})
        .CompileInfo(&g_compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&raw->platformInfo))
        .NodeInputTd(0, p.xDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, p.yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(1, p.scaleDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(2, p.yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(3, p.scaleDtype, ge::FORMAT_ND, ge::FORMAT_ND);
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs;
    for (const auto& attr : MakeAttrs(p)) {
        attrs.emplace_back(attr.attrName_, attr.attr_);
    }
    faker.NodeAttrs(attrs);
    if (withTilingData) {
        raw->tilingData = gert::TilingData::CreateCap(4096);
        faker.TilingData(raw->tilingData.get());
    }
    if (withWorkspace) {
        raw->workspace = gert::ContinuousVector::Create<size_t>(4096);
        faker.Workspace(reinterpret_cast<gert::ContinuousVector*>(raw->workspace.get()));
    }
    raw->holder = faker.Build();
    auto* context = raw->holder.GetContext<gert::TilingContext>();
    if (context != nullptr) {
        context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
        context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
        context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
        context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
        context->GetPlatformInfo()->SetPlatformRes("version", socVersions);
    }
    return raw;
}

ge::graphStatus RunRawTiling(const std::unique_ptr<RawContext>& raw)
{
    auto* tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl(kOpName)->tiling;
    return tilingFunc(raw->holder.GetContext<gert::TilingContext>());
}

ge::graphStatus CheckRequiredInput(gert::TilingContext* context, void* ptr)
{
    OP_CHECK_NULL_WITH_INVALID_INPUT(context, ptr, "x");
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus CheckExecutionContract(gert::TilingContext* context, void* ptr)
{
    OP_CHECK_NULL_EXEC_FAILURE(context, ptr, "injected framework contract failure");
    return ge::GRAPH_SUCCESS;
}

class SwigluMxQuantWithDualAxisErrorCodeTest : public testing::Test {
protected:
    static void SetUpTestCase() { (void)Ops::Base::ToString(ge::DT_FLOAT16); }
};

TEST_F(SwigluMxQuantWithDualAxisErrorCodeTest, valid_baseline_reports_no_error)
{
    ScopedErrorContext errorContext;
    TilingInfo tilingInfo;
    ASSERT_TRUE(ExecuteTiling(MakePara(DualAxisParams()), tilingInfo));
    EXPECT_GT(tilingInfo.tilingKey, 0U);
    const auto error = CaptureError();
    EXPECT_EQ(error.count, 0U) << "actual code=" << error.code;
}

TEST_F(SwigluMxQuantWithDualAxisErrorCodeTest, invalid_x_dtype_preserves_formal_first_error)
{
    DualAxisParams p;
    p.xDtype = ge::DT_INT32;
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ0019", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "x");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
}

TEST_F(SwigluMxQuantWithDualAxisErrorCodeTest, invalid_y_shape_preserves_formal_first_error_through_wrappers)
{
    DualAxisParams p;
    p.xDims = {2, 510};
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ0009", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "y1");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
}

TEST_F(SwigluMxQuantWithDualAxisErrorCodeTest, invalid_round_mode_preserves_formal_first_error)
{
    DualAxisParams p;
    p.roundMode = "ceil";
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ0024", 4U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "round_mode");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
}

TEST_F(SwigluMxQuantWithDualAxisErrorCodeTest, invalid_scale_rank_preserves_formal_first_error_through_wrappers)
{
    DualAxisParams p;
    p.scale1Dims = {2, 4};
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ0013", 4U);
    EXPECT_EQ(ErrorValue(error, "param_names"), "mx_scale1 and mx_scale2");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
}

TEST_F(SwigluMxQuantWithDualAxisErrorCodeTest, core_num_zero_reports_ez1008_once)
{
    DualAxisParams p;
    p.coreNum = 0U;
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ1008", 2U);
    EXPECT_EQ(ErrorValue(error, "opName"), kOpName);
    EXPECT_EQ(ErrorValue(error, "reason"), "Failed to get core num, totalCoreNum is 0, expected greater than 0.");
}

TEST_F(SwigluMxQuantWithDualAxisErrorCodeTest, ub_size_zero_reports_ez1008_once)
{
    DualAxisParams p;
    p.ubSize = 0U;
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ1008", 2U);
    EXPECT_EQ(ErrorValue(error, "opName"), kOpName);
    EXPECT_EQ(ErrorValue(error, "reason"), "Failed to get UB size, ubSize is 0 bytes, expected greater than 0.");
}

TEST_F(SwigluMxQuantWithDualAxisErrorCodeTest, ub_insufficient_reports_ez1008_once)
{
    DualAxisParams p;
    p.ubSize = 1024U;
    ScopedErrorContext errorContext;
    ExecuteTestCase(MakePara(p), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ1008", 2U);
    EXPECT_EQ(ErrorValue(error, "opName"), kOpName);
    EXPECT_EQ(ErrorValue(error, "reason"), "The basic split block (64, 256) cannot fit, required UB size is 238080 "
                                           "bytes, available UB size is 1024 bytes.");
}

TEST_F(SwigluMxQuantWithDualAxisErrorCodeTest, tiling_data_null_reports_ez1008_once)
{
    auto raw = BuildRawContext(DualAxisParams(), false, true);
    ASSERT_NE(raw->holder.GetContext<gert::TilingContext>(), nullptr);
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunRawTiling(raw), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ1008", 2U);
    EXPECT_EQ(ErrorValue(error, "opName"), kOpName);
    EXPECT_EQ(ErrorValue(error, "reason"), "tiling data ptr is null");
}

TEST_F(SwigluMxQuantWithDualAxisErrorCodeTest, workspace_null_reports_ez1008_once)
{
    auto raw = BuildRawContext(DualAxisParams(), true, false);
    ASSERT_NE(raw->holder.GetContext<gert::TilingContext>(), nullptr);
    ScopedErrorContext errorContext;
    EXPECT_EQ(RunRawTiling(raw), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ1008", 2U);
    EXPECT_EQ(ErrorValue(error, "opName"), kOpName);
    EXPECT_EQ(ErrorValue(error, "reason"), "workspace sizes is null");
}

TEST_F(SwigluMxQuantWithDualAxisErrorCodeTest, null_tiling_context_reports_ez1008_once)
{
    ScopedErrorContext errorContext;
    EXPECT_EQ(optiling::TilingForSwigluMxQuantWithDualAxis(nullptr), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ1008", 2U);
    EXPECT_EQ(ErrorValue(error, "opName"), "SwigluMxQuantWithDualAxisTiling");
    EXPECT_EQ(ErrorValue(error, "reason"), "Tiling context is null.");
}

TEST_F(SwigluMxQuantWithDualAxisErrorCodeTest, null_tiling_parse_context_reports_ez1008_once)
{
    ScopedErrorContext errorContext;
    EXPECT_EQ(optiling::TilingPrepareForSwigluMxQuantWithDualAxis(nullptr), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ1008", 2U);
    EXPECT_EQ(ErrorValue(error, "opName"), "SwigluMxQuantWithDualAxisTiling");
    EXPECT_EQ(ErrorValue(error, "reason"), "TilingParse context is null.");
}

TEST_F(SwigluMxQuantWithDualAxisErrorCodeTest, required_input_null_entry_reports_ez0004_once)
{
    auto raw = BuildRawContext(DualAxisParams());
    ASSERT_NE(raw->holder.GetContext<gert::TilingContext>(), nullptr);
    ScopedErrorContext errorContext;
    EXPECT_EQ(CheckRequiredInput(raw->holder.GetContext<gert::TilingContext>(), nullptr), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ0004", 2U);
    EXPECT_EQ(ErrorValue(error, "param_name"), "x");
    EXPECT_EQ(ErrorValue(error, "op_name"), kOpName);
}

TEST_F(SwigluMxQuantWithDualAxisErrorCodeTest, execution_null_entry_reports_ez1008_once)
{
    auto raw = BuildRawContext(DualAxisParams());
    ASSERT_NE(raw->holder.GetContext<gert::TilingContext>(), nullptr);
    ScopedErrorContext errorContext;
    EXPECT_EQ(CheckExecutionContract(raw->holder.GetContext<gert::TilingContext>(), nullptr), ge::GRAPH_FAILED);
    const auto error = CaptureError();
    ExpectSingleFormalError(error, "EZ1008", 2U);
    EXPECT_EQ(ErrorValue(error, "opName"), kOpName);
    EXPECT_EQ(ErrorValue(error, "reason"), "injected framework contract failure");
}
} // namespace
