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
#include <initializer_list>
#include <map>
#include <string>
#include <vector>
#include <gtest/gtest.h>
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "register/op_impl_registry.h"
#include "kernel_run_context_facker.h"
#include "../../../op_kernel/arch35/inplace_gemm_symm_tiling_data.h"
#include "../../../op_kernel/arch35/inplace_gemm_symm_tiling_key.h"
#include "platform/platform_infos_def.h"
#include "test_cube_util.h"

using namespace std;

namespace {

struct InplaceGemmSymmTilingParam {
    string caseName;
    initializer_list<int64_t> aShape;
    initializer_list<int64_t> bShape;
    initializer_list<int64_t> cShape;
    initializer_list<int64_t> yShape;
    float alpha{1.0F};
    float beta{1.0F};
    bool transA{false};
    bool transB{false};
    string side{"left"};
    string fillMode{"up"};
    ge::DataType dtype{ge::DT_FLOAT16};
    ge::DataType bDtype{ge::DT_FLOAT16};
    ge::DataType cDtype{ge::DT_FLOAT16};
    ge::DataType yDtype{ge::DT_FLOAT16};
    ge::Format aFormat{ge::FORMAT_ND};
    ge::Format bFormat{ge::FORMAT_ND};
    ge::Format cFormat{ge::FORMAT_ND};
    ge::Format yFormat{ge::FORMAT_ND};
    ge::graphStatus expectStatus{ge::GRAPH_SUCCESS};
    int64_t expectM{0};
    int64_t expectN{0};
    int64_t expectBatch{1};
};

class InplaceGemmSymmTilingTest : public testing::TestWithParam<InplaceGemmSymmTilingParam> {};

static const string kAscend950CompileInfo = R"({
    "hardware_info": {"BT_SIZE": 4096, "load3d_constraints": "unknown",
    "Intrinsic_fix_pipe_l0c2out": true, "Intrinsic_data_move_l12ub": false,
    "Intrinsic_data_move_l0c2ub": false, "Intrinsic_data_move_out2l1_nd2nz": true,
    "UB_SIZE": 253952, "L2_SIZE": 134217728, "L1_SIZE": 524288,
    "L0A_SIZE": 65536, "L0B_SIZE": 65536, "L0C_SIZE": 262144,
    "CORE_NUM": 32, "socVersion": "Ascend950",
    "core_type_list": "CubeCore,VectorCore",
    "cube_core_cnt": 32, "vector_core_cnt": 64}
})";

void RunTilingCase(const InplaceGemmSymmTilingParam& param)
{
    gert::StorageShape aShape = {param.aShape, param.aShape};
    gert::StorageShape bShape = {param.bShape, param.bShape};
    gert::StorageShape cShape = {param.cShape, param.cShape};
    gert::StorageShape yShape = {param.yShape, param.yShape};

    fe::PlatFormInfos platformInfo;
    platformInfo.Init();
    struct InplaceGemmSymmUtCompileInfo {
    } compileInfo;

    map<string, string> socInfos;
    map<string, string> aicoreSpec;
    map<string, string> intrinsics;
    map<string, string> socVersion;
    GetPlatFormInfos(kAscend950CompileInfo.c_str(), socInfos, aicoreSpec, intrinsics, socVersion);

    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceGemmSymm"), nullptr);
    auto tilingFunc = gert::OpImplRegistry::GetInstance().GetOpImpl("InplaceGemmSymm")->tiling;

    auto tilingData = gert::TilingData::CreateCap(4096);
    auto workspaceHolder = gert::ContinuousVector::Create<size_t>(16);
    auto workspace = reinterpret_cast<gert::ContinuousVector*>(workspaceHolder.get());
    auto holder = gert::TilingContextFaker()
                      .SetOpType("InplaceGemmSymm")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes({&aShape, &bShape, &cShape})
                      .OutputShapes({&yShape})
                      .NodeAttrs({{"alpha", Ops::NN::AnyValue::CreateFrom<float>(param.alpha)},
                                  {"beta", Ops::NN::AnyValue::CreateFrom<float>(param.beta)},
                                  {"transpose_a", Ops::NN::AnyValue::CreateFrom<bool>(param.transA)},
                                  {"transpose_b", Ops::NN::AnyValue::CreateFrom<bool>(param.transB)},
                                  {"symm_type", Ops::NN::AnyValue::CreateFrom<std::string>("inplace")},
                                  {"op_impl_mode", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"side", Ops::NN::AnyValue::CreateFrom<std::string>(param.side)},
                                  {"fill_mode", Ops::NN::AnyValue::CreateFrom<std::string>(param.fillMode)}})
                      .NodeInputTd(0, param.dtype, param.aFormat, param.aFormat)
                      .NodeInputTd(1, param.bDtype, param.bFormat, param.bFormat)
                      .NodeInputTd(2, param.cDtype, param.cFormat, param.cFormat)
                      .NodeOutputTd(0, param.yDtype, param.yFormat, param.yFormat)
                      .CompileInfo(&compileInfo)
                      .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
                      .TilingData(tilingData.get())
                      .Workspace(workspace)
                      .Build();

    auto* context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(context->GetPlatformInfo(), nullptr);
    context->GetPlatformInfo()->SetPlatformRes("version", socVersion);
    context->GetPlatformInfo()->SetPlatformRes("SoCInfo", socInfos);
    context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicoreSpec);
    context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    context->GetPlatformInfo()->SetCoreNumByCoreType("VectorCore");
    context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    context->GetWorkspaceSizes(1)[0] = 123;

    EXPECT_EQ(tilingFunc(context), param.expectStatus) << param.caseName;
    if (param.expectStatus != ge::GRAPH_SUCCESS) {
        return;
    }

    const uint32_t fillCode = param.fillMode == "low" ? SYMM_TPL_FILL_MODE_LOW : SYMM_TPL_FILL_MODE_UP;
    EXPECT_EQ(context->GetTilingKey(),
              GET_TPL_TILING_KEY(SYMM_API_LEVEL_TENSOR, SYMM_TRANS_FALSE,
                                 param.transB ? SYMM_TRANS_TRUE : SYMM_TRANS_FALSE, fillCode, SYMM_TPL_SIDE_LEFT));
    ASSERT_GE(context->GetRawTilingData()->GetDataSize(), sizeof(GemmSymmTilingData));
    const auto* data = reinterpret_cast<const GemmSymmTilingData*>(context->GetRawTilingData()->GetData());
    EXPECT_EQ(data->m, param.expectM) << param.caseName;
    EXPECT_EQ(data->k, param.expectM) << param.caseName;
    EXPECT_EQ(data->n, param.expectN) << param.caseName;
    EXPECT_EQ(data->batch, param.expectBatch) << param.caseName;
    EXPECT_GE(data->usedCoreNum, 1U);
    EXPECT_LE(data->usedCoreNum, 32U);
    EXPECT_EQ(context->GetBlockDim(), data->usedCoreNum);
    EXPECT_GE(data->baseM, 32U);
    EXPECT_GE(data->baseN, 32U);
    EXPECT_GE(data->baseK, 1U);
    EXPECT_FLOAT_EQ(data->alpha, param.alpha);
    EXPECT_FLOAT_EQ(data->beta, param.beta);
    EXPECT_EQ(data->isHf32, param.dtype == ge::DT_FLOAT ? 1U : 0U);
    EXPECT_EQ(context->GetWorkspaceSizes(1)[0] % 512U, 0U);
}

static const InplaceGemmSymmTilingParam kCases[] = {
    {"fp16_up",
     {128, 128},
     {128, 64},
     {128, 64},
     {128, 64},
     1.0F,
     1.0F,
     false,
     false,
     "left",
     "up",
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::GRAPH_SUCCESS,
     128,
     64,
     1},
    {"bf16_low",
     {64, 64},
     {64, 96},
     {64, 96},
     {64, 96},
     0.5F,
     1.5F,
     false,
     false,
     "left",
     "low",
     ge::DT_BF16,
     ge::DT_BF16,
     ge::DT_BF16,
     ge::DT_BF16,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::GRAPH_SUCCESS,
     64,
     96,
     1},
    {"transpose_b",
     {64, 64},
     {96, 64},
     {64, 96},
     {64, 96},
     1.0F,
     1.0F,
     false,
     true,
     "left",
     "up",
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::GRAPH_SUCCESS,
     64,
     96,
     1},
    {"batch",
     {2, 64, 64},
     {2, 64, 32},
     {2, 64, 32},
     {2, 64, 32},
     1.0F,
     1.0F,
     false,
     false,
     "left",
     "up",
     ge::DT_BF16,
     ge::DT_BF16,
     ge::DT_BF16,
     ge::DT_BF16,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::GRAPH_SUCCESS,
     64,
     32,
     2},
    {"fp32_hf32",
     {64, 64},
     {64, 32},
     {64, 32},
     {64, 32},
     1.0F,
     1.0F,
     false,
     false,
     "left",
     "up",
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     ge::DT_FLOAT,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::GRAPH_SUCCESS,
     64,
     32,
     1},
    {"empty_n",
     {64, 64},
     {64, 0},
     {64, 0},
     {64, 0},
     1.0F,
     1.0F,
     false,
     false,
     "left",
     "up",
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::GRAPH_SUCCESS,
     64,
     0,
     1},
    {"empty_batch",
     {0, 64, 64},
     {0, 64, 32},
     {0, 64, 32},
     {0, 64, 32},
     1.0F,
     1.0F,
     false,
     false,
     "left",
     "up",
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::GRAPH_SUCCESS,
     64,
     32,
     0},
    {"alpha_zero",
     {64, 64},
     {64, 32},
     {64, 32},
     {64, 32},
     0.0F,
     0.0F,
     false,
     false,
     "left",
     "up",
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::GRAPH_SUCCESS,
     64,
     32,
     1},
    {"reject_side_right",
     {32, 32},
     {64, 32},
     {64, 32},
     {64, 32},
     1.0F,
     1.0F,
     false,
     false,
     "right",
     "up",
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::GRAPH_FAILED},
    {"reject_fill_mode",
     {64, 64},
     {64, 32},
     {64, 32},
     {64, 32},
     1.0F,
     1.0F,
     false,
     false,
     "left",
     "full",
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::GRAPH_FAILED},
    {"reject_dtype_mismatch",
     {64, 64},
     {64, 32},
     {64, 32},
     {64, 32},
     1.0F,
     1.0F,
     false,
     false,
     "left",
     "up",
     ge::DT_FLOAT16,
     ge::DT_BF16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::GRAPH_FAILED},
    {"reject_dtype_int8",
     {64, 64},
     {64, 32},
     {64, 32},
     {64, 32},
     1.0F,
     1.0F,
     false,
     false,
     "left",
     "up",
     ge::DT_INT8,
     ge::DT_INT8,
     ge::DT_INT8,
     ge::DT_INT8,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::GRAPH_FAILED},
    {"reject_a_nz",  {64, 64},       {64, 32},       {64, 32},
     {64, 32},       1.0F,           1.0F,           false,
     false,          "left",         "up",           ge::DT_FLOAT16,
     ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::FORMAT_FRACTAL_NZ,
     ge::FORMAT_ND,  ge::FORMAT_ND,  ge::FORMAT_ND,  ge::GRAPH_FAILED},
    {"reject_b_nz",
     {64, 64},
     {64, 32},
     {64, 32},
     {64, 32},
     1.0F,
     1.0F,
     false,
     false,
     "left",
     "up",
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::FORMAT_ND,
     ge::FORMAT_FRACTAL_NZ,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::GRAPH_FAILED},
    {"reject_c_nz",  {64, 64},        {64, 32},       {64, 32},      {64, 32},      1.0F,
     1.0F,           false,           false,          "left",        "up",          ge::DT_FLOAT16,
     ge::DT_FLOAT16, ge::DT_FLOAT16,  ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_FRACTAL_NZ,
     ge::FORMAT_ND,  ge::GRAPH_FAILED},
    {"reject_y_nz",
     {64, 64},
     {64, 32},
     {64, 32},
     {64, 32},
     1.0F,
     1.0F,
     false,
     false,
     "left",
     "up",
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_FRACTAL_NZ,
     ge::GRAPH_FAILED},
    {"reject_rank1", {64},           {64},           {64},           {64},
     1.0F,           1.0F,           false,          false,          "left",
     "up",           ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16, ge::DT_FLOAT16,
     ge::FORMAT_ND,  ge::FORMAT_ND,  ge::FORMAT_ND,  ge::FORMAT_ND,  ge::GRAPH_FAILED},
    {"reject_a_not_square",
     {64, 32},
     {64, 32},
     {64, 32},
     {64, 32},
     1.0F,
     1.0F,
     false,
     false,
     "left",
     "up",
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::GRAPH_FAILED},
    {"reject_b_shape",
     {64, 64},
     {64, 31},
     {64, 32},
     {64, 32},
     1.0F,
     1.0F,
     false,
     false,
     "left",
     "up",
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::GRAPH_FAILED},
    {"reject_c_shape",
     {64, 64},
     {64, 32},
     {64, 31},
     {64, 32},
     1.0F,
     1.0F,
     false,
     false,
     "left",
     "up",
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::GRAPH_FAILED},
    {"reject_y_shape",
     {64, 64},
     {64, 32},
     {64, 32},
     {64, 31},
     1.0F,
     1.0F,
     false,
     false,
     "left",
     "up",
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::GRAPH_FAILED},
    {"reject_batch_mismatch",
     {2, 64, 64},
     {1, 64, 32},
     {2, 64, 32},
     {2, 64, 32},
     1.0F,
     1.0F,
     false,
     false,
     "left",
     "up",
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::DT_FLOAT16,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::FORMAT_ND,
     ge::GRAPH_FAILED},
    {"reject_y_rank", {2, 64, 64},    {2, 64, 32},    {2, 64, 32},
     {64, 32},        1.0F,           1.0F,           false,
     false,           "left",         "up",           ge::DT_FLOAT16,
     ge::DT_FLOAT16,  ge::DT_FLOAT16, ge::DT_FLOAT16, ge::FORMAT_ND,
     ge::FORMAT_ND,   ge::FORMAT_ND,  ge::FORMAT_ND,  ge::GRAPH_FAILED},
};

INSTANTIATE_TEST_SUITE_P(InplaceGemmSymm, InplaceGemmSymmTilingTest, testing::ValuesIn(kCases));

TEST_P(InplaceGemmSymmTilingTest, tiling) { RunTilingCase(GetParam()); }

} // namespace
