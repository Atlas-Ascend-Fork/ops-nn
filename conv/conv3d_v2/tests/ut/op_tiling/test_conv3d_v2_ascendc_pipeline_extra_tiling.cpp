/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_conv3d_v2_ascendc_pipeline_extra_tiling.cpp
 * \brief Additional UT for conv3d_v2 base tiling pipeline coverage
 */

#include <gtest/gtest.h>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "log/log.h"
#include "array_ops.h"
#include "tests/ut/common/ut_op_util.h"
#include "exe_graph/runtime/storage_format.h"
#include "exe_graph/runtime/storage_shape.h"
#include "exe_graph/runtime/tiling_parse_context.h"
#include "tests/ut/common/kernel_run_context_facker.h"
#include <tiling/platform/platform_ascendc.h>
#include "test_cube_util.h"
#include "conv/conv3d_v2/op_host/op_tiling/conv3d_base_tiling.h"
#include "conv/common/op_host/op_tiling/arch35/conv_base_utils.h"

using namespace std;
using namespace ge;
using namespace ut_util;

constexpr uint64_t NUM_4 = 4;

namespace {
struct Conv3dPipelineParams {
    string caseName;
    std::vector<int64_t> fmShape;
    std::vector<int64_t> weightShape;
    std::vector<uint32_t> pads;
    std::vector<uint32_t> strides;
    std::vector<uint32_t> dilations;
    int64_t groups;
    std::string padMode;
    std::string format;
    ge::DataType dtype;
    bool hasBias;
    bool expectFail;
};

struct ConvShape {
    uint64_t inputV;
    uint64_t kernelV;
    uint64_t padone;
    uint64_t padtwo;
    uint64_t dilationV;
    uint64_t strideV;
};

int64_t InferOut3D(ConvShape convShape)
{
    if (convShape.strideV == 0) {
        return 0;
    }
    return (convShape.inputV + convShape.padone + convShape.padtwo - convShape.dilationV * (convShape.kernelV - 1) -
            1) /
               convShape.strideV +
           1;
}

void RunConv3dPipelineTest(const Conv3dPipelineParams& params)
{
    uint32_t padh = params.pads[0], padt = params.pads[1];
    uint32_t padu = params.pads[2], padd = params.pads[3];
    uint32_t padl = params.pads[4], padr = params.pads[5];
    uint32_t strideD = params.strides[0], strideH = params.strides[1], strideW = params.strides[2];
    uint32_t dilationD = params.dilations[0], dilationH = params.dilations[1], dilationW = params.dilations[2];

    int64_t cout = params.weightShape[0];
    int64_t kd = params.weightShape[2];
    int64_t kh = params.weightShape[3];
    int64_t kw = params.weightShape[4];
    int64_t batch = params.fmShape[0];
    int64_t cin = params.fmShape[1];
    int64_t di = params.fmShape[2];
    int64_t hi = params.fmShape[3];
    int64_t wi = params.fmShape[4];

    bool isNdhwc = (params.format == "NDHWC");
    ge::Format fmapFormat = isNdhwc ? ge::FORMAT_NDHWC : ge::FORMAT_NCDHW;
    ge::Format weightFormat = isNdhwc ? ge::FORMAT_DHWCN : ge::FORMAT_NCDHW;
    ge::Format outputFormat = isNdhwc ? ge::FORMAT_NDHWC : ge::FORMAT_NCDHW;

    ConvShape convShapeDo = {static_cast<uint64_t>(di), static_cast<uint64_t>(kd), padh, padt, dilationD, strideD};
    ConvShape convShapeHo = {static_cast<uint64_t>(hi), static_cast<uint64_t>(kh), padu, padd, dilationH, strideH};
    ConvShape convShapeWo = {static_cast<uint64_t>(wi), static_cast<uint64_t>(kw), padl, padr, dilationW, strideW};
    int64_t Do = InferOut3D(convShapeDo);
    int64_t ho = InferOut3D(convShapeHo);
    int64_t wo = InferOut3D(convShapeWo);
    if (params.padMode == "SAME" || params.padMode == "SAME_UPPER" || params.padMode == "SAME_LOWER") {
        Do = (di + strideD - 1) / strideD;
        ho = (hi + strideH - 1) / strideH;
        wo = (wi + strideW - 1) / strideW;
    }

    gert::StorageShape featuremap;
    gert::StorageShape weight;
    gert::StorageShape bias = {{cout}, {cout}};
    gert::StorageShape output;

    if (isNdhwc) {
        featuremap = {{batch, di, hi, wi, cin}, {batch, di, hi, wi, cin}};
        weight = {{kd, kh, kw, cin / params.groups, cout}, {kd, kh, kw, cin / params.groups, cout}};
        output = {{batch, Do, ho, wo, cout}, {batch, Do, ho, wo, cout}};
    } else {
        featuremap = {{batch, cin, di, hi, wi}, {batch, cin, di, hi, wi}};
        weight = {{cout, cin / params.groups, kd, kh, kw}, {cout, cin / params.groups, kd, kh, kw}};
        output = {{batch, cout, Do, ho, wo}, {batch, cout, Do, ho, wo}};
    }

    std::vector<void*> input_shape_ref = params.hasBias ? std::vector<void*>{&featuremap, &weight, &bias, nullptr} :
                                                          std::vector<void*>{&featuremap, &weight, nullptr, nullptr};
    std::vector<void*> output_shapes_ref = {&output};

    std::vector<int64_t> stridesVec;
    std::vector<int64_t> dilationsVec;
    if (isNdhwc) {
        stridesVec = {1, static_cast<int64_t>(strideD), static_cast<int64_t>(strideH), static_cast<int64_t>(strideW),
                      1};
        dilationsVec = {1, static_cast<int64_t>(dilationD), static_cast<int64_t>(dilationH),
                        static_cast<int64_t>(dilationW), 1};
    } else {
        stridesVec = {1, 1, static_cast<int64_t>(strideD), static_cast<int64_t>(strideH),
                      static_cast<int64_t>(strideW)};
        dilationsVec = {1, 1, static_cast<int64_t>(dilationD), static_cast<int64_t>(dilationH),
                        static_cast<int64_t>(dilationW)};
    }
    std::vector<int64_t> padsVec = {static_cast<int64_t>(padh), static_cast<int64_t>(padt), static_cast<int64_t>(padu),
                                    static_cast<int64_t>(padd), static_cast<int64_t>(padl), static_cast<int64_t>(padr)};

    std::string op_type = "Conv3DV2";
    ASSERT_NE(gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()), nullptr);
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    string compile_info_string = R"({"hardware_info":
        {"BT_SIZE": 4096, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": false,
        "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true,
        "Intrinsic_data_move_out2l1_nd2nz": false, "UB_SIZE": 253952,
        "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "FB_SIZE": 4096,
        "BT_SIZE": 4096, "L0C_SIZE": 262144, "CORE_NUM": 32, "cube_core_cnt": 32, "vector_core_cnt": 64,
        "core_type_list": "CubeCore,VectorCore"}})";
    std::map<std::string, std::string> soc_infos, aicore_spec, intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
    std::map<std::string, std::string> soc_version_infos = {{"NpuArch", "3510"}};
    aicore_spec.insert({"fb0_size", "4096"});

    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::conv_ops_tiling::ConvTilingParseInfo compile_info;

    auto tilingDataPtr = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(tilingDataPtr, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType(op_type)
                      .NodeIoNum(NUM_4, 1)
                      .IrInstanceNum({1, 1, 1, 1})
                      .InputShapes(input_shape_ref)
                      .OutputShapes(output_shapes_ref)
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, params.dtype, fmapFormat, fmapFormat)
                      .NodeInputTd(1, params.dtype, weightFormat, weightFormat)
                      .NodeInputTd(2, params.dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, params.dtype, outputFormat, outputFormat)
                      .NodeAttrs({{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(stridesVec)},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(padsVec)},
                                  {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(dilationsVec)},
                                  {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(params.groups)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(params.format)},
                                  {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"pad_mode", Ops::NN::AnyValue::CreateFrom<std::string>(params.padMode)},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(tilingDataPtr.get())
                      .Workspace(ws_size)
                      .Build();

    gert::TilingContext* tiling_context = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(tiling_context->GetPlatformInfo(), nullptr);
    tiling_context->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    tiling_context->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    tiling_context->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    ge::graphStatus ret = tiling_func(tiling_context);

    if (params.expectFail) {
        EXPECT_EQ(ret, ge::GRAPH_FAILED) << "Case [" << params.caseName << "] expected FAILED but got SUCCESS";
    } else {
        EXPECT_EQ(ret, ge::GRAPH_SUCCESS) << "Case [" << params.caseName << "] expected SUCCESS but got FAILED";
    }
}
} // namespace

class TestConv3dPipelineExtra : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

// ============================================================================
// Basic 3D conv → SUCCESS
// ============================================================================
TEST_F(TestConv3dPipelineExtra, basic_3d_conv_success)
{
    RunConv3dPipelineTest({"basic_3d",
                           {1, 16, 8, 16, 16},
                           {16, 16, 3, 3, 3},
                           {1, 1, 1, 1, 1, 1},
                           {1, 1, 1},
                           {1, 1, 1},
                           1,
                           "SPECIFIC",
                           "NCDHW",
                           DT_FLOAT16,
                           true,
                           false});
}

// ============================================================================
// Group conv → SUCCESS
// ============================================================================
TEST_F(TestConv3dPipelineExtra, group_conv_success)
{
    RunConv3dPipelineTest({"group_conv",
                           {1, 32, 4, 16, 16},
                           {64, 8, 3, 3, 3},
                           {1, 1, 1, 1, 1, 1},
                           {1, 1, 1},
                           {1, 1, 1},
                           4,
                           "SPECIFIC",
                           "NCDHW",
                           DT_FLOAT16,
                           true,
                           false});
}

// ============================================================================
// NDHWC format → SUCCESS
// ============================================================================
TEST_F(TestConv3dPipelineExtra, ndhwc_format_success)
{
    RunConv3dPipelineTest({"ndhwc",
                           {1, 16, 8, 16, 32},
                           {32, 16, 3, 3, 3},
                           {1, 1, 1, 1, 1, 1},
                           {1, 1, 1},
                           {1, 1, 1},
                           1,
                           "SPECIFIC",
                           "NDHWC",
                           DT_FLOAT16,
                           true,
                           false});
}

// ============================================================================
// NDHWC with groups → SUCCESS
// ============================================================================
TEST_F(TestConv3dPipelineExtra, ndhwc_group_success)
{
    RunConv3dPipelineTest({"ndhwc_group",
                           {1, 16, 4, 16, 32},
                           {16, 4, 3, 3, 3},
                           {1, 1, 1, 1, 1, 1},
                           {2, 2, 2},
                           {1, 1, 1},
                           4,
                           "SPECIFIC",
                           "NDHWC",
                           DT_FLOAT16,
                           true,
                           false});
}

// ============================================================================
// FLOAT32 dtype → SUCCESS
// ============================================================================
TEST_F(TestConv3dPipelineExtra, float32_dtype_success)
{
    RunConv3dPipelineTest({"fp32",
                           {1, 16, 4, 16, 16},
                           {32, 16, 3, 3, 3},
                           {1, 1, 1, 1, 1, 1},
                           {1, 1, 1},
                           {1, 1, 1},
                           1,
                           "SPECIFIC",
                           "NCDHW",
                           DT_FLOAT,
                           true,
                           false});
}

// ============================================================================
// SAME pad mode → SUCCESS
// ============================================================================
TEST_F(TestConv3dPipelineExtra, same_pad_success)
{
    RunConv3dPipelineTest({"same_pad",
                           {1, 16, 8, 28, 28},
                           {32, 16, 3, 3, 3},
                           {0, 0, 0, 0, 0, 0},
                           {2, 2, 2},
                           {1, 1, 1},
                           1,
                           "SAME",
                           "NCDHW",
                           DT_FLOAT16,
                           true,
                           false});
}

// ============================================================================
// VALID pad mode → SUCCESS
// ============================================================================
TEST_F(TestConv3dPipelineExtra, valid_pad_success)
{
    RunConv3dPipelineTest({"valid_pad",
                           {1, 16, 8, 28, 28},
                           {32, 16, 3, 3, 3},
                           {0, 0, 0, 0, 0, 0},
                           {1, 1, 1},
                           {1, 1, 1},
                           1,
                           "VALID",
                           "NCDHW",
                           DT_FLOAT16,
                           true,
                           false});
}

// ============================================================================
// No bias → SUCCESS
// ============================================================================
TEST_F(TestConv3dPipelineExtra, no_bias_success)
{
    RunConv3dPipelineTest({"no_bias",
                           {1, 32, 4, 28, 28},
                           {64, 32, 3, 3, 3},
                           {1, 1, 1, 1, 1, 1},
                           {2, 2, 2},
                           {1, 1, 1},
                           1,
                           "SPECIFIC",
                           "NCDHW",
                           DT_FLOAT16,
                           false,
                           false});
}

// ============================================================================
// Depthwise-like conv (groups = cin) → SUCCESS
// ============================================================================
TEST_F(TestConv3dPipelineExtra, depthwise_success)
{
    RunConv3dPipelineTest({"dw",
                           {1, 32, 4, 14, 14},
                           {32, 1, 3, 3, 3},
                           {1, 1, 1, 1, 1, 1},
                           {1, 1, 1},
                           {1, 1, 1},
                           32,
                           "SPECIFIC",
                           "NCDHW",
                           DT_FLOAT16,
                           true,
                           false});
}

// ============================================================================
// Batch > 1 → SUCCESS
// ============================================================================
TEST_F(TestConv3dPipelineExtra, batch_2_success)
{
    RunConv3dPipelineTest({"batch2",
                           {2, 16, 8, 16, 16},
                           {16, 16, 3, 3, 3},
                           {1, 1, 1, 1, 1, 1},
                           {1, 1, 1},
                           {1, 1, 1},
                           1,
                           "SPECIFIC",
                           "NCDHW",
                           DT_FLOAT16,
                           true,
                           false});
}

// ============================================================================
// Pointwise 1x1x1 conv → SUCCESS
// ============================================================================
TEST_F(TestConv3dPipelineExtra, pointwise_3d_success)
{
    RunConv3dPipelineTest({"pointwise",
                           {1, 128, 4, 14, 14},
                           {256, 128, 1, 1, 1},
                           {0, 0, 0, 0, 0, 0},
                           {1, 1, 1},
                           {1, 1, 1},
                           1,
                           "SPECIFIC",
                           "NCDHW",
                           DT_FLOAT16,
                           false,
                           false});
}

// ============================================================================
// Additional direct-call coverage for conv3d_v2 static helpers.
// ============================================================================
#include "../../../op_host/op_tiling/arch35/conv3d_v2_base_tiling.h"
#include "../../../op_host/op_tiling/arch35/conv3d_v2_base_tiling_template_tilingkey.h"
#include "conv/conv3d_v2/op_host/op_tiling/conv3d_common_utils.h"

namespace {
using namespace optiling::conv_ops_tiling;
} // namespace

class Conv3dStaticHelperExtra : public testing::Test {};

TEST_F(Conv3dStaticHelperExtra, load3d_max_filter_hw)
{
    Conv3dBaseTilingV2 sut(nullptr);
    sut.descInfo_.fMapFormat = ge::FORMAT_NCDHW;
    EXPECT_EQ(sut.GetLoad3dMaxFilterHW(), LOAD3D_MAX_FILTER_H_W_DAV);
    sut.descInfo_.fMapFormat = ge::FORMAT_NDHWC;
    EXPECT_EQ(sut.GetLoad3dMaxFilterHW(), LOAD3D_MAX_FILTER_H_W_DAV);
    sut.descInfo_.fMapFormat = ge::FORMAT_NCHW;
    EXPECT_EQ(sut.GetLoad3dMaxFilterHW(), 0u);
}

TEST_F(Conv3dStaticHelperExtra, template_tiling_key_zero_const_params)
{
    // Zero m0/k0/n0 force the CeilDiv/AlignB zero-divisor guards in the template key helpers.
    Ops::NN::Conv3dV2::Conv3DV2TilingDataV2 tilingData = {};
    ConvAscendcTilingFlag flagInfo;
    ConvAscendcDescInfo descInfo;
    descInfo.fMapDtype = ge::DT_FLOAT16;
    descInfo.weightDtype = ge::DT_FLOAT16;
    descInfo.fMapFormat = ge::FORMAT_NCDHW;
    descInfo.weightFormat = ge::FORMAT_NCDHW;
    descInfo.outFormat = ge::FORMAT_NCDHW;
    ConvAscendcShapesInfo shapeInfo;
    shapeInfo.ci = 16;
    shapeInfo.co = 16;
    shapeInfo.kd = 3;
    shapeInfo.kh = 3;
    shapeInfo.kw = 3;
    NumBlocksRes numBlocksRes;
    ConvOpsConstParams constParams;
    Conv3dV2BaseTilingKey key(tilingData, flagInfo, descInfo, shapeInfo, numBlocksRes, constParams);
    ConvTilingKeyPara tilingKeyPara;
    key.GetTemplateTilingKey(tilingKeyPara);
    EXPECT_EQ(tilingKeyPara.outputOrder, 0u);
}

TEST_F(Conv3dStaticHelperExtra, common_utils_edge_cases)
{
    uint64_t mulRes = 0;
    EXPECT_FALSE(Conv3dCommon::MulWithOverflowCheck(mulRes, static_cast<uint64_t>(0), static_cast<uint64_t>(5)));
    EXPECT_EQ(mulRes, 0u);
    EXPECT_EQ(Conv3dCommon::CeilDiv(static_cast<uint64_t>(1), static_cast<uint64_t>(0)), 0u);
    EXPECT_EQ(Conv3dCommon::AlignUp(static_cast<uint64_t>(1), static_cast<uint64_t>(0)), 0u);

    std::vector<uint32_t> factorList;
    Conv3dCommon::CalcCommFactor(static_cast<uint64_t>(12), static_cast<uint32_t>(8), factorList);
    EXPECT_EQ(factorList, std::vector<uint32_t>({1, 2, 3, 4, 6}));

    std::vector<uint64_t> factorList64;
    Conv3dCommon::CalcCommFactor(static_cast<uint64_t>(12), static_cast<uint64_t>(8), factorList64);
    EXPECT_EQ(factorList64, std::vector<uint64_t>({1, 2, 3, 4, 6}));

    EXPECT_TRUE(Conv3dCommon::IsArrayEqual(std::vector<uint32_t>({1, 2, 3}), std::vector<uint32_t>({1, 2, 3}), 3));
    EXPECT_FALSE(Conv3dCommon::IsArrayEqual(std::vector<uint32_t>({1, 2}), std::vector<uint32_t>({1, 2, 3}), 3));
}

/*
 * 覆盖 Conv3dBaseTilingV2::GetWorkspaceSize 的 weight5HD 分支
 * （9201/9202 + weightUbTrans=OPEN）：
 * workspaces[0] = LibApiWorkSpaceSize + N × AlignB(C, k0) × D × H × W × dtypeSize
 * 用例：weight [512, 512, 3, 3, 3] fp16（k0=16，C 已 16 对齐），
 *       weight5HDSize = 512 × 512 × 3 × 3 × 3 × 2 = 14155776 字节
 */
TEST_F(Conv3dStaticHelperExtra, workspace_size_weight5hd)
{
    Conv3dBaseTilingV2 sut(nullptr);
    ConvTilingParseInfo opInfo;
    opInfo.npuArch = NpuArch::DAV_9201;
    sut.opInfo_ = &opInfo;
    sut.descInfo_.weightDtype = ge::DT_FLOAT16;
    sut.descInfo_.weightFormat = ge::FORMAT_NCDHW;
    sut.tilingKeyPara_.weightUbTrans = WEIGHT_UB_TRANS_OPEN;

    gert::StorageShape fmap = {{1, 512, 19, 38, 42}, {1, 512, 19, 38, 42}};
    gert::StorageShape weight = {{512, 512, 3, 3, 3}, {512, 512, 3, 3, 3}};
    gert::StorageShape output = {{1, 512, 17, 36, 40}, {1, 512, 17, 36, 40}};
    std::vector<void*> inputs = {&fmap, &weight, nullptr};
    std::vector<void*> outputs = {&output};
    std::vector<int64_t> strides = {1, 1, 1, 1, 1};
    std::vector<int64_t> pads = {0, 0, 0, 0, 0, 0};
    std::vector<int64_t> dilations = {1, 1, 1, 1, 1};

    uint32_t aicoreNum = 64;
    string compile_info_string = R"({"hardware_info":
      {"BT_SIZE": 4096, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": false, "Intrinsic_data_move_l12ub":
      true,
       "Intrinsic_data_move_l0c2ub": true, "Intrinsic_data_move_out2l1_nd2nz": false, "UB_SIZE": 393216,
       "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "FB_SIZE": 4096,
       "L0C_SIZE": 262144, "CORE_NUM": 64, "cube_core_cnt": 64, "vector_core_cnt": 64,
       "core_type_list": "CubeCore,VectorCore"}})";
    map<string, string> soc_infos;
    map<string, string> aicore_spec;
    map<string, string> intrinsics;
    GetPlatFormInfos(compile_info_string.c_str(), soc_infos, aicore_spec, intrinsics);
    map<string, string> soc_version_infos = {{"NpuArch", "9201"}};
    aicore_spec.insert({"fb0_size", "4096"});
    fe::PlatFormInfos platform_info;
    platform_info.Init();
    optiling::conv_ops_tiling::ConvTilingParseInfo compile_info;
    compile_info.tilingType = "Conv3DV2";
    compile_info.aicoreNum = aicoreNum;
    auto tilingDataPtr = gert::TilingData::CreateCap(4096);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(4096);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(tilingDataPtr, nullptr);

    auto holder = gert::TilingContextFaker()
                      .SetOpType("Conv3DV2")
                      .NodeIoNum(3, 1)
                      .IrInstanceNum({1, 1, 1})
                      .InputShapes(inputs)
                      .OutputShapes(outputs)
                      .CompileInfo(&compile_info)
                      .PlatformInfo(reinterpret_cast<char*>(&platform_info))
                      .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCDHW, ge::FORMAT_NCDHW)
                      .NodeAttrs({{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(strides)},
                                  {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(pads)},
                                  {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(dilations)},
                                  {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
                                  {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")},
                                  {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
                                  {"pad_mode", Ops::NN::AnyValue::CreateFrom<std::string>("SPECIFIC")},
                                  {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)}})
                      .TilingData(tilingDataPtr.get())
                      .Workspace(ws_size)
                      .Build();
    gert::TilingContext* ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    ctx->GetPlatformInfo()->SetPlatformRes("version", soc_version_infos);
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);

    sut.Reset(ctx);

    ASSERT_EQ(sut.GetWorkspaceSize(), ge::GRAPH_SUCCESS);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(ctx->GetPlatformInfo());
    const size_t libApiWs = ascendcPlatform.GetLibApiWorkSpaceSize();
    const size_t expectWeight5HDSize = 512ULL * 512 * 3 * 3 * 3 * 2;
    ASSERT_EQ(ctx->GetWorkspaceSizes(1)[0], libApiWs + expectWeight5HDSize);
}

/*
 * 覆盖 Conv3dBaseTilingV2::NumBlocksDecision 的 W5HD 理论模型分支（9201）：
 * w5hd_mmode_9201::TryPlan 成功后置 mBasicBlockFlag=false 并提前返回，
 * 后续 GetTiling 跳过 Compute，直接使用模型给出的 L1/L0 切分。
 * 用例：fmap [1, 65, 3, 8, 16] / weight [80, 65, 3, 3, 3] fp16，stride/dilation 全 1，
 *       ci/co > 64 满足 weight5HD 条件，带 bias。
 */
TEST_F(Conv3dStaticHelperExtra, fast_tiling_selects_w5hd_mmode_9201_plan)
{
    Conv3dBaseTilingV2 sut(nullptr);
    sut.shapeInfo_.batch = 1;
    sut.shapeInfo_.ci = 65;
    sut.shapeInfo_.di = 3;
    sut.shapeInfo_.hi = 8;
    sut.shapeInfo_.wi = 16;
    sut.shapeInfo_.co = 80;
    sut.shapeInfo_.kd = 3;
    sut.shapeInfo_.kh = 3;
    sut.shapeInfo_.kw = 3;
    sut.shapeInfo_.dout = 1;
    sut.shapeInfo_.ho = 6;
    sut.shapeInfo_.wo = 14;
    sut.attrInfo_.groups = 1;
    sut.descInfo_.fMapDtype = ge::DT_FLOAT16;
    sut.descInfo_.weightDtype = ge::DT_FLOAT16;
    sut.descInfo_.outDtype = ge::DT_FLOAT16;
    sut.descInfo_.biasDtype = ge::DT_FLOAT16;
    sut.descInfo_.fMapFormat = ge::FORMAT_NCDHW;
    sut.descInfo_.weightFormat = ge::FORMAT_NCDHW;
    sut.descInfo_.outFormat = ge::FORMAT_NCDHW;
    sut.flagInfo_.hasBias = true;
    sut.flagInfo_.mSplitModeFlag = true;
    sut.flagInfo_.mBasicBlockFlag = true;
    sut.paramInfo_.nodeType = "Conv3DV2";
    sut.convOpsConstParams_.m0 = 16;
    sut.convOpsConstParams_.k0 = 16;
    sut.convOpsConstParams_.n0 = 16;

    conv_tiling::PlatformInfo platform;
    platform.npuArch = NpuArch::DAV_9201;
    platform.aicoreNum = 64;
    platform.l1Size = 512 * 1024;
    platform.l0ASize = 64 * 1024;
    platform.l0BSize = 64 * 1024;
    platform.l0CSize = 256 * 1024;
    platform.ubSize = 384 * 1024;
    platform.btSize = 4096;
    sut.conv3dApiTiling_ = conv_tiling::Conv3dTiling(platform);

    sut.NumBlocksDecision();

    EXPECT_TRUE(sut.useW5hdPlan9201_);
    EXPECT_FALSE(sut.flagInfo_.mBasicBlockFlag);
    EXPECT_EQ(sut.numBlocksRes.groupDim, 1u);
    EXPECT_GT(sut.numBlocksRes.mDim, 0u);
    EXPECT_GT(sut.numBlocksRes.nDim, 0u);
    EXPECT_LE(sut.numBlocksRes.batchDim * sut.numBlocksRes.doDim * sut.numBlocksRes.mDim * sut.numBlocksRes.nDim, 64u);

    EXPECT_EQ(sut.GetConv3dOpsTiling(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(sut.GetConv3dApiTiling(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(sut.tilingData_.batchDim, sut.numBlocksRes.batchDim);
    EXPECT_EQ(sut.tilingData_.nDim, sut.numBlocksRes.nDim);
    EXPECT_EQ(sut.tilingData_.doDim, sut.numBlocksRes.doDim);
    EXPECT_EQ(sut.tilingData_.groupDim, sut.numBlocksRes.groupDim);
    EXPECT_EQ(sut.tilingData_.hoDim, sut.numBlocksRes.mDim);
    EXPECT_EQ(sut.tilingData_.hoL1, sut.conv3dApiTiling_.l1TilingInfo.mAL1);
    EXPECT_EQ(sut.tilingData_.hoL0, sut.conv3dApiTiling_.l0TilingInfo.mL0);
    EXPECT_EQ(sut.tilingData_.kAL1, sut.conv3dApiTiling_.l1TilingInfo.kAL1);
    EXPECT_EQ(sut.tilingData_.kBL1, sut.conv3dApiTiling_.l1TilingInfo.kBL1);
    EXPECT_EQ(sut.tilingData_.nBL1, sut.conv3dApiTiling_.l1TilingInfo.nBL1);
    EXPECT_EQ(sut.tilingData_.kL0, sut.conv3dApiTiling_.l0TilingInfo.kL0);
    EXPECT_EQ(sut.tilingData_.nL0, sut.conv3dApiTiling_.l0TilingInfo.nL0);
    EXPECT_EQ(sut.tilingData_.pBufferFlag, sut.conv3dApiTiling_.dbValue.pBufferFlag);
}
