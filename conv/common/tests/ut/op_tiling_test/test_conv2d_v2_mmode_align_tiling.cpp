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
 * \file test_conv2d_v2_mmode_align_tiling.cpp
 * \brief Additional UT for conv2d_v2 M-mode L0 alignment and base tiling pipeline coverage
 */

#include "op_common/op_host/util/op_const_def.h"
#include <gtest/gtest.h>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>
#include <cstdio>
#include "log/log.h"
#include "array_ops.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "../../../../common/op_host/op_tiling/arch35/conv_base_utils.h"
#include "../../../../common/op_host/op_tiling/arch35/conv_base.h"
#include "../../../../conv2d_v2/op_host/op_tiling/arch35/conv2d_v2_base_tiling.h"
#include "../../../../conv2d_v2/tests/ut/op_tiling/test_conv2d_v2_ascendc_utils_tiling.h"

using namespace ut_util;
using namespace conv_tiling_utils;

namespace {
struct PipelineTestParams {
    std::string caseName;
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

int64_t InferOutLocal(const ConvShape& convShape)
{
    if (convShape.strideV == 0) {
        return 0;
    }
    return (convShape.inputV + convShape.padone + convShape.padtwo - convShape.dilationV * (convShape.kernelV - 1) -
            1) /
               convShape.strideV +
           1;
}

void RunPipelineTest(const PipelineTestParams& params)
{
    optiling::conv_ops_tiling::Conv2dTilingCache::GetInstance().cachedTiling.clear();
    uint32_t padu = params.pads[0], padd = params.pads[1], padl = params.pads[2], padr = params.pads[3];
    uint32_t strideH = params.strides[0], strideW = params.strides[1];
    uint32_t dilationH = params.dilations[0], dilationW = params.dilations[1];

    int64_t cout = params.weightShape[0], ci_per_group = params.weightShape[1];
    int64_t kH = params.weightShape[2], kW = params.weightShape[3];
    int64_t batch = params.fmShape[0], cin = params.fmShape[1];
    int64_t hi = params.fmShape[2], wi = params.fmShape[3];

    ge::Format fmapFormat = ge::FORMAT_NCHW;
    ge::Format weightFormat = ge::FORMAT_NCHW;
    ge::Format outputFormat = ge::FORMAT_NCHW;

    gert::StorageShape featuremap;
    gert::StorageShape weight;
    gert::StorageShape bias = {{cout}, {cout}};
    gert::StorageShape output;

    ConvShape convShapeH = {static_cast<uint64_t>(hi), static_cast<uint64_t>(kH), padu, padd, dilationH, strideH};
    ConvShape convShapeW = {static_cast<uint64_t>(wi), static_cast<uint64_t>(kW), padl, padr, dilationW, strideW};
    int64_t ho = InferOutLocal(convShapeH);
    int64_t wo = InferOutLocal(convShapeW);
    if (params.padMode == "SAME" || params.padMode == "SAME_UPPER" || params.padMode == "SAME_LOWER") {
        ho = (hi + strideH - 1) / strideH;
        wo = (wi + strideW - 1) / strideW;
    }

    if (params.format == "NHWC") {
        fmapFormat = ge::FORMAT_NHWC;
        weightFormat = ge::FORMAT_HWCN;
        outputFormat = ge::FORMAT_NHWC;
        featuremap = {{batch, hi, wi, cin}, {batch, hi, wi, cin}};
        weight = {{kH, kW, ci_per_group, cout}, {kH, kW, ci_per_group, cout}};
        output = {{batch, ho, wo, cout}, {batch, ho, wo, cout}};
    } else {
        featuremap = {{batch, cin, hi, wi}, {batch, cin, hi, wi}};
        weight = {{cout, ci_per_group, kH, kW}, {cout, ci_per_group, kH, kW}};
        output = {{batch, cout, ho, wo}, {batch, cout, ho, wo}};
    }

    std::vector<void*> input_shape_ref = params.hasBias ? std::vector<void*>{&featuremap, &weight, &bias, nullptr} :
                                                          std::vector<void*>{&featuremap, &weight, nullptr, nullptr};
    std::vector<void*> output_shapes_ref = {&output};

    std::vector<int64_t> stridesVec = params.format == "NHWC" ?
                                          std::vector<int64_t>{1, static_cast<int64_t>(strideH),
                                                               static_cast<int64_t>(strideW), 1} :
                                          std::vector<int64_t>{1, 1, static_cast<int64_t>(strideH),
                                                               static_cast<int64_t>(strideW)};
    std::vector<int64_t> padsVec = {static_cast<int64_t>(padu), static_cast<int64_t>(padd), static_cast<int64_t>(padl),
                                    static_cast<int64_t>(padr)};
    std::vector<int64_t> dilationsVec = params.format == "NHWC" ?
                                            std::vector<int64_t>{1, static_cast<int64_t>(dilationH),
                                                                 static_cast<int64_t>(dilationW), 1} :
                                            std::vector<int64_t>{1, 1, static_cast<int64_t>(dilationH),
                                                                 static_cast<int64_t>(dilationW)};

    std::string op_type = "Conv2DV2";
    if (gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str()) == nullptr) {
        GTEST_SKIP() << "Conv2DV2 op impl is not registered in current UT build.";
    }
    auto tiling_func = gert::OpImplRegistry::GetInstance().GetOpImpl(op_type.c_str())->tiling;

    std::string compile_info_string = R"({"hardware_info":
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

    auto tilingDataPtr = gert::TilingData::CreateCap(MEM_SIZE_4K);
    auto workspace_size_holer = gert::ContinuousVector::Create<size_t>(MEM_SIZE_4K);
    auto ws_size = reinterpret_cast<gert::ContinuousVector*>(workspace_size_holer.get());
    ASSERT_NE(tilingDataPtr, nullptr);

    ge::DataType bias_dtype = params.dtype;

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
                      .NodeInputTd(DIM_2, bias_dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(DIM_3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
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

class TestConv2dPipelineExtra : public testing::Test {
protected:
    void SetUp() override {}
    void TearDown() override {}
};

// ============================================================================
// Group conv: groups=8 depthwise
// ============================================================================
TEST_F(TestConv2dPipelineExtra, group_conv_depthwise_success)
{
    RunPipelineTest({"group_dw",
                     {1, 8, 16, 16},
                     {8, 1, 3, 3},
                     {1, 1, 1, 1},
                     {1, 1},
                     {1, 1},
                     8,
                     "SPECIFIC",
                     "NCHW",
                     ge::DT_FLOAT16,
                     true,
                     false});
}

// ============================================================================
// Group conv: groups=2 with multiple channels per group
// ============================================================================
TEST_F(TestConv2dPipelineExtra, group_conv_2groups_success)
{
    RunPipelineTest({"group_2g",
                     {1, 32, 32, 32},
                     {64, 16, 3, 3},
                     {1, 1, 1, 1},
                     {1, 1},
                     {1, 1},
                     2,
                     "SPECIFIC",
                     "NCHW",
                     ge::DT_FLOAT16,
                     true,
                     false});
}

// ============================================================================
// Group conv: groups=4 with asymmetric pads + stride
// ============================================================================
TEST_F(TestConv2dPipelineExtra, group_conv_with_pad_stride_success)
{
    RunPipelineTest({"group_pad_stride",
                     {1, 16, 28, 28},
                     {32, 4, 3, 3},
                     {1, 1, 1, 1},
                     {2, 2},
                     {1, 1},
                     4,
                     "SPECIFIC",
                     "NCHW",
                     ge::DT_FLOAT16,
                     true,
                     false});
}

// ============================================================================
// NHWC format basic conv
// ============================================================================
TEST_F(TestConv2dPipelineExtra, nhwc_basic_success)
{
    RunPipelineTest({"nhwc_basic",
                     {1, 16, 32, 64},
                     {32, 16, 3, 3},
                     {1, 1, 1, 1},
                     {1, 1},
                     {1, 1},
                     1,
                     "SPECIFIC",
                     "NHWC",
                     ge::DT_FLOAT16,
                     true,
                     false});
}

// ============================================================================
// NHWC format with groups
// ============================================================================
TEST_F(TestConv2dPipelineExtra, nhwc_group_conv_success)
{
    RunPipelineTest({"nhwc_group",
                     {1, 16, 16, 32},
                     {16, 4, 3, 3},
                     {1, 1, 1, 1},
                     {2, 2},
                     {1, 1},
                     4,
                     "SPECIFIC",
                     "NHWC",
                     ge::DT_FLOAT16,
                     true,
                     false});
}

// ============================================================================
// FLOAT32 dtype
// ============================================================================
TEST_F(TestConv2dPipelineExtra, float32_basic_success)
{
    RunPipelineTest({"fp32_basic",
                     {1, 16, 16, 16},
                     {32, 16, 3, 3},
                     {1, 1, 1, 1},
                     {1, 1},
                     {1, 1},
                     1,
                     "SPECIFIC",
                     "NCHW",
                     ge::DT_FLOAT,
                     true,
                     false});
}

// ============================================================================
// SAME pad mode with large kernel
// ============================================================================
TEST_F(TestConv2dPipelineExtra, same_pad_large_kernel_success)
{
    RunPipelineTest({"same_largek",
                     {1, 16, 56, 56},
                     {32, 16, 7, 7},
                     {0, 0, 0, 0},
                     {2, 2},
                     {1, 1},
                     1,
                     "SAME",
                     "NCHW",
                     ge::DT_FLOAT16,
                     true,
                     false});
}

// ============================================================================
// VALID pad mode
// ============================================================================
TEST_F(TestConv2dPipelineExtra, valid_pad_success)
{
    RunPipelineTest({"valid_pad",
                     {1, 16, 32, 32},
                     {16, 16, 3, 3},
                     {0, 0, 0, 0},
                     {1, 1},
                     {1, 1},
                     1,
                     "VALID",
                     "NCHW",
                     ge::DT_FLOAT16,
                     true,
                     false});
}

// ============================================================================
// Dilated conv
// ============================================================================
TEST_F(TestConv2dPipelineExtra, dilated_conv_success)
{
    RunPipelineTest({"dilated",
                     {1, 16, 32, 32},
                     {32, 16, 3, 3},
                     {2, 2, 2, 2},
                     {1, 1},
                     {2, 2},
                     1,
                     "SPECIFIC",
                     "NCHW",
                     ge::DT_FLOAT16,
                     true,
                     false});
}

// ============================================================================
// Batch > 1
// ============================================================================
TEST_F(TestConv2dPipelineExtra, batch_2_success)
{
    RunPipelineTest({"batch2",
                     {2, 16, 28, 28},
                     {32, 16, 3, 3},
                     {1, 1, 1, 1},
                     {1, 1},
                     {1, 1},
                     1,
                     "SPECIFIC",
                     "NCHW",
                     ge::DT_FLOAT16,
                     true,
                     false});
}

// ============================================================================
// Batch > 1 with groups
// ============================================================================
TEST_F(TestConv2dPipelineExtra, batch_group_success)
{
    RunPipelineTest({"batch_group",
                     {4, 32, 14, 14},
                     {64, 8, 3, 3},
                     {1, 1, 1, 1},
                     {1, 1},
                     {1, 1},
                     4,
                     "SPECIFIC",
                     "NCHW",
                     ge::DT_FLOAT16,
                     true,
                     false});
}

// ============================================================================
// Large batch
// ============================================================================
TEST_F(TestConv2dPipelineExtra, batch_8_success)
{
    RunPipelineTest({"batch8",
                     {8, 16, 16, 16},
                     {16, 16, 1, 1},
                     {0, 0, 0, 0},
                     {1, 1},
                     {1, 1},
                     1,
                     "SPECIFIC",
                     "NCHW",
                     ge::DT_FLOAT16,
                     false,
                     false});
}

// ============================================================================
// Stride=2 with padding
// ============================================================================
TEST_F(TestConv2dPipelineExtra, stride2_with_pad_success)
{
    RunPipelineTest({"stride2_pad",
                     {1, 3, 224, 224},
                     {64, 3, 7, 7},
                     {3, 3, 3, 3},
                     {2, 2},
                     {1, 1},
                     1,
                     "SPECIFIC",
                     "NCHW",
                     ge::DT_FLOAT16,
                     true,
                     false});
}

// ============================================================================
// Pointwise conv (1x1 kernel)
// ============================================================================
TEST_F(TestConv2dPipelineExtra, pointwise_success)
{
    RunPipelineTest({"pointwise",
                     {1, 128, 28, 28},
                     {256, 128, 1, 1},
                     {0, 0, 0, 0},
                     {1, 1},
                     {1, 1},
                     1,
                     "SPECIFIC",
                     "NCHW",
                     ge::DT_FLOAT16,
                     false,
                     false});
}

// ============================================================================
// Small spatial input with large kernel
// ============================================================================
TEST_F(TestConv2dPipelineExtra, small_input_large_kernel_success)
{
    RunPipelineTest({"small_largek",
                     {1, 64, 7, 7},
                     {128, 64, 5, 5},
                     {0, 0, 0, 0},
                     {1, 1},
                     {1, 1},
                     1,
                     "SPECIFIC",
                     "NCHW",
                     ge::DT_FLOAT16,
                     true,
                     false});
}

// ============================================================================
// Asymmetric padding
// ============================================================================
TEST_F(TestConv2dPipelineExtra, asymmetric_pad_success)
{
    RunPipelineTest({"asym_pad",
                     {1, 16, 16, 16},
                     {16, 16, 3, 3},
                     {2, 1, 1, 2},
                     {1, 1},
                     {1, 1},
                     1,
                     "SPECIFIC",
                     "NCHW",
                     ge::DT_FLOAT16,
                     true,
                     false});
}

// ============================================================================
// NHWC with no bias
// ============================================================================
TEST_F(TestConv2dPipelineExtra, nhwc_no_bias_success)
{
    RunPipelineTest({"nhwc_nobias",
                     {1, 32, 14, 64},
                     {64, 32, 3, 3},
                     {1, 1, 1, 1},
                     {1, 1},
                     {1, 1},
                     1,
                     "SPECIFIC",
                     "NHWC",
                     ge::DT_FLOAT16,
                     false,
                     false});
}

// ============================================================================
// Depthwise conv (groups = cin = cout)
// ============================================================================
TEST_F(TestConv2dPipelineExtra, depthwise_separable_success)
{
    RunPipelineTest({"dw_sep",
                     {1, 32, 56, 56},
                     {32, 1, 3, 3},
                     {1, 1, 1, 1},
                     {1, 1},
                     {1, 1},
                     32,
                     "SPECIFIC",
                     "NCHW",
                     ge::DT_FLOAT16,
                     true,
                     false});
}

// ============================================================================
// Tiling key computation coverage. The tiling key getters are only reachable
// through the full tiling pipeline, so drive them directly here.
// ============================================================================
// Do not include conv_tilingkey.h here: its macros shadow the optiling::conv_ops_tiling constants below.
namespace {
using namespace optiling::conv_ops_tiling;

void InitTilingKeyState(optiling::conv_ops_tiling::Conv2dBaseTiling& sut,
                        optiling::conv_ops_tiling::ConvTilingParseInfo& opInfo)
{
    opInfo.aicoreNum = AIC_NUM;
    opInfo.l0cSize = MEM_SIZE_256K;
    opInfo.ubSize = MEM_SIZE_200K;
    opInfo.npuArch = Ops::Base::DAV_3510;
    sut.opInfo_ = &opInfo;

    sut.shapeInfo_.batch = 1;
    sut.shapeInfo_.ci = 16;
    sut.shapeInfo_.hi = 16;
    sut.shapeInfo_.wi = 16;
    sut.shapeInfo_.co = 16;
    sut.shapeInfo_.kh = 3;
    sut.shapeInfo_.kw = 3;
    sut.shapeInfo_.ho = 14;
    sut.shapeInfo_.wo = 14;
    sut.attrInfo_.groups = 1;
    sut.attrInfo_.strideH = 1;
    sut.attrInfo_.strideW = 1;
    sut.attrInfo_.dilationH = 1;
    sut.attrInfo_.dilationW = 1;
    sut.descInfo_.fMapDtype = ge::DT_FLOAT16;
    sut.descInfo_.weightDtype = ge::DT_FLOAT16;
    sut.descInfo_.outDtype = ge::DT_FLOAT16;
    sut.descInfo_.fMapFormat = ge::FORMAT_NCHW;
    sut.descInfo_.weightFormat = ge::FORMAT_NCHW;
    sut.descInfo_.outFormat = ge::FORMAT_NCHW;
    sut.flagInfo_.hasBias = true;
    sut.flagInfo_.convGroupType = ConvGroupType::NORMAL_CONV;
    sut.paramInfo_.nodeType = "Conv2DV2";
    sut.convOpsConstParams_.m0 = CUBE_M0;
    sut.convOpsConstParams_.k0 = CUBE_K0_16;
    sut.convOpsConstParams_.n0 = CUBE_N0;
    sut.numBlocksRes.nDim = 1;
    sut.apiInputPlatformInfo.npuArch = Ops::Base::DAV_3510;
    sut.apiInputPlatformInfo.l0BSize = MEM_SIZE_64K;

    sut.tilingData_.set_kAL1(144);
    sut.tilingData_.set_kBL1(144);
    sut.tilingData_.set_nBL1(16);
    sut.tilingData_.set_nL0(16);
    sut.tilingData_.set_hoL1(14);
    sut.tilingData_.set_woL1(14);
    sut.tilingData_.set_hoL0(16);
    sut.tilingData_.set_woL0(16);
    sut.tilingData_.set_singleCoreBatch(1);
    sut.tilingData_.set_singleCoreHo(14);
    sut.tilingData_.set_singleCoreWo(14);
    sut.tilingData_.set_pBufferFlag(27);
    sut.tilingData_.set_kernelH(3);
    sut.tilingData_.set_kernelW(3);
    sut.tilingData_.set_innerBatch(1);
    sut.tilingData_.set_iterateMNOrder(1);
}

// Preload scene: OPT_GROUP + Load3D + M-FST + L1 all open + hoL1 == hoL0.
void InitPreloadBl1Scene(optiling::conv_ops_tiling::Conv2dBaseTiling& sut, uint32_t nBL1, uint32_t singleCoreCo)
{
    sut.flagInfo_.convGroupType = optiling::conv_ops_tiling::ConvGroupType::OPT_GROUP_CONV;
    sut.flagInfo_.mSplitModeFlag = true;
    sut.tilingKeyPara_.groupType = static_cast<uint64_t>(optiling::conv_ops_tiling::ConvGroupType::OPT_GROUP_CONV);
    sut.tilingKeyPara_.fmapCppyMode = optiling::conv_ops_tiling::FMAP_LOAD3D_MODE;
    sut.tilingKeyPara_.l1PingPong = optiling::conv_ops_tiling::L1_PB_ALL_OPEN;
    sut.tilingKeyPara_.weightTiling = optiling::conv_ops_tiling::WEIGHT_OTHER;
    sut.tilingKeyPara_.fmpTiling = optiling::conv_ops_tiling::FMP_OTHER;
    sut.tilingKeyPara_.outputOrder = 1;
    sut.tilingData_.set_iterateMNOrder(static_cast<uint64_t>(optiling::conv_ops_tiling::IterateMNOrder::ITER_M_FST));
    sut.tilingData_.set_innerBatch(1);
    sut.tilingData_.set_hoL1(16);
    sut.tilingData_.set_hoL0(16);
    sut.tilingData_.set_singleCoreHo(16);
    sut.tilingData_.set_nBL1(nBL1);
    sut.tilingData_.set_singleCoreCo(singleCoreCo);
}

void InitMmodeAlignState(optiling::conv_ops_tiling::Conv2dBaseTiling& sut, uint64_t l0ASize = MEM_SIZE_64K,
                         uint64_t l0CSize = MEM_SIZE_256K)
{
    sut.opInfo_->npuArch = Ops::Base::DAV_5102;
    sut.flagInfo_.mSplitModeFlag = true;
    sut.descInfo_.outFormat = ge::FORMAT_NCHW;
    sut.descInfo_.outDtype = ge::DT_FLOAT16;
    sut.apiInputPlatformInfo.l0ASize = l0ASize;
    sut.apiInputPlatformInfo.l0CSize = l0CSize;
    sut.tilingData_.set_kAL1(144);
    sut.tilingData_.set_kBL1(144);
    sut.tilingData_.set_nBL1(16);
    sut.tilingData_.set_kL0(16);
    sut.tilingData_.set_nL0(16);
    sut.tilingData_.set_innerBatch(1);
    sut.tilingData_.set_singleCoreBatch(1);
    sut.tilingData_.set_pBufferFlag(0);
}

void InitMmodeShapeAlignState(optiling::conv_ops_tiling::Conv2dBaseTiling& sut)
{
    sut.opInfo_->npuArch = Ops::Base::DAV_5102;
    sut.flagInfo_.mSplitModeFlag = true;
    sut.flagInfo_.convGroupType = optiling::conv_ops_tiling::ConvGroupType::NORMAL_CONV;
    sut.flagInfo_.mBasicBlockFlag = false;
    sut.flagInfo_.enableC04Flag = false;
    sut.flagInfo_.disContinuousFlag = false;
    sut.featureFlagInfo_ = optiling::conv_ops_tiling::ConvAscendcFeatureFlag::IS_LOAD3D_FLAG;
    sut.descInfo_.outFormat = ge::FORMAT_NCHW;
    sut.descInfo_.outDtype = ge::DT_FLOAT16;
    sut.shapeInfo_.batch = 1;
    sut.shapeInfo_.ci = 16;
    sut.shapeInfo_.hi = 16;
    sut.shapeInfo_.wi = 19;
    sut.shapeInfo_.co = 16;
    sut.shapeInfo_.kh = 3;
    sut.shapeInfo_.kw = 3;
    sut.shapeInfo_.ho = 16;
    sut.shapeInfo_.wo = 19;
    sut.convOpsConstParams_.m0 = CUBE_M0;
    sut.convOpsConstParams_.k0 = CUBE_K0_16;
    sut.convOpsConstParams_.n0 = CUBE_N0;
    sut.numBlocksRes.batchDim = 1;
    sut.numBlocksRes.mDim = 5;
    sut.numBlocksRes.nDim = 1;
    sut.numBlocksRes.doDim = 1;
    sut.numBlocksRes.hoDim = 5;
    sut.numBlocksRes.woDim = 1;
    sut.numBlocksRes.groupDim = 1;
}

// NZ weight not L1-full (kBL1 < full K), K/N tiling kL0-compatible.
void EnableWeightPartloadState(optiling::conv_ops_tiling::Conv2dBaseTiling& sut)
{
    sut.descInfo_.weightFormat = ge::FORMAT_FRACTAL_Z;
    sut.tilingData_.set_kL0(16);
    sut.tilingData_.set_kAL1(144);
    sut.tilingData_.set_kBL1(48);
    sut.tilingData_.set_nBL1(16);
}

// DAV920 simplified-group scene: OPT_GROUP + ci == groups (pure depthwise-like).
void InitAscend960SimplifiedGroupScene(optiling::conv_ops_tiling::Conv2dBaseTiling& sut,
                                       optiling::conv_ops_tiling::ConvTilingParseInfo& opInfo)
{
    opInfo.npuArch = Ops::Base::DAV_9201;
    opInfo.l1Size = 524288;
    sut.flagInfo_.convGroupType = optiling::conv_ops_tiling::ConvGroupType::OPT_GROUP_CONV;
    sut.flagInfo_.mSplitModeFlag = true;
    sut.shapeInfo_.ci = 32;
    sut.shapeInfo_.co = 32;
    sut.attrInfo_.groups = 32;
    sut.optGroupInfo_.enlarge = 16;
    sut.optGroupInfo_.groupOpt = 2;
    sut.optGroupInfo_.cinOpt = 16;
    sut.optGroupInfo_.coutOpt = 16;
    sut.descInfo_.biasDtype = ge::DT_FLOAT16;
    sut.tilingData_.set_aL1SpaceSize(4096);
    sut.tilingData_.set_hasBias(0);
    sut.tilingData_.set_singleCoreCo(32);
    sut.tilingData_.set_nBL1(32);
    sut.tilingData_.set_kAL1(144);
    sut.tilingData_.set_kBL1(144);
    sut.tilingKeyPara_.groupType = 3; // CONV_GROUP_TYPE_OPT_SIMPLIFIED_GROUP_CONV
}

// DAV920 opt-group scene: api tiling built from apiInputPlatformInfo so that
// CalcOptGroupParams applies the DAV920 enlarge rule.
void InitAscend960OptGroupScene(optiling::conv_ops_tiling::Conv2dBaseTiling& sut,
                                optiling::conv_ops_tiling::ConvTilingParseInfo& opInfo)
{
    opInfo.npuArch = Ops::Base::DAV_9201;
    opInfo.ubSize = MEM_SIZE_200K;
    sut.apiInputPlatformInfo.npuArch = Ops::Base::DAV_9201;
    sut.apiInputPlatformInfo.ubSize = MEM_SIZE_200K;
    sut.descInfo_.fMapDtype = ge::DT_FLOAT16;
    sut.descInfo_.weightDtype = ge::DT_FLOAT16;
    sut.descInfo_.fMapFormat = ge::FORMAT_NCHW;
    sut.descInfo_.weightFormat = ge::FORMAT_NCHW;
    sut.descInfo_.outFormat = ge::FORMAT_NCHW;
    sut.conv2dApiTiling_ = conv_tiling::Conv2dTiling(sut.apiInputPlatformInfo);
}
} // namespace

class Conv2dTilingKeyExtra : public testing::Test {
protected:
    void SetUp() override
    {
        optiling::conv_ops_tiling::Conv2dTilingCache::GetInstance().cachedTiling.clear();
        sut_ = std::make_unique<optiling::conv_ops_tiling::Conv2dBaseTiling>(nullptr);
        InitTilingKeyState(*sut_, opInfo_);
    }
    void TearDown() override {}

    std::unique_ptr<optiling::conv_ops_tiling::Conv2dBaseTiling> sut_;
    optiling::conv_ops_tiling::ConvTilingParseInfo opInfo_;
};

TEST_F(Conv2dTilingKeyExtra, getters_normal_conv)
{
    EXPECT_EQ(sut_->GetL0PingPongVal(), 27u & optiling::conv_ops_tiling::L0A_L0B_PB_FLAG_MASK);
    EXPECT_EQ(sut_->GetL1PingPongVal(),
              (27u & optiling::conv_ops_tiling::L1A_L1B_PB_FLAG_MASK) >> optiling::conv_ops_tiling::L1_PB_OFFSET);
    EXPECT_EQ(sut_->GetOutputOrderVal(), 0u);
    sut_->flagInfo_.mSplitModeFlag = true;
    EXPECT_EQ(sut_->GetOutputOrderVal(), 1u);
    EXPECT_EQ(sut_->GetWeightUbTrans(), optiling::conv_ops_tiling::WEIGHT_UB_TRANS_CLOSE);
    EXPECT_EQ(sut_->GetFmapCopyMode(), optiling::conv_ops_tiling::FMAP_LOAD3D_MODE);
    EXPECT_EQ(sut_->GetNoPad(), 1u); // CONV_NO_PAD
    sut_->attrInfo_.padTop = 1;
    EXPECT_EQ(sut_->GetNoPad(), 0u); // CONV_HAS_PAD

    sut_->tilingData_.set_bUbNStep(16);
    sut_->tilingData_.set_bUbKStep(16);
    EXPECT_EQ(sut_->GetWeightUbTrans(), optiling::conv_ops_tiling::WEIGHT_UB_TRANS_OPEN);
    sut_->tilingData_.set_khUb(1);
    sut_->tilingData_.set_kwUb(1);
    EXPECT_EQ(sut_->GetFmapCopyMode(), optiling::conv_ops_tiling::FMAP_DMA_MODE);
}

TEST_F(Conv2dTilingKeyExtra, getters_group_conv)
{
    sut_->flagInfo_.convGroupType = ConvGroupType::OPT_GROUP_CONV;
    sut_->tilingData_.set_pBufferFlag(optiling::conv_ops_tiling::L1_PB_ALL_OPEN
                                      << optiling::conv_ops_tiling::L1_PB_OFFSET);
    EXPECT_EQ(sut_->GetL1PingPongVal(), optiling::conv_ops_tiling::L1_PB_ALL_OPEN);
    sut_->tilingData_.set_pBufferFlag(optiling::conv_ops_tiling::L1_PB_ALL_CLOSE
                                      << optiling::conv_ops_tiling::L1_PB_OFFSET);
    EXPECT_EQ(sut_->GetL1PingPongVal(), optiling::conv_ops_tiling::L1_PB_ALL_CLOSE);
}

TEST_F(Conv2dTilingKeyExtra, fmp_tiling_hw_split_partial)
{
    sut_->tilingData_.set_singleCoreWo(24);
    sut_->tilingData_.set_woL0(16);
    sut_->tilingData_.set_woL1(32);
    sut_->tilingData_.set_hoL0(32);
    sut_->tilingData_.set_hoL1(32);
    sut_->tilingData_.set_singleCoreHo(32);
    EXPECT_EQ(sut_->GetFmpTilingValForHWSplit(false), optiling::conv_ops_tiling::FMP_OTHER);
}

TEST_F(Conv2dTilingKeyExtra, set_tiling_key_nchw)
{
    ASSERT_EQ(sut_->SetTilingKey(), ge::GRAPH_SUCCESS);
    EXPECT_NE(sut_->tilingKey_, 0u);
}

TEST_F(Conv2dTilingKeyExtra, set_tiling_key_nz_weight)
{
    sut_->descInfo_.weightFormat = ge::FORMAT_FRACTAL_Z;
    sut_->tilingData_.set_singleCoreBatch(1);
    ASSERT_EQ(sut_->SetTilingKey(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(sut_->GetNoPad(), 1u); // CONV_NO_PAD
    EXPECT_NE(sut_->tilingKey_, 0u);
}

TEST_F(Conv2dTilingKeyExtra, weight_partload_bias_part_load_non_fold)
{
    EnableWeightPartloadState(*sut_);
    sut_->tilingData_.set_innerBatch(1);
    sut_->tilingData_.set_biasFullLoadFlag(0);
    sut_->tilingData_.set_fixpParamsFullLoadFlag(1);
    EXPECT_EQ(sut_->GetSmallKernelVal(), 3u); // CONV_SMALL_KERNEL_WEIGHT_PARTLOAD
}

TEST_F(Conv2dTilingKeyExtra, weight_partload_vector_fixp_part_load_non_fold)
{
    EnableWeightPartloadState(*sut_);
    sut_->tilingData_.set_innerBatch(1);
    sut_->tilingData_.set_biasFullLoadFlag(1);
    sut_->tilingData_.set_fixpParamsFullLoadFlag(0);
    sut_->tilingData_.set_quantMode0(static_cast<uint8_t>(optiling::conv_ops_tiling::QuantMode::VECTOR_QUANT));
    EXPECT_EQ(sut_->GetSmallKernelVal(), 3u); // CONV_SMALL_KERNEL_WEIGHT_PARTLOAD
}

TEST_F(Conv2dTilingKeyExtra, weight_partload_bias_part_load_fold_falls_back)
{
    EnableWeightPartloadState(*sut_);
    sut_->flagInfo_.mSplitModeFlag = true; // required to pass IsSmallKernelBlocked for fold
    sut_->flagInfo_.convGroupType = ConvGroupType::NORMAL_CONV;
    sut_->tilingData_.set_innerBatch(2);
    sut_->tilingData_.set_singleCoreBatch(2);
    sut_->tilingData_.set_biasFullLoadFlag(0);
    sut_->tilingData_.set_fixpParamsFullLoadFlag(1);
    EXPECT_EQ(sut_->GetSmallKernelVal(), 0u); // CONV_NOT_SMALL_KERNEL
}

TEST_F(Conv2dTilingKeyExtra, weight_partload_bias_full_fold_ok)
{
    EnableWeightPartloadState(*sut_);
    sut_->flagInfo_.mSplitModeFlag = true;
    sut_->flagInfo_.convGroupType = ConvGroupType::NORMAL_CONV;
    sut_->tilingData_.set_innerBatch(2);
    sut_->tilingData_.set_singleCoreBatch(2);
    sut_->tilingData_.set_biasFullLoadFlag(1);
    sut_->tilingData_.set_fixpParamsFullLoadFlag(1);
    EXPECT_EQ(sut_->GetSmallKernelVal(), 3u); // CONV_SMALL_KERNEL_WEIGHT_PARTLOAD
}

TEST_F(Conv2dTilingKeyExtra, reset_tiling_key_para_9201_group)
{
    sut_->apiInputPlatformInfo.npuArch = Ops::Base::DAV_9201;
    sut_->flagInfo_.convGroupType = ConvGroupType::ORI_GROUP_CONV;
    sut_->tilingKeyPara_.weightTiling = 1;
    sut_->ReSetTilingKeyPara();
    EXPECT_EQ(sut_->tilingKeyPara_.weightTiling, 1u);

    sut_->apiInputPlatformInfo.npuArch = Ops::Base::DAV_3510;
    sut_->flagInfo_.convGroupType = ConvGroupType::NORMAL_CONV;
    sut_->flagInfo_.mSplitModeFlag = true;
    sut_->tilingKeyPara_.weightTiling = 1;
    sut_->tilingKeyPara_.fmpTiling = 1;
    sut_->tilingKeyPara_.outputOrder = 1;
    sut_->ReSetTilingKeyPara();
    EXPECT_EQ(sut_->tilingKeyPara_.weightTiling, 1u);
    EXPECT_EQ(sut_->tilingKeyPara_.fmpTiling, 1u);
}

TEST_F(Conv2dTilingKeyExtra, reset_tiling_key_para_reset_flags)
{
    sut_->flagInfo_.mSplitModeFlag = false;
    sut_->tilingKeyPara_.weightTiling = 1;
    sut_->tilingKeyPara_.fmpTiling = 1;
    sut_->tilingKeyPara_.outputOrder = 0;
    sut_->ReSetTilingKeyPara();
    EXPECT_EQ(sut_->tilingKeyPara_.weightTiling, optiling::conv_ops_tiling::WEIGHT_OTHER);
    EXPECT_EQ(sut_->tilingKeyPara_.fmpTiling, optiling::conv_ops_tiling::FMP_OTHER);

    sut_->flagInfo_.convGroupType = ConvGroupType::OPT_GROUP_CONV;
    sut_->flagInfo_.mSplitModeFlag = true;
    sut_->tilingKeyPara_.weightTiling = 1;
    sut_->tilingKeyPara_.fmpTiling = 1;
    sut_->tilingKeyPara_.outputOrder = 1;
    sut_->tilingKeyPara_.fmapCppyMode = optiling::conv_ops_tiling::FMAP_LOAD3D_MODE;
    sut_->tilingKeyPara_.l1PingPong = optiling::conv_ops_tiling::L1_PB_ALL_OPEN;
    sut_->tilingData_.set_iterateMNOrder(0);
    sut_->tilingData_.set_hoL0(14);
    sut_->tilingKeyPara_.weightTiling = optiling::conv_ops_tiling::WEIGHT_OTHER;
    sut_->tilingKeyPara_.fmpTiling = optiling::conv_ops_tiling::FMP_OTHER;
    sut_->ReSetTilingKeyPara();
    EXPECT_EQ(sut_->tilingKeyPara_.weightTiling, optiling::conv_ops_tiling::FULLLOAD_BL1);
}

TEST_F(Conv2dTilingKeyExtra, reset_tiling_key_para_preload_nbl1_short_keeps_weight_other)
{
    InitPreloadBl1Scene(*sut_, 32, 64);
    sut_->ReSetTilingKeyPara();
    EXPECT_EQ(sut_->tilingKeyPara_.fmpTiling, optiling::conv_ops_tiling::FULLLOAD_AL1);
    EXPECT_EQ(sut_->GetWeightTilingVal(), optiling::conv_ops_tiling::WEIGHT_OTHER);
    EXPECT_EQ(sut_->tilingKeyPara_.weightTiling, sut_->GetWeightTilingVal());
    EXPECT_NE(sut_->tilingKeyPara_.weightTiling, optiling::conv_ops_tiling::FULLLOAD_BL1);
}

TEST_F(Conv2dTilingKeyExtra, reset_tiling_key_para_preload_nbl1_covered_marks_fullload_bl1)
{
    InitPreloadBl1Scene(*sut_, 64, 64);
    sut_->ReSetTilingKeyPara();
    EXPECT_EQ(sut_->tilingKeyPara_.fmpTiling, optiling::conv_ops_tiling::FULLLOAD_AL1);
    EXPECT_EQ(sut_->tilingKeyPara_.weightTiling, optiling::conv_ops_tiling::FULLLOAD_BL1);
}

TEST_F(Conv2dTilingKeyExtra, reset_tiling_key_para_preload_nbl1_short_clears_stale_fullload_bl1)
{
    InitPreloadBl1Scene(*sut_, 32, 64);
    sut_->tilingKeyPara_.weightTiling = optiling::conv_ops_tiling::FULLLOAD_BL1;
    sut_->ReSetTilingKeyPara();
    EXPECT_EQ(sut_->tilingKeyPara_.fmpTiling, optiling::conv_ops_tiling::FULLLOAD_AL1);
    EXPECT_EQ(sut_->tilingKeyPara_.weightTiling, optiling::conv_ops_tiling::WEIGHT_OTHER);
}

TEST_F(Conv2dTilingKeyExtra, set_tiling_key_preload_nbl1_short_not_fullload_bl1)
{
    InitPreloadBl1Scene(*sut_, 32, 64);
    ASSERT_EQ(sut_->SetTilingKey(), ge::GRAPH_SUCCESS);
    const uint64_t shortNBl1Key = sut_->tilingKey_;
    EXPECT_EQ(sut_->tilingKeyPara_.weightTiling, optiling::conv_ops_tiling::WEIGHT_OTHER);
    EXPECT_NE(shortNBl1Key, 0u);

    sut_->tilingData_.set_nBL1(64);
    ASSERT_EQ(sut_->SetTilingKey(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(sut_->tilingKeyPara_.weightTiling, optiling::conv_ops_tiling::FULLLOAD_BL1);
    EXPECT_NE(sut_->tilingKey_, shortNBl1Key);
}

// ============================================================================
// DAV920 (9201/9202) simplified-group branch in GetGroupTypeVal: OPT_GROUP +
// ci == groups + mSplit + NCHW/NCHW + dtypeOk + simplifiedBeneficial, and the
// modified fall-through condition (!isAscend960 || simplifiedBeneficial).
// ============================================================================
TEST_F(Conv2dTilingKeyExtra, group_type_ascend960dt_simplified_co_eq_groups)
{
    InitAscend960SimplifiedGroupScene(*sut_, opInfo_);
    sut_->shapeInfo_.kh = 1;
    sut_->shapeInfo_.kw = 1;
    sut_->tilingData_.set_kAL1(16);
    sut_->tilingData_.set_kBL1(16);
    EXPECT_EQ(sut_->GetGroupTypeVal(), 3u); // CONV_GROUP_TYPE_OPT_SIMPLIFIED_GROUP_CONV
}

TEST_F(Conv2dTilingKeyExtra, group_type_ascend960dt_simplified_large_kernel)
{
    InitAscend960SimplifiedGroupScene(*sut_, opInfo_);
    sut_->shapeInfo_.co = 64;
    sut_->shapeInfo_.kh = 5;
    sut_->shapeInfo_.kw = 5;
    sut_->tilingData_.set_kAL1(400);
    sut_->tilingData_.set_kBL1(400);
    EXPECT_EQ(sut_->GetGroupTypeVal(), 3u); // beneficial: kh == kw && kh * kw > 9
}

TEST_F(Conv2dTilingKeyExtra, group_type_ascend960dt_simplified_float_dtype)
{
    InitAscend960SimplifiedGroupScene(*sut_, opInfo_);
    opInfo_.npuArch = Ops::Base::DAV_9202;
    sut_->descInfo_.fMapDtype = ge::DT_FLOAT;
    sut_->shapeInfo_.co = 64;
    sut_->shapeInfo_.kh = 3;
    sut_->shapeInfo_.kw = 5;
    sut_->tilingData_.set_kAL1(240);
    sut_->tilingData_.set_kBL1(240);
    EXPECT_EQ(sut_->GetGroupTypeVal(), 3u); // beneficial: DT_FLOAT
}

TEST_F(Conv2dTilingKeyExtra, group_type_ascend960dt_3x3_co_eq_groups_via_l1_fullload)
{
    InitAscend960SimplifiedGroupScene(*sut_, opInfo_);
    sut_->optGroupInfo_.enlarge = 16;
    sut_->tilingData_.set_singleCoreCo(16);
    EXPECT_EQ(sut_->GetGroupTypeVal(), 3u);
}

TEST_F(Conv2dTilingKeyExtra, group_type_ascend960dt_3x3_ndim_split_keeps_simplified)
{
    InitAscend960SimplifiedGroupScene(*sut_, opInfo_);
    sut_->optGroupInfo_.enlarge = 16;
    sut_->tilingData_.set_singleCoreCo(16);
    sut_->numBlocksRes.nDim = 2;
    EXPECT_EQ(sut_->GetGroupTypeVal(), 3u);
}

TEST_F(Conv2dTilingKeyExtra, group_type_ascend960dt_3x3_not_beneficial_keeps_opt_group)
{
    InitAscend960SimplifiedGroupScene(*sut_, opInfo_);
    sut_->shapeInfo_.co = 64;
    EXPECT_EQ(sut_->GetGroupTypeVal(), 2u); // CONV_GROUP_TYPE_OPT_GROUP_CONV
}

TEST_F(Conv2dTilingKeyExtra, group_type_ascend960dt_msplit_off_keeps_opt_group)
{
    InitAscend960SimplifiedGroupScene(*sut_, opInfo_);
    sut_->flagInfo_.mSplitModeFlag = false;
    EXPECT_EQ(sut_->GetGroupTypeVal(), 2u);
}

TEST_F(Conv2dTilingKeyExtra, group_type_ascend960dt_bad_dtype_keeps_opt_group)
{
    InitAscend960SimplifiedGroupScene(*sut_, opInfo_);
    sut_->descInfo_.fMapDtype = ge::DT_INT8;
    sut_->descInfo_.weightDtype = ge::DT_INT8;
    EXPECT_EQ(sut_->GetGroupTypeVal(), 2u);
}

TEST_F(Conv2dTilingKeyExtra, group_type_ascend960dt_nhwc_keeps_opt_group)
{
    InitAscend960SimplifiedGroupScene(*sut_, opInfo_);
    sut_->descInfo_.fMapFormat = ge::FORMAT_NHWC;
    sut_->descInfo_.weightFormat = ge::FORMAT_HWCN;
    EXPECT_EQ(sut_->GetGroupTypeVal(), 2u);
}

TEST_F(Conv2dTilingKeyExtra, group_type_non920_l1_fullload_simplified)
{
    InitAscend960SimplifiedGroupScene(*sut_, opInfo_);
    opInfo_.npuArch = Ops::Base::DAV_3510;
    sut_->shapeInfo_.co = 64;
    sut_->optGroupInfo_.enlarge = 16;
    sut_->tilingData_.set_singleCoreCo(16);
    EXPECT_EQ(sut_->GetGroupTypeVal(), 3u); // !isAscend960 bypasses simplifiedBeneficial
}

// ============================================================================
// GetL1PingPongVal: largePureDepthwise early return of L1_PB_ALL_OPEN on
// DAV920 when pingPongL1Bytes fits L1.
// ============================================================================
TEST_F(Conv2dTilingKeyExtra, l1_pingpong_large_pure_depthwise_all_open)
{
    InitAscend960SimplifiedGroupScene(*sut_, opInfo_);
    sut_->tilingData_.set_pBufferFlag(optiling::conv_ops_tiling::L1_PB_ALL_CLOSE
                                      << optiling::conv_ops_tiling::L1_PB_OFFSET);
    // 2 * 4096 + 144 * 16 * 2 = 12800 <= 524288
    EXPECT_EQ(sut_->GetL1PingPongVal(), optiling::conv_ops_tiling::L1_PB_ALL_OPEN);
}

TEST_F(Conv2dTilingKeyExtra, l1_pingpong_depthwise_groups_at_limit_not_all_open)
{
    InitAscend960SimplifiedGroupScene(*sut_, opInfo_);
    sut_->shapeInfo_.ci = 16;
    sut_->shapeInfo_.co = 16;
    sut_->attrInfo_.groups = 16; // not > DEPTHWISE_OPT_GROUP_ENLARGE_LIMIT
    sut_->tilingData_.set_pBufferFlag(optiling::conv_ops_tiling::L1_PB_ALL_CLOSE
                                      << optiling::conv_ops_tiling::L1_PB_OFFSET);
    EXPECT_EQ(sut_->GetL1PingPongVal(), optiling::conv_ops_tiling::L1_PB_ALL_CLOSE);
}

TEST_F(Conv2dTilingKeyExtra, l1_pingpong_depthwise_l1_exceeded_not_all_open)
{
    InitAscend960SimplifiedGroupScene(*sut_, opInfo_);
    sut_->tilingData_.set_aL1SpaceSize(300000); // 2 * 300000 + 4608 > l1Size
    sut_->tilingData_.set_pBufferFlag(optiling::conv_ops_tiling::L1_PB_ALL_CLOSE
                                      << optiling::conv_ops_tiling::L1_PB_OFFSET);
    EXPECT_EQ(sut_->GetL1PingPongVal(), optiling::conv_ops_tiling::L1_PB_ALL_CLOSE);
}

TEST_F(Conv2dTilingKeyExtra, l1_pingpong_depthwise_bias_bytes_break_budget)
{
    InitAscend960SimplifiedGroupScene(*sut_, opInfo_);
    sut_->tilingData_.set_hasBias(1);
    sut_->tilingData_.set_pBufferFlag(optiling::conv_ops_tiling::L1_PB_ALL_CLOSE
                                      << optiling::conv_ops_tiling::L1_PB_OFFSET);
    sut_->tilingData_.set_singleCoreCo(300000); // biasBytes = 600000, over budget
    EXPECT_EQ(sut_->GetL1PingPongVal(), optiling::conv_ops_tiling::L1_PB_ALL_CLOSE);

    sut_->tilingData_.set_singleCoreCo(16); // biasBytes = 32, back within budget
    EXPECT_EQ(sut_->GetL1PingPongVal(), optiling::conv_ops_tiling::L1_PB_ALL_OPEN);
}

TEST_F(Conv2dTilingKeyExtra, l1_pingpong_depthwise_group_type_mismatch_not_all_open)
{
    InitAscend960SimplifiedGroupScene(*sut_, opInfo_);
    sut_->tilingKeyPara_.groupType = 2; // CONV_GROUP_TYPE_OPT_GROUP_CONV
    sut_->tilingData_.set_pBufferFlag(optiling::conv_ops_tiling::L1_PB_ALL_CLOSE
                                      << optiling::conv_ops_tiling::L1_PB_OFFSET);
    EXPECT_EQ(sut_->GetL1PingPongVal(), optiling::conv_ops_tiling::L1_PB_ALL_CLOSE);
}

TEST_F(Conv2dTilingKeyExtra, l1_pingpong_depthwise_nhwc_not_all_open)
{
    InitAscend960SimplifiedGroupScene(*sut_, opInfo_);
    sut_->descInfo_.fMapFormat = ge::FORMAT_NHWC;
    sut_->descInfo_.weightFormat = ge::FORMAT_HWCN;
    sut_->tilingData_.set_pBufferFlag(optiling::conv_ops_tiling::L1_PB_ALL_CLOSE
                                      << optiling::conv_ops_tiling::L1_PB_OFFSET);
    EXPECT_EQ(sut_->GetL1PingPongVal(), optiling::conv_ops_tiling::L1_PB_ALL_CLOSE);
}

// ============================================================================
// ReSetTilingKeyPara / SetTilingKey via IsDAV920Arch: 9202 early-return and
// ASWT key only enabled on DAV920.
// ============================================================================
TEST_F(Conv2dTilingKeyExtra, reset_tiling_key_para_9202_group)
{
    sut_->apiInputPlatformInfo.npuArch = Ops::Base::DAV_9202;
    sut_->flagInfo_.convGroupType = ConvGroupType::ORI_GROUP_CONV;
    sut_->tilingKeyPara_.weightTiling = 1;
    sut_->tilingKeyPara_.fmpTiling = 1;
    sut_->tilingKeyPara_.outputOrder = 1;
    sut_->ReSetTilingKeyPara();
    EXPECT_EQ(sut_->tilingKeyPara_.weightTiling, 1u);
    EXPECT_EQ(sut_->tilingKeyPara_.fmpTiling, 1u);
}

TEST_F(Conv2dTilingKeyExtra, set_tiling_key_aswt_9202_enable)
{
    opInfo_.npuArch = Ops::Base::DAV_9202;
    sut_->flagInfo_.isASWT = true;
    ASSERT_EQ(sut_->SetTilingKey(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(sut_->tilingKeyPara_.isAswt, 1u); // CONV_ASWT_ENABLE
    EXPECT_NE(sut_->tilingKey_, 0u);
}

TEST_F(Conv2dTilingKeyExtra, set_tiling_key_aswt_3510_disable)
{
    sut_->flagInfo_.isASWT = true;
    ASSERT_EQ(sut_->SetTilingKey(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(sut_->tilingKeyPara_.isAswt, 0u); // CONV_ASWT_DISABLE
    EXPECT_NE(sut_->tilingKey_, 0u);
}

// ============================================================================
// EnableOptGroup: new DAV920 alignment guard — OPT group disabled when
// ci != groups and cinOpt/coutOpt are not multiples of k0/n0.
// ============================================================================
TEST_F(Conv2dTilingKeyExtra, enable_opt_group_ascend960dt_cin_misaligned_false)
{
    InitAscend960OptGroupScene(*sut_, opInfo_);
    sut_->shapeInfo_.ci = 48;
    sut_->attrInfo_.groups = 16;
    sut_->shapeInfo_.kh = 1;
    sut_->shapeInfo_.kw = 1;
    sut_->optGroupInfo_.enlarge = 2;
    sut_->optGroupInfo_.cinOpt = 24; // 24 % k0(16) != 0
    sut_->optGroupInfo_.coutOpt = 16;
    EXPECT_FALSE(sut_->EnableOptGroup());
}

TEST_F(Conv2dTilingKeyExtra, enable_opt_group_ascend960dt_cout_misaligned_false)
{
    InitAscend960OptGroupScene(*sut_, opInfo_);
    sut_->shapeInfo_.ci = 48;
    sut_->attrInfo_.groups = 16;
    sut_->shapeInfo_.kh = 1;
    sut_->shapeInfo_.kw = 1;
    sut_->optGroupInfo_.enlarge = 2;
    sut_->optGroupInfo_.cinOpt = 32;
    sut_->optGroupInfo_.coutOpt = 8; // 8 % n0(16) != 0
    EXPECT_FALSE(sut_->EnableOptGroup());
}

TEST_F(Conv2dTilingKeyExtra, enable_opt_group_ascend960dt_depthwise_skips_align_check)
{
    InitAscend960OptGroupScene(*sut_, opInfo_);
    sut_->shapeInfo_.ci = 16;
    sut_->attrInfo_.groups = 16; // ci == groups bypasses the alignment guard
    sut_->shapeInfo_.kh = 1;
    sut_->shapeInfo_.kw = 1;
    sut_->optGroupInfo_.enlarge = 2;
    sut_->optGroupInfo_.cinOpt = 24;
    sut_->optGroupInfo_.coutOpt = 16;
    EXPECT_TRUE(sut_->EnableOptGroup());
}

TEST_F(Conv2dTilingKeyExtra, enable_opt_group_3510_skips_align_check)
{
    opInfo_.npuArch = Ops::Base::DAV_3510;
    sut_->apiInputPlatformInfo.npuArch = Ops::Base::DAV_3510;
    sut_->apiInputPlatformInfo.ubSize = MEM_SIZE_200K;
    sut_->descInfo_.weightDtype = ge::DT_FLOAT16;
    sut_->descInfo_.fMapDtype = ge::DT_FLOAT16;
    sut_->descInfo_.weightFormat = ge::FORMAT_NCHW;
    sut_->descInfo_.outFormat = ge::FORMAT_NCHW;
    sut_->shapeInfo_.ci = 48;
    sut_->attrInfo_.groups = 16;
    sut_->shapeInfo_.kh = 1;
    sut_->shapeInfo_.kw = 1;
    sut_->optGroupInfo_.enlarge = 2;
    sut_->optGroupInfo_.cinOpt = 24;
    sut_->optGroupInfo_.coutOpt = 16;
    EXPECT_TRUE(sut_->EnableOptGroup());
}

// ============================================================================
// GetGroupsInfo: block-diag flow on DAV920 — canUseBlockDiag calls
// EnableOptGroup inside the branch; misaligned opt groups fall back to
// ORI_GROUP_CONV, non-920 keeps the legacy flow.
// ============================================================================
TEST_F(Conv2dTilingKeyExtra, get_groups_info_ascend960dt_block_diag_opt_group)
{
    // Pure depthwise 32/32/32: CalcOptGroupParams enlarge = min(Lcm(32, 16), 32) = 32
    // > 16, so the new reset branch clamps it to DEPTHWISE_OPT_GROUP_ENLARGE_LIMIT.
    InitAscend960OptGroupScene(*sut_, opInfo_);
    sut_->oriShapeAttrInfo_.oriGroups = 32;
    sut_->shapeInfo_.ci = 32;
    sut_->shapeInfo_.co = 32;
    sut_->GetGroupsInfo();
    EXPECT_EQ(sut_->flagInfo_.convGroupType, ConvGroupType::OPT_GROUP_CONV);
    EXPECT_EQ(sut_->optGroupInfo_.enlarge, 16u);
    EXPECT_EQ(sut_->optGroupInfo_.groupOpt, 2u);
    EXPECT_EQ(sut_->optGroupInfo_.cinOpt, 16u);
    EXPECT_EQ(sut_->optGroupInfo_.coutOpt, 16u);
}

TEST_F(Conv2dTilingKeyExtra, get_groups_info_ascend960dt_vselr_budget_falls_to_ori_group)
{
    // groups=16, ciPerGroup=3, coPerGroup=7: enlarge = min(Lcm(32, 16), 16) = 16,
    // cinOpt=48, coutOpt=112. The vselr weight-UB budget (weight + vscatter offset)
    // overflows, so the block-diag flow ends with ORI_GROUP_CONV.
    InitAscend960OptGroupScene(*sut_, opInfo_);
    sut_->oriShapeAttrInfo_.oriGroups = 16;
    sut_->shapeInfo_.ci = 48;
    sut_->shapeInfo_.co = 112;
    sut_->GetGroupsInfo();
    EXPECT_EQ(sut_->flagInfo_.convGroupType, ConvGroupType::ORI_GROUP_CONV);
    EXPECT_EQ(sut_->optGroupInfo_.enlarge, 16u);
    EXPECT_EQ(sut_->optGroupInfo_.cinOpt, 48u);
    EXPECT_EQ(sut_->optGroupInfo_.coutOpt, 112u);
}

TEST_F(Conv2dTilingKeyExtra, get_groups_info_3510_same_shape_keeps_opt_group)
{
    // Same shapes on DAV_3510: no vselr penalty, the plain UB budget fits and the
    // legacy flow keeps OPT_GROUP_CONV.
    opInfo_.npuArch = Ops::Base::DAV_3510;
    sut_->apiInputPlatformInfo.npuArch = Ops::Base::DAV_3510;
    sut_->apiInputPlatformInfo.ubSize = MEM_SIZE_200K;
    sut_->conv2dApiTiling_ = conv_tiling::Conv2dTiling(sut_->apiInputPlatformInfo);
    sut_->oriShapeAttrInfo_.oriGroups = 16;
    sut_->shapeInfo_.ci = 48;
    sut_->shapeInfo_.co = 112;
    sut_->GetGroupsInfo();
    EXPECT_EQ(sut_->flagInfo_.convGroupType, ConvGroupType::OPT_GROUP_CONV);
    EXPECT_EQ(sut_->optGroupInfo_.enlarge, 16u);
    EXPECT_EQ(sut_->optGroupInfo_.cinOpt, 48u);
    EXPECT_EQ(sut_->optGroupInfo_.coutOpt, 112u);
}

TEST_F(Conv2dTilingKeyExtra, get_groups_info_ascend960dt_depthwise_second_reset_retry)
{
    // Pure depthwise 64/448/64: coPerGroup=7 makes the first EnableOptGroup fail on
    // the vselr budget (enlarge=32, coutOpt=224), then the new second-reset branch
    // clamps enlarge to 16 and retries successfully (coutOpt=112).
    InitAscend960OptGroupScene(*sut_, opInfo_);
    sut_->oriShapeAttrInfo_.oriGroups = 64;
    sut_->shapeInfo_.ci = 64;
    sut_->shapeInfo_.co = 448;
    sut_->GetGroupsInfo();
    EXPECT_EQ(sut_->flagInfo_.convGroupType, ConvGroupType::OPT_GROUP_CONV);
    EXPECT_EQ(sut_->optGroupInfo_.enlarge, 16u);
    EXPECT_EQ(sut_->optGroupInfo_.groupOpt, 4u);
    EXPECT_EQ(sut_->optGroupInfo_.cinOpt, 16u);
    EXPECT_EQ(sut_->optGroupInfo_.coutOpt, 112u);
}

TEST_F(Conv2dTilingKeyExtra, get_groups_info_ascend960dt_nhwc_skips_block_diag)
{
    // NHWC disables canUseBlockDiag: the legacy flow runs EnableOptGroup after
    // InitGroupInfo and keeps the unclamped CalcOptGroupParams enlarge.
    InitAscend960OptGroupScene(*sut_, opInfo_);
    sut_->descInfo_.fMapFormat = ge::FORMAT_NHWC;
    sut_->descInfo_.weightFormat = ge::FORMAT_HWCN;
    sut_->descInfo_.outFormat = ge::FORMAT_NHWC;
    sut_->oriShapeAttrInfo_.oriGroups = 32;
    sut_->shapeInfo_.ci = 32;
    sut_->shapeInfo_.co = 32;
    sut_->GetGroupsInfo();
    EXPECT_EQ(sut_->flagInfo_.convGroupType, ConvGroupType::OPT_GROUP_CONV);
    EXPECT_EQ(sut_->optGroupInfo_.enlarge, 32u);
    EXPECT_EQ(sut_->optGroupInfo_.cinOpt, 32u);
    EXPECT_EQ(sut_->optGroupInfo_.coutOpt, 32u);
}

TEST_F(Conv2dTilingKeyExtra, get_groups_info_ascend960dt_single_opt_group_unaligned_cout)
{
    InitAscend960OptGroupScene(*sut_, opInfo_);
    sut_->descInfo_.fMapDtype = ge::DT_FLOAT;
    sut_->descInfo_.weightDtype = ge::DT_FLOAT;
    sut_->descInfo_.outDtype = ge::DT_FLOAT;
    sut_->oriShapeAttrInfo_.oriGroups = 8;
    sut_->shapeInfo_.ci = 16;
    sut_->shapeInfo_.co = 8;
    sut_->shapeInfo_.kh = 5;
    sut_->shapeInfo_.kw = 5;
    sut_->GetGroupsInfo();
    EXPECT_EQ(sut_->flagInfo_.convGroupType, ConvGroupType::OPT_GROUP_CONV);
    EXPECT_EQ(sut_->optGroupInfo_.enlarge, 8u);
    EXPECT_EQ(sut_->optGroupInfo_.cinOpt, 16u);
    EXPECT_EQ(sut_->optGroupInfo_.coutOpt, 8u);
}

TEST_F(Conv2dTilingKeyExtra, group_type_ascend960dt_simplified_requires_l1_fullload)
{
    InitAscend960SimplifiedGroupScene(*sut_, opInfo_);
    sut_->shapeInfo_.kh = 1;
    sut_->shapeInfo_.kw = 1;
    sut_->tilingData_.set_kAL1(16);
    sut_->tilingData_.set_kBL1(16);
    sut_->tilingData_.set_nBL1(16); // < singleCoreCo(32)
    EXPECT_EQ(sut_->GetGroupTypeVal(), 2u);
    sut_->tilingData_.set_nBL1(32);
    EXPECT_EQ(sut_->GetGroupTypeVal(), 3u);
    sut_->tilingData_.set_kAL1(8); // kAL1 != weightKSize
    EXPECT_EQ(sut_->GetGroupTypeVal(), 2u);
}

TEST_F(Conv2dTilingKeyExtra, group_type_ascend960dt_large_kernel_group_conv)
{
    InitAscend960SimplifiedGroupScene(*sut_, opInfo_);
    sut_->shapeInfo_.ci = 48;
    sut_->shapeInfo_.co = 112;
    sut_->attrInfo_.groups = 16;
    sut_->optGroupInfo_.enlarge = 16;
    sut_->optGroupInfo_.groupOpt = 1;
    sut_->optGroupInfo_.cinOpt = 48;
    sut_->optGroupInfo_.coutOpt = 112;
    sut_->shapeInfo_.kh = 5;
    sut_->shapeInfo_.kw = 5;
    sut_->tilingData_.set_kAL1(1200);
    sut_->tilingData_.set_kBL1(1200);
    sut_->tilingData_.set_singleCoreCo(112);
    sut_->tilingData_.set_nBL1(112);
    EXPECT_EQ(sut_->GetGroupTypeVal(), 3u);

    sut_->tilingData_.set_nBL1(16);
    EXPECT_EQ(sut_->GetGroupTypeVal(), 2u);
}

TEST_F(Conv2dTilingKeyExtra, group_type_non920_large_kernel_group_conv_keeps_opt_group)
{
    InitAscend960SimplifiedGroupScene(*sut_, opInfo_);
    opInfo_.npuArch = Ops::Base::DAV_3510;
    sut_->shapeInfo_.ci = 48;
    sut_->shapeInfo_.co = 112;
    sut_->attrInfo_.groups = 16;
    sut_->optGroupInfo_.enlarge = 16;
    sut_->optGroupInfo_.groupOpt = 1;
    sut_->optGroupInfo_.cinOpt = 48;
    sut_->optGroupInfo_.coutOpt = 112;
    sut_->shapeInfo_.kh = 5;
    sut_->shapeInfo_.kw = 5;
    sut_->tilingData_.set_kAL1(1200);
    sut_->tilingData_.set_kBL1(1200);
    sut_->tilingData_.set_singleCoreCo(112);
    sut_->tilingData_.set_nBL1(112);
    EXPECT_EQ(sut_->GetGroupTypeVal(), 2u);
}

TEST_F(Conv2dTilingKeyExtra, group_type_ascend960dt_large_kernel_group_conv_nhwc_keeps_opt_group)
{
    InitAscend960SimplifiedGroupScene(*sut_, opInfo_);
    sut_->shapeInfo_.ci = 48;
    sut_->shapeInfo_.co = 112;
    sut_->attrInfo_.groups = 16;
    sut_->optGroupInfo_.enlarge = 16;
    sut_->optGroupInfo_.groupOpt = 1;
    sut_->optGroupInfo_.cinOpt = 48;
    sut_->optGroupInfo_.coutOpt = 112;
    sut_->shapeInfo_.kh = 5;
    sut_->shapeInfo_.kw = 5;
    sut_->tilingData_.set_kAL1(1200);
    sut_->tilingData_.set_kBL1(1200);
    sut_->tilingData_.set_singleCoreCo(112);
    sut_->tilingData_.set_nBL1(112);
    sut_->descInfo_.fMapFormat = ge::FORMAT_NHWC;
    sut_->descInfo_.weightFormat = ge::FORMAT_HWCN;
    sut_->descInfo_.outFormat = ge::FORMAT_NHWC;
    EXPECT_EQ(sut_->GetGroupTypeVal(), 2u);
}

TEST_F(Conv2dTilingKeyExtra, enable_opt_group_ascend960dt_non3x3_vselr_budget_false)
{
    InitAscend960OptGroupScene(*sut_, opInfo_);
    sut_->shapeInfo_.ci = 32;
    sut_->shapeInfo_.co = 16;
    sut_->attrInfo_.groups = 16;
    sut_->shapeInfo_.kh = 8;
    sut_->shapeInfo_.kw = 10;
    sut_->optGroupInfo_.enlarge = 16;
    sut_->optGroupInfo_.groupOpt = 1;
    sut_->optGroupInfo_.cinOpt = 32;
    sut_->optGroupInfo_.coutOpt = 16;
    EXPECT_FALSE(sut_->EnableOptGroup());
}

TEST_F(Conv2dTilingKeyExtra, enable_opt_group_ascend960dt_scatter_index_overflow_falls_back)
{
    InitAscend960OptGroupScene(*sut_, opInfo_);
    sut_->shapeInfo_.ci = 32;
    sut_->shapeInfo_.co = 48;
    sut_->attrInfo_.groups = 16;
    sut_->shapeInfo_.kh = 5;
    sut_->shapeInfo_.kw = 13;
    sut_->optGroupInfo_.enlarge = 8;
    sut_->optGroupInfo_.groupOpt = 2;
    sut_->optGroupInfo_.cinOpt = 16;
    sut_->optGroupInfo_.coutOpt = 48;
    EXPECT_TRUE(sut_->EnableOptGroup());
}

TEST_F(Conv2dTilingKeyExtra, enable_opt_group_ascend960dt_simplified_compact_budget_false)
{
    InitAscend960OptGroupScene(*sut_, opInfo_);
    sut_->descInfo_.fMapDtype = ge::DT_FLOAT;
    sut_->descInfo_.weightDtype = ge::DT_FLOAT;
    sut_->descInfo_.outDtype = ge::DT_FLOAT;
    sut_->shapeInfo_.ci = 16;
    sut_->shapeInfo_.co = 16;
    sut_->attrInfo_.groups = 16;
    sut_->shapeInfo_.kh = 9;
    sut_->shapeInfo_.kw = 11;
    sut_->optGroupInfo_.enlarge = 16;
    sut_->optGroupInfo_.groupOpt = 1;
    sut_->optGroupInfo_.cinOpt = 16;
    sut_->optGroupInfo_.coutOpt = 16;
    EXPECT_FALSE(sut_->EnableOptGroup());
}

TEST_F(Conv2dTilingKeyExtra, l1_pingpong_depthwise_full_weight_bl1_budget)
{
    InitAscend960SimplifiedGroupScene(*sut_, opInfo_);
    sut_->shapeInfo_.kh = 14;
    sut_->shapeInfo_.kw = 14;
    sut_->tilingData_.set_aL1SpaceSize(220000);
    sut_->tilingData_.set_pBufferFlag(optiling::conv_ops_tiling::L1_PB_ALL_CLOSE
                                      << optiling::conv_ops_tiling::L1_PB_OFFSET);
    EXPECT_EQ(sut_->GetL1PingPongVal(), optiling::conv_ops_tiling::L1_PB_ALL_CLOSE);
    sut_->shapeInfo_.kh = 3;
    sut_->shapeInfo_.kw = 3;
    EXPECT_EQ(sut_->GetL1PingPongVal(), optiling::conv_ops_tiling::L1_PB_ALL_OPEN);
}

// M-mode L0 alignment: AdjustMmodeL0Align aligns hoL0 to the 128B output
// granularity for NCHW SmallKernel only.
// ============================================================================
TEST_F(Conv2dTilingKeyExtra, adjust_mmode_skip_repo_and_cache)
{
    InitMmodeAlignState(*sut_);
    sut_->tilingData_.set_singleCoreHo(64);
    sut_->tilingData_.set_hoL1(192);
    sut_->tilingData_.set_hoL0(48);

    sut_->flagInfo_.useTilingRepo = true;
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 48U);
    EXPECT_EQ(sut_->tilingData_.get_mStep(), 0U);

    sut_->flagInfo_.useTilingRepo = false;
    sut_->flagInfo_.useTilingCache = true;
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 48U);
    EXPECT_EQ(sut_->tilingData_.get_mStep(), 0U);
}

TEST_F(Conv2dTilingKeyExtra, adjust_mmode_skip_guards)
{
    InitMmodeAlignState(*sut_);
    sut_->tilingData_.set_singleCoreHo(64);
    sut_->tilingData_.set_hoL1(192);
    sut_->tilingData_.set_hoL0(48);

    sut_->descInfo_.outFormat = ge::FORMAT_NHWC;
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 48U);

    sut_->descInfo_.outFormat = ge::FORMAT_NCHW;
    sut_->flagInfo_.mSplitModeFlag = false;
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 48U);

    sut_->flagInfo_.mSplitModeFlag = true;
    sut_->opInfo_->npuArch = Ops::Base::DAV_3510;
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 48U);

    sut_->opInfo_->npuArch = Ops::Base::DAV_5102;
    sut_->tilingData_.set_kL0(0);
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 48U);
}

TEST_F(Conv2dTilingKeyExtra, adjust_mmode_skip_when_single_core_ho_not_aligned)
{
    InitMmodeAlignState(*sut_);
    sut_->tilingData_.set_singleCoreHo(98); // fp16 alignElem=64, 98 is not aligned
    sut_->tilingData_.set_hoL1(192);
    sut_->tilingData_.set_hoL0(48);
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 48U);
    EXPECT_EQ(sut_->tilingData_.get_mStep(), 0U);
}

TEST_F(Conv2dTilingKeyExtra, adjust_mmode_skip_when_not_small_kernel)
{
    InitMmodeAlignState(*sut_);
    sut_->tilingData_.set_singleCoreHo(64);
    sut_->tilingData_.set_hoL1(192);
    sut_->tilingData_.set_hoL0(48);
    sut_->tilingData_.set_kAL1(128); // K not fully loaded: not a SmallKernel
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 48U);
    EXPECT_EQ(sut_->tilingData_.get_mStep(), 0U);
}

TEST_F(Conv2dTilingKeyExtra, adjust_mmode_skip_when_l0_wider_than_single_core)
{
    InitMmodeAlignState(*sut_);
    sut_->tilingData_.set_singleCoreHo(64);
    sut_->tilingData_.set_hoL1(256);
    sut_->tilingData_.set_hoL0(96);
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 96U);
    EXPECT_EQ(sut_->tilingData_.get_mStep(), 0U);
}

TEST_F(Conv2dTilingKeyExtra, adjust_mmode_align_up_fp16)
{
    InitMmodeAlignState(*sut_);
    sut_->tilingData_.set_singleCoreHo(64);
    sut_->tilingData_.set_hoL1(192);
    sut_->tilingData_.set_hoL0(48);
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 64U);
    EXPECT_EQ(sut_->tilingData_.get_hoL1(), 192U);
    EXPECT_EQ(sut_->tilingData_.get_nL0(), 16U);
    EXPECT_EQ(sut_->tilingData_.get_mStep(), 64U);
    EXPECT_EQ(sut_->tilingData_.get_fmapKStride(), 4U);
    EXPECT_EQ(sut_->tilingData_.get_multiNBL1(), 1U);
    EXPECT_EQ(sut_->tilingData_.get_nStep(), 1U);
    EXPECT_EQ(sut_->tilingData_.get_weightKStride(), 1U);
}

TEST_F(Conv2dTilingKeyExtra, adjust_mmode_align_up_int8_to_core)
{
    InitMmodeAlignState(*sut_);
    sut_->descInfo_.outDtype = ge::DT_INT8; // 128 elements = 128B
    sut_->tilingData_.set_singleCoreHo(128);
    sut_->tilingData_.set_hoL1(128);
    sut_->tilingData_.set_hoL0(64);
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 128U);
    EXPECT_EQ(sut_->tilingData_.get_mStep(), 128U);
    EXPECT_EQ(sut_->tilingData_.get_fmapKStride(), 8U);
}

TEST_F(Conv2dTilingKeyExtra, adjust_mmode_align_up_int8)
{
    InitMmodeAlignState(*sut_);
    sut_->descInfo_.outDtype = ge::DT_INT8; // 128 elements = 128B
    sut_->tilingData_.set_singleCoreHo(256);
    sut_->tilingData_.set_hoL1(256);
    sut_->tilingData_.set_hoL0(160);
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 256U);
    EXPECT_EQ(sut_->tilingData_.get_mStep(), 256U);
    EXPECT_EQ(sut_->tilingData_.get_fmapKStride(), 16U);
}

TEST_F(Conv2dTilingKeyExtra, adjust_mmode_align_up_to_full_load)
{
    InitMmodeAlignState(*sut_);
    sut_->tilingData_.set_singleCoreHo(64);
    sut_->tilingData_.set_hoL1(64); // alignedUp == hoL1: natural full load, allowed
    sut_->tilingData_.set_hoL0(32);
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 64U);
    EXPECT_EQ(sut_->tilingData_.get_mStep(), 64U);
}

TEST_F(Conv2dTilingKeyExtra, adjust_mmode_extend_conv_uses_min_output_dtype)
{
    InitMmodeAlignState(*sut_);
    sut_->flagInfo_.extendConvFlag = true;
    sut_->descInfo_.outDtype = ge::DT_FLOAT16;
    sut_->descInfo_.out1Dtype = ge::DT_INT8; // smaller output dtype -> 128 elements align
    sut_->tilingData_.set_singleCoreHo(128);
    sut_->tilingData_.set_hoL1(256);
    sut_->tilingData_.set_hoL0(64);
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 128U);
    EXPECT_EQ(sut_->tilingData_.get_mStep(), 128U);
}

TEST_F(Conv2dTilingKeyExtra, adjust_mmode_align_for_fm_partload)
{
    InitMmodeAlignState(*sut_);
    sut_->descInfo_.weightFormat = ge::FORMAT_FRACTAL_Z;
    sut_->tilingData_.set_kAL1(128); // Fmap K not full, weight full -> FmPartload SmallKernel
    sut_->tilingData_.set_singleCoreHo(64);
    sut_->tilingData_.set_hoL1(64);
    sut_->tilingData_.set_hoL0(32);
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 64U);
    EXPECT_EQ(sut_->SetTilingKey(), ge::GRAPH_SUCCESS);
}

TEST_F(Conv2dTilingKeyExtra, adjust_mmode_align_down_when_up_exceeds_l0c)
{
    InitMmodeAlignState(*sut_, MEM_SIZE_64K, 2048);
    sut_->shapeInfo_.ho = 8;
    sut_->shapeInfo_.wo = 16; // totalM=128 equals singleCoreHo: no tail core
    sut_->tilingData_.set_singleCoreHo(128);
    sut_->tilingData_.set_hoL1(128);
    sut_->tilingData_.set_hoL0(96);
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 64U);
    EXPECT_EQ(sut_->tilingData_.get_mStep(), 64U);
}

TEST_F(Conv2dTilingKeyExtra, adjust_mmode_align_down_when_up_exceeds_l0a)
{
    InitMmodeAlignState(*sut_, 2048, MEM_SIZE_256K);
    sut_->shapeInfo_.ho = 8;
    sut_->shapeInfo_.wo = 16; // totalM=128 equals singleCoreHo: no tail core
    sut_->tilingData_.set_singleCoreHo(128);
    sut_->tilingData_.set_hoL1(256);
    sut_->tilingData_.set_hoL0(96);
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 64U);
    EXPECT_EQ(sut_->tilingData_.get_mStep(), 64U);
}

TEST_F(Conv2dTilingKeyExtra, adjust_mmode_keep_when_down_raises_max_core_iters)
{
    InitMmodeAlignState(*sut_, 1024, MEM_SIZE_256K);
    sut_->descInfo_.outDtype = ge::DT_INT8; // alignElem=128
    sut_->tilingData_.set_singleCoreHo(384);
    sut_->tilingData_.set_hoL1(384);
    sut_->tilingData_.set_hoL0(192);
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 192U);
    EXPECT_EQ(sut_->tilingData_.get_mStep(), 0U);
}

TEST_F(Conv2dTilingKeyExtra, adjust_mmode_keep_when_down_raises_tail_core_iters)
{
    InitMmodeAlignState(*sut_, 1024, MEM_SIZE_256K);
    sut_->descInfo_.outDtype = ge::DT_INT8; // alignElem=128
    sut_->shapeInfo_.ho = 16;
    sut_->shapeInfo_.wo = 28; // totalM=448, singleCoreHo=256 -> tail=192
    sut_->tilingData_.set_singleCoreHo(256);
    sut_->tilingData_.set_hoL1(256);
    sut_->tilingData_.set_hoL0(192);
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 192U);
}

TEST_F(Conv2dTilingKeyExtra, adjust_mmode_keep_when_down_align_not_possible)
{
    InitMmodeAlignState(*sut_, 2048, MEM_SIZE_256K);
    sut_->tilingData_.set_singleCoreHo(64);
    sut_->tilingData_.set_hoL1(64); // alignedUp=64 needs 4096B > 2048B, alignedDown=0
    sut_->tilingData_.set_hoL0(48);
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 48U);
    EXPECT_EQ(sut_->tilingData_.get_mStep(), 0U);
}

TEST_F(Conv2dTilingKeyExtra, adjust_mmode_keep_when_down_exceeds_ho_l1)
{
    InitMmodeAlignState(*sut_);
    sut_->tilingData_.set_singleCoreHo(192);
    sut_->tilingData_.set_hoL1(48);
    sut_->tilingData_.set_hoL0(160);
    // Non-SmallKernel (singleCoreHo > hoL1) would skip in Adjust; exercise value selection directly.
    EXPECT_EQ(sut_->GetAlignedMmodeL0Value(160), 160U);
}

TEST_F(Conv2dTilingKeyExtra, adjust_mmode_idempotent_on_reentry)
{
    InitMmodeAlignState(*sut_);
    sut_->tilingData_.set_singleCoreHo(64);
    sut_->tilingData_.set_hoL1(192);
    sut_->tilingData_.set_hoL0(48);
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 64U);
    uint32_t mStep = sut_->tilingData_.get_mStep();
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 64U);
    EXPECT_EQ(sut_->tilingData_.get_mStep(), mStep);
}

TEST_F(Conv2dTilingKeyExtra, adjust_mmode_noop_when_already_aligned)
{
    InitMmodeAlignState(*sut_);
    sut_->tilingData_.set_singleCoreHo(64);
    sut_->tilingData_.set_hoL1(192);
    sut_->tilingData_.set_hoL0(64);
    sut_->tilingData_.set_mStep(7); // Untouched when no adjustment happens
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 64U);
    EXPECT_EQ(sut_->tilingData_.get_mStep(), 7U);
}

TEST_F(Conv2dTilingKeyExtra, mmode_derived_scalar_params_shared_formula)
{
    optiling::Conv2DTilingData tiling;
    optiling::conv_ops_tiling::SetMmodeDerivedScalarParams(tiling, 64, 0, 64, 100, 16, 16, true);
    EXPECT_EQ(tiling.get_mStep(), 64U);
    EXPECT_EQ(tiling.get_fmapKStride(), 4U);
    EXPECT_EQ(tiling.get_multiNBL1(), 2U);
    EXPECT_EQ(tiling.get_nStep(), 4U);
    EXPECT_EQ(tiling.get_weightKStride(), 7U);
}

TEST_F(Conv2dTilingKeyExtra, mmode_l0_size_respects_pbufferflag_and_inner_batch)
{
    InitMmodeAlignState(*sut_);
    sut_->tilingData_.set_pBufferFlag(0);
    sut_->tilingData_.set_innerBatch(1);
    // Plain SmallKernel pipelines always ping-pong L0A halves; L0C follows pBufferFlag bit2.
    EXPECT_EQ(sut_->CalcMmodeL0AlignASize(64, 16), conv_tiling::CalcL0ASize(64, 16, 16, 16, 2, 2, 1));
    EXPECT_EQ(sut_->CalcMmodeL0AlignCSize(64, 16), conv_tiling::CalcL0CSize(64, 16, 16, 16, 1, 4, 1));

    sut_->tilingData_.set_pBufferFlag(optiling::conv_ops_tiling::L0A_PB_FLAG_BIT);
    EXPECT_EQ(sut_->CalcMmodeL0AlignASize(64, 16), conv_tiling::CalcL0ASize(64, 16, 16, 16, 2, 2, 1));
    EXPECT_EQ(sut_->CalcMmodeL0AlignCSize(64, 16), conv_tiling::CalcL0CSize(64, 16, 16, 16, 1, 4, 1));

    sut_->tilingData_.set_pBufferFlag(optiling::conv_ops_tiling::L0C_PB_FLAG_BIT);
    EXPECT_EQ(sut_->CalcMmodeL0AlignASize(64, 16), conv_tiling::CalcL0ASize(64, 16, 16, 16, 2, 2, 1));
    EXPECT_EQ(sut_->CalcMmodeL0AlignCSize(64, 16), conv_tiling::CalcL0CSize(64, 16, 16, 16, 2, 4, 1));

    sut_->tilingData_.set_pBufferFlag(optiling::conv_ops_tiling::L0A_PB_FLAG_BIT |
                                      optiling::conv_ops_tiling::L0C_PB_FLAG_BIT);
    sut_->tilingData_.set_innerBatch(2);
    EXPECT_EQ(sut_->CalcMmodeL0AlignASize(64, 16), conv_tiling::CalcL0ASize(64, 16, 16, 16, 2, 2, 2));
    EXPECT_EQ(sut_->CalcMmodeL0AlignCSize(64, 16), conv_tiling::CalcL0CSize(64, 16, 16, 16, 2, 4, 2));

    // WeightPartload follows pBufferFlag bit0 for L0A: single buffer when bit0 is off.
    InitMmodeAlignState(*sut_);
    sut_->descInfo_.weightFormat = ge::FORMAT_FRACTAL_Z;
    sut_->flagInfo_.hasBias = false;
    sut_->tilingData_.set_kBL1(128);
    sut_->tilingData_.set_innerBatch(1);
    sut_->tilingData_.set_pBufferFlag(0);
    EXPECT_EQ(sut_->CalcMmodeL0AlignASize(64, 16), conv_tiling::CalcL0ASize(64, 16, 16, 16, 1, 2, 1));
    sut_->tilingData_.set_pBufferFlag(optiling::conv_ops_tiling::L0A_PB_FLAG_BIT);
    EXPECT_EQ(sut_->CalcMmodeL0AlignASize(64, 16), conv_tiling::CalcL0ASize(64, 16, 16, 16, 2, 2, 1));
}

TEST_F(Conv2dTilingKeyExtra, mmode_l0_size_rejects_unknown_dtype)
{
    sut_->descInfo_.fMapDtype = ge::DT_UNDEFINED;
    EXPECT_EQ(sut_->CalcMmodeL0AlignASize(64, 16), std::numeric_limits<uint64_t>::max());
    EXPECT_EQ(sut_->CalcMmodeL0AlignCSize(64, 16), std::numeric_limits<uint64_t>::max());
}

TEST_F(Conv2dTilingKeyExtra, mmode_l0_iter_count_tail_core)
{
    sut_->shapeInfo_.ho = 10;
    sut_->shapeInfo_.wo = 20; // totalM=200, singleCoreHo=104 -> tail=96
    sut_->tilingData_.set_singleCoreHo(104);
    EXPECT_TRUE(sut_->MmodeL0IterCountIncreases(96, 64));
    EXPECT_FALSE(sut_->MmodeL0IterCountIncreases(64, 96));
}

TEST_F(Conv2dTilingKeyExtra, adjust_mmode_l0a_budget_follows_small_kernel_strategy)
{
    // Plain SmallKernel always uses two half L0A buffers: hoL0=64 needs 4096B.
    InitMmodeAlignState(*sut_, 2048, MEM_SIZE_256K);
    sut_->tilingData_.set_singleCoreHo(64);
    sut_->tilingData_.set_hoL1(64);
    sut_->tilingData_.set_hoL0(32);
    sut_->tilingData_.set_pBufferFlag(0);
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 32U);

    // WeightPartload uses bit0: bit0 off => single full L0A (2048B fits hoL0=64).
    InitMmodeAlignState(*sut_, 2048, MEM_SIZE_256K);
    sut_->descInfo_.weightFormat = ge::FORMAT_FRACTAL_Z;
    sut_->flagInfo_.hasBias = false;
    sut_->tilingData_.set_kBL1(128);
    sut_->tilingData_.set_singleCoreHo(64);
    sut_->tilingData_.set_hoL1(64);
    sut_->tilingData_.set_hoL0(32);
    sut_->tilingData_.set_pBufferFlag(0);
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 64U);

    // WeightPartload bit0 on => double half L0A (4096B > 2048B) rejects align-up.
    sut_->tilingData_.set_singleCoreHo(64);
    sut_->tilingData_.set_hoL1(64);
    sut_->tilingData_.set_hoL0(32);
    sut_->tilingData_.set_pBufferFlag(optiling::conv_ops_tiling::L0A_PB_FLAG_BIT);
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 32U);
}

TEST_F(Conv2dTilingKeyExtra, adjust_mmode_l0c_budget_follows_pbufferflag_bit2)
{
    InitMmodeAlignState(*sut_, MEM_SIZE_64K, 4096);
    sut_->tilingData_.set_singleCoreHo(64);
    sut_->tilingData_.set_hoL1(64);
    sut_->tilingData_.set_hoL0(32);
    sut_->tilingData_.set_pBufferFlag(0); // Single L0C buffer: hoL0=64 needs 4096B
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 64U);

    sut_->tilingData_.set_singleCoreHo(64);
    sut_->tilingData_.set_hoL1(64);
    sut_->tilingData_.set_hoL0(32);
    sut_->tilingData_.set_pBufferFlag(optiling::conv_ops_tiling::L0C_PB_FLAG_BIT); // Double: 8192B
    sut_->AdjustMmodeL0Align();
    EXPECT_EQ(sut_->tilingData_.get_hoL0(), 32U);
}

// ============================================================================
// M-mode singleCoreM alignment in Conv2dApiTilingSetShape.
// ============================================================================
TEST_F(Conv2dTilingKeyExtra, conv2d_api_tiling_aligns_single_core_m)
{
    InitMmodeShapeAlignState(*sut_);
    sut_->shapeInfo_.ho = 56;
    sut_->shapeInfo_.wo = 24; // totalM=1344, 1344 % 64 == 0
    sut_->numBlocksRes.mDim = 2;
    sut_->numBlocksRes.hoDim = 2;
    sut_->Conv2dApiTilingSetShape();
    // Base singleCoreM=672 -> aligned 704, active cores stay 2, growth 32/672 < 5%
    EXPECT_EQ(sut_->conv2dApiTiling_.shapeInfo.singleM, 704);
}

TEST_F(Conv2dTilingKeyExtra, conv2d_api_tiling_rejects_single_core_m_align_when_growth_exceeds_limit)
{
    InitMmodeShapeAlignState(*sut_);
    sut_->shapeInfo_.ho = 16;
    sut_->shapeInfo_.wo = 28; // totalM=448, 448 % 64 == 0
    sut_->numBlocksRes.mDim = 4;
    sut_->numBlocksRes.hoDim = 4;
    sut_->Conv2dApiTilingSetShape();
    // Base singleCoreM=112 -> aligned 128 grows 14%; active cores stay 4, but growth is rejected.
    EXPECT_EQ(sut_->conv2dApiTiling_.shapeInfo.singleM, 112);
}

TEST_F(Conv2dTilingKeyExtra, conv2d_api_tiling_skips_single_core_m_align_guards)
{
    InitMmodeShapeAlignState(*sut_);
    sut_->shapeInfo_.ho = 56;
    sut_->shapeInfo_.wo = 24; // totalM=1344, base 672 -> aligned 704
    sut_->numBlocksRes.mDim = 2;
    sut_->numBlocksRes.hoDim = 2;
    sut_->descInfo_.outFormat = ge::FORMAT_NHWC;
    sut_->Conv2dApiTilingSetShape();
    EXPECT_EQ(sut_->conv2dApiTiling_.shapeInfo.singleM, 672);

    InitMmodeShapeAlignState(*sut_);
    sut_->shapeInfo_.ho = 56;
    sut_->shapeInfo_.wo = 24;
    sut_->numBlocksRes.mDim = 2;
    sut_->numBlocksRes.hoDim = 2;
    sut_->flagInfo_.mBasicBlockFlag = true;
    sut_->Conv2dApiTilingSetShape();
    EXPECT_EQ(sut_->conv2dApiTiling_.shapeInfo.singleM, 672);

    InitMmodeShapeAlignState(*sut_);
    sut_->shapeInfo_.ho = 56;
    sut_->shapeInfo_.wo = 24;
    sut_->numBlocksRes.mDim = 2;
    sut_->numBlocksRes.hoDim = 2;
    sut_->featureFlagInfo_ = optiling::conv_ops_tiling::ConvAscendcFeatureFlag::IS_DMA_FLAG;
    sut_->Conv2dApiTilingSetShape();
    EXPECT_EQ(sut_->conv2dApiTiling_.shapeInfo.singleM, 672);

    InitMmodeShapeAlignState(*sut_);
    sut_->shapeInfo_.ho = 56;
    sut_->shapeInfo_.wo = 24;
    sut_->numBlocksRes.mDim = 2;
    sut_->numBlocksRes.hoDim = 2;
    sut_->opInfo_->npuArch = Ops::Base::DAV_3510;
    sut_->Conv2dApiTilingSetShape();
    EXPECT_EQ(sut_->conv2dApiTiling_.shapeInfo.singleM, 672);
}

TEST_F(Conv2dTilingKeyExtra, conv2d_api_tiling_single_core_m_uses_min_extend_conv_dtype)
{
    InitMmodeShapeAlignState(*sut_);
    sut_->shapeInfo_.ho = 56;
    sut_->shapeInfo_.wo = 24; // totalM=1344, fp16 aligned but int8 min dtype needs 128B total divisibility
    sut_->numBlocksRes.mDim = 2;
    sut_->numBlocksRes.hoDim = 2;
    sut_->flagInfo_.extendConvFlag = true;
    sut_->descInfo_.out1Dtype = ge::DT_INT8; // 1344 % 128 != 0 -> skip singleCoreM alignment
    sut_->Conv2dApiTilingSetShape();
    EXPECT_EQ(sut_->conv2dApiTiling_.shapeInfo.singleM, 672);
}

TEST_F(Conv2dTilingKeyExtra, conv2d_api_tiling_skips_single_core_m_align_when_total_not_128b)
{
    InitMmodeShapeAlignState(*sut_);
    sut_->shapeInfo_.ho = 22;
    sut_->shapeInfo_.wo = 22; // totalM=484, 484 % 64 != 0 -> skip singleCoreM alignment
    sut_->numBlocksRes.mDim = 2;
    sut_->numBlocksRes.hoDim = 2;
    sut_->Conv2dApiTilingSetShape();
    EXPECT_EQ(sut_->conv2dApiTiling_.shapeInfo.singleM, 248);
}

TEST_F(Conv2dTilingKeyExtra, clamp_msplit_ho_l1_success_when_limit_ge_ho_l0)
{
    sut_->flagInfo_.mSplitModeFlag = true;
    sut_->tilingData_.set_kAL1(16);
    sut_->tilingData_.set_kBL1(16);
    sut_->tilingData_.set_nBL1(32);
    sut_->tilingData_.set_nL0(16);
    sut_->tilingData_.set_hoL0(32);
    sut_->tilingData_.set_hoL1(100);
    sut_->shapeInfo_.wo = 65485; // mAL1Limit = 50 >= hoL0, clamp works normally
    sut_->ClampMSplitHoL1();
    EXPECT_EQ(sut_->tilingData_.get_hoL1(), 32U);
}

// ============================================================================
// ASWT / FullMN post-tiling branches that are not reachable on ascend960dt
// (DAV_5102 ASWT enable, FullMN buffer error path, non-9201 ASWT block dim).
// ============================================================================
namespace {
gert::KernelRunContextHolder BuildPostTilingContext(optiling::conv_ops_tiling::ConvTilingParseInfo& compileInfo,
                                                    fe::PlatFormInfos& platformInfo, const void* tilingData,
                                                    gert::ContinuousVector* ws)
{
    gert::StorageShape fmap = {{1, 16, 16, 16}, {1, 16, 16, 16}};
    gert::StorageShape weight = {{16, 16, 3, 3}, {16, 16, 3, 3}};
    gert::StorageShape bias = {{16}, {16}};
    gert::StorageShape output = {{1, 16, 16, 16}, {1, 16, 16, 16}};
    std::vector<void*> inputShapes = {&fmap, &weight, &bias, nullptr};
    std::vector<void*> outputShapes = {&output};
    return gert::TilingContextFaker()
        .SetOpType("Conv2DV2")
        .NodeIoNum(NUM_4, 1)
        .IrInstanceNum({1, 1, 1, 1})
        .InputShapes(inputShapes)
        .OutputShapes(outputShapes)
        .CompileInfo(&compileInfo)
        .PlatformInfo(reinterpret_cast<char*>(&platformInfo))
        .NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
        .NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
        .NodeInputTd(2, ge::DT_FLOAT16, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
        .NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW)
        .TilingData(tilingData)
        .Workspace(ws)
        .Build();
}

void InitPostTilingSut(optiling::conv_ops_tiling::Conv2dBaseTiling& sut,
                       optiling::conv_ops_tiling::ConvTilingParseInfo& opInfo, gert::TilingContext* ctx)
{
    sut.opInfo_ = &opInfo;
    sut.paramInfo_.nodeType = "Conv2DV2";
    sut.paramInfo_.paramsIdxVec = {{0, 1, 2, 3, 4}, {0, 1, 2, 3, 4}, {0, 1, 2, 3, 4}};
    sut.shapeInfo_.batch = 1;
    sut.shapeInfo_.ci = 16;
    sut.shapeInfo_.hi = 16;
    sut.shapeInfo_.wi = 16;
    sut.shapeInfo_.co = 16;
    sut.shapeInfo_.kh = 3;
    sut.shapeInfo_.kw = 3;
    sut.shapeInfo_.ho = 16;
    sut.shapeInfo_.wo = 16;
    sut.attrInfo_.groups = 1;
    sut.descInfo_.fMapDtype = ge::DT_FLOAT16;
    sut.descInfo_.weightDtype = ge::DT_FLOAT16;
    sut.descInfo_.outDtype = ge::DT_FLOAT16;
    sut.descInfo_.fMapFormat = ge::FORMAT_NCHW;
    sut.descInfo_.weightFormat = ge::FORMAT_NCHW;
    sut.descInfo_.outFormat = ge::FORMAT_NCHW;
    sut.convOpsConstParams_.m0 = CUBE_M0;
    sut.convOpsConstParams_.k0 = CUBE_K0_16;
    sut.convOpsConstParams_.n0 = CUBE_N0;
    sut.numBlocksRes = {1, 1, 1, 1, 1, 0};
    (void)ctx;
}

void SetMNFullLoadKeyParams(optiling::conv_ops_tiling::Conv2dBaseTiling& sut)
{
    sut.descInfo_.weightFormat = ge::FORMAT_NCHW;
    sut.tilingKeyPara_.fmpTiling = optiling::conv_ops_tiling::ONLY_M_FULLLOAD_AL1_AL0;
    sut.tilingKeyPara_.weightTiling = optiling::conv_ops_tiling::ONLY_N_FULLLOAD_BL1_BL0;
    sut.tilingKeyPara_.l1PingPong = optiling::conv_ops_tiling::L1_PB_ALL_OPEN;
    sut.tilingKeyPara_.l0PingPong = optiling::conv_ops_tiling::L0_PB_ALL_OPEN;
    sut.tilingKeyPara_.groupType = static_cast<uint64_t>(optiling::conv_ops_tiling::ConvGroupType::NORMAL_CONV);
    sut.tilingKeyPara_.weightUbTrans = optiling::conv_ops_tiling::WEIGHT_UB_TRANS_OPEN;
    sut.tilingKeyPara_.fmapCppyMode = optiling::conv_ops_tiling::FMAP_LOAD3D_MODE;
    sut.tilingKeyPara_.innerBatch = optiling::conv_ops_tiling::CONV_INNER_BATCH_SINGLE;
    sut.flagInfo_.mSplitModeFlag = true;
    sut.flagInfo_.enableC04Flag = false;
    sut.flagInfo_.disContinuousFlag = false;
    sut.flagInfo_.isASWT = false;
    sut.tilingData_.set_iterateMNOrder(static_cast<uint64_t>(optiling::conv_ops_tiling::IterateMNOrder::ITER_M_FST));
    // 5HD 路径参数：验证 FillMNFullLoadKPartialTiling 对 bUbNStep/bUbKStep 的透传
    sut.tilingData_.set_bUbNStep(5);
    sut.tilingData_.set_bUbKStep(64);
}
} // namespace

TEST_F(Conv2dTilingKeyExtra, post_tiling_fullmn_small_buffer)
{
    optiling::conv_ops_tiling::ConvTilingParseInfo opInfo;
    fe::PlatFormInfos platformInfo;
    auto tilingData = gert::TilingData::CreateCap(1);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(MEM_SIZE_4K);
    auto ws = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    auto holder = BuildPostTilingContext(opInfo, platformInfo, tilingData.get(), ws);
    auto ctx = holder.GetContext<gert::TilingContext>();
    optiling::conv_ops_tiling::Conv2dBaseTiling sut(ctx);
    InitPostTilingSut(sut, opInfo, ctx);
    sut.opInfo_->npuArch = Ops::Base::DAV_9201;
    SetMNFullLoadKeyParams(sut);
    EXPECT_TRUE(sut.IsMNFullLoadKPartia());
    EXPECT_EQ(sut.PostTiling(), ge::GRAPH_FAILED);
}

TEST_F(Conv2dTilingKeyExtra, post_tiling_fullmn_success)
{
    optiling::conv_ops_tiling::ConvTilingParseInfo opInfo;
    fe::PlatFormInfos platformInfo;
    auto tilingData = gert::TilingData::CreateCap(MEM_SIZE_4K);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(MEM_SIZE_4K);
    auto ws = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    auto holder = BuildPostTilingContext(opInfo, platformInfo, tilingData.get(), ws);
    auto ctx = holder.GetContext<gert::TilingContext>();
    optiling::conv_ops_tiling::Conv2dBaseTiling sut(ctx);
    InitPostTilingSut(sut, opInfo, ctx);
    sut.opInfo_->npuArch = Ops::Base::DAV_9201;
    SetMNFullLoadKeyParams(sut);
    EXPECT_EQ(sut.PostTiling(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ctx->GetRawTilingData()->GetDataSize(), sizeof(Ops::NN::Conv2dV2::Conv2DMNFullLoadKPartialTiling));
    // 5HD 路径参数透传：bUbNStep/bUbKStep 应从 tilingData_ 进入 Conv2DMNFullLoadKPartialTiling
    const auto* mnTilingData = reinterpret_cast<const Ops::NN::Conv2dV2::Conv2DMNFullLoadKPartialTiling*>(
        ctx->GetRawTilingData()->GetData());
    EXPECT_EQ(mnTilingData->bUbNStep, 5U);
    EXPECT_EQ(mnTilingData->bUbKStep, 64U);
}

TEST_F(Conv2dTilingKeyExtra, post_tiling_fullmn_disabled_for_hif8)
{
    optiling::conv_ops_tiling::ConvTilingParseInfo opInfo;
    fe::PlatFormInfos platformInfo;
    auto tilingData = gert::TilingData::CreateCap(MEM_SIZE_4K);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(MEM_SIZE_4K);
    auto ws = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    auto holder = BuildPostTilingContext(opInfo, platformInfo, tilingData.get(), ws);
    auto ctx = holder.GetContext<gert::TilingContext>();
    optiling::conv_ops_tiling::Conv2dBaseTiling sut(ctx);
    InitPostTilingSut(sut, opInfo, ctx);
    sut.opInfo_->npuArch = Ops::Base::DAV_9201;
    sut.descInfo_.fMapDtype = ge::DataType::DT_HIFLOAT8;
    SetMNFullLoadKeyParams(sut);
    EXPECT_FALSE(sut.IsMNFullLoadKPartia());
    EXPECT_EQ(sut.PostTiling(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ctx->GetRawTilingData()->GetDataSize(), sut.tilingData_.GetDataSize());
}

TEST_F(Conv2dTilingKeyExtra, post_tiling_aswt_5102_block_dim)
{
    optiling::conv_ops_tiling::ConvTilingParseInfo opInfo;
    fe::PlatFormInfos platformInfo;
    auto tilingData = gert::TilingData::CreateCap(MEM_SIZE_4K);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(MEM_SIZE_4K);
    auto ws = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    auto holder = BuildPostTilingContext(opInfo, platformInfo, tilingData.get(), ws);
    auto ctx = holder.GetContext<gert::TilingContext>();
    optiling::conv_ops_tiling::Conv2dBaseTiling sut(ctx);
    InitPostTilingSut(sut, opInfo, ctx);
    sut.opInfo_->npuArch = Ops::Base::DAV_5102;
    sut.opInfo_->aicoreNum = 4;
    sut.flagInfo_.isASWT = true;
    sut.tilingData_.set_innerBatch(1);
    sut.tilingData_.set_hoL1(16);
    sut.tilingData_.set_nBL1(16);
    EXPECT_EQ(sut.PostTiling(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(ctx->GetBlockDim(), 4U);
}

TEST_F(Conv2dTilingKeyExtra, calc_aswt_strategy_5102_enable)
{
    optiling::conv_ops_tiling::ConvTilingParseInfo opInfo;
    fe::PlatFormInfos platformInfo;
    auto tilingData = gert::TilingData::CreateCap(MEM_SIZE_4K);
    auto wsHolder = gert::ContinuousVector::Create<size_t>(MEM_SIZE_4K);
    auto ws = reinterpret_cast<gert::ContinuousVector*>(wsHolder.get());
    auto holder = BuildPostTilingContext(opInfo, platformInfo, tilingData.get(), ws);
    auto ctx = holder.GetContext<gert::TilingContext>();
    optiling::conv_ops_tiling::Conv2dBaseTiling sut(ctx);
    InitPostTilingSut(sut, opInfo, ctx);
    sut.opInfo_->npuArch = Ops::Base::DAV_5102;
    sut.opInfo_->aicoreNum = 32;
    sut.flagInfo_.mSplitModeFlag = true;
    sut.flagInfo_.convGroupType = optiling::conv_ops_tiling::ConvGroupType::NORMAL_CONV;
    sut.attrInfo_.groups = 1;
    sut.descInfo_.weightFormat = ge::FORMAT_FRACTAL_Z;
    sut.descInfo_.fMapFormat = ge::FORMAT_NCHW;
    sut.descInfo_.outFormat = ge::FORMAT_NCHW;
    sut.tilingData_.set_kAL1(288);
    sut.tilingData_.set_kBL1(288);
    sut.tilingData_.set_nBL1(16);
    sut.tilingData_.set_nL0(16);
    sut.tilingData_.set_hoL1(16);
    sut.tilingData_.set_hoL0(8);
    sut.tilingData_.set_singleCoreHo(16);
    sut.tilingData_.set_innerBatch(1);
    sut.tilingData_.set_pBufferFlag(0);
    sut.numBlocksRes = {1, 1, 1, 1, 1, 0};
    sut.CalcASWTStrategy();
    EXPECT_TRUE(sut.flagInfo_.isASWT);
    EXPECT_GT(sut.tilingData_.get_mWindows(), 0U);
}
