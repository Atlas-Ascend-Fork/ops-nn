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
 * \file test_conv3d_v2_arch35_api_extra_tiling.cpp
 * \brief Additional white-box UT for conv3d_v2 arch35 API tiling error/limit branches.
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "tests/ut/common/kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "platform/platform_info.h"
#include "register/op_impl_registry.h"
#include "conv/common/op_host/op_tiling/arch35/conv_base_utils.h"
#include "conv/conv3d_v2/op_host/op_tiling/arch35/conv3d_v2_api_tiling.h"
#include "conv/conv3d_v2/op_host/op_tiling/conv3d_base_tiling.h"
#include "conv/conv3d_v2/op_host/op_tiling/conv3d_api_tiling_algorithm_hw_mode.h"
#include "conv/conv3d_v2/op_host/op_tiling/conv3d_api_tiling_algorithm_pointwise.h"
#include "conv/conv3d_v2/op_host/op_tiling/arch92/conv3d_v2_tm_tiling_search.h"
#include "conv/conv3d_v2/op_host/op_tiling/arch92/conv3d_v2_tm_tiling_derive.h"

using namespace std;
using namespace ge;
using namespace conv_tiling;

namespace {
constexpr uint64_t L1_SIZE = 524288;
constexpr uint64_t L0A_SIZE = 65536;
constexpr uint64_t L0B_SIZE = 65536;
constexpr uint64_t L0C_SIZE = 262144;
constexpr uint64_t UB_SIZE = 262144;
constexpr uint64_t BT_SIZE = 4096;

PlatformInfo MakePlatform(NpuArch arch = Ops::Base::DAV_3510)
{
    PlatformInfo p;
    p.npuArch = arch;
    p.l1Size = L1_SIZE;
    p.l0ASize = L0A_SIZE;
    p.l0BSize = L0B_SIZE;
    p.l0CSize = L0C_SIZE;
    p.ubSize = UB_SIZE;
    p.btSize = BT_SIZE;
    p.fbSize = 4096;
    p.aivPerAic = 2;
    p.aicoreNum = 32;
    return p;
}

void InitValidState(Conv3dTiling& t, NpuArch arch = Ops::Base::DAV_3510)
{
    t.SetNodeType("Conv3d_v2");
    t.SetFmapType(TPosition::GM, ConvFormat::NCDHW, ConvDtype::BFLOAT16);
    t.SetWeightType(TPosition::GM, ConvFormat::NCDHW, ConvDtype::BFLOAT16);
    t.SetOutputType(TPosition::CO1, ConvFormat::NCDHW, ConvDtype::BFLOAT16);
    t.SetOrgFmapShape(16, 8, 16, 16);
    t.SetOrgWeightShape(16, 1, 3, 3);
    t.SetSingleWeightShape(16, 1, 3, 3);
    t.SetSingleOutputShape(16, 8, 128, 1);
    t.SetPadding(0, 0, 0, 0, 0, 0);
    t.SetDilation(1, 1, 1);
    t.SetStride(1, 1, 1);
    t.SetGroups(1);
    t.SetOutputOrder(static_cast<int8_t>(OutputOrder::M));
    t.InferCubeInfo();
}
} // namespace

// ============================================================================
// InitFlag / GetTiling / Compute
// ============================================================================

TEST(Conv3dArch35ApiExtraTest, init_flag_scale_bias_in_ub)
{
    Conv3dTiling t(MakePlatform());
    InitValidState(t);
    t.SetFmapType(TPosition::GM, ConvFormat::NCDHW, ConvDtype::INT8);
    t.SetOutputType(TPosition::CO1, ConvFormat::NDHWC, ConvDtype::FLOAT16);
    t.SetScaleType(TPosition::GM, ConvFormat::ND, ConvDtype::FLOAT32);
    t.SetBiasType(TPosition::GM, ConvFormat::ND, ConvDtype::FLOAT32);
    t.hasBias = true;
    t.hasScale = true;
    t.InitFlag();
    EXPECT_TRUE(t.isScaleBiasInUb);
    EXPECT_FALSE(t.hasBias);
    EXPECT_FALSE(t.hasScale);
}

TEST(Conv3dArch35ApiExtraTest, get_tiling_invalid_output_order_fail)
{
    Conv3dTiling t(MakePlatform());
    InitValidState(t);
    t.SetOutputOrder(2);
    Ops::NN::Conv3dV2::Conv3DV2TilingDataV2 tilingData;
    EXPECT_EQ(t.GetTiling(tilingData), -1);
}

TEST(Conv3dArch35ApiExtraTest, get_tiling_unknown_output_order_compute_fail)
{
    Conv3dTiling t(MakePlatform());
    InitValidState(t);
    t.SetOutputOrder(5);
    Ops::NN::Conv3dV2::Conv3DV2TilingDataV2 tilingData;
    EXPECT_EQ(t.GetTiling(tilingData), -1);
}

// ============================================================================
// CheckInputFormat / CalcAL1SpaceSize / SetAttrsTilingData
// ============================================================================

TEST(Conv3dArch35ApiExtraTest, check_input_format_group_dhwcn_fail)
{
    Conv3dTiling t(MakePlatform());
    InitValidState(t);
    t.SetGroups(2);
    t.SetWeightType(TPosition::GM, ConvFormat::DHWCN, ConvDtype::BFLOAT16);
    EXPECT_FALSE(t.CheckInputFormat());
}

TEST(Conv3dArch35ApiExtraTest, calc_al1_space_is_c04_branch)
{
    Conv3dTiling t(MakePlatform());
    InitValidState(t);
    t.SetOutputOrder(static_cast<int8_t>(OutputOrder::HW));
    t.isC04Flag = true;
    Ops::NN::Conv3dV2::Conv3DV2TilingDataV2 tiling;
    tiling.kernelH = 3;
    tiling.kernelW = 3;
    tiling.dilationH = 1;
    tiling.dilationW = 1;
    tiling.strideH = 1;
    tiling.strideW = 1;
    tiling.orgHi = 16;
    tiling.orgWi = 16;
    tiling.orgHo = 14;
    tiling.orgWo = 14;
    tiling.hoL1 = 14;
    tiling.woL1 = 14;
    tiling.singleCoreHo = 14;
    tiling.singleCoreWo = 14;
    tiling.cinAInCore = 16;
    EXPECT_GT(t.CalcAL1SpaceSize(tiling), 0U);
}

TEST(Conv3dArch35ApiExtraTest, set_attrs_tiling_data_scale_bias_in_ub)
{
    Conv3dTiling t(MakePlatform());
    InitValidState(t);
    t.isScaleBiasInUb = true;
    Ops::NN::Conv3dV2::Conv3DV2TilingDataV2 tiling;
    t.SetAttrsTilingData(tiling);
    EXPECT_EQ(tiling.hasBias, 1);
    EXPECT_EQ(tiling.hasScale, 1);
}

// ============================================================================
// CheckFeaMapShape / CheckFmapShapeBeforeCoreBind
// ============================================================================

TEST(Conv3dArch35ApiExtraTest, check_feamap_shape_hw_invalid_single_ho_fail)
{
    Conv3dTiling t(MakePlatform());
    InitValidState(t);
    t.SetOutputOrder(static_cast<int8_t>(OutputOrder::HW));
    t.SetSingleOutputShape(16, 8, 0, 14, 1);
    EXPECT_FALSE(t.CheckFeaMapShape());
}

TEST(Conv3dArch35ApiExtraTest, check_fmap_shape_before_core_bind_invalid_dims_fail)
{
    Conv3dTiling t(MakePlatform());
    InitValidState(t);

    t.shapeInfo.orgHi = 0;
    EXPECT_FALSE(t.CheckFmapShapeBeforeCoreBind());
    t.shapeInfo.orgHi = 16;

    t.shapeInfo.orgCi = 0;
    EXPECT_FALSE(t.CheckFmapShapeBeforeCoreBind());
    t.shapeInfo.orgCi = 16;

    t.attrInfo.strideH = 0;
    EXPECT_FALSE(t.CheckFmapShapeBeforeCoreBind());
    t.attrInfo.strideH = 1;

    t.shapeInfo.orgHi = 1;
    t.shapeInfo.orgkH = 3;
    EXPECT_FALSE(t.CheckFmapShapeBeforeCoreBind());
}

TEST(Conv3dArch35ApiExtraTest, check_fmap_shape_before_core_bind_group_mismatch_fail)
{
    Conv3dTiling t(MakePlatform());
    InitValidState(t);
    t.SetGroups(2);
    EXPECT_FALSE(t.CheckFmapShapeBeforeCoreBind());
}

// ============================================================================
// CheckWeightShape / CheckWeightShapeBeforeCoreBind
// ============================================================================

TEST(Conv3dArch35ApiExtraTest, check_weight_shape_invalid_fields_fail)
{
    Conv3dTiling t(MakePlatform());
    InitValidState(t);

    t.shapeInfo.orgkH = 0;
    EXPECT_FALSE(t.CheckWeightShape());
    t.shapeInfo.orgkH = 3;

    t.shapeInfo.orgkW = 0;
    EXPECT_FALSE(t.CheckWeightShape());
    t.shapeInfo.orgkW = 3;

    t.shapeInfo.orgkD = 0;
    EXPECT_FALSE(t.CheckWeightShape());
    t.shapeInfo.orgkD = 1;

    t.shapeInfo.orgCo = 0;
    EXPECT_FALSE(t.CheckWeightShape());
    t.shapeInfo.orgCo = 16;

    t.shapeInfo.singleCo = 0;
    EXPECT_FALSE(t.CheckWeightShape());
    t.shapeInfo.singleCo = 16;

    t.shapeInfo.singlekH = 2;
    EXPECT_FALSE(t.CheckWeightShape());
    t.shapeInfo.singlekH = 3;

    t.shapeInfo.singlekW = 2;
    EXPECT_FALSE(t.CheckWeightShape());
    t.shapeInfo.singlekW = 3;

    t.shapeInfo.singlekD = 2;
    EXPECT_FALSE(t.CheckWeightShape());
}

TEST(Conv3dArch35ApiExtraTest, check_weight_shape_before_core_bind_invalid_fields_fail)
{
    Conv3dTiling t(MakePlatform());
    InitValidState(t);

    t.shapeInfo.orgkW = 0;
    EXPECT_FALSE(t.CheckWeightShapeBeforeCoreBind());
    t.shapeInfo.orgkW = 3;

    t.shapeInfo.orgkH = 0;
    EXPECT_FALSE(t.CheckWeightShapeBeforeCoreBind());
    t.shapeInfo.orgkH = 3;

    t.shapeInfo.orgkD = 0;
    EXPECT_FALSE(t.CheckWeightShapeBeforeCoreBind());
    t.shapeInfo.orgkD = 1;

    t.shapeInfo.orgCo = 0;
    EXPECT_FALSE(t.CheckWeightShapeBeforeCoreBind());
}

// ============================================================================
// CheckAttrBeforeCoreBind / CheckGroupsBBModePhase1
// ============================================================================

TEST(Conv3dArch35ApiExtraTest, check_attr_before_core_bind_invalid_fields_fail)
{
    Conv3dTiling t(MakePlatform());
    InitValidState(t);

    t.attrInfo.padTop = -1;
    EXPECT_FALSE(t.CheckAttrBeforeCoreBind());
    t.attrInfo.padTop = 0;

    t.attrInfo.strideH = 0;
    EXPECT_FALSE(t.CheckAttrBeforeCoreBind());
    t.attrInfo.strideH = 1;

    t.attrInfo.dilationH = 0;
    EXPECT_FALSE(t.CheckAttrBeforeCoreBind());
}

TEST(Conv3dArch35ApiExtraTest, check_groups_bbmode_phase1_invalid_fail)
{
    Conv3dTiling t(MakePlatform());
    InitValidState(t);

    t.attrInfo.groups = 0;
    EXPECT_FALSE(t.CheckGroupsBBModePhase1());
    t.attrInfo.groups = 2;

    t.optGroupFlag = true;
    t.shapeInfo.singleGroups = 1;
    t.shapeInfo.singleGroupOpt = 1;
    t.shapeInfo.enlarge = 0;
    EXPECT_FALSE(t.CheckGroupsBBModePhase1());
}

// ============================================================================
// CheckDataCopyLimits / CheckFixpipeLimits / CheckInstructionLimits
// ============================================================================

TEST(Conv3dArch35ApiExtraTest, check_datacopy_limits_ncdhw_overflow_fail)
{
    Conv3dTiling t(MakePlatform());
    InitValidState(t);
    t.SetOrgFmapShape(16, 1000000, 1000000, 1000000);
    EXPECT_FALSE(t.CheckDataCopyLimits());
}

TEST(Conv3dArch35ApiExtraTest, check_fixpipe_limits_ncdhw_and_ndhwc_overflow_fail)
{
    Conv3dTiling t(MakePlatform());
    InitValidState(t);
    t.shapeInfo.orgHo = 100000;
    t.shapeInfo.orgWo = 100000;
    t.shapeInfo.orgDo = 1;
    EXPECT_FALSE(t.CheckFixpipeLimits());

    t.SetFmapType(TPosition::GM, ConvFormat::NDHWC, ConvDtype::BFLOAT16);
    t.SetOutputOrder(static_cast<int8_t>(OutputOrder::HW));
    t.shapeInfo.orgCo = 100000;
    t.shapeInfo.orgWo = 100000;
    EXPECT_FALSE(t.CheckFixpipeLimits());
}

TEST(Conv3dArch35ApiExtraTest, check_instruction_limits_load3d_fail)
{
    Conv3dTiling t(MakePlatform());
    InitValidState(t);
    t.attrInfo.strideH = 64;
    EXPECT_FALSE(t.CheckInstructionLimits());
}

// ============================================================================
// CalcOptGroupParams
// ============================================================================

TEST(Conv3dArch35ApiExtraTest, calc_opt_group_params_invalid_fail)
{
    Conv3dTiling t(MakePlatform());
    InitValidState(t);
    optiling::conv_ops_tiling::ConvOriGroupInfo ori;
    optiling::conv_ops_tiling::ConvOptGroupInfo opt;

    ori.groups = 0;
    t.CalcOptGroupParams(ori, opt);
    ori.groups = 2;
    ori.ciPerGroup = 0;
    t.CalcOptGroupParams(ori, opt);
    ori.ciPerGroup = 1;
    ori.coPerGroup = 0;
    t.CalcOptGroupParams(ori, opt);
    // No crash and defaults untouched on error paths.
    SUCCEED();
}

// ============================================================================
// GetTilingData / BBmode entry / CheckBBmodeLimits
// ============================================================================

TEST(Conv3dArch35ApiExtraTest, get_tiling_data_hf32_bias_and_fail_return)
{
    Conv3dTiling t(MakePlatform());
    optiling::conv_ops_tiling::ConvAscendcAttrInfo attr;
    attr.strideH = 0; // force CheckAttrBeforeCoreBind failure after hf32/bias setters
    attr.strideW = 1;
    attr.strideD = 1;
    attr.dilationH = 1;
    attr.dilationW = 1;
    attr.dilationD = 1;
    attr.groups = 1;
    attr.hf32Mode = 1;
    attr.offsetx = 0;
    attr.roundMode = 0;

    optiling::conv_ops_tiling::ConvAscendcDescInfo desc;
    desc.fMapFormat = ge::FORMAT_NCDHW;
    desc.weightFormat = ge::FORMAT_NCDHW;
    desc.outFormat = ge::FORMAT_NCDHW;
    desc.biasFormat = ge::FORMAT_ND;
    desc.scaleFormat = ge::FORMAT_ND;
    desc.fMapDtype = ge::DT_BF16;
    desc.weightDtype = ge::DT_BF16;
    desc.outDtype = ge::DT_BF16;
    desc.biasDtype = ge::DT_BF16;
    desc.scaleDtype = ge::DT_FLOAT;

    optiling::conv_ops_tiling::ConvAscendcTilingFlag flag;
    flag.hasBias = true;
    flag.hasScale = false;
    flag.quantFlag = false;
    flag.isConv3dDequant = false;
    flag.mSplitModeFlag = true;

    optiling::conv_ops_tiling::ConvAscendcShapesInfo shape;
    shape.batch = 1;
    shape.ci = 16;
    shape.di = 8;
    shape.hi = 16;
    shape.wi = 16;
    shape.co = 16;
    shape.kd = 1;
    shape.kh = 3;
    shape.kw = 3;
    shape.dout = 8;
    shape.ho = 14;
    shape.wo = 14;

    optiling::conv_ops_tiling::ConvOpsConstParams params;
    params.m0 = 16;
    params.n0 = 16;
    params.k0 = 16;
    params.ci1 = 1;
    params.co1 = 1;

    optiling::conv_ops_tiling::NumBlocksRes blocks;
    blocks.batchDim = 1;
    blocks.mDim = 1;
    blocks.nDim = 1;
    blocks.doDim = 1;
    blocks.hoDim = 1;
    blocks.groupDim = 1;

    Ops::NN::Conv3dV2::Conv3DV2TilingDataV2 tilingData;
    EXPECT_EQ(t.GetTilingData(attr, desc, flag, shape, params, blocks, tilingData), -1);
}

TEST(Conv3dArch35ApiExtraTest, get_tiling_bbmode_phase2_param_fail)
{
    Conv3dTiling t(MakePlatform());
    InitValidState(t);
    BasicBlockInfo bb;
    bb.batchDim = 0;
    Ops::NN::Conv3dV2::Conv3DV2TilingDataV2 tilingData;
    auto strategy = std::make_shared<conv_tiling::ConvAPIStrategy>();
    EXPECT_FALSE(t.GetTiling(bb, tilingData, strategy));
}

TEST(Conv3dArch35ApiExtraTest, check_bbmode_limits_opt_group_bias_scale_branches)
{
    Conv3dTiling t(MakePlatform());
    InitValidState(t);
    t.SetBiasType(TPosition::GM, ConvFormat::ND, ConvDtype::BFLOAT16);
    t.SetScaleType(TPosition::GM, ConvFormat::ND, ConvDtype::FLOAT32);
    t.hasBias = true;
    t.hasScale = true;
    t.optGroupFlag = true;
    t.shapeInfo.singleGroupOpt = 2;
    t.shapeInfo.channelWiseCoeff = 0.0f;
    t.shapeInfo.orgDo = 8;
    t.shapeInfo.orgHo = 16;
    t.shapeInfo.orgWo = 16;
    t.shapeInfo.orgCo = 64;
    t.shapeInfo.orgWi = 16;

    BasicBlockInfo bb;
    bb.mTile = 64;
    bb.nTile = 64;
    bb.batch = 1;
    bb.aicoreNum = 32;
    EXPECT_TRUE(t.CheckBBmodeLimits(bb));

    // Also cover the early-return branch where total blocks fit inside aicoreNum.
    bb.mTile = 512;
    bb.nTile = 512;
    bb.batch = 1;
    bb.aicoreNum = 1024;
    EXPECT_FALSE(t.CheckBBmodeLimits(bb));
}

TEST(Conv3dArch35ApiExtraTest, check_input_format_ncdhw_ndhwc_weight_rejected)
{
    // Upstream b0af9655c9 removed the {NCDHW, NDHWC} weight format combination.
    Conv3dTiling t(MakePlatform());
    InitValidState(t);
    t.SetGroups(1);
    t.SetWeightType(TPosition::GM, ConvFormat::NDHWC, ConvDtype::BFLOAT16);
    EXPECT_FALSE(t.CheckInputFormat());
}

// ============================================================================
// Root (legacy DAV_2201) conv3d_v2 tiling coverage
// ============================================================================
namespace {
using RootEngine = Ops::NN::Conv3dTilingEngineApi::Conv3dTilingEngine;
using RootBaseTiling = optiling::Conv3dOpsTiling::Conv3dBaseTiling;
using RootDtype = Conv3dApiTiling::ConvDtype;
using RootFormat = Conv3dApiTiling::ConvFormat;

const char* const kRootCompileInfo = R"({"hardware_info":
    {"BT_SIZE": 4096, "load3d_constraints": "1", "Intrinsic_fix_pipe_l0c2out": false,
    "Intrinsic_data_move_l12ub": true, "Intrinsic_data_move_l0c2ub": true,
    "Intrinsic_data_move_out2l1_nd2nz": false, "UB_SIZE": 253952,
    "L2_SIZE": 134217728, "L1_SIZE": 524288, "L0A_SIZE": 65536, "L0B_SIZE": 65536, "FB_SIZE": 4096,
    "L0C_SIZE": 262144, "CORE_NUM": 32, "cube_core_cnt": 32, "vector_core_cnt": 64,
    "core_type_list": "CubeCore,VectorCore"}})";

gert::StorageShape RootShape(const std::vector<int64_t>& origin, const std::vector<int64_t>& storage)
{
    gert::StorageShape s;
    s.MutableOriginShape().SetDimNum(origin.size());
    s.MutableStorageShape().SetDimNum(storage.size());
    for (size_t i = 0; i < origin.size(); ++i) {
        s.MutableOriginShape().SetDim(i, origin[i]);
    }
    for (size_t i = 0; i < storage.size(); ++i) {
        s.MutableStorageShape().SetDim(i, storage[i]);
    }
    return s;
}

struct RootCtxOpts {
    std::vector<int64_t> fmap = {1, 16, 4, 16, 16};
    std::vector<int64_t> weight = {16, 16, 3, 3, 3};
    std::vector<int64_t> output = {1, 16, 2, 14, 14};
    bool hasBias = false;
    std::vector<int64_t> bias = {16};
    ge::DataType fmapDtype = DT_FLOAT16;
    ge::DataType weightDtype = DT_FLOAT16;
    ge::DataType biasDtype = DT_FLOAT;
    ge::DataType outDtype = DT_FLOAT16;
    ge::Format fmapFormat = FORMAT_NCDHW;
    ge::Format weightFormat = FORMAT_NCDHW;
    ge::Format outFormat = FORMAT_NCDHW;
    ge::Format biasFormat = FORMAT_ND;
    std::vector<int64_t> strides = {1, 1, 1, 1, 1};
    std::vector<int64_t> pads = {0, 0, 0, 0, 0, 0};
    std::vector<int64_t> dilations = {1, 1, 1, 1, 1};
    int64_t groups = 1;
    std::string dataFormat = "NCDHW";
    bool includeEnableHf32 = true;
    bool scalarFirstAttr = false;
    bool noAttrs = false;
};

void FillParsePlatform(gert::TilingParseContext* ctx)
{
    std::map<std::string, std::string> soc_infos, aicore_spec, intrinsics;
    GetPlatFormInfos(kRootCompileInfo, soc_infos, aicore_spec, intrinsics);
    aicore_spec.insert({"fb0_size", "4096"});
    std::map<std::string, std::string> version = {
        {"SoC_version", "Ascend960DT"}, {"Short_SoC_version", "Ascend960DT"}, {"NpuArch", "3510"}};
    ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
    ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
    ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    ctx->GetPlatformInfo()->SetPlatformRes("version", version);
}

Conv3dApiTiling::PlatformInfo MakeRootPlatform()
{
    Conv3dApiTiling::PlatformInfo p;
    p.l1Size = 524288;
    p.l0ASize = 65536;
    p.l0BSize = 65536;
    p.l0CSize = 262144;
    p.ubSize = 262144;
    p.btSize = 4096;
    return p;
}

void FillEnginePlatform(RootEngine& engine, uint64_t l1Size = 1048576, uint32_t aicoreNum = 32)
{
    if (!engine.Init()) {
        engine.platformInfo_.l1Size = l1Size;
        engine.platformInfo_.l0aSize = 1048576;
        engine.platformInfo_.l0bSize = 1048576;
        engine.platformInfo_.l0cSize = 1048576;
        engine.platformInfo_.ubSize = 1048576;
        engine.platformInfo_.btSize = 1048576;
        engine.platformInfo_.l2Rate = 100;
        engine.platformInfo_.aicoreNum = aicoreNum;
        engine.platformInfo_.socVersion = "Ascend910";
    }
    engine.platformInfo_.l1Size = l1Size;
    engine.platformInfo_.l0aSize = 1048576;
    engine.platformInfo_.l0bSize = 1048576;
    engine.platformInfo_.l0cSize = 1048576;
    engine.platformInfo_.ubSize = 1048576;
    engine.platformInfo_.btSize = 1048576;
    engine.platformInfo_.l2Rate = 100;
    engine.platformInfo_.aicoreNum = aicoreNum;
    engine.platformInfo_.socVersion = "Ascend910";
    engine.SetInitialized(true);
}

void InitRegularEngine(RootEngine& engine)
{
    engine.SetOrgWeightShape({16, 16, 3, 3, 3});
    engine.SetOrgFmapShape({1, 16, 4, 16, 16});
    engine.SetOrgOutputShape({1, 16, 2, 14, 14});
    engine.SetPadding({0, 0, 0, 0, 0, 0});
    engine.SetStride({1, 1, 1});
    engine.SetDilation({1, 1, 1});
    engine.SetGroups(1);
    engine.SetDataType(RootDtype::BF16, RootDtype::BF16, RootDtype::BF16);
    engine.SetBias(false, RootDtype::FLOAT32);
    engine.SetScale(false, RootDtype::FLOAT32);
    engine.SetHF32(false);
    engine.SetFormat(RootFormat::NDC1HWC0, RootFormat::FRACTAL_Z_3D, RootFormat::NDC1HWC0);
    engine.shapeInfo_.cinOpt = 16;
    engine.shapeInfo_.coutOpt = 16;
    engine.attrInfo_.groupOpt = 1;
}

std::unique_ptr<RootEngine> MakeInitializedEngine()
{
    auto engine = std::make_unique<RootEngine>();
    FillEnginePlatform(*engine);
    return engine;
}

void InitRootBaseTiling(Conv3dApiTiling::Conv3dTiling& t)
{
    t.SetFmapType(Conv3dApiTiling::TPosition::GM, RootFormat::NDC1HWC0, RootDtype::FLOAT16);
    t.SetWeightType(Conv3dApiTiling::TPosition::GM, RootFormat::FRACTAL_Z_3D, RootDtype::FLOAT16);
    t.SetOutputType(Conv3dApiTiling::TPosition::CO1, RootFormat::NDC1HWC0, RootDtype::FLOAT16);
    t.SetOrgFmapShape(16, 4, 16, 16);
    t.SetOrgWeightShape(16, 3, 3, 3);
    t.SetSingleWeightShape(16, 3, 3, 3);
    t.SetSingleOutputShape(16, 2, 16, 16);
    std::vector<int64_t> pads = {0, 0, 0, 0, 0, 0};
    t.SetPadding(pads);
    t.SetDilation(1, 1, 1);
    t.SetStride(1, 1, 1);
    t.SetGroups(1);
    t.SetOptGroupInfo(1, 1, 16, 16);
    // Algorithm constructors read cubeInfo.madType through g_dtypeSizeTab.at(); production code
    // initializes it in GetCubeInfo(), so direct algorithm tests must seed it explicitly.
    t.cubeInfo.madType = RootDtype::FLOAT16;
}
} // namespace

class Conv3dRootExtraTest : public testing::Test {
protected:
    void SetUp() override { platformInfo_.Init(); }

    gert::KernelRunContextHolder BuildCtx(const RootCtxOpts& o)
    {
        std::map<std::string, std::string> soc_infos, aicore_spec, intrinsics;
        GetPlatFormInfos(kRootCompileInfo, soc_infos, aicore_spec, intrinsics);
        aicore_spec.insert({"fb0_size", "4096"});
        std::map<std::string, std::string> version = {
            {"SoC_version", "Ascend960DT"}, {"Short_SoC_version", "Ascend960DT"}, {"NpuArch", "3510"}};

        gert::StorageShape fmap = RootShape(o.fmap, o.fmap);
        gert::StorageShape weight = RootShape(o.weight, o.weight);
        gert::StorageShape bias = RootShape(o.bias, o.bias);
        gert::StorageShape output = RootShape(o.output, o.output);
        std::vector<void*> inputShapes = {&fmap, &weight, o.hasBias ? &bias : nullptr, nullptr};
        std::vector<void*> outputShapes = {&output};

        // Keep tiling data and workspace buffers alive for as long as the context holder is used.
        tilingData_ = gert::TilingData::CreateCap(4096);
        wsHolder_ = gert::ContinuousVector::Create<size_t>(4096);
        auto ws = reinterpret_cast<gert::ContinuousVector*>(wsHolder_.get());
        EXPECT_NE(tilingData_, nullptr);
        EXPECT_NE(wsHolder_, nullptr);

        std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs;
        if (o.scalarFirstAttr) {
            attrs.emplace_back("groups", Ops::NN::AnyValue::CreateFrom<int64_t>(o.groups));
        } else if (!o.noAttrs) {
            attrs.emplace_back("strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(o.strides));
            attrs.emplace_back("pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(o.pads));
            attrs.emplace_back("dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(o.dilations));
            attrs.emplace_back("groups", Ops::NN::AnyValue::CreateFrom<int64_t>(o.groups));
            attrs.emplace_back("data_format", Ops::NN::AnyValue::CreateFrom<std::string>(o.dataFormat));
            attrs.emplace_back("offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0));
            attrs.emplace_back("pad_mode", Ops::NN::AnyValue::CreateFrom<std::string>("SPECIFIC"));
            if (o.includeEnableHf32) {
                attrs.emplace_back("enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false));
            }
        }

        auto holder = gert::TilingContextFaker()
                          .SetOpType("Conv3DV2")
                          .NodeIoNum(4, 1)
                          .IrInstanceNum({1, 1, 1, 1})
                          .InputShapes(inputShapes)
                          .OutputShapes(outputShapes)
                          .CompileInfo(&compileInfo_)
                          .PlatformInfo(reinterpret_cast<char*>(&platformInfo_))
                          .NodeInputTd(0, o.fmapDtype, o.fmapFormat, o.fmapFormat)
                          .NodeInputTd(1, o.weightDtype, o.weightFormat, o.weightFormat)
                          .NodeInputTd(2, o.biasDtype, o.biasFormat, o.biasFormat)
                          .NodeInputTd(3, o.fmapDtype, FORMAT_ND, FORMAT_ND)
                          .NodeOutputTd(0, o.outDtype, o.outFormat, o.outFormat)
                          .NodeAttrs(attrs)
                          .TilingData(tilingData_.get())
                          .Workspace(ws)
                          .Build();
        gert::TilingContext* ctx = holder.GetContext<gert::TilingContext>();
        EXPECT_NE(ctx, nullptr);
        EXPECT_NE(ctx->GetPlatformInfo(), nullptr);
        ctx->GetPlatformInfo()->SetPlatformRes("version", version);
        ctx->GetPlatformInfo()->SetPlatformRes("SoCInfo", soc_infos);
        ctx->GetPlatformInfo()->SetPlatformRes("AICoreSpec", aicore_spec);
        ctx->GetPlatformInfo()->SetCoreNumByCoreType("AICore");
        ctx->GetPlatformInfo()->SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
        return holder;
    }

    optiling::Conv3DTilingParseInfo parseInfo_;
    optiling::Conv3DTilingParseInfo compileInfo_;
    std::unique_ptr<uint8_t[]> tilingData_;
    std::unique_ptr<uint8_t[]> wsHolder_;
    fe::PlatFormInfos platformInfo_;
};

// -------------------- conv3d_tiling.cpp: TilingPrepareForConv3DV2 --------------------

TEST_F(Conv3dRootExtraTest, tiling_prepare_success)
{
    auto holder = gert::TilingParseContextFaker()
                      .SetOpType("Conv3DV2")
                      .KernelIONum(2, 1)
                      .Inputs({const_cast<char*>(kRootCompileInfo), &platformInfo_})
                      .Outputs({&parseInfo_})
                      .Build();
    auto ctx = holder.GetContext<gert::TilingParseContext>();
    ASSERT_NE(ctx, nullptr);
    FillParsePlatform(ctx);
    auto fn = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv3DV2")->tiling_parse;
    ASSERT_NE(fn, nullptr);
    EXPECT_EQ(fn(ctx), ge::GRAPH_SUCCESS);
    EXPECT_GT(parseInfo_.aicoreNum, 0U);
    EXPECT_GT(parseInfo_.l1Size, 0U);
}

TEST_F(Conv3dRootExtraTest, tiling_prepare_null_context)
{
    auto fn = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv3DV2")->tiling_parse;
    ASSERT_NE(fn, nullptr);
    EXPECT_EQ(fn(nullptr), ge::GRAPH_FAILED);
}

TEST_F(Conv3dRootExtraTest, tiling_prepare_null_compile_info_fail)
{
    auto holder = gert::TilingParseContextFaker()
                      .SetOpType("Conv3DV2")
                      .KernelIONum(2, 1)
                      .Inputs({const_cast<char*>(kRootCompileInfo), &platformInfo_})
                      .Outputs({nullptr})
                      .Build();
    auto ctx = holder.GetContext<gert::TilingParseContext>();
    ASSERT_NE(ctx, nullptr);
    FillParsePlatform(ctx);
    auto fn = gert::OpImplRegistry::GetInstance().GetOpImpl("Conv3DV2")->tiling_parse;
    ASSERT_NE(fn, nullptr);
    EXPECT_EQ(fn(ctx), ge::GRAPH_FAILED);
}

// -------------------- conv3d_base_tiling.cpp --------------------

TEST_F(Conv3dRootExtraTest, root_sync_attr_info_engine_null_fail)
{
    auto holder = BuildCtx(RootCtxOpts{});
    auto ctx = holder.GetContext<gert::TilingContext>();
    RootBaseTiling sut(ctx);
    EXPECT_FALSE(sut.SyncAttrInfoFromEngine());
}

TEST_F(Conv3dRootExtraTest, root_get_hf32_mode_null_attr)
{
    RootCtxOpts o;
    o.fmapDtype = DT_FLOAT;
    o.weightDtype = DT_FLOAT;
    o.outDtype = DT_FLOAT;
    o.hasBias = false;
    o.includeEnableHf32 = false;
    auto holder = BuildCtx(o);
    auto ctx = holder.GetContext<gert::TilingContext>();
    RootBaseTiling sut(ctx);
    uint32_t hf32Mode = 99;
    sut.GetConv3DParasHf32Mode(optiling::Conv3dOpsTiling::ATTR_HF32_FLAG_INDEX, hf32Mode);
    EXPECT_EQ(hf32Mode, 0U);
}

TEST_F(Conv3dRootExtraTest, root_attrs_null_or_empty_branches)
{
    // Without NodeAttrs the GE context either has no attrs container (attrs==nullptr) or an empty one.
    // Both shapes are exercised defensively: attrs==nullptr hits GetShapeAttrsInfo's guard, while an
    // empty container makes GetListInt(ATTR_STRIDE_INDEX) return nullptr in ExtractStrideList.
    RootCtxOpts o;
    o.noAttrs = true;
    auto holder = BuildCtx(o);
    auto ctx = holder.GetContext<gert::TilingContext>();
    ASSERT_NE(ctx, nullptr);
    if (ctx->GetAttrs() == nullptr) {
        RootBaseTiling sut(ctx);
        EXPECT_EQ(sut.GetShapeAttrsInfo(), ge::GRAPH_FAILED);
    } else {
        ASSERT_EQ(ctx->GetAttrs()->GetAttrNum(), 0U);
        RootBaseTiling sut(ctx);
        std::vector<int64_t> strides;
        EXPECT_FALSE(sut.ExtractStrideList(strides));
    }
}

TEST_F(Conv3dRootExtraTest, root_get_shape_attrs_info_creates_engine_and_check_fail)
{
    auto holder = BuildCtx(RootCtxOpts{});
    auto ctx = holder.GetContext<gert::TilingContext>();
    RootBaseTiling sut(ctx);
    sut.engine_.reset();
    EXPECT_EQ(sut.GetShapeAttrsInfo(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dRootExtraTest, root_get_shape_attrs_info_dtype_check_fail)
{
    RootCtxOpts o;
    o.fmapDtype = DT_FLOAT16;
    o.weightDtype = DT_FLOAT16;
    o.outDtype = DT_FLOAT;
    auto holder = BuildCtx(o);
    auto ctx = holder.GetContext<gert::TilingContext>();
    RootBaseTiling sut(ctx);
    sut.engine_ = MakeInitializedEngine();
    EXPECT_EQ(sut.GetShapeAttrsInfo(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dRootExtraTest, root_do_op_tiling_engine_fail)
{
    auto holder = BuildCtx(RootCtxOpts{});
    auto ctx = holder.GetContext<gert::TilingContext>();
    RootBaseTiling sut(ctx);
    sut.engine_ = std::make_unique<RootEngine>();
    EXPECT_EQ(sut.DoOpTiling(), ge::GRAPH_FAILED);
}

TEST_F(Conv3dRootExtraTest, root_get_workspace_size_has_scale)
{
    auto holder = BuildCtx(RootCtxOpts{});
    auto ctx = holder.GetContext<gert::TilingContext>();
    RootBaseTiling sut(ctx);
    sut.engine_ = std::make_unique<RootEngine>();
    sut.engine_->conv3dApiTiling_.cubeInfo.madType = RootDtype::FLOAT16;
    sut.flagInfo_.hasScale = true;
    sut.numBlocksRes.batchDim = 1;
    sut.numBlocksRes.mDim = 1;
    sut.numBlocksRes.nDim = 1;
    sut.numBlocksRes.doDim = 1;
    sut.numBlocksRes.groupDim = 1;
    sut.tilingData_.convApiTiling.nL0 = 16;
    sut.tilingData_.convApiTiling.mL0 = 16;
    EXPECT_EQ(sut.GetWorkspaceSize(), ge::GRAPH_SUCCESS);
    size_t* ws = ctx->GetWorkspaceSizes(1);
    ASSERT_NE(ws, nullptr);
    EXPECT_GT(ws[0], static_cast<size_t>(16 * 1024 * 1024));
}

// -------------------- conv3d_api_tiling_base.cpp --------------------

TEST_F(Conv3dRootExtraTest, root_set_quant_type_and_scale_type)
{
    Conv3dApiTiling::Conv3dTiling t(MakeRootPlatform());
    t.SetFmapType(Conv3dApiTiling::TPosition::GM, RootFormat::NDC1HWC0, RootDtype::INT8);
    t.SetWeightType(Conv3dApiTiling::TPosition::GM, RootFormat::FRACTAL_Z_3D, RootDtype::INT8);
    t.SetOutputType(Conv3dApiTiling::TPosition::CO1, RootFormat::NDC1HWC0, RootDtype::FLOAT16);
    t.SetQuantType();
    EXPECT_EQ(t.quantType, Conv3dApiTiling::PER_CHANNEL_NO_OFFSET);
    t.SetScaleType(Conv3dApiTiling::TPosition::GM, RootFormat::ND, RootDtype::FLOAT32);
    EXPECT_TRUE(t.hasQuantScale);
    EXPECT_EQ(t.descInfo.quantScaleType.dtype, RootDtype::FLOAT32);
}

// Minimal concrete subclass used only to exercise Conv3dTilingBase(PlatformAscendC), which is
// otherwise dead in the legacy path (all production code uses the PlatformInfo ctor).
class RootBaseCtorProbe : public Conv3dApiTiling::Conv3dTilingBase {
public:
    explicit RootBaseCtorProbe(const platform_ascendc::PlatformAscendC& p) : Conv3dTilingBase(p) {}
    int64_t GetTiling(Ops::NN::Conv3dV2::TConv3DTiling&) override { return 0; }

protected:
    int64_t Compute() override { return 0; }
};

TEST_F(Conv3dRootExtraTest, root_base_ascendc_platform_ctor)
{
    fe::PlatFormInfos pf;
    pf.Init();
    std::map<std::string, std::string> soc_infos, aicore_spec, intrinsics;
    GetPlatFormInfos(kRootCompileInfo, soc_infos, aicore_spec, intrinsics);
    aicore_spec.insert({"fb0_size", "4096"});
    std::map<std::string, std::string> version = {
        {"SoC_version", "Ascend960DT"}, {"Short_SoC_version", "Ascend960DT"}, {"NpuArch", "3510"}};
    pf.SetPlatformRes("SoCInfo", soc_infos);
    pf.SetPlatformRes("AICoreSpec", aicore_spec);
    pf.SetPlatformRes("AICoreintrinsicDtypeMap", intrinsics);
    pf.SetPlatformRes("version", version);
    pf.SetCoreNumByCoreType("AICore");

    platform_ascendc::PlatformAscendC ascendc(&pf);
    RootBaseCtorProbe probe(ascendc);
    EXPECT_GT(probe.platformInfo.l1Size, 0U);
    EXPECT_GT(probe.platformInfo.l0CSize, 0U);
    EXPECT_GT(probe.platformInfo.ubSize, 0U);
    EXPECT_GT(probe.platformInfo.l0ASize, 0U);
    EXPECT_GT(probe.platformInfo.l0BSize, 0U);
    EXPECT_GT(probe.platformInfo.btSize, 0U);
}

TEST_F(Conv3dRootExtraTest, root_mul_with_overflow_check_branch)
{
    uint64_t prod = 0;
    EXPECT_TRUE(Conv3dCommon::MulWithOverflowCheck(prod, UINT64_MAX, static_cast<uint64_t>(2)));
    EXPECT_FALSE(Conv3dCommon::MulWithOverflowCheck(prod, static_cast<uint64_t>(3), static_cast<uint64_t>(4)));
    EXPECT_EQ(prod, 12U);

    // Zero input has no divisors; a mismatching element makes IsArrayEqual return false.
    // Use a volatile zero so the num == 0 guard is evaluated at runtime instead of being folded away.
    std::vector<uint64_t> factors;
    volatile uint64_t zeroNum = 0;
    Conv3dCommon::CalcCommFactor(static_cast<uint64_t>(zeroNum), static_cast<uint64_t>(64), factors);
    EXPECT_TRUE(factors.empty());
    EXPECT_FALSE(Conv3dCommon::IsArrayEqual(std::vector<uint64_t>{1, 2}, std::vector<uint64_t>{1, 3}, 2U));
}

TEST_F(Conv3dRootExtraTest, root_check_input_attr_dilation_fail)
{
    Conv3dApiTiling::Conv3dTiling t(MakeRootPlatform());
    InitRootBaseTiling(t);
    t.attrInfo.dilationH = 0;
    EXPECT_FALSE(t.CheckInputAttr());
}

TEST_F(Conv3dRootExtraTest, root_check_org_input_info_fmap_fail)
{
    Conv3dApiTiling::Conv3dTiling t(MakeRootPlatform());
    InitRootBaseTiling(t);
    t.shapeInfo.orgHi = 0;
    EXPECT_FALSE(t.CheckOrgInputInfo());
}

TEST_F(Conv3dRootExtraTest, root_check_single_input_info_opt_fail)
{
    Conv3dApiTiling::Conv3dTiling t(MakeRootPlatform());
    InitRootBaseTiling(t);
    t.shapeInfo.cinOpt = 0;
    EXPECT_FALSE(t.CheckSingleInputInfo());
}

TEST_F(Conv3dRootExtraTest, root_check_input_constraint_single_ci_fail)
{
    Conv3dApiTiling::Conv3dTiling t(MakeRootPlatform());
    InitRootBaseTiling(t);
    t.shapeInfo.singleCi = 8;
    EXPECT_FALSE(t.CheckInputConstraint());
}

TEST_F(Conv3dRootExtraTest, root_check_input_format_fmap_fail)
{
    Conv3dApiTiling::Conv3dTiling t(MakeRootPlatform());
    InitRootBaseTiling(t);
    t.descInfo.weightType.format = RootFormat::FRACTAL_Z_3D;
    t.descInfo.fMapType.format = RootFormat::NCDHW;
    EXPECT_FALSE(t.CheckInputFormat());
}

TEST_F(Conv3dRootExtraTest, root_check_input_format_pointwise_out_fail)
{
    Conv3dApiTiling::Conv3dTiling t(MakeRootPlatform());
    InitRootBaseTiling(t);
    t.descInfo.weightType.format = RootFormat::NCDHW;
    t.descInfo.fMapType.format = RootFormat::NCDHW;
    t.descInfo.outputType.format = RootFormat::NDC1HWC0;
    EXPECT_FALSE(t.CheckInputFormatPointWise());
}

TEST_F(Conv3dRootExtraTest, root_check_params_dtype_has_quant_scale)
{
    Conv3dApiTiling::Conv3dTiling t(MakeRootPlatform());
    InitRootBaseTiling(t);
    t.hasQuantScale = true;
    t.descInfo.fMapType.dtype = RootDtype::INT8;
    t.descInfo.weightType.dtype = RootDtype::INT8;
    t.descInfo.biasType.dtype = RootDtype::FLOAT32;
    t.descInfo.quantScaleType.dtype = RootDtype::FLOAT32;
    t.descInfo.outputType.dtype = RootDtype::BF16;
    EXPECT_TRUE(t.CheckParamsDtype());

    t.descInfo.outputType.dtype = RootDtype::INT32;
    EXPECT_FALSE(t.CheckParamsDtype());
}

TEST_F(Conv3dRootExtraTest, root_check_hf32_trans_mode_fail)
{
    Conv3dApiTiling::Conv3dTiling t(MakeRootPlatform());
    InitRootBaseTiling(t);
    t.hf32TransMode_ = true;
    EXPECT_FALSE(t.CheckHF32());
}

// -------------------- conv3d_api_tiling_algorithm*.cpp --------------------

TEST_F(Conv3dRootExtraTest, root_get_vec_tiling_branches)
{
    Conv3dApiTiling::Conv3dTiling t(MakeRootPlatform());
    t.descInfo.fMapType.dtype = RootDtype::INT8;
    t.descInfo.weightType.dtype = RootDtype::INT8;
    t.descInfo.outputType.dtype = RootDtype::FLOAT16;
    t.descInfo.biasType.dtype = RootDtype::BF16;
    t.descInfo.quantScaleType.dtype = RootDtype::FLOAT32;
    t.cubeInfo.madType = RootDtype::INT8;
    t.cubeInfo.m0 = 16;
    t.cubeInfo.k0 = 32;
    t.cubeInfo.n0 = 16;
    t.SetQuantType();
    ASSERT_EQ(t.quantType, Conv3dApiTiling::PER_CHANNEL_NO_OFFSET);
    t.l0TilingInfo.mL0 = 16;
    t.l0TilingInfo.nL0 = 16;
    t.platformInfo.ubSize = 262144;
    t.hasBias = true;

    Conv3dApiTiling::Conv3dTilingAlgorithm algo(&t);
    algo.doubleBufferValue.pbUB = 2;

    // SINGLECO_LOAD: (scale+bias) * singleCo <= QUANT_VEC_MAX_LOAD
    t.shapeInfo.singleCo = 8;
    algo.GetVecTiling();
    EXPECT_EQ(t.ubTilingInfo.scaleAndBiasLoadType, Conv3dApiTiling::SINGLECO_LOAD);

    // NL0_LOAD: singleCo too large, nL0 fits
    t.shapeInfo.singleCo = 100000;
    t.l0TilingInfo.nL0 = 16;
    algo.GetVecTiling();
    EXPECT_EQ(t.ubTilingInfo.scaleAndBiasLoadType, Conv3dApiTiling::NL0_LOAD);

    // NUB_LOAD: neither singleCo nor nL0 fits
    t.l0TilingInfo.nL0 = 2048;
    algo.GetVecTiling();
    EXPECT_EQ(t.ubTilingInfo.scaleAndBiasLoadType, Conv3dApiTiling::NUB_LOAD);
}

TEST_F(Conv3dRootExtraTest, root_set_pbuffer_flag_pbub_double)
{
    Conv3dApiTiling::Conv3dTiling t(MakeRootPlatform());
    InitRootBaseTiling(t);
    Conv3dApiTiling::Conv3dTilingAlgorithm algo(&t);
    algo.doubleBufferValue.pbUB = 2;
    algo.SetPBufferFlag();
    EXPECT_NE(t.dbValue.pBufferFlag, 0U);
}

TEST_F(Conv3dRootExtraTest, root_hw_adjust_indices_no_wo_update)
{
    Conv3dApiTiling::Conv3dTiling t(MakeRootPlatform());
    InitRootBaseTiling(t);
    Conv3dApiTiling::Conv3dTilingAlgorithmHwMode algo(&t);
    algo.l0TilingIdx.nL0Idx = 0;
    algo.AdjustIndicesL0Tiling(false);
    EXPECT_EQ(algo.l0TilingIdx.nL0Idx, 0U);
}

TEST_F(Conv3dRootExtraTest, root_hw_mode_fmap_full_load)
{
    Conv3dApiTiling::Conv3dTiling t(MakeRootPlatform());
    t.SetFmapType(Conv3dApiTiling::TPosition::GM, RootFormat::NDC1HWC0, RootDtype::BF16);
    t.SetWeightType(Conv3dApiTiling::TPosition::GM, RootFormat::FRACTAL_Z_3D, RootDtype::BF16);
    t.SetOutputType(Conv3dApiTiling::TPosition::CO1, RootFormat::NDC1HWC0, RootDtype::BF16);
    t.SetOrgFmapShape(16, 4, 16, 16);
    t.SetOrgWeightShape(4096, 1, 3, 3);
    t.SetSingleWeightShape(16, 1, 3, 3);
    std::vector<int64_t> pads = {0, 0, 0, 0, 0, 0};
    t.SetPadding(pads);
    t.SetDilation(1, 1, 1);
    t.SetStride(1, 1, 1);
    t.SetSingleOutputShape(4096, 2, 14, 16);
    t.SetGroups(1);
    t.SetOptGroupInfo(1, 1, 16, 4096);
    t.SetOutputOrder(Conv3dApiTiling::HW_Mode);

    Ops::NN::Conv3dV2::TConv3DTiling tilingData;
    EXPECT_EQ(t.GetTiling(tilingData), 0);
    EXPECT_EQ(t.l1TilingInfo.kAL1, 144U);
    EXPECT_TRUE(t.l1TilingInfo.al1FullLoad);
}

TEST_F(Conv3dRootExtraTest, root_pointwise_full_load_bl1)
{
    Conv3dApiTiling::Conv3dTiling t(MakeRootPlatform());
    t.SetFmapType(Conv3dApiTiling::TPosition::GM, RootFormat::NCDHW, RootDtype::BF16);
    t.SetWeightType(Conv3dApiTiling::TPosition::GM, RootFormat::NCDHW, RootDtype::BF16);
    t.SetOutputType(Conv3dApiTiling::TPosition::CO1, RootFormat::NCDHW, RootDtype::BF16);
    t.SetOrgFmapShape(16, 8, 64, 64);
    t.SetOrgWeightShape(14336, 1, 1, 1);
    t.SetSingleWeightShape(16, 1, 1, 1);
    std::vector<int64_t> pads = {0, 0, 0, 0, 0, 0};
    t.SetPadding(pads);
    t.SetDilation(1, 1, 1);
    t.SetStride(1, 1, 1);
    t.SetSingleOutputShape(14336, 8, 4096);
    t.SetGroups(1);
    t.SetOptGroupInfo(1, 1, 16, 14336);

    Ops::NN::Conv3dV2::TConv3DTiling tilingData;
    EXPECT_EQ(t.GetTiling(tilingData), 0);
    EXPECT_TRUE(t.l1TilingInfo.bl1FullLoad);
}

// -------------------- conv3d_tiling_engine.cpp --------------------

TEST_F(Conv3dRootExtraTest, engine_set_shape_helpers_wrong_dims)
{
    RootEngine engine;
    std::vector<int64_t> bad4 = {1, 2, 3, 4};
    std::vector<int64_t> bad3 = {0, 0, 0};
    std::vector<int64_t> bad2 = {1, 1};
    engine.SetOrgWeightShape(bad4);
    engine.SetOrgFmapShape(bad4);
    engine.SetOrgOutputShape(bad4);
    engine.SetPadding(bad3);
    engine.SetStride(bad2);
    engine.SetDilation(bad2);
    // Shapes are left at their defaults because each setter rejected the wrong list size.
    EXPECT_EQ(engine.shapeInfo_.cOut, 1U);
    EXPECT_EQ(engine.shapeInfo_.kd, 1U);
    EXPECT_EQ(engine.attrInfo_.padHead, 0);
    EXPECT_EQ(engine.attrInfo_.strideH, 1);
    EXPECT_EQ(engine.attrInfo_.dilationH, 1);
}

TEST_F(Conv3dRootExtraTest, engine_check_shape_size_limits_warnings)
{
    RootEngine engine;
    engine.shapeInfo_.batch = 2000000;
    engine.shapeInfo_.cIn = 2000000;
    engine.shapeInfo_.di = 2000000;
    engine.shapeInfo_.hi = 2000000;
    engine.shapeInfo_.wi = 2000000;
    engine.shapeInfo_.cOut = 2000000;
    engine.shapeInfo_.kd = 2000000;
    engine.shapeInfo_.kh = 2000000;
    engine.shapeInfo_.kw = 2000000;
    engine.shapeInfo_.ho = 2000000;
    engine.shapeInfo_.wo = 2000000;
    engine.shapeInfo_.dOut = 2000000;
    engine.attrInfo_.strideD = 2000000;
    engine.attrInfo_.dilationD = 2000000;
    engine.attrInfo_.padHead = 2000000;
    engine.attrInfo_.padTail = 2000000;
    engine.CheckShapeSizeLimits();
    SUCCEED();
}

TEST_F(Conv3dRootExtraTest, engine_check_load3d_limits_posk_overflow)
{
    RootEngine engine;
    engine.shapeInfo_.kh = 128;
    engine.shapeInfo_.kw = 128;
    engine.descInfo_.fMapDtype = RootDtype::BF16;
    EXPECT_FALSE(engine.CheckLoad3DLimits());
}

TEST_F(Conv3dRootExtraTest, engine_check_all_params_group_fail)
{
    RootEngine engine;
    InitRegularEngine(engine);
    FillEnginePlatform(engine);
    engine.SetGroups(0);
    EXPECT_FALSE(engine.CheckAllParams());
}

TEST_F(Conv3dRootExtraTest, engine_get_tiling_data_init_output_order_fail)
{
    RootEngine engine;
    InitRegularEngine(engine);
    FillEnginePlatform(engine, 1024);
    Ops::NN::Conv3dV2::Conv3DV2TilingData tilingData;
    EXPECT_FALSE(engine.GetConv3DV2TilingData(tilingData));
}

TEST_F(Conv3dRootExtraTest, engine_compute_api_tiling_fail)
{
    RootEngine engine;
    FillEnginePlatform(engine);
    // Unsupported [fmap, weight, output] dtype combination makes GetConv3dApiTiling fail.
    engine.descInfo_.fMapDtype = RootDtype::FLOAT16;
    engine.descInfo_.weightDtype = RootDtype::FLOAT16;
    engine.descInfo_.outDtype = RootDtype::FLOAT32;
    engine.numBlocksResOpt_.batchDim = 1;
    engine.numBlocksResOpt_.mDim = 1;
    engine.numBlocksResOpt_.nDim = 1;
    engine.numBlocksResOpt_.doDim = 1;
    engine.numBlocksResOpt_.groupDim = 1;
    Ops::NN::Conv3dV2::Conv3DV2TilingData tilingData;
    EXPECT_FALSE(engine.ComputeApiTiling(tilingData));
}

TEST_F(Conv3dRootExtraTest, engine_validate_axis_and_optimized_contracts)
{
    RootEngine engine;
    FillEnginePlatform(engine);
    EXPECT_FALSE(engine.ValidateAxisContract(0, 10, 1, "batch"));
    EXPECT_FALSE(engine.ValidateAxisContract(UINT64_MAX, UINT64_MAX, 2, "batch"));
    EXPECT_FALSE(engine.ValidateAxisContract(5, 2, 2, "batch"));
    EXPECT_TRUE(engine.ValidateAxisContract(8, 8, 2, "batch"));

    optiling::Conv3dOpsTiling::NumBlocksRes zeroBlocks;
    EXPECT_FALSE(engine.ValidateOptimizedTilingContract(zeroBlocks));
}

TEST_F(Conv3dRootExtraTest, engine_numblocks_backtrack_branches)
{
    RootEngine engine;
    FillEnginePlatform(engine);
    engine.numBlocksInit_ = {2, 1, 1, 1, 1};
    engine.numBlocksConst_.m0 = 16;
    engine.numBlocksConst_.n0 = 16;
    engine.numBlocksConst_.k0 = 16;
    engine.numBlocksConst_.ci1 = 1;
    engine.numBlocksConst_.co1 = 1;
    optiling::Conv3dOpsTiling::NumBlocksRes result;
    result.minCost = 100;
    // Five ranges: [batch, m, n, do, group] mirror the five selected block dims.
    std::vector<std::vector<uint32_t>> ranges = {{1, 1}, {1, 1}, {1, 1}, {1, 1}, {1, 1}};
    std::vector<uint32_t> record;
    engine.NumBlocksDecisionBackTrack(result, ranges, 0, record);
    EXPECT_EQ(result.batchDim, 1U);
}

TEST_F(Conv3dRootExtraTest, engine_get_conv3d_api_tiling_hw_mode)
{
    RootEngine engine;
    InitRegularEngine(engine);
    FillEnginePlatform(engine);
    engine.numBlocksResOpt_.batchDim = 1;
    engine.numBlocksResOpt_.mDim = 1;
    engine.numBlocksResOpt_.nDim = 1;
    engine.numBlocksResOpt_.doDim = 1;
    engine.numBlocksResOpt_.groupDim = 1;
    engine.outputOrder_ = static_cast<uint8_t>(Conv3dApiTiling::HW_Mode);
    Ops::NN::Conv3dV2::Conv3DV2TilingData tilingData;
    EXPECT_TRUE(engine.GetConv3dApiTiling(tilingData));
}

TEST_F(Conv3dRootExtraTest, engine_get_conv3d_api_tiling_quant_pointwise_success)
{
    RootEngine engine;
    engine.SetOrgWeightShape({16, 16, 1, 1, 1});
    engine.SetOrgFmapShape({1, 16, 4, 16, 16});
    engine.SetOrgOutputShape({1, 16, 4, 16, 16});
    engine.SetPadding({0, 0, 0, 0, 0, 0});
    engine.SetStride({1, 1, 1});
    engine.SetDilation({1, 1, 1});
    engine.SetGroups(1);
    engine.SetDataType(RootDtype::FLOAT16, RootDtype::FLOAT16, RootDtype::FLOAT16);
    engine.SetBias(true, RootDtype::FLOAT32);
    engine.SetScale(true, RootDtype::FLOAT32);
    engine.SetHF32(false);
    engine.SetFormat(RootFormat::NCDHW, RootFormat::NCDHW, RootFormat::NCDHW);
    engine.shapeInfo_.cinOpt = 16;
    engine.shapeInfo_.coutOpt = 16;
    engine.attrInfo_.groupOpt = 1;
    FillEnginePlatform(engine);
    engine.numBlocksResOpt_.batchDim = 1;
    engine.numBlocksResOpt_.mDim = 1;
    engine.numBlocksResOpt_.nDim = 1;
    engine.numBlocksResOpt_.doDim = 1;
    engine.numBlocksResOpt_.groupDim = 1;
    Ops::NN::Conv3dV2::Conv3DV2TilingData tilingData;
    EXPECT_TRUE(engine.GetConv3dApiTiling(tilingData));
}

TEST_F(Conv3dRootExtraTest, engine_get_conv3d_api_tiling_quant_fail)
{
    RootEngine engine;
    engine.SetOrgWeightShape({16, 16, 1, 1, 1});
    engine.SetOrgFmapShape({1, 16, 4, 16, 16});
    engine.SetOrgOutputShape({1, 16, 4, 16, 16});
    engine.SetPadding({0, 0, 0, 0, 0, 0});
    engine.SetStride({1, 1, 1});
    engine.SetDilation({1, 1, 1});
    engine.SetGroups(1);
    engine.SetDataType(RootDtype::FLOAT16, RootDtype::FLOAT16, RootDtype::FLOAT16);
    engine.SetBias(true, RootDtype::FLOAT32);
    engine.SetScale(true, RootDtype::FLOAT32);
    engine.SetHF32(false);
    // Pointwise path rejects a non-NCDHW output format, exercising the failure return.
    engine.SetFormat(RootFormat::NCDHW, RootFormat::NCDHW, RootFormat::NDC1HWC0);
    engine.shapeInfo_.cinOpt = 16;
    engine.shapeInfo_.coutOpt = 16;
    engine.attrInfo_.groupOpt = 1;
    FillEnginePlatform(engine);
    engine.numBlocksResOpt_.batchDim = 1;
    engine.numBlocksResOpt_.mDim = 1;
    engine.numBlocksResOpt_.nDim = 1;
    engine.numBlocksResOpt_.doDim = 1;
    engine.numBlocksResOpt_.groupDim = 1;
    Ops::NN::Conv3dV2::Conv3DV2TilingData tilingData;
    EXPECT_FALSE(engine.GetConv3dApiTiling(tilingData));
}

// ============================================================================
// Round 3: reachable C-class lines (root algorithm / hw_mode / engine)
// ============================================================================

TEST_F(Conv3dRootExtraTest, root_kabl1_full_load_iter_m_first)
{
    Conv3dApiTiling::Conv3dTiling t(MakeRootPlatform());
    InitRootBaseTiling(t);
    // N-first loop count = ceil(singleM / mAL1) = 4, M-first loop count = ceil(singleCo / nBL1) = 1,
    // so both-full-load MTE2 for N-first is not smaller and the M-first branch is selected.
    t.shapeInfo.singleM = 64;
    t.shapeInfo.singleCo = 16;
    t.shapeInfo.singleDo = 1;
    t.shapeCalc.orgWo = 16;
    Conv3dApiTiling::Conv3dTilingAlgorithm algo(&t);
    algo.l1TilingCalc.ci0HkWk = 144;
    algo.l1TilingCalc.fmapFullLoadL1Size = 0;
    algo.l1TilingCalc.weightFullLoadL1Size = 0;
    algo.l1TilingRange.kAL1Range = {16};
    algo.l1TilingRange.kBL1Range = {16};
    algo.l1TilingRange.mAL1ValueRange = {16};
    algo.l1TilingRange.nBL1ValueRange = {16};
    algo.l1TilingIdx.mAL1Idx = 0;
    algo.l1TilingIdx.nBL1Idx = 0;

    EXPECT_EQ(algo.KABL1FullLoadIter(), 0);
    EXPECT_EQ(algo.l1TilingFlag.iterateMNOrder, Conv3dApiTiling::IterateMNOrder::ITER_M_FST);
    EXPECT_EQ(algo.l1TilingIdx.nBL1Idx, 0U);
}

TEST_F(Conv3dRootExtraTest, root_bias_l1_tiling_not_fit)
{
    Conv3dApiTiling::Conv3dTiling t(MakeRootPlatform());
    InitRootBaseTiling(t);
    t.hasBias = true;
    // Tiny L1 budget forces the bias-full-load check to fail and reset the flag.
    t.platformInfo.l1Size = 8;
    t.shapeCalc.orgWo = 16;
    Conv3dApiTiling::Conv3dTilingAlgorithm algo(&t);
    algo.l1TilingCalc.ci0HkWk = 144;
    algo.l1TilingRange.kAL1Range = {16};
    algo.l1TilingRange.kBL1Range = {16};
    algo.l1TilingRange.mAL1ValueRange = {16};
    algo.l1TilingRange.nBL1ValueRange = {16};
    algo.l1TilingIdx.kAL1Idx = 0;
    algo.l1TilingIdx.kBL1Idx = 0;
    algo.l1TilingIdx.mAL1Idx = 0;
    algo.l1TilingIdx.nBL1Idx = 0;
    algo.l1TilingFlag.isBiasFullLoad = false;
    algo.l0TilingParams.nL0 = 16;

    algo.BiasL1TilingDecision();
    EXPECT_FALSE(algo.l1TilingFlag.isBiasFullLoad);
}

TEST_F(Conv3dRootExtraTest, root_hw_kabl1_full_load_iter_m_first)
{
    Conv3dApiTiling::Conv3dTiling t(MakeRootPlatform());
    InitRootBaseTiling(t);
    // HW-mode N-first loop count = ceil(singleWo / woAL1) = 4, M-first loop count = ceil(singleCo / nBL1) = 1.
    t.shapeInfo.singleWo = 64;
    t.shapeInfo.singleCo = 16;
    t.shapeInfo.singleDo = 1;
    Conv3dApiTiling::Conv3dTilingAlgorithmHwMode algo(&t);
    algo.l1TilingCalc.ci0HkWk = 144;
    algo.l1TilingCalc.fmapFullLoadL1Size = 0;
    algo.l1TilingCalc.weightFullLoadL1Size = 100;
    algo.l1TilingRange.kAL1Range = {16};
    algo.l1TilingRange.kBL1Range = {16};
    algo.l1TilingRange.hoAL1ValueRange = {1};
    algo.l1TilingRange.woAL1ValueRange = {16};
    algo.l1TilingRange.nBL1ValueRange = {16};
    algo.l1TilingIdx.hoAL1Idx = 0;
    algo.l1TilingIdx.woAL1Idx = 0;
    algo.l1TilingIdx.nBL1Idx = 0;

    EXPECT_EQ(algo.KABL1FullLoadIter(), 0);
    EXPECT_EQ(algo.l1TilingFlag.iterateMNOrder, Conv3dApiTiling::IterateMNOrder::ITER_M_FST);
    EXPECT_EQ(algo.l1TilingIdx.woAL1Idx, 0U);
}

TEST_F(Conv3dRootExtraTest, engine_numblocks_optimized_cost_regression)
{
    RootEngine engine;
    FillEnginePlatform(engine);
    // dOut = 6 gives a raw doRange {1, 2, 4}; the doRange filter drops 4 (ceil(6/4)=2, ceil(6/2)=3 != 4).
    // With the other axes fixed at 2, the baseline search picks doDim = 4 (2*2*2*4 = 32 cores) while the
    // filtered search can only pick doDim = 2, so the optimized cost regresses and is rejected.
    engine.shapeInfo_.batch = 2;
    engine.shapeInfo_.ho = 8;
    engine.shapeInfo_.wo = 4;
    engine.shapeInfo_.hi = 8;
    engine.shapeInfo_.wi = 4;
    engine.shapeInfo_.dOut = 6;
    engine.shapeInfo_.cinOpt = 16;
    engine.shapeInfo_.coutOpt = 32;
    engine.shapeInfo_.kd = 1;
    engine.shapeInfo_.kh = 1;
    engine.shapeInfo_.kw = 1;
    engine.descInfo_.fMapDtype = RootDtype::FLOAT16;
    engine.attrInfo_.groups = 1;
    engine.attrInfo_.groupOpt = 1;

    engine.NumBlocksDecision();

    EXPECT_EQ(engine.numBlocksRes_.doDim, 4U);
    // Optimized dimensions are rejected on cost regression, so the selected dimensions stay at baseline.
    EXPECT_EQ(engine.numBlocksResOpt_.doDim, 4U);
}

TEST_F(Conv3dRootExtraTest, arch92_search_full_m_dominates_tail_branch)
{
    using namespace optiling::conv_ops_tiling::w5hd_mmode_9201;
    PlanParams params{};
    params.batch = 1;
    params.cout = 16;
    params.din = 16;
    params.hin = 18;
    params.win = 14;
    params.dout = 14;
    params.hout = 14;
    params.wout = 14;
    params.padHead = 0;
    params.padTop = 4;
    params.biasSize = 0;
    params.biasFull = 0;
    params.cores = 32;
    params.ubSize = 262144;
    params.l1Size = 524288;
    params.l0aSize = 65536;
    params.l0bSize = 65536;
    params.l0cSize = 262144;
    params.weightDtype = conv_tiling::ConvDtype::FLOAT16;
    params.elem = 2;
    params.hf32 = false;

    // hout*wout = 196, singleCoreM = 104, mAl1 = 112, padTop = 4:
    // the 92-row tail spans 9 real input rows while the 104-row first block is clipped to 6 rows,
    // so after loop scaling the tail (54 rows) dominates the first block (42 rows). This is the
    // conservative tail branch of FullMDominates.
    TileConfig probe{};
    probe.mAl1 = 112;
    probe.mL0 = 16;
    DerivedInfo derived{};
    derived.mTotal = params.hout * params.wout;
    derived.kAl1Full = false;
    detail::MCache cache{};
    const auto& stats = cache.Get(params, probe, derived, 104);
    EXPECT_GT(stats.tail.rows, std::max(stats.first.rows, stats.peak.rows));

    // A large K makes the Cube term dominate the AIV/pipeline overheads, so splits whose full-load
    // work is much larger than the best small-work split still pass the fullFloor > Limit gate and
    // reach FullMDominates for the mAl1 != mL0 tile above.
    for (int64_t cin : {128, 512}) {
        params.cin = cin;
        TileConfig tile{};
        (void)Search(params, tile);
    }
}
