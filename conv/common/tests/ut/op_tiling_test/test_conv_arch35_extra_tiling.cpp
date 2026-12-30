/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_conv_arch35_extra_tiling.cpp
 * \brief Extra white-box UT for conv/common/op_host/op_tiling/arch35:
 *        ConvTilingBase validation helpers, ConvBase shape/format/string helpers,
 *        HWmode / Mmode limit & UB helpers, and basic-block candidate generators.
 */

#include "op_common/op_host/util/op_const_def.h"
#include <gtest/gtest.h>
#include <map>
#include <string>
#include <vector>
#include <sstream>
#include <tuple>
#include <memory>

#include "log/log.h"
#include "kernel_run_context_facker.h"
#include "error_util.h"
#include "conv/common/op_host/op_tiling/arch35/conv_base_utils.h"
#include "conv/common/op_host/op_tiling/arch35/conv_api_tiling_base.h"
#include "conv/common/op_host/op_tiling/arch35/conv_base.h"
#include "conv/common/op_host/op_tiling/arch35/conv_api_tiling_algorithm_HWmode.h"
#include "conv/common/op_host/op_tiling/arch35/conv_api_tiling_algorithm_Mmode.h"
#include "conv/common/op_host/op_tiling/arch35/conv_api_tiling_algorithm_BBmode.h"
#include "conv/common/op_host/op_tiling/arch35/conv_basic_block.h"
#include "conv/common/op_host/op_tiling/arch35/conv_basic_block_strategy.h"
#include "conv/common/op_host/op_tiling/arch35/conv2d_basic_block_strategy.h"
#include "conv/common/op_host/op_tiling/arch35/conv_base_numblocks_decision.h"
#include "conv/common/op_host/op_tiling/arch35/conv3d_dimension_strategy.h"
#include "conv/common/op_host/op_tiling/arch35/conv3d_basic_block_strategy.h"
#include "conv/common/op_host/op_tiling/arch35/conv_cache_tiling.h"

using namespace conv_tiling;
using namespace conv_tiling_algo_hw;
using namespace conv_tiling_algo_m;
using namespace conv_tiling_algo_bb;
using namespace optiling;
using namespace optiling::conv_ops_tiling;

namespace {

PlatformInfo MakeArch35Platform()
{
    PlatformInfo p;
    p.npuArch = Ops::Base::DAV_3510;
    p.l1Size = 524288;
    p.l0ASize = 65536;
    p.l0BSize = 65536;
    p.l0CSize = 262144;
    p.ubSize = 262144;
    p.btSize = 4096;
    p.fbSize = 4096;
    p.aivPerAic = 2;
    p.aicoreNum = 32;
    return p;
}

// Concrete ConvTilingBase whose virtual predicates are controlled by the test.
class TestTilingBase : public ConvTilingBase {
public:
    TestTilingBase() : ConvTilingBase(MakeArch35Platform()) {}
    bool checkBbmodeLimits = false;

protected:
    int64_t Compute() override { return 0; }
    bool CheckAlgorithmLimit() override { return true; }
    bool CheckAttr() override { return true; }
    bool CheckAttrBBModePhase1() override { return true; }
    bool CheckShape() override { return true; }
    bool CheckFormat() override { return true; }
    bool CheckInstructionLimits() override { return true; }
    bool CheckBBmodeLimits(BasicBlockInfo&) override { return checkBbmodeLimits; }
    bool CheckShapeBBModePhase1() override { return true; }
};

void InitBaseTiling(TestTilingBase& t)
{
    t.SetNodeType("Conv2DV2");
    t.descInfo.fMapType = {ConvFormat::NCHW, ConvDtype::FLOAT16, TPosition::GM};
    t.descInfo.weightType = {ConvFormat::NCHW, ConvDtype::FLOAT16, TPosition::GM};
    t.descInfo.biasType = {ConvFormat::ND, ConvDtype::FLOAT16, TPosition::GM};
    t.descInfo.outputType = {ConvFormat::NCHW, ConvDtype::FLOAT16, TPosition::CO1};
    t.descInfo.scaleType = {ConvFormat::ND, ConvDtype::INT64, TPosition::GM};
    t.hasBias = false;
    t.hasScale = false;
    t.shapeInfo.orgkH = 3;
    t.shapeInfo.orgkW = 3;
    t.shapeInfo.orgHi = 16;
    t.shapeInfo.orgWi = 16;
    t.shapeInfo.orgHo = 16;
    t.shapeInfo.orgWo = 16;
    t.shapeInfo.orgCo = 16;
    t.shapeInfo.orgCi = 16;
    t.shapeInfo.singlekH = 3;
    t.shapeInfo.singlekW = 3;
    t.shapeInfo.singleHo = 16;
    t.shapeInfo.singleWo = 16;
    t.shapeInfo.singleCo = 16;
    t.shapeInfo.singleCi = 16;
    t.shapeInfo.singleM = 16;
    t.shapeInfo.singleBatch = 1;
    t.shapeInfo.singleCi1 = 1;
    t.shapeInfo.singleCo1 = 1;
    t.shapeInfo.singlekD = 1;
    t.shapeInfo.orgkD = 1;
    t.shapeInfo.channelWiseCoeff = 0;
    t.attrInfo.dilationH = 1;
    t.attrInfo.dilationW = 1;
    t.attrInfo.strideH = 1;
    t.attrInfo.strideW = 1;
    t.attrInfo.groups = 1;
    t.cubeInfo.m0 = 16;
    t.cubeInfo.k0 = 16;
    t.cubeInfo.n0 = 16;
    t.cubeInfo.madType = ConvDtype::FLOAT16;
    t.cubeInfo.biasType = ConvDtype::FLOAT16;
    t.InferCubeInfo();
}

BasicBlockInfo MakeValidBBInfo()
{
    BasicBlockInfo bb;
    bb.fDim = 1;
    bb.nDim = 1;
    bb.batchDim = 1;
    bb.mDim = 1;
    bb.groupDim = 1;
    bb.aicoreNum = 1;
    bb.mIn = 16;
    bb.mTile = 16;
    bb.nTile = 16;
    bb.mCut = 1;
    bb.nCut = 1;
    bb.batch = 1;
    bb.doCut = 1;
    bb.iterateMNOrder = IterateMNOrder::ITER_M_FST;
    return bb;
}

// -------------------- context fixture for ConvBase helpers --------------------
class ConvArch35ExtraTest : public testing::Test {
protected:
    void SetUp() override
    {
        platform_info_.Init();
        tilingData_ = gert::TilingData::CreateCap(4096);
        wsHolder_ = gert::ContinuousVector::Create<size_t>(4096);
        ws_ = reinterpret_cast<gert::ContinuousVector*>(wsHolder_.get());
        x_ = {{1, 16, 16, 16}, {1, 16, 16, 16}};
        w_ = {{16, 16, 3, 3}, {16, 16, 3, 3}};
        y_ = {{1, 16, 14, 14}, {1, 16, 14, 14}};
    }

    gert::KernelRunContextHolder BuildSimpleCtx(
        const std::string& opType, const std::vector<gert::StorageShape*>& inShapes,
        const std::vector<gert::StorageShape*>& outShapes,
        const std::vector<std::pair<ge::DataType, ge::Format>>& inDescs,
        const std::vector<std::pair<ge::DataType, ge::Format>>& outDescs,
        const std::vector<std::pair<std::string, Ops::NN::AnyValue>>& attrs = {})
    {
        gert::TilingContextFaker faker;
        faker.SetOpType(opType).NodeIoNum(inShapes.size(), outShapes.size());
        faker.IrInstanceNum(std::vector<uint32_t>(inShapes.size(), 1u));
        faker.InputShapes(inShapes)
            .OutputShapes(outShapes)
            .CompileInfo(&compileInfo_)
            .PlatformInfo(reinterpret_cast<char*>(&platform_info_));
        for (size_t i = 0; i < inDescs.size(); ++i) {
            faker.NodeInputTd(static_cast<int32_t>(i), inDescs[i].first, inDescs[i].second, inDescs[i].second);
        }
        for (size_t i = 0; i < outDescs.size(); ++i) {
            faker.NodeOutputTd(static_cast<int32_t>(i), outDescs[i].first, outDescs[i].second, outDescs[i].second);
        }
        if (!attrs.empty()) {
            faker.NodeAttrs(attrs);
        }
        faker.TilingData(tilingData_.get()).Workspace(ws_);
        return faker.Build();
    }

    ConvParamInfo MakeParamInfo()
    {
        ConvParamInfo info;
        info.paramsFormat = {ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW};
        info.paramsIdxVec = {{0, 1, 2, 3, 4}, {0, 1, 2, 3, 4}, {0, 1, 2, 3, 4}};
        info.nodeType = "Conv2DV2";
        return info;
    }

    ConvAscendcOriginShapeAttrInfo MakeOriginAttr()
    {
        ConvAscendcOriginShapeAttrInfo a;
        a.oriFmapN = 1;
        a.oriFmapC = 16;
        a.oriFmapD = 1;
        a.oriFmapH = 16;
        a.oriFmapW = 16;
        a.oriWeightN = 16;
        a.oriWeightC = 16;
        a.oriWeightD = 1;
        a.oriWeightH = 3;
        a.oriWeightW = 3;
        a.oriOutputN = 1;
        a.oriOutputC = 16;
        a.oriOutputD = 1;
        a.oriOutputH = 14;
        a.oriOutputW = 14;
        a.oriDilationH = 1;
        a.oriDilationW = 1;
        a.oriDilationD = 1;
        a.oriStrideH = 1;
        a.oriStrideW = 1;
        a.oriStrideD = 1;
        a.oriPadTop = 0;
        a.oriPadBottom = 0;
        a.oriPadLeft = 0;
        a.oriPadRight = 0;
        a.oriPadHead = 0;
        a.oriPadTail = 0;
        a.oriGroups = 1;
        return a;
    }

    ConvTilingParseInfo compileInfo_;
    fe::PlatFormInfos platform_info_;
    std::unique_ptr<uint8_t[]> tilingData_;
    std::unique_ptr<uint8_t[]> wsHolder_;
    gert::ContinuousVector* ws_ = nullptr;
    gert::StorageShape x_;
    gert::StorageShape w_;
    gert::StorageShape y_;
};

// ============================================================================
// ConvTilingBase helpers (conv_api_tiling_base.cpp)
// ============================================================================
TEST_F(ConvArch35ExtraTest, CheckTilingResMFailed)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.outputOrder = static_cast<int8_t>(OutputOrder::M);
    EXPECT_EQ(t.CheckTilingRes(), -1);
}

TEST_F(ConvArch35ExtraTest, CheckTilingResHWFailed)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.outputOrder = static_cast<int8_t>(OutputOrder::HW);
    EXPECT_EQ(t.CheckTilingRes(), -1);
}

TEST_F(ConvArch35ExtraTest, CheckTilingResKL1Failed)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.outputOrder = static_cast<int8_t>(OutputOrder::M);
    t.l1TilingInfo.mAL1 = 1;
    t.l0TilingInfo.mL0 = 1;
    EXPECT_EQ(t.CheckTilingRes(), -1);
}

TEST_F(ConvArch35ExtraTest, CheckTilingResL0Failed)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.outputOrder = static_cast<int8_t>(OutputOrder::M);
    t.l1TilingInfo.mAL1 = 1;
    t.l1TilingInfo.kAL1 = 1;
    t.l1TilingInfo.kBL1 = 1;
    t.l1TilingInfo.nBL1 = 1;
    t.l0TilingInfo.mL0 = 1;
    EXPECT_EQ(t.CheckTilingRes(), -1);
}

TEST_F(ConvArch35ExtraTest, CheckQuantUniqueAttrHif8OffsetRejected)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.quantConvFlag = true;
    t.descInfo.fMapType.dtype = ConvDtype::HIFLOAT8;
    t.attrInfo.offsetx = 1;
    EXPECT_FALSE(t.CheckQuantUniqueAttr());
}

TEST_F(ConvArch35ExtraTest, CheckQuantUniqueAttrHif8RoundRejected)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.quantConvFlag = true;
    t.descInfo.fMapType.dtype = ConvDtype::HIFLOAT8;
    t.descInfo.outputType.dtype = ConvDtype::HIFLOAT8;
    t.attrInfo.roundMode = static_cast<int8_t>(conv_tiling::ROUND_MODE_RINT);
    EXPECT_FALSE(t.CheckQuantUniqueAttr());
}

TEST_F(ConvArch35ExtraTest, CheckQuantUniqueAttrInt8RoundRejected)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.quantConvFlag = true;
    t.descInfo.outputType.dtype = ConvDtype::INT8;
    t.attrInfo.roundMode = static_cast<int8_t>(conv_tiling::ROUND_MODE_ROUND);
    EXPECT_FALSE(t.CheckQuantUniqueAttr());
}

TEST_F(ConvArch35ExtraTest, CheckDtypeUnsupportedWithBias)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.hasBias = true;
    t.descInfo.biasType.dtype = ConvDtype::FLOAT32;
    EXPECT_FALSE(t.CheckDtype());
}

TEST_F(ConvArch35ExtraTest, CheckLoad3DAttrLimitOnFuse)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.platformInfo.isCubeVectorFuse = true;
    t.attrInfo.strideH = static_cast<int32_t>(LOAD3D_MAX_STRIDE_H_W) + 1;
    EXPECT_FALSE(t.CheckLoad3DLimits());
}

TEST_F(ConvArch35ExtraTest, CheckLoad3DAllPadLimit)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.shapeInfo.orgkH = 600;
    t.shapeInfo.orgkW = 1;
    t.attrInfo.padTop = 600;
    EXPECT_FALSE(t.CheckLoad3DAllPadLimits());
}

TEST_F(ConvArch35ExtraTest, CheckL1SizeLimitFailed)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.platformInfo.l1Size = 1;
    t.hasBias = true;
    EXPECT_FALSE(t.CheckL1SizeLimit());
}

TEST_F(ConvArch35ExtraTest, CheckTilingAlgorithmTypeDefaultBranch)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.platformInfo.l1Size = 524288;
    BasicBlockInfo bb = MakeValidBBInfo();
    t.checkBbmodeLimits = false;
    EXPECT_FALSE(t.CheckTilingAlgorithmType(bb, static_cast<int8_t>(BB_PHASE_2)));
}

TEST_F(ConvArch35ExtraTest, CheckTilingAlgorithmTypeL1Failed)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.platformInfo.l1Size = 0;
    t.hasBias = true;
    BasicBlockInfo bb = MakeValidBBInfo();
    EXPECT_FALSE(t.CheckTilingAlgorithmType(bb, static_cast<int8_t>(BB_PHASE_1)));
}

TEST_F(ConvArch35ExtraTest, CheckBasicBlockInfoPhase1DoCutZero)
{
    TestTilingBase t;
    InitBaseTiling(t);
    BasicBlockInfo bb = MakeValidBBInfo();
    bb.doCut = 0;
    EXPECT_FALSE(t.CheckBasicBlockInfoPhase1(bb));
}

// ============================================================================
// ConvBase free helpers (conv_base.cpp)
// ============================================================================
TEST_F(ConvArch35ExtraTest, ShapeAttrSynthesisCheckFmapN)
{
    auto holder = BuildSimpleCtx("Conv2DV2", {&x_, &w_}, {&y_},
                                 {{ge::DT_FLOAT16, ge::FORMAT_NCHW}, {ge::DT_FLOAT16, ge::FORMAT_NCHW}},
                                 {{ge::DT_FLOAT16, ge::FORMAT_NCHW}});
    auto ctx = holder.GetContext<gert::TilingContext>();
    auto ori = MakeOriginAttr();
    ori.oriFmapN = 2;
    EXPECT_EQ(ShapeAttrSynthesisCheck(ori, MakeParamInfo(), ctx), ge::GRAPH_FAILED);
}

TEST_F(ConvArch35ExtraTest, ShapeAttrSynthesisCheckHo)
{
    auto holder = BuildSimpleCtx("Conv2DV2", {&x_, &w_}, {&y_},
                                 {{ge::DT_FLOAT16, ge::FORMAT_NCHW}, {ge::DT_FLOAT16, ge::FORMAT_NCHW}},
                                 {{ge::DT_FLOAT16, ge::FORMAT_NCHW}});
    auto ctx = holder.GetContext<gert::TilingContext>();
    auto ori = MakeOriginAttr();
    ori.oriOutputH = 99;
    EXPECT_EQ(ShapeAttrSynthesisCheck(ori, MakeParamInfo(), ctx), ge::GRAPH_FAILED);
}

TEST_F(ConvArch35ExtraTest, ShapeAttrSynthesisCheckWo)
{
    auto holder = BuildSimpleCtx("Conv2DV2", {&x_, &w_}, {&y_},
                                 {{ge::DT_FLOAT16, ge::FORMAT_NCHW}, {ge::DT_FLOAT16, ge::FORMAT_NCHW}},
                                 {{ge::DT_FLOAT16, ge::FORMAT_NCHW}});
    auto ctx = holder.GetContext<gert::TilingContext>();
    auto ori = MakeOriginAttr();
    ori.oriOutputW = 99;
    EXPECT_EQ(ShapeAttrSynthesisCheck(ori, MakeParamInfo(), ctx), ge::GRAPH_FAILED);
}

TEST_F(ConvArch35ExtraTest, ShapeAttrSynthesisCheckDo)
{
    auto holder = BuildSimpleCtx("Conv2DV2", {&x_, &w_}, {&y_},
                                 {{ge::DT_FLOAT16, ge::FORMAT_NCDHW}, {ge::DT_FLOAT16, ge::FORMAT_NCDHW}},
                                 {{ge::DT_FLOAT16, ge::FORMAT_NCDHW}});
    auto ctx = holder.GetContext<gert::TilingContext>();
    auto ori = MakeOriginAttr();
    ori.oriOutputD = 99;
    EXPECT_EQ(ShapeAttrSynthesisCheck(ori, MakeParamInfo(), ctx), ge::GRAPH_FAILED);
}

TEST_F(ConvArch35ExtraTest, ShapeAttrSynthesisCheckGroupsNotDivisible)
{
    auto holder = BuildSimpleCtx("Conv2DV2", {&x_, &w_}, {&y_},
                                 {{ge::DT_FLOAT16, ge::FORMAT_NCHW}, {ge::DT_FLOAT16, ge::FORMAT_NCHW}},
                                 {{ge::DT_FLOAT16, ge::FORMAT_NCHW}});
    auto ctx = holder.GetContext<gert::TilingContext>();
    auto ori = MakeOriginAttr();
    ori.oriFmapC = 15;
    ori.oriGroups = 4;
    EXPECT_EQ(ShapeAttrSynthesisCheck(ori, MakeParamInfo(), ctx), ge::GRAPH_FAILED);
}

TEST_F(ConvArch35ExtraTest, ShapeAttrSynthesisCheckWeightNNotDivisible)
{
    auto holder = BuildSimpleCtx("Conv2DV2", {&x_, &w_}, {&y_},
                                 {{ge::DT_FLOAT16, ge::FORMAT_NCHW}, {ge::DT_FLOAT16, ge::FORMAT_NCHW}},
                                 {{ge::DT_FLOAT16, ge::FORMAT_NCHW}});
    auto ctx = holder.GetContext<gert::TilingContext>();
    auto ori = MakeOriginAttr();
    ori.oriGroups = 8;
    ori.oriFmapC = 16;
    ori.oriWeightN = 12; // 12 % 8 != 0
    EXPECT_EQ(ShapeAttrSynthesisCheck(ori, MakeParamInfo(), ctx), ge::GRAPH_FAILED);
}

TEST_F(ConvArch35ExtraTest, ShapeAttrSynthesisCheckFmapCNeWeightCxGroups)
{
    auto holder = BuildSimpleCtx("Conv2DV2", {&x_, &w_}, {&y_},
                                 {{ge::DT_FLOAT16, ge::FORMAT_NCHW}, {ge::DT_FLOAT16, ge::FORMAT_NCHW}},
                                 {{ge::DT_FLOAT16, ge::FORMAT_NCHW}});
    auto ctx = holder.GetContext<gert::TilingContext>();
    auto ori = MakeOriginAttr();
    ori.oriGroups = 2;
    ori.oriFmapC = 16;
    ori.oriWeightN = 16; // 16 % 2 == 0
    ori.oriWeightC = 16; // 16 * 2 != 16
    EXPECT_EQ(ShapeAttrSynthesisCheck(ori, MakeParamInfo(), ctx), ge::GRAPH_FAILED);
}

TEST_F(ConvArch35ExtraTest, ConvBaseC04L1SizeLimitsInHWSplitMode)
{
    auto holder = BuildSimpleCtx("Conv2DV2", {&x_, &w_}, {&y_},
                                 {{ge::DT_FLOAT16, ge::FORMAT_NCHW}, {ge::DT_FLOAT16, ge::FORMAT_NCHW}},
                                 {{ge::DT_FLOAT16, ge::FORMAT_NCHW}});
    auto ctx = holder.GetContext<gert::TilingContext>();
    ConvTilingParseInfo opInfo;
    opInfo.npuArch = Ops::Base::DAV_3510;
    opInfo.aicoreNum = 32;
    opInfo.l1Size = 0;
    ConvAscendcShapesInfo shapes;
    shapes.hi = 1; // exercises ConvInferWiL1 branch
    shapes.wi = 16;
    shapes.ho = 1;
    shapes.wo = 16;
    shapes.kh = 3;
    shapes.kw = 3;
    ConvAscendcDescInfo desc;
    desc.fMapDtype = ge::DT_FLOAT16;
    desc.weightDtype = ge::DT_FLOAT16;
    desc.biasDtype = ge::DT_FLOAT16;
    desc.outDtype = ge::DT_FLOAT16;
    ConvAscendcTilingFlag flag;
    ConvParamInfo param;
    ConvBase cb;
    cb.ConvBaseInit(shapes, desc, flag, param, ctx);
    cb.ConvBaseInitOpInfo(&opInfo);
    cb.convOpsConstParams_.m0 = 16;
    cb.convOpsConstParams_.k0 = 16;
    cb.convOpsConstParams_.n0 = 16;
    EXPECT_EQ(cb.CheckC04L1SizeLimitsInHWSplitMode(), ge::GRAPH_FAILED);
}

TEST_F(ConvArch35ExtraTest, GetConvParamsIdxWrongIdxListSize)
{
    std::vector<std::vector<size_t>> idx(1, std::vector<size_t>(4, 0));
    EXPECT_FALSE(GetConvParamsIdx({ge::FORMAT_NCHW}, idx));
}

TEST_F(ConvArch35ExtraTest, ConvBaseSetParams)
{
    ConvBase cb;
    cb.SetParams(3);
    EXPECT_EQ(cb.l2Rate_, 3u);
}

TEST_F(ConvArch35ExtraTest, ConvBaseKernelSplitL1LimitFailed)
{
    auto holder = BuildSimpleCtx("Conv2DV2", {&x_, &w_}, {&y_},
                                 {{ge::DT_FLOAT16, ge::FORMAT_NCHW}, {ge::DT_FLOAT16, ge::FORMAT_NCHW}},
                                 {{ge::DT_FLOAT16, ge::FORMAT_NCHW}});
    auto ctx = holder.GetContext<gert::TilingContext>();
    ConvTilingParseInfo opInfo;
    opInfo.npuArch = Ops::Base::DAV_3510;
    opInfo.aicoreNum = 32;
    opInfo.l1Size = 0;
    ConvAscendcShapesInfo shapes;
    shapes.hi = 16;
    shapes.wi = 16;
    shapes.ho = 16;
    shapes.wo = 16;
    shapes.kh = 3;
    shapes.kw = 3;
    ConvAscendcDescInfo desc;
    desc.fMapDtype = ge::DT_FLOAT16;
    desc.weightDtype = ge::DT_FLOAT16;
    desc.biasDtype = ge::DT_FLOAT16;
    desc.outDtype = ge::DT_FLOAT16;
    ConvAscendcTilingFlag flag;
    ConvParamInfo param;
    ConvBase cb;
    cb.ConvBaseInit(shapes, desc, flag, param, ctx);
    cb.ConvBaseInitOpInfo(&opInfo);
    cb.updatePlatformInfoFromOpInfo();
    cb.convOpsConstParams_.m0 = 16;
    cb.convOpsConstParams_.k0 = 16;
    cb.convOpsConstParams_.n0 = 16;
    EXPECT_EQ(cb.CheckKernelSplitL1SizeLimitsInHWSplitMode(), ge::GRAPH_FAILED);
}

TEST_F(ConvArch35ExtraTest, ConvBaseC04L1LimitInMsplitFailed)
{
    auto holder = BuildSimpleCtx("Conv2DV2", {&x_, &w_}, {&y_},
                                 {{ge::DT_FLOAT16, ge::FORMAT_NCHW}, {ge::DT_FLOAT16, ge::FORMAT_NCHW}},
                                 {{ge::DT_FLOAT16, ge::FORMAT_NCHW}});
    auto ctx = holder.GetContext<gert::TilingContext>();
    ConvTilingParseInfo opInfo;
    opInfo.npuArch = Ops::Base::DAV_3510;
    opInfo.aicoreNum = 32;
    opInfo.l1Size = 0;
    ConvAscendcShapesInfo shapes;
    shapes.hi = 16;
    shapes.wi = 16;
    shapes.ho = 16;
    shapes.wo = 16;
    shapes.kh = 3;
    shapes.kw = 3;
    ConvAscendcDescInfo desc;
    desc.fMapDtype = ge::DT_FLOAT16;
    desc.weightDtype = ge::DT_FLOAT16;
    desc.biasDtype = ge::DT_FLOAT16;
    desc.outDtype = ge::DT_FLOAT16;
    ConvAscendcTilingFlag flag;
    ConvParamInfo param;
    ConvBase cb;
    cb.ConvBaseInit(shapes, desc, flag, param, ctx);
    cb.ConvBaseInitOpInfo(&opInfo);
    cb.convOpsConstParams_.m0 = 16;
    cb.convOpsConstParams_.k0 = 16;
    cb.convOpsConstParams_.n0 = 16;
    EXPECT_EQ(cb.CheckC04L1SizeLimitsInMsplitMode(), ge::GRAPH_FAILED);
}

// ============================================================================
// HWmode helpers (conv_api_tiling_algorithm_HWmode.cpp)
// ============================================================================
TEST_F(ConvArch35ExtraTest, HWmodeSetHoL0ForC04)
{
    TestTilingBase t;
    InitBaseTiling(t);
    ConvTilingAlgorithmHWmode algo(&t);
    t.isC04Flag = true;
    t.shapeInfo.orgHi = 2;
    t.shapeInfo.orgWo = 8;
    algo.l0Params.woL0 = 3;
    algo.SetHoL0ForC04();
    EXPECT_EQ(algo.l0Params.hoL0, 1u);
}

TEST_F(ConvArch35ExtraTest, HWmodeUpdateL0TilingIndex5162HoBranch)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.platformInfo.npuArch = Ops::Base::DAV_5162;
    ConvTilingAlgorithmHWmode algo(&t);
    algo.l0TilingRange.nL0Range = {16};
    algo.l0TilingRange.woL0Range = {16};
    algo.l0TilingRange.hoL0Range = {16, 32};
    algo.l0Params.nL0Index = 0;
    algo.l0Params.woL0Index = 0;
    algo.l0Params.hoL0Index = 0;
    algo.isL0TilingKh = true;
    bool overflow = false;
    algo.UpdateL0TilingParamsIndex(overflow);
    EXPECT_FALSE(overflow);
    EXPECT_EQ(algo.l0Params.hoL0Index, 1u);
}

TEST_F(ConvArch35ExtraTest, HWmodeInitKL0SingleBufferKhTiling5162)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.platformInfo.npuArch = Ops::Base::DAV_5162;
    t.platformInfo.l0BSize = 16;
    t.shapeInfo.singleCi1 = 1;
    t.shapeInfo.orgkH = 1;
    t.shapeInfo.orgkW = 1;
    t.cubeInfo.k0 = 16;
    t.cubeInfo.n0 = 16;
    ConvTilingAlgorithmHWmode algo(&t);
    algo.dbValue.pbBL0 = 1;
    EXPECT_EQ(algo.InitKL0(), 16u);
    EXPECT_TRUE(algo.GetIsL0TilingKh());
}

TEST_F(ConvArch35ExtraTest, HWmodeCheckWoL0FullLoadC04)
{
    TestTilingBase t;
    InitBaseTiling(t);
    ConvTilingAlgorithmHWmode algo(&t);
    t.shapeInfo.singleWo = 4;
    t.platformInfo.l0ASize = 16;
    EXPECT_FALSE(algo.CheckWoL0FullLoadC04Mode());
    t.platformInfo.l0ASize = 1024;
    EXPECT_TRUE(algo.CheckWoL0FullLoadC04Mode());
}

TEST_F(ConvArch35ExtraTest, HWmodeGetFixpParamsL1MinLoadSize)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.cubeInfo.n0 = 16;
    t.shapeInfo.channelWiseCoeff = 2.0f;
    ConvTilingAlgorithmHWmode algo(&t);
    EXPECT_EQ(algo.GetFixpParamsL1MinLoadSize(), 64u);
}

TEST_F(ConvArch35ExtraTest, HWmodeCheckHoWoL1FullLoad)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.shapeInfo.singleHo = 4;
    t.shapeInfo.singleWo = 4;
    t.cubeInfo.m0 = 16;
    t.shapeInfo.singlekH = 3;
    t.shapeInfo.singlekW = 3;
    t.shapeInfo.orgHi = 16;
    t.shapeInfo.orgWi = 16;
    t.isDmaFlag = false;
    t.isKernelSplit = false;
    ConvTilingAlgorithmHWmode algo(&t);
    EXPECT_TRUE(algo.CheckHoWoL1FullLoad());

    t.shapeInfo.singleHo = 100000;
    t.shapeInfo.singleWo = 100000;
    EXPECT_FALSE(algo.CheckHoWoL1FullLoad());

    t.isDmaFlag = true;
    t.shapeInfo.singleHo = 40000;
    t.shapeInfo.singleWo = 1;
    t.cubeInfo.m0 = 1;
    t.shapeInfo.orgHi = 100000;
    EXPECT_FALSE(algo.CheckHoWoL1FullLoad());
}

TEST_F(ConvArch35ExtraTest, HWmodeIsBL1FullLoadFirst)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.platformInfo.abL1mte2BandWidthCof = 1;
    ConvTilingAlgorithmHWmode algo(&t);
    algo.l1TilingCalc.bL1MaxSize = 100;
    algo.l1TilingCalc.aL1MaxSize = 200;
    EXPECT_FALSE(algo.IsBL1FullLoadFirst());
    algo.l1TilingCalc.aL1MaxSize = 50;
    EXPECT_TRUE(algo.IsBL1FullLoadFirst());
}

TEST_F(ConvArch35ExtraTest, HWmodeInitABL1TilingMode)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.platformInfo.abL1mte2BandWidthCof = 1;
    t.platformInfo.l1Size = 1000;
    t.shapeInfo.singleHo = 4;
    t.shapeInfo.singleWo = 4;
    t.shapeInfo.singlekH = 3;
    t.shapeInfo.singlekW = 3;
    t.shapeInfo.singleCi1 = 1;
    t.cubeInfo.m0 = 16;
    t.cubeInfo.k0 = 16;
    t.cubeInfo.n0 = 16;
    t.isDmaFlag = false;
    t.isKernelSplit = false;
    ConvTilingAlgorithmHWmode algo(&t);
    algo.l1TilingCalc.aL1MaxSize = 900;
    algo.l1TilingCalc.bL1MaxSize = 500;
    algo.l1TilingCalc.biasL1MaxSize = 0;
    algo.l1TilingCalc.fixpParamsL1MaxSize = 0;
    algo.l1TilingCalc.bL1Minsize = 50;
    algo.l1TilingCalc.biasL1MinSize = 0;
    algo.l1TilingCalc.fixpParamsL1MinSize = 0;
    algo.InitABL1TilingMode();
    EXPECT_EQ(algo.l1Flags.abL1Mode, L1TilingMode::FULL_LOAD_AL1);

    algo.l1TilingCalc.aL1MaxSize = 5000;
    algo.l1TilingCalc.bL1MaxSize = 5000;
    algo.InitABL1TilingMode();
    EXPECT_EQ(algo.l1Flags.abL1Mode, L1TilingMode::NONE_FULL_LOAD);
}

TEST_F(ConvArch35ExtraTest, HWmodeCheckMinL1Tiling)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.hasBias = true;
    t.shapeInfo.singleWo = 8;
    t.shapeInfo.singlekH = 3;
    t.shapeInfo.singlekW = 3;
    t.shapeInfo.singleCi1 = 1;
    t.cubeInfo.m0 = 16;
    t.cubeInfo.k0 = 16;
    t.cubeInfo.n0 = 16;
    t.platformInfo.l1Size = 524288;
    ConvTilingAlgorithmHWmode algo(&t);
    EXPECT_EQ(algo.CheckMinL1Tiling(), 0);
    t.platformInfo.l1Size = 1;
    EXPECT_EQ(algo.CheckMinL1Tiling(), -1);
}

TEST_F(ConvArch35ExtraTest, HWmodeGetCaseStatusAndUbDecision)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.isC04Flag = true;
    t.shapeInfo.orgHi = 2;
    t.isScaleBiasInUb = true;
    t.descInfo.biasType.dtype = ConvDtype::FLOAT32;
    ConvTilingAlgorithmHWmode algo(&t);
    algo.GetCaseStatus();
    EXPECT_TRUE(algo.l1Flags.isWoL1MustFullLoadFlagC04);

    algo.l0Params.woL0 = 16;
    algo.l0Params.hoL0 = 1;
    algo.l0Params.nL0 = 16;
    t.platformInfo.ubSize = 1024 * 1024;
    t.platformInfo.aivPerAic = 2;
    algo.ScaleBiasUbTilingDecision();
    EXPECT_EQ(t.ubTilingInfo.mUb, 8u);
    EXPECT_EQ(t.ubTilingInfo.nUb, 16u);

    algo.l0Params.hoL0 = 2;
    t.platformInfo.ubSize = 1;
    algo.ScaleBiasUbTilingDecision();
    EXPECT_EQ(t.ubTilingInfo.mUb, 0u);
}

// ============================================================================
// Mmode helpers (conv_api_tiling_algorithm_Mmode.cpp)
// ============================================================================
TEST_F(ConvArch35ExtraTest, MmodeCheckMinL1TilingZeroDiv)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.shapeInfo.orgWo = 0;
    ConvTilingAlgorithmMmode algo(&t);
    EXPECT_FALSE(algo.CheckMinL1Tiling());
}

TEST_F(ConvArch35ExtraTest, MmodeCheckMinL1TilingOverflow)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.hasBias = true;
    t.shapeInfo.orgWo = 16;
    t.shapeInfo.orgHo = 16;
    t.shapeInfo.singlekH = 3;
    t.shapeInfo.singlekW = 3;
    t.shapeInfo.singleCi1 = 1;
    t.cubeInfo.m0 = 16;
    t.cubeInfo.k0 = 16;
    t.cubeInfo.n0 = 16;
    t.platformInfo.l1Size = 524288;
    ConvTilingAlgorithmMmode algo(&t);
    EXPECT_TRUE(algo.CheckMinL1Tiling());
    t.platformInfo.l1Size = 1;
    EXPECT_FALSE(algo.CheckMinL1Tiling());
}

TEST_F(ConvArch35ExtraTest, MmodeInitCalcL1FullLoadC04Nhwc1x1)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.isC04Flag = true;
    t.descInfo.fMapType.format = ConvFormat::NHWC;
    t.shapeInfo.orgkH = 1;
    t.shapeInfo.orgkW = 1;
    t.shapeInfo.singlekH = 1;
    t.shapeInfo.singlekW = 1;
    t.shapeInfo.singleM = 16;
    t.shapeInfo.orgWo = 16;
    t.shapeInfo.orgHo = 16;
    t.shapeInfo.singlekD = 1;
    t.shapeInfo.singleCi1 = 1;
    t.cubeInfo.k0 = 16;
    t.cubeInfo.n0 = 16;
    ConvTilingAlgorithmMmode algo(&t);
    EXPECT_EQ(algo.InitCalcL1FullLoadParams(), 0);
}

TEST_F(ConvArch35ExtraTest, MmodeWeightFullLoadPredicates)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.platformInfo.abL1mte2BandWidthCof = 1;
    t.platformInfo.l1Size = 1000;
    ConvTilingAlgorithmMmode algo(&t);
    algo.l1TilingCalc.fmapFullLoadL1Size = 100;
    algo.l1TilingCalc.weightFullLoadL1Size = 100;
    algo.l1TilingCalc.fmapMinLoadL1Size = 50;
    algo.l1TilingCalc.biasMinLoadL1Size = 0;
    algo.l1TilingCalc.fixpMinLoadL1Size = 0;
    EXPECT_TRUE(algo.IsWeightFullLoadDominant());
    EXPECT_TRUE(algo.IsWeightFullLoadPossible());
    algo.l1TilingCalc.weightFullLoadL1Size = 2000;
    EXPECT_FALSE(algo.IsWeightFullLoadPossible());
}

TEST_F(ConvArch35ExtraTest, MmodeScaleBiasUbTilingDecision)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.isScaleBiasInUb = true;
    t.descInfo.biasType.dtype = ConvDtype::FLOAT32;
    t.platformInfo.aivPerAic = 2;
    t.platformInfo.ubSize = 1024 * 1024;
    ConvTilingAlgorithmMmode algo(&t);
    algo.l0TilingParams.mL0 = 16;
    algo.l0TilingParams.nL0 = 16;
    algo.ScaleBiasUbTilingDecision();
    EXPECT_EQ(t.ubTilingInfo.mUb, 8u);
    EXPECT_EQ(t.ubTilingInfo.nUb, 16u);

    t.platformInfo.ubSize = 1;
    algo.ScaleBiasUbTilingDecision();
    EXPECT_EQ(t.ubTilingInfo.mUb, 0u);
}

TEST_F(ConvArch35ExtraTest, MmodeFmapL1FullLoadIterNbl1Loop)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.platformInfo.l1Size = 1024 * 1024;
    t.hasBias = false;
    t.shapeInfo.orgWo = 16;
    t.shapeInfo.orgHo = 16;
    t.shapeInfo.orgHi = 16;
    t.shapeInfo.orgWi = 16;
    t.shapeInfo.singlekH = 3;
    t.shapeInfo.singlekW = 3;
    t.shapeInfo.singleCi1 = 1;
    t.cubeInfo.k0 = 16;
    t.cubeInfo.n0 = 16;
    ConvTilingAlgorithmMmode algo(&t);
    algo.l1TilingRange.kAL1Range = {16};
    algo.l1TilingRange.kBL1Range = {16};
    algo.l1TilingRange.nBL1ValueRange = {16};
    algo.l1TilingRange.mAL1ValueRange = {16};
    algo.l1TilingIdx.kAL1Idx = 0;
    algo.l1TilingIdx.kBL1Idx = 0;
    algo.l1TilingIdx.nBL1Idx = 0;
    algo.l1TilingIdx.mAL1Idx = 0;
    algo.l0TilingParams.nL0 = 16;
    algo.l1TilingFlag.isFixpFullLoad = false;
    algo.l1TilingFlag.isBiasFullLoad = false;
    algo.l1TilingFlag.abL1Mode = L1TilingMode::INVALID;
    algo.dbValue.pbAL1 = 1;
    algo.dbValue.pbBL1 = 1;
    algo.FmapL1FullLoadIter();
    EXPECT_EQ(algo.l1TilingIdx.nBL1Idx, 0u);
}

// ============================================================================
// Basic-block static candidate helpers (conv_basic_block.cpp)
// ============================================================================
TEST(ConvBasicBlockExtraStatic, GenerateCandidatesInvalid)
{
    auto candidates = ConvBasicBlock::GenerateCandidates(0, 1, 0, 0, 0, "Conv2DV2");
    EXPECT_NE(candidates.find({0, 0}), candidates.end());
}

TEST(ConvBasicBlockExtraStatic, GenerateCandidatesGcdBranch)
{
    auto candidates = ConvBasicBlock::GenerateCandidates(4, 4, 1, 2, 2, "Conv2DV2");
    EXPECT_FALSE(candidates.empty());
}

TEST(ConvBasicBlockExtraStatic, GenerateSingleCandidateCaseCommonZeroDim)
{
    std::unordered_set<std::pair<uint32_t, uint32_t>, BBPairHash> candidates;
    ConvBasicBlock::GenerateSingleCandidateCaseCommon(4, 0, 4, candidates, "Conv2DV2");
    EXPECT_TRUE(candidates.empty());
}

// ============================================================================
// Small header helpers
// ============================================================================
TEST(ConvArch35HeaderExtra, FeatureFlagEnumToString)
{
    EXPECT_EQ(std::string(FeatureFlagEnumToString(ConvAscendcFeatureFlag::IS_DMA_FLAG)), "IS_DMA_FLAG");
    EXPECT_EQ(std::string(FeatureFlagEnumToString(ConvAscendcFeatureFlag::INVALID)), "INVALID");
}

TEST(ConvArch35HeaderExtra, CubeMknMapOutOfRangeIndex) { EXPECT_NE(CUBE_MKN_MAP.GetMKN(ConvDtype::FLOAT16, 99), 0); }

TEST(ConvArch35HeaderExtra, Conv3DAPIStrategyDefaults)
{
    Conv3DAPIStrategy strategy;
    EXPECT_EQ(strategy.ValidateAndAdjustKL1(16, 0), 16u);
    EXPECT_EQ(strategy.ValidateAndAdjustKL1(0, 2), 0u);
    EXPECT_EQ(strategy.CalcDinFromCinSlice(0, 16), 1u);
}

// ============================================================================
// Conv3D basic block strategy and BBmode construction
// ============================================================================
namespace {

struct StrategyEnv {
    ConvAscendcShapesInfo sh;
    ConvAscendcDescInfo desc;
    ConvAscendcAttrInfo attr;
    ConvOpsConstParams constP;
    ConvAscendcTilingFlag flag;
    PlatformInfo plat;
    ConvOriGroupInfo ori;
    ConvOptGroupInfo opt;
    FixpipeInfo fixp;

    StrategyEnv()
    {
        sh.batch = 1;
        sh.dout = 2;
        sh.di = 1;
        sh.ho = 8;
        sh.wo = 8;
        sh.hi = 8;
        sh.wi = 8;
        sh.co = 16;
        sh.ci = 16;
        sh.kd = 3;
        sh.kh = 3;
        sh.kw = 3;
        desc.fMapDtype = ge::DT_FLOAT16;
        desc.outDtype = ge::DT_FLOAT16;
        desc.weightDtype = ge::DT_FLOAT16;
        attr.groups = 1;
        constP.m0 = 16;
        constP.k0 = 16;
        constP.n0 = 16;
        flag.convGroupType = ConvGroupType::NORMAL_CONV;
        plat = MakeArch35Platform();
    }
};

} // namespace

TEST_F(ConvArch35ExtraTest, Conv3DBasicBlockStrategySimpleOverrides)
{
    StrategyEnv env;
    TestTilingBase t;
    InitBaseTiling(t);
    BBCommonParams params{env.sh,   env.desc, env.attr,  env.constP, env.flag, ConvAscendcFeatureFlag::IS_LOAD3D_FLAG,
                          env.plat, 32u,      524288ULL, 262144ULL,  env.ori,  env.opt,
                          env.fixp, &t,       false,     1u};
    Conv3DBasicBlockStrategy strategy;
    Tuple3Hash h;
    EXPECT_EQ(h(std::make_tuple(1u, 2u, 3u)),
              std::hash<uint32_t>()(1u) ^ std::hash<uint32_t>()(2u) ^ std::hash<uint32_t>()(3u));
    EXPECT_EQ(strategy.GetDoCut(params), 2u);
    EXPECT_TRUE(strategy.ShouldSkipBasicBlock(params)); // non-9201 arch skips
    BasicBlockInfo bb = MakeValidBBInfo();
    bb.mTile = 16;
    bb.nTile = 16;
    EXPECT_EQ(strategy.GetFwCutForGroup(params, bb), 2u * 4u * 1u);
}

TEST_F(ConvArch35ExtraTest, Conv3DBasicBlockStrategyAdjustMnTile)
{
    StrategyEnv env;
    TestTilingBase t;
    InitBaseTiling(t);
    env.plat.npuArch = Ops::Base::DAV_3510;
    BBCommonParams params{env.sh,   env.desc, env.attr,  env.constP, env.flag, ConvAscendcFeatureFlag::IS_LOAD3D_FLAG,
                          env.plat, 1u,       524288ULL, 262144ULL,  env.ori,  env.opt,
                          env.fixp, &t,       false,     1u};
    Conv3DBasicBlockStrategy strategy;
    BasicBlockInfo bb = MakeValidBBInfo();
    bb.mCut = 64;
    bb.nTile = 16;
    bb.nDim = 2;
    bb.doCut = 2;
    env.sh.kh = 1;
    env.sh.kw = 1;
    EXPECT_FALSE(strategy.ShouldAdjustMnTile(params, bb));
    env.sh.kh = 3;
    EXPECT_TRUE(strategy.ShouldAdjustMnTile(params, bb));
}

TEST_F(ConvArch35ExtraTest, Conv3DBasicBlockStrategyBatchMDimAndOutputShape)
{
    StrategyEnv env;
    TestTilingBase t;
    InitBaseTiling(t);
    BBCommonParams params{env.sh,   env.desc, env.attr,  env.constP, env.flag, ConvAscendcFeatureFlag::IS_LOAD3D_FLAG,
                          env.plat, 32u,      524288ULL, 262144ULL,  env.ori,  env.opt,
                          env.fixp, &t,       false,     1u};
    Conv3DBasicBlockStrategy strategy;
    BasicBlockInfo bb = MakeValidBBInfo();
    bb.fDim = 1;
    bb.doCut = 2;
    bb.doDim = 0;
    bb.batchDim = 0;
    strategy.ExecuteBatchMDimDecision(params, bb);
    EXPECT_EQ(bb.batchDim, 1u);
    EXPECT_EQ(bb.doDim, 1u);

    bb.doDim = 1;
    bb.batchDim = 1;
    strategy.SetCandidateSingleOutputShape(params, bb, 1);
    EXPECT_EQ(t.shapeInfo.singleCo, 16);
    EXPECT_EQ(t.shapeInfo.singleDo, 2);
}

TEST_F(ConvArch35ExtraTest, Conv3DBasicBlockStrategyBatchMDimCandidatesFallback)
{
    StrategyEnv env;
    TestTilingBase t;
    InitBaseTiling(t);
    env.sh.ho = 0;
    env.sh.wo = 0;
    env.sh.dout = 1;
    BBCommonParams params{env.sh,   env.desc, env.attr,  env.constP, env.flag, ConvAscendcFeatureFlag::IS_LOAD3D_FLAG,
                          env.plat, 32u,      524288ULL, 262144ULL,  env.ori,  env.opt,
                          env.fixp, &t,       false,     1u};
    Conv3DBasicBlockStrategy strategy;
    BasicBlockInfo bb = MakeValidBBInfo();
    bb.fDim = 1;
    auto candidates = strategy.Generate3DBatchMDimCandidates(params, bb);
    EXPECT_FALSE(candidates.empty());
}

TEST_F(ConvArch35ExtraTest, BBmodeConstructInitializesStrategyMapAndBinds)
{
    TestTilingBase t;
    InitBaseTiling(t);
    BasicBlockInfo bb = MakeValidBBInfo();
    auto strategy = std::make_shared<ConvAPIStrategy>();
    ConvTilingAlgorithmBBmode algo(&t, bb, strategy);
    EXPECT_NE(algo.basicBlockInfoPtr, nullptr);
}

TEST_F(ConvArch35ExtraTest, Conv3DAPIStrategyWithBoundBbMode)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.shapeInfo.orgkD = 2;
    BasicBlockInfo bb = MakeValidBBInfo();
    ConvTilingAlgorithmBBmode algo(&t, bb);
    auto strategy = std::make_shared<Conv3DAPIStrategy>();
    strategy->Bind(&algo);
    EXPECT_EQ(strategy->ValidateAndAdjustKL1(16, 2), 16u);
    EXPECT_EQ(strategy->CalcDinFromCinSlice(100, 16), 2u);
}

TEST_F(ConvArch35ExtraTest, SetSingleOutputShapeCoMBatchHelper)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.SetSingleOutputShapeCoMBatch(16, 32, 1);
    EXPECT_EQ(t.shapeInfo.singleCo, 16);
    EXPECT_EQ(t.shapeInfo.singleM, 32);
    EXPECT_EQ(t.shapeInfo.singleBatch, 1);
    t.SetSingleOutputShapeCoDoMBatch(16, 2, 32, 1);
    EXPECT_EQ(t.shapeInfo.singleDo, 2);
}

TEST_F(ConvArch35ExtraTest, IsDav920ArchAndMknOutOfRange)
{
    EXPECT_TRUE(IsDAV920Arch(NpuArch::DAV_9201));
    EXPECT_FALSE(IsDAV920Arch(NpuArch::DAV_3510));
    EXPECT_EQ(CUBE_MKN_MAP.GetMKN(ConvDtype::FLOAT16, 99), optiling::conv_ops_tiling::MKN_VALUE_DEFAULT);
}

TEST_F(ConvArch35ExtraTest, ConvInputArgsEqualityAllFields)
{
    ConvInputArgs a;
    ConvInputArgs b;
    EXPECT_TRUE(a == b);
    b.dual_output = 1;
    EXPECT_FALSE(a == b);
    b.dual_output = 0;
    b.quantMode1 = 1;
    EXPECT_FALSE(a == b);
}

// ============================================================================
// HWmode second batch: 5162 InitPingPong, L1 iterators, full-load predicates
// ============================================================================
TEST_F(ConvArch35ExtraTest, HWmodeCalcL0Conv5162KhConvBinarySearch)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.platformInfo.npuArch = Ops::Base::DAV_5162;
    t.platformInfo.l0BSize = 1;
    t.shapeInfo.orgkH = 3;
    t.shapeInfo.orgkW = 3;
    t.cubeInfo.k0 = 16;
    ConvTilingAlgorithmHWmode algo(&t);
    algo.l0Params.nL0 = 16;
    EXPECT_EQ(algo.CalcL0Conv(), -1);
    EXPECT_EQ(t.l0TilingInfo.khConv, 0u);
}

TEST_F(ConvArch35ExtraTest, HWmodeIterKAL1Branches)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.shapeInfo.singlekD = 2;
    ConvTilingAlgorithmHWmode algo(&t);
    algo.l1TilingRange.kAL1StrictRange = {16, 32};
    uint64_t kAL1 = 0;

    t.platformInfo.l1Size = 3000;
    algo.IterKAL1(kAL1, 16, 1, 8, 16);
    EXPECT_EQ(kAL1, 32u);

    t.platformInfo.l1Size = 2000;
    algo.IterKAL1(kAL1, 16, 1, 8, 16);
    EXPECT_EQ(kAL1, 16u);

    t.platformInfo.l1Size = 0;
    algo.IterKAL1(kAL1, 16, 1, 8, 16);
    EXPECT_EQ(kAL1, 0u);

    t.isC04Flag = true;
    algo.l1TilingInit.kAL1Init = 48;
    algo.IterKAL1(kAL1, 16, 1, 8, 16);
    EXPECT_EQ(kAL1, 48u);
}

TEST_F(ConvArch35ExtraTest, HWmodeIterKBL1AndIterNBL1Branches)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.shapeInfo.singlekD = 2;
    ConvTilingAlgorithmHWmode algo(&t);
    algo.l1TilingRange.kBL1StrictRange = {16, 32};
    algo.l1TilingRange.nBL1StrictRange = {16, 32};
    algo.l1TilingCalc.nBL1MaxSize = 16;

    uint64_t kBL1 = 0;
    t.platformInfo.l1Size = 1800;
    algo.IterKBL1(16, kBL1, 1, 8, 16);
    EXPECT_EQ(kBL1, 16u);

    t.platformInfo.l1Size = 0;
    algo.IterKBL1(16, kBL1, 1, 8, 16);
    EXPECT_EQ(kBL1, 0u);

    t.isC04Flag = true;
    algo.l1TilingInit.kBL1Init = 32;
    algo.IterKBL1(16, kBL1, 1, 8, 16);
    EXPECT_EQ(kBL1, 32u);

    t.isC04Flag = false;
    uint64_t nBL1 = 0;
    t.platformInfo.l1Size = 1800;
    algo.IterNBL1(16, 16, 1, 8, nBL1);
    EXPECT_EQ(nBL1, 16u);
    EXPECT_TRUE(algo.l1Flags.isBiasFullLoad);

    t.platformInfo.l1Size = 0;
    algo.IterNBL1(16, 16, 1, 8, nBL1);
    EXPECT_EQ(nBL1, 0u);
}

TEST_F(ConvArch35ExtraTest, HWmodeIterHoWoAL1Branches)
{
    TestTilingBase t;
    InitBaseTiling(t);
    ConvTilingAlgorithmHWmode algo(&t);
    algo.l1TilingRange.hoAL1StrictRange = {1, 4};
    algo.l1TilingRange.woAL1StrictRange = {8, 16};
    conv_tiling_algo_hw::L1TilingParams inputTiling;
    inputTiling.kAL1 = 16;
    inputTiling.kBL1 = 16;
    inputTiling.nBL1 = 16;

    uint64_t hoAL1 = 0;
    uint64_t woAL1 = 0;
    t.platformInfo.l1Size = 1800;
    algo.IterHoWoAL1(16, 16, hoAL1, woAL1, 16);
    EXPECT_EQ(hoAL1, 1u);
    EXPECT_EQ(woAL1, 8u);

    t.platformInfo.l1Size = 0;
    algo.IterHoWoAL1(16, 16, hoAL1, woAL1, 16);
    EXPECT_EQ(hoAL1, 0u);
    EXPECT_EQ(woAL1, 0u);
}

TEST_F(ConvArch35ExtraTest, HWmodeFullLoadPredicates)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.platformInfo.abL1mte2BandWidthCof = 1;
    ConvTilingAlgorithmHWmode algo(&t);
    algo.l1TilingCalc.kAL1MaxSize = 32;
    algo.l1TilingCalc.kBL1MaxSize = 32;
    t.shapeInfo.singleHo = 4;
    t.shapeInfo.singleWo = 4;
    t.shapeInfo.singleCo = 16;
    EXPECT_TRUE(algo.IsAL1FullFload(4, 4, 32));
    EXPECT_FALSE(algo.IsAL1FullFload(2, 4, 32));
    EXPECT_TRUE(algo.IsBL1FullFload(16, 32));
    EXPECT_FALSE(algo.IsBL1FullFload(8, 32));
    algo.l1TilingCalc.aL1MaxSize = 32;
    algo.l1TilingCalc.bL1MaxSize = 64;
    EXPECT_TRUE(algo.IsKBL1FullLoadFirst());
    algo.l1TilingCalc.aL1MaxSize = 128;
    EXPECT_FALSE(algo.IsKBL1FullLoadFirst());
}

// ============================================================================
// BBmode second batch: UB decision, strategy predicates, L0 double buffer, GetKL0
// ============================================================================
TEST_F(ConvArch35ExtraTest, BBmodeScaleBiasUbTilingDecision)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.isScaleBiasInUb = true;
    t.descInfo.biasType.dtype = ConvDtype::FLOAT32;
    t.platformInfo.ubSize = 1024 * 1024;
    t.platformInfo.aivPerAic = 2;
    BasicBlockInfo bb = MakeValidBBInfo();
    bb.mTile = 16;
    bb.nTile = 16;
    ConvTilingAlgorithmBBmode algo(&t, bb);
    algo.ScaleBiasUbTilingDecision();
    EXPECT_EQ(t.ubTilingInfo.mUb, 8u);
    EXPECT_EQ(t.ubTilingInfo.nUb, 16u);

    t.platformInfo.ubSize = 1;
    algo.ScaleBiasUbTilingDecision();
    EXPECT_EQ(t.ubTilingInfo.mUb, 0u);
}

TEST_F(ConvArch35ExtraTest, BBmodeStrategyHelpers)
{
    TestTilingBase t;
    InitBaseTiling(t);
    BasicBlockInfo bb = MakeValidBBInfo();
    bb.nDim = 3;
    bb.fDim = 2;
    bb.mIn = 16;
    bb.nTile = 8;
    ConvTilingAlgorithmBBmode algo(&t, bb);
    algo.GetL1LoadStrategyOneInputFullLoad();
    EXPECT_EQ(algo.mRepeats, 3u);
    EXPECT_EQ(algo.nRepeats, 2u);

    algo.multiM = 2;
    algo.multiN = 2;
    ConvTilingAlgorithmBBmode::KFullLoadAndMOrNFullLoad strategyK;
    strategyK.GetL1LoadTilingWithoutFullLoad(&algo);
    EXPECT_EQ(algo.l1TilingParams.mAL1Value, 16u);
    EXPECT_EQ(algo.l1TilingParams.nBL1Value, 8u);
}

TEST_F(ConvArch35ExtraTest, BBmodeKAndNoneFullLoadInnerBatch)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.enableInnerBatch = true;
    t.innerBatch = 1;
    t.platformInfo.l1Size = 1024 * 1024;
    t.shapeInfo.orgHo = 16;
    t.shapeInfo.orgWo = 16;
    t.cubeInfo.m0 = 16;
    t.shapeInfo.singleCi1 = 1;
    t.shapeInfo.singlekH = 3;
    t.shapeInfo.singlekW = 3;
    t.cubeInfo.k0 = 16;
    BasicBlockInfo bb = MakeValidBBInfo();
    bb.mAl1FullLoad = true;
    bb.nBl1FullLoad = true;
    bb.doCut = 2;
    bb.batch = 1;
    bb.mTile = 16;
    bb.mCut = 4;
    bb.nTile = 16;
    bb.nDim = 1;
    ConvTilingAlgorithmBBmode algo(&t, bb);
    algo.availableL1Size = 1024 * 1024;
    ConvTilingAlgorithmBBmode::KAndNoneFullLoad strategy;
    EXPECT_TRUE(strategy.GetL1LoadStrategy(&algo));
    EXPECT_EQ(algo.nRepeats, 16u);
}

TEST_F(ConvArch35ExtraTest, BBmodeCheckL0CDoubleBufferFullLoad)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.platformInfo.npuArch = Ops::Base::DAV_9201;
    t.platformInfo.l0CSize = 262144;
    t.shapeInfo.singlekD = 1;
    t.shapeInfo.singleCi1 = 1;
    t.cubeInfo.k0 = 16;
    t.shapeInfo.singlekH = 3;
    t.shapeInfo.singlekW = 3;
    t.shapeInfo.singleM = 16;
    t.shapeInfo.singleCo = 16;
    t.shapeInfo.singleBatch = 1;
    t.innerBatch = 1;
    BasicBlockInfo bb = MakeValidBBInfo();
    bb.mTile = 16;
    bb.nTile = 16;
    bb.kTile = 144;
    ConvTilingAlgorithmBBmode algo(&t, bb);
    algo.dbValue.pbAL0 = 2;
    algo.dbValue.pbBL0 = 2;
    t.l1TilingInfo.iterateMNOrder = IterateMNOrder::ITER_M_FST;
    algo.CheckL0CDoubleBuffer();
    EXPECT_EQ(algo.dbValue.pbAL0, 1u);

    // singleM/singleCo larger than L0 tile: L0 pingpong decided by iterateMNOrder
    t.shapeInfo.singleM = 32;
    t.shapeInfo.singleCo = 32;
    algo.dbValue.pbAL0 = 2;
    algo.dbValue.pbBL0 = 2;
    t.l1TilingInfo.iterateMNOrder = IterateMNOrder::ITER_M_FST;
    algo.CheckL0CDoubleBuffer();
    EXPECT_EQ(algo.dbValue.pbBL0, 1u);

    algo.dbValue.pbAL0 = 2;
    algo.dbValue.pbBL0 = 2;
    t.l1TilingInfo.iterateMNOrder = IterateMNOrder::ITER_N_FST;
    algo.CheckL0CDoubleBuffer();
    EXPECT_EQ(algo.dbValue.pbAL0, 1u);

    algo.dbValue.pbAL0 = 1;
    algo.dbValue.pbBL0 = 2;
    t.l1TilingInfo.iterateMNOrder = IterateMNOrder::ITER_N_FST;
    algo.CheckL0CDoubleBuffer();
    EXPECT_EQ(t.l1TilingInfo.iterateMNOrder, IterateMNOrder::ITER_N_FST);
}

TEST_F(ConvArch35ExtraTest, BBmodeEvalL0MNTileCandidateInnerBatch)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.enableInnerBatch = true;
    t.innerBatch = 1;
    t.shapeInfo.singleBatch = 1;
    t.shapeInfo.singlekD = 1;
    t.shapeInfo.singleCi1 = 1;
    t.cubeInfo.k0 = 16;
    t.shapeInfo.singlekH = 3;
    t.shapeInfo.singlekW = 3;
    t.shapeInfo.singleM = 16;
    t.shapeInfo.singleCo = 16;
    BasicBlockInfo bb = MakeValidBBInfo();
    bb.kTile = 144;
    bb.mTile = 16;
    bb.nTile = 16;
    ConvTilingAlgorithmBBmode algo(&t, bb);
    L0MNTileEvalResult result;
    EXPECT_TRUE(algo.EvalL0MNTileCandidate(16, 16, result));
    EXPECT_EQ(result.pbAL0, 1u);
}

TEST_F(ConvArch35ExtraTest, BBmodeGetKABFullLoadL1TilingParamsBranches)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.enableInnerBatch = true;
    t.innerBatch = 1;
    t.shapeInfo.singleBatch = 4;
    t.shapeInfo.orgDi = 1;
    t.shapeInfo.orgHi = 16;
    t.shapeInfo.orgWi = 16;
    t.shapeInfo.orgkH = 3;
    t.shapeInfo.orgkW = 3;
    t.shapeInfo.singleCo = 16;
    t.cubeInfo.k0 = 16;
    t.cubeInfo.n0 = 16;
    t.shapeInfo.singleCi = 16;
    t.shapeInfo.singleCi1 = 1;
    BasicBlockInfo bb = MakeValidBBInfo();
    bb.fDim = 2;
    bb.nDim = 2;
    bb.batch = 1;
    bb.mCut = 2;
    bb.nCut = 2;
    ConvTilingAlgorithmBBmode algo(&t, bb);
    bb.mAl1FullLoad = true;
    bb.nBl1FullLoad = true;
    algo.GetKABFullLoadL1TilingParams();
    EXPECT_EQ(algo.dbValue.pbAL1, 2u);

    bb.mAl1FullLoad = true;
    bb.nBl1FullLoad = false;
    algo.GetKABFullLoadL1TilingParams();
    EXPECT_EQ(algo.dbValue.pbAL1, 2u);

    bb.mAl1FullLoad = false;
    bb.nBl1FullLoad = true;
    algo.GetKABFullLoadL1TilingParams();
    EXPECT_EQ(algo.dbValue.pbBL1, 1u);

    bb.mAl1FullLoad = false;
    bb.nBl1FullLoad = false;
    algo.GetKABFullLoadL1TilingParams();
    EXPECT_TRUE(bb.iterateMNOrder == IterateMNOrder::ITER_M_FST || bb.iterateMNOrder == IterateMNOrder::ITER_N_FST);
}

TEST_F(ConvArch35ExtraTest, BBmodeAOrBFullLoadL1TilingBranches)
{
    TestTilingBase t;
    InitBaseTiling(t);
    BasicBlockInfo bb = MakeValidBBInfo();
    bb.mCut = 4;
    bb.mDim = 1;
    bb.nCut = 4;
    bb.nDim = 1;
    bb.iterateMNOrder = IterateMNOrder::ITER_N_FST;
    ConvTilingAlgorithmBBmode algo(&t, bb);
    ConvTilingAlgorithmBBmode::KFullLoadAndMOrNFullLoad strategyK;
    algo.availableL1Size = 1000;

    // N_FST fmap full load branch: singleBBFmap + 2*weightMultix1 <= available
    EXPECT_TRUE(strategyK.GetAOrBFullLoadL1TilingParams(&algo, 100, 100, 700, 700));
    // N_FST weight full load branch: 2*fmapMultix1 + singleBBWeight <= available
    EXPECT_TRUE(strategyK.GetAOrBFullLoadL1TilingParams(&algo, 100, 200, 700, 700));
    // M_FST weight full load branch
    bb.iterateMNOrder = IterateMNOrder::ITER_M_FST;
    EXPECT_TRUE(strategyK.GetAOrBFullLoadL1TilingParams(&algo, 100, 200, 700, 700));
    // M_FST fmap full load branch
    EXPECT_TRUE(strategyK.GetAOrBFullLoadL1TilingParams(&algo, 100, 100, 700, 700));
    // none full load: neither fmap nor weight full load fits -> GetAOrB returns false
    EXPECT_FALSE(strategyK.GetAOrBFullLoadL1TilingParams(&algo, 400, 400, 700, 700));
    // all full load
    EXPECT_TRUE(strategyK.GetAOrBFullLoadL1TilingParams(&algo, 100, 100, 300, 300));
}

TEST_F(ConvArch35ExtraTest, BBmodeNoneFullLoadL1TilingParams)
{
    TestTilingBase t;
    InitBaseTiling(t);
    BasicBlockInfo bb = MakeValidBBInfo();
    ConvTilingAlgorithmBBmode algo(&t, bb);
    ConvTilingAlgorithmBBmode::KFullLoadAndMOrNFullLoad strategyK;
    algo.availableL1Size = 1000;
    EXPECT_TRUE(strategyK.GetNoneFullLoadL1TilingParams(&algo, 100, 100));
    algo.availableL1Size = 300;
    EXPECT_TRUE(strategyK.GetNoneFullLoadL1TilingParams(&algo, 100, 100));
    EXPECT_TRUE(algo.aL1DBNeedClose);
    algo.availableL1Size = 100;
    EXPECT_FALSE(strategyK.GetNoneFullLoadL1TilingParams(&algo, 100, 100));

    // GetL1LoadTilingParams: AOrB full-load fails, falls back to none-full-load
    TestTilingBase t2;
    InitBaseTiling(t2);
    BasicBlockInfo bb2 = MakeValidBBInfo();
    bb2.mCut = 4;
    bb2.mDim = 1;
    bb2.nCut = 1;
    bb2.nDim = 1;
    bb2.mIn = 16;
    bb2.nTile = 16;
    ConvTilingAlgorithmBBmode algo2(&t2, bb2);
    algo2.availableL1Size = 5200;
    ConvTilingAlgorithmBBmode::KFullLoadAndMOrNFullLoad strategyK2;
    EXPECT_TRUE(strategyK2.GetL1LoadTilingParams(&algo2));
}

TEST_F(ConvArch35ExtraTest, BBmodeMultiLoadKL1Branches)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.shapeInfo.singlekH = 3;
    t.shapeInfo.singlekW = 3;
    t.shapeInfo.orgkH = 0;
    t.shapeInfo.orgkW = 0;
    t.innerBatch = 1;
    t.shapeInfo.singleCi = 16;
    t.cubeInfo.k0 = 16;
    BasicBlockInfo bb = MakeValidBBInfo();
    ConvTilingAlgorithmBBmode algo(&t, bb);
    ConvTilingAlgorithmBBmode::KAllSplit strategy;
    algo.l1TilingParams.kBL1 = 16;
    algo.l1TilingParams.nBL1Value = 16;
    algo.dbValue.pbBL1 = 2;
    algo.weightL1FullLoadSize = 0;
    algo.availableL1Size = 100;
    EXPECT_FALSE(strategy.MultiLoadKL1(&algo, Kl1MultiAxis::KBL1));

    // KAL1 branch with DB on and kStartPos limit exceeded
    algo.l1TilingParams.kAL1 = 65536;
    algo.l1TilingParams.mAL1Value = 16;
    algo.dbValue.pbAL1 = 2;
    algo.fmapL1FullLoadSize = -1;
    algo.availableL1Size = 100;
    t.shapeInfo.orgkH = 3;
    t.shapeInfo.orgkW = 3;
    EXPECT_FALSE(strategy.MultiLoadKL1(&algo, Kl1MultiAxis::KAL1));
}

TEST_F(ConvArch35ExtraTest, BBmodeKAllSplitGetCinL1AndAdjustKL1)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.shapeInfo.singleCi1 = 1;
    t.shapeInfo.orgkH = 3;
    t.shapeInfo.orgkW = 3;
    t.cubeInfo.k0 = 16;
    t.innerBatch = 1;
    BasicBlockInfo bb = MakeValidBBInfo();
    bb.mIn = 16;
    bb.nTile = 16;
    ConvTilingAlgorithmBBmode algo(&t, bb);
    algo.availableL1Size = 0;
    ConvTilingAlgorithmBBmode::KAllSplit strategy;
    EXPECT_EQ(strategy.GetCinL1(&algo), 0);
    EXPECT_FALSE(strategy.GetL1LoadTilingParams(&algo));

    algo.availableL1Size = 1000;
    algo.l1TilingParams.kAL1 = 16;
    algo.l1TilingParams.kBL1 = 144;
    algo.l1TilingParams.nBL1Value = 16;
    algo.dbValue.pbAL1 = 1;
    algo.dbValue.pbBL1 = 1;
    EXPECT_TRUE(strategy.AdjustKL1(&algo));
}

TEST_F(ConvArch35ExtraTest, BBmodeFmapFullLoadParamsInnerBatch)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.enableInnerBatch = true;
    t.innerBatch = 1;
    t.shapeInfo.singleBatch = 4;
    t.shapeInfo.orgHi = 16;
    t.shapeInfo.orgWi = 16;
    t.shapeInfo.orgkH = 3;
    t.shapeInfo.orgkW = 3;
    t.shapeInfo.singleCi = 16;
    t.shapeInfo.singleCi1 = 1;
    t.cubeInfo.k0 = 16;
    BasicBlockInfo bb = MakeValidBBInfo();
    bb.mCut = 2;
    bb.mDim = 1;
    bb.mIn = 16;
    bb.nTile = 16;
    ConvTilingAlgorithmBBmode algo(&t, bb);
    algo.availableL1Size = 1024 * 1024;
    ConvTilingAlgorithmBBmode::FmapFullLoad strategy;
    (void)strategy.GetL1LoadTilingParams(&algo);
    EXPECT_EQ(algo.dbValue.pbAL1, 2u);
}

TEST_F(ConvArch35ExtraTest, BBmodeGetKL0IllegalInput)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.platformInfo.l0ASize = 0;
    t.platformInfo.l0BSize = 0;
    t.l1TilingInfo.kAL1 = 0;
    t.l1TilingInfo.kBL1 = 0;
    BasicBlockInfo bb = MakeValidBBInfo();
    bb.mTile = 16;
    bb.nTile = 16;
    ConvTilingAlgorithmBBmode algo(&t, bb);
    algo.GetKL0();
    EXPECT_EQ(bb.kTile, 0u);
}

// ============================================================================
// conv_base.cpp helpers: shape vec getters, dtype tables, supported formats,
// hf32 attr read and valid-string checks.
// ============================================================================
TEST_F(ConvArch35ExtraTest, ConvBaseShapeVecHelperNullPaths)
{
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs;
    attrs.emplace_back("strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1}));
    auto holder = BuildSimpleCtx("Conv2DV2", {&x_, &w_}, {&y_},
                                 {{ge::DT_FLOAT16, ge::FORMAT_NCHW}, {ge::DT_FLOAT16, ge::FORMAT_NCHW}},
                                 {{ge::DT_FLOAT16, ge::FORMAT_NCHW}}, attrs);
    auto ctx = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(GetInputShapeVec(ctx, 0).size(), 4u);
    EXPECT_TRUE(GetInputShapeVec(ctx, 9).empty());
    EXPECT_EQ(GetOutputShapeVec(ctx, 0).size(), 4u);
    EXPECT_TRUE(GetOutputShapeVec(ctx, 9).empty());
    EXPECT_EQ(GetAttrShapeVec(ctx, 0).size(), 4u);
    EXPECT_TRUE(GetAttrShapeVec(ctx, 5).empty());
}

TEST_F(ConvArch35ExtraTest, ConvBaseHf32ModeAttrBranches)
{
    // FP32 in/out, no bool attr at index -> nullptr
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrsNoBool;
    attrsNoBool.emplace_back("groups", Ops::NN::AnyValue::CreateFrom<int64_t>(1));
    auto holder = BuildSimpleCtx("Conv2DV2", {&x_, &w_}, {&y_},
                                 {{ge::DT_FLOAT, ge::FORMAT_NCHW}, {ge::DT_FLOAT, ge::FORMAT_NCHW}},
                                 {{ge::DT_FLOAT, ge::FORMAT_NCHW}}, attrsNoBool);
    auto ctx = holder.GetContext<gert::TilingContext>();
    ConvAscendcShapesInfo shapes;
    shapes.hi = 16;
    shapes.wi = 16;
    shapes.ho = 16;
    shapes.wo = 16;
    shapes.kh = 3;
    shapes.kw = 3;
    ConvAscendcDescInfo desc;
    desc.fMapDtype = ge::DT_FLOAT;
    desc.weightDtype = ge::DT_FLOAT;
    desc.biasDtype = ge::DT_FLOAT;
    desc.outDtype = ge::DT_FLOAT;
    ConvAscendcTilingFlag flag;
    ConvParamInfo param;
    ConvBase cb;
    cb.ConvBaseInit(shapes, desc, flag, param, ctx);
    uint32_t hf32Mode = 99;
    cb.GetConvParasHf32Mode(5, hf32Mode); // out-of-range attr -> nullptr
    EXPECT_EQ(hf32Mode, 0u);

    // with bool attr at index 0 -> value used
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrsBool;
    attrsBool.emplace_back("enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(true));
    auto holder2 = BuildSimpleCtx("Conv2DV2", {&x_, &w_}, {&y_},
                                  {{ge::DT_FLOAT, ge::FORMAT_NCHW}, {ge::DT_FLOAT, ge::FORMAT_NCHW}},
                                  {{ge::DT_FLOAT, ge::FORMAT_NCHW}}, attrsBool);
    auto ctx2 = holder2.GetContext<gert::TilingContext>();
    ConvBase cb2;
    cb2.ConvBaseInit(shapes, desc, flag, param, ctx2);
    hf32Mode = 0;
    cb2.GetConvParasHf32Mode(0, hf32Mode);
    EXPECT_EQ(hf32Mode, 1u);
}

TEST_F(ConvArch35ExtraTest, ConvBaseGetSupportedFormatsAndValidString)
{
    // core-vector-fuse platform with no arch key: extend & non-extend branches
    std::map<std::string, std::string> socVersionInfos = {{"NpuArch", "0000"}};
    platform_info_.SetPlatformRes("version", socVersionInfos);
    std::map<std::string, std::string> socInfos = {{"cube_vector_combine", "fuse"}};
    platform_info_.SetPlatformRes("SoCInfo", socInfos);
    auto holder = BuildSimpleCtx("ExtendConv2D", {&x_, &w_}, {&y_},
                                 {{ge::DT_FLOAT16, ge::FORMAT_NCHW}, {ge::DT_FLOAT16, ge::FORMAT_NCHW}},
                                 {{ge::DT_FLOAT16, ge::FORMAT_NCHW}});
    auto ctx = holder.GetContext<gert::TilingContext>();
    ConvAscendcShapesInfo shapes;
    shapes.hi = 16;
    shapes.wi = 16;
    shapes.ho = 16;
    shapes.wo = 16;
    shapes.kh = 3;
    shapes.kw = 3;
    ConvAscendcDescInfo desc;
    desc.fMapDtype = ge::DT_FLOAT16;
    desc.weightDtype = ge::DT_FLOAT16;
    desc.biasDtype = ge::DT_FLOAT16;
    desc.outDtype = ge::DT_FLOAT16;
    ConvAscendcTilingFlag flag;
    ConvParamInfo param;
    ConvBase cb;
    cb.ConvBaseInit(shapes, desc, flag, param, ctx);
    std::stringstream ss;
    std::vector<std::vector<ge::Format>> formats;
    cb.GetSupportedFormats(true, ss, formats);
    EXPECT_FALSE(formats.empty());

    auto holder2 = BuildSimpleCtx("Conv2DV2", {&x_, &w_}, {&y_},
                                  {{ge::DT_FLOAT16, ge::FORMAT_NCHW}, {ge::DT_FLOAT16, ge::FORMAT_NCHW}},
                                  {{ge::DT_FLOAT16, ge::FORMAT_NCHW}});
    auto ctx2 = holder2.GetContext<gert::TilingContext>();
    ConvBase cb2;
    cb2.ConvBaseInit(shapes, desc, flag, param, ctx2);
    std::stringstream ss2;
    formats.clear();
    cb2.GetSupportedFormats(true, ss2, formats);
    EXPECT_FALSE(formats.empty());

    // no known arch key and no fuse -> default format list
    platform_info_.Init();
    platform_info_.SetPlatformRes("version", socVersionInfos);
    auto holder3 = BuildSimpleCtx("Conv2DV2", {&x_, &w_}, {&y_},
                                  {{ge::DT_FLOAT16, ge::FORMAT_NCHW}, {ge::DT_FLOAT16, ge::FORMAT_NCHW}},
                                  {{ge::DT_FLOAT16, ge::FORMAT_NCHW}});
    auto ctx3 = holder3.GetContext<gert::TilingContext>();
    ConvBase cb3;
    cb3.ConvBaseInit(shapes, desc, flag, param, ctx3);
    std::stringstream ss3;
    formats.clear();
    cb3.GetSupportedFormats(false, ss3, formats);
    EXPECT_FALSE(formats.empty());

    EXPECT_TRUE(cb3.CheckValidString("", ctx3));
    EXPECT_TRUE(cb3.CheckValidString("rint_0", ctx3));
    EXPECT_FALSE(cb3.CheckValidString("bad-char", ctx3));
    EXPECT_FALSE(cb3.CheckValidString(std::string(1025, 'a'), ctx3));
}

TEST_F(ConvArch35ExtraTest, ConvBaseGetSupportedDataTypesBranches)
{
    std::vector<std::vector<ge::DataType>> types;
    GetSupportedDataTypes(true, true, types);
    EXPECT_FALSE(types.empty());
    types.clear();
    GetSupportedDataTypes(true, false, types);
    EXPECT_FALSE(types.empty());
    types.clear();
    GetSupportedDataTypes(false, true, types);
    EXPECT_FALSE(types.empty());
    types.clear();
    GetSupportedDataTypes(false, false, types);
    EXPECT_FALSE(types.empty());
    types.clear();
    GetSupportedDataTypes(NPU_ARCH_KEY_3510, false, ge::FORMAT_NCHW, false, types);
    EXPECT_FALSE(types.empty());
    types.clear();
    GetSupportedDataTypes(NPU_ARCH_KEY_3510, false, ge::FORMAT_NCHW, true, types);
    EXPECT_FALSE(types.empty());
    types.clear();
    GetSupportedDataTypes(NPU_ARCH_KEY_3510, false, ge::FORMAT_NHWC, true, types);
    EXPECT_FALSE(types.empty());
    types.clear();
    GetSupportedDataTypes(NPU_ARCH_KEY_9201, true, ge::FORMAT_NCHW, false, types);
    EXPECT_FALSE(types.empty());
}

// ============================================================================
// conv_basic_block.cpp: inner batch, bound mode, M-mode selection
// ============================================================================
namespace {

class FakeBBStrategy : public ConvBasicBlockStrategy {
public:
    bool supportsInnerBatch = false;
    uint64_t inAI = 200;
    uint64_t outAI = 300;
    bool useBBMN = false;
    bool skip = false;
    bool adjustMn = true;

    bool SupportsInnerBatch() const override { return supportsInnerBatch; }
    uint32_t GetDoCut(const BBCommonParams&) const override { return 1; }
    uint64_t GetFwCutForGroup(const BBCommonParams&, const BasicBlockInfo&) const override { return 1; }
    uint64_t CalcInputAI(const BBCommonParams&, const BasicBlockInfo&) const override { return inAI; }
    uint64_t CalcOutputAI(const BBCommonParams&) const override { return outAI; }
    void CalcL0InitParams(const BBCommonParams&, BasicBlockInfo& bb, uint64_t) const override
    {
        bb.mTile = 16;
        bb.nTile = 16;
    }
    void ExecuteBatchMDimDecision(const BBCommonParams&, BasicBlockInfo&) const override {}
    bool ShouldAdjustMnTile(const BBCommonParams&, const BasicBlockInfo&) const override { return adjustMn; }
    bool ShouldSkipBasicBlock(const BBCommonParams&) const override { return skip; }
    bool ShouldUseBasicBlockMN(const BBCommonParams&, uint64_t, uint64_t) const override { return useBBMN; }
    void SetCandidateSingleOutputShape(const BBCommonParams&, BasicBlockInfo&, uint32_t) const override {}
};

} // namespace

TEST_F(ConvArch35ExtraTest, BasicBlockBoundModeBranches)
{
    StrategyEnv env;
    TestTilingBase t;
    InitBaseTiling(t);
    auto fake = std::make_shared<FakeBBStrategy>();
    BasicBlockInfo bbInfo = MakeValidBBInfo();
    BBCommonParams params{env.sh,   env.desc, env.attr,  env.constP, env.flag, ConvAscendcFeatureFlag::IS_LOAD3D_FLAG,
                          env.plat, 32u,      524288ULL, 262144ULL,  env.ori,  env.opt,
                          env.fixp, &t,       false,     1u};
    ConvBasicBlock bb(params, bbInfo, fake);

    // non-9201, fp16: sweet point 144; real AI = 200 > 144 -> cube bound
    fake->inAI = 200;
    fake->outAI = 300;
    bb.BasicBlockBoundMode();
    EXPECT_EQ(bbInfo.boundType, BoundType::CUBE_BOUND);

    // fp32 + hf32 halves sweet point (hits line 305)
    env.desc.fMapDtype = ge::DT_FLOAT;
    env.attr.hf32Mode = 1;
    bb.BasicBlockBoundMode();
    EXPECT_EQ(bbInfo.boundType, BoundType::CUBE_BOUND);

    // fp32 without hf32 quarters sweet point
    env.attr.hf32Mode = 0;
    bb.BasicBlockBoundMode();
    EXPECT_EQ(bbInfo.boundType, BoundType::CUBE_BOUND);

    // quant flag doubles sweet point
    env.desc.fMapDtype = ge::DT_FLOAT16;
    env.flag.quantFlag = true;
    fake->inAI = 200;
    bb.BasicBlockBoundMode();
    EXPECT_EQ(bbInfo.boundType, BoundType::MEMORY_BOUND);
    env.flag.quantFlag = false;

    // l0cSize > L0C_SIZE uses 137 sweet point
    BBCommonParams params2{env.sh,   env.desc, env.attr,  env.constP, env.flag, ConvAscendcFeatureFlag::IS_LOAD3D_FLAG,
                           env.plat, 32u,      524288ULL, 524288ULL,  env.ori,  env.opt,
                           env.fixp, &t,       false,     1u};
    ConvBasicBlock bb2(params2, bbInfo, fake);
    fake->inAI = 140;
    fake->outAI = 140;
    bb2.BasicBlockBoundMode();
    EXPECT_EQ(bbInfo.boundType, BoundType::CUBE_BOUND);

    // 9201 sweet point 89 (l0cSize <= L0C_SIZE)
    env.plat.npuArch = Ops::Base::DAV_9201;
    BBCommonParams params3{env.sh,   env.desc, env.attr,  env.constP, env.flag, ConvAscendcFeatureFlag::IS_LOAD3D_FLAG,
                           env.plat, 32u,      524288ULL, 262144ULL,  env.ori,  env.opt,
                           env.fixp, &t,       false,     1u};
    ConvBasicBlock bb3(params3, bbInfo, fake);
    fake->inAI = 100;
    fake->outAI = 100;
    bb3.BasicBlockBoundMode();
    EXPECT_EQ(bbInfo.boundType, BoundType::CUBE_BOUND);
}

TEST_F(ConvArch35ExtraTest, BasicBlockEnableInnerBatchBranches)
{
    StrategyEnv env;
    env.sh.co = 64;
    env.sh.batch = 8;
    env.desc.weightDtype = ge::DT_INT8;
    env.plat.l0ASize = 65536;
    env.plat.aicoreNum = 2;
    TestTilingBase t;
    InitBaseTiling(t);
    auto fake = std::make_shared<FakeBBStrategy>();
    fake->supportsInnerBatch = true;
    BasicBlockInfo bbInfo = MakeValidBBInfo();
    bbInfo.mTile = 256;
    bbInfo.nTile = 16;
    BBCommonParams params{env.sh,   env.desc, env.attr,  env.constP, env.flag, ConvAscendcFeatureFlag::IS_LOAD3D_FLAG,
                          env.plat, 2u,       524288ULL, 262144ULL,  env.ori,  env.opt,
                          env.fixp, &t,       false,     1u};
    ConvBasicBlock bb(params, bbInfo, fake);
    bb.EnableInnerBatch(524288);
    EXPECT_TRUE(params.enableInnerBatch);
    EXPECT_EQ(params.innerBatch, 8u);

    // unsupported strategy returns early
    fake->supportsInnerBatch = false;
    params.enableInnerBatch = false;
    params.innerBatch = 1;
    bb.EnableInnerBatch(524288);
    EXPECT_FALSE(params.enableInnerBatch);

    // c04 / group / dma guards
    fake->supportsInnerBatch = true;
    env.flag.enableC04Flag = true;
    bb.EnableInnerBatch(524288);
    EXPECT_FALSE(params.enableInnerBatch);
    env.flag.enableC04Flag = false;
    env.flag.convGroupType = ConvGroupType::ORI_GROUP_CONV;
    bb.EnableInnerBatch(524288);
    EXPECT_FALSE(params.enableInnerBatch);
    env.flag.convGroupType = ConvGroupType::NORMAL_CONV;

    BBCommonParams paramsDma{env.sh,   env.desc, env.attr,  env.constP, env.flag, ConvAscendcFeatureFlag::IS_DMA_FLAG,
                             env.plat, 2u,       524288ULL, 262144ULL,  env.ori,  env.opt,
                             env.fixp, &t,       false,     1u};
    ConvBasicBlock bbDma(paramsDma, bbInfo, fake);
    bbDma.EnableInnerBatch(524288);
    EXPECT_FALSE(paramsDma.enableInnerBatch);

    // l0ASize == 0 path and batch == 1 early return
    env.plat.l0ASize = 0;
    env.plat.aicoreNum = 2;
    params.enableInnerBatch = false;
    params.innerBatch = 1;
    bb.EnableInnerBatch(524288);
    EXPECT_TRUE(params.enableInnerBatch);
    EXPECT_EQ(params.innerBatch, 8u);

    env.sh.batch = 1;
    params.enableInnerBatch = false;
    params.innerBatch = 1;
    bb.EnableInnerBatch(524288);
    EXPECT_FALSE(params.enableInnerBatch);
}

TEST_F(ConvArch35ExtraTest, BasicBlockSelectMModeAlgorithmBranches)
{
    StrategyEnv env;
    TestTilingBase t;
    InitBaseTiling(t);
    auto fake = std::make_shared<FakeBBStrategy>();
    BasicBlockInfo bbInfo = MakeValidBBInfo();
    BBCommonParams params{env.sh,   env.desc, env.attr,  env.constP, env.flag, ConvAscendcFeatureFlag::IS_LOAD3D_FLAG,
                          env.plat, 32u,      524288ULL, 524288ULL,  env.ori,  env.opt,
                          env.fixp, &t,       false,     1u};
    ConvBasicBlock bb(params, bbInfo, fake);

    // skip basic block
    fake->skip = true;
    EXPECT_FALSE(bb.SelectMModeAlgorithm());
    fake->skip = false;

    // l0cSize > L0C_SIZE, first ShouldUseBasicBlockMN false, second also false
    fake->useBBMN = false;
    EXPECT_FALSE(bb.SelectMModeAlgorithm());

    // second check passes
    fake->useBBMN = true;
    EXPECT_TRUE(bb.SelectMModeAlgorithm());
    EXPECT_GT(bbInfo.mTile, 0u);
    EXPECT_GT(bbInfo.nTile, 0u);
}

} // namespace

// ============================================================================
// Round 3: remaining reachable branches in arch35 (HWmode/Mmode/basic_block)
// ============================================================================

namespace {

void SetMmodeBase(TestTilingBase& t)
{
    InitBaseTiling(t);
    t.platformInfo.npuArch = Ops::Base::DAV_3510;
    t.platformInfo.l1Size = 524288;
    t.platformInfo.l0ASize = 65536;
    t.platformInfo.l0BSize = 65536;
    t.platformInfo.l0CSize = 262144;
    t.platformInfo.ubSize = 262144;
    t.platformInfo.btSize = 4096;
    t.platformInfo.fbSize = 4096;
    t.platformInfo.abL1mte2BandWidthCof = 1;
    t.cubeInfo.m0 = 16;
    t.cubeInfo.k0 = 16;
    t.cubeInfo.n0 = 16;
    t.cubeInfo.madType = ConvDtype::FLOAT16;
    t.descInfo.fMapType = {ConvFormat::NCHW, ConvDtype::FLOAT16, TPosition::GM};
    t.shapeInfo.orgWo = 16;
    t.shapeInfo.orgHo = 16;
    t.shapeInfo.orgHi = 16;
    t.shapeInfo.orgkH = 3;
    t.shapeInfo.orgkW = 3;
    t.shapeInfo.singlekH = 3;
    t.shapeInfo.singlekW = 3;
    t.shapeInfo.singlekD = 1;
    t.shapeInfo.singleCi1 = 1;
    t.shapeInfo.singleCo1 = 1;
    t.shapeInfo.singlekD = 1;
    t.shapeInfo.singleDo = 1;
    t.shapeInfo.singleBatch = 1;
    t.shapeInfo.singleM = 16;
    t.shapeInfo.singleCo = 16;
    t.shapeInfo.orgCo = 16;
    t.shapeInfo.orgCi = 16;
    t.shapeInfo.orgWi = 16;
    t.shapeInfo.channelWiseCoeff = 0;
    t.hasBias = false;
    t.hasScale = false;
    t.innerBatch = 1;
    t.enableInnerBatch = false;
}

void SetMmodeAlgo(ConvTilingAlgorithmMmode& algo)
{
    algo.l1TilingFlag.isBiasFullLoad = false;
    algo.l1TilingFlag.isFixpFullLoad = false;
    algo.l1TilingFlag.kAL1CanFullLoadFlag = false;
    algo.l1TilingFlag.kBL1CanFullLoadFlag = false;
    algo.l1TilingFlag.kABL1CanFullLoadFlag = false;
    algo.l1TilingFlag.abL1Mode = L1TilingMode::NONE_FULL_LOAD;
    algo.l1TilingFlag.iterateMNOrder = IterateMNOrder::ITER_M_FST;
    algo.l0TilingParams.mL0 = 16;
    algo.l0TilingParams.nL0 = 16;
    algo.l0TilingParams.kL0 = 16;
    algo.dbValue.pbAL1 = 1;
    algo.dbValue.pbBL1 = 1;
    algo.dbValue.pbAL0 = 2;
    algo.dbValue.pbBL0 = 2;
    algo.dbValue.pbCL0 = 1;
}

void SetMmodeRangeSingle(TestTilingBase&, ConvTilingAlgorithmMmode& algo)
{
    algo.l1TilingRange.mAL1ValueRange = {16, 32};
    algo.l1TilingRange.kAL1Range = {16, 32};
    algo.l1TilingRange.kBL1Range = {16, 32};
    algo.l1TilingRange.nBL1ValueRange = {16, 32};
    algo.l1TilingIdx = {};
}

void SetHwBase(TestTilingBase& t, bool is5162)
{
    InitBaseTiling(t);
    t.platformInfo.npuArch = is5162 ? Ops::Base::DAV_5162 : Ops::Base::DAV_3510;
    t.platformInfo.l1Size = 524288;
    t.platformInfo.l0ASize = 65536;
    t.platformInfo.l0BSize = 65536;
    t.platformInfo.l0CSize = 262144;
    t.platformInfo.ubSize = 262144;
    t.platformInfo.btSize = 4096;
    t.platformInfo.fbSize = 4096;
    t.cubeInfo.m0 = 16;
    t.cubeInfo.k0 = 16;
    t.cubeInfo.n0 = 16;
    t.cubeInfo.madType = ConvDtype::FLOAT16;
    t.shapeInfo.orgHi = 16;
    t.shapeInfo.orgWi = 16;
    t.shapeInfo.orgkH = 3;
    t.shapeInfo.orgkW = 3;
    t.shapeInfo.singlekH = 3;
    t.shapeInfo.singlekW = 3;
    t.shapeInfo.singlekD = 1;
    t.shapeInfo.singleCi = 16;
    t.shapeInfo.singleCo = 16;
    t.shapeInfo.singleCi1 = 1;
    t.shapeInfo.singleCo1 = 1;
    t.shapeInfo.singleHo = 16;
    t.shapeInfo.singleWo = 16;
    t.shapeInfo.channelWiseCoeff = 0;
    t.attrInfo.strideH = 1;
    t.attrInfo.strideW = 1;
    t.attrInfo.dilationH = 1;
    t.attrInfo.dilationW = 1;
    t.attrInfo.padTop = 0;
    t.attrInfo.padBottom = 0;
    t.attrInfo.padLeft = 0;
    t.attrInfo.padRight = 0;
    t.hasBias = false;
    t.hasScale = false;
    t.isDmaFlag = false;
    t.isKernelSplit = false;
    t.isC04Flag = false;
    t.enableInnerBatch = false;
    t.innerBatch = 1;
}

} // namespace

// -------------------- HWmode remaining reachable lines --------------------

TEST_F(ConvArch35ExtraTest, HWmodeUpdateHoWoForArch5162ContinueBranch)
{
    TestTilingBase t;
    SetHwBase(t, true);
    t.shapeInfo.singleHo = 16;
    t.shapeInfo.singleWo = 16;
    t.shapeInfo.singleCi = 64;
    t.shapeInfo.orgWi = 64;
    t.shapeInfo.singleCo1 = 1;
    t.cubeInfo.k0 = 16;
    t.cubeInfo.n0 = 16;
    ConvTilingAlgorithmHWmode algo(&t);
    algo.l0TilingRange.hoL0Range = {8, 16};
    algo.l0TilingRange.woL0Range = {16};
    algo.l0TilingRange.nL0Range = {16, 32, 64, 128, 256};
    algo.l0Params.hoL0Index = 1;
    algo.l0Params.hoL0 = 16;
    algo.l0Params.woL0 = 16;
    algo.l0Params.nL0 = 16;
    algo.l0Params.kL0 = 144;
    algo.l1Params.kAL1 = 576;
    algo.l1Params.kBL1 = 576;
    algo.l1Params.hoAL1 = 16;
    algo.l1Params.woAL1 = 16;
    algo.l1Params.nBL1 = 16;
    algo.UpdateHoWoForArch5162();
    EXPECT_EQ(algo.l0Params.hoL0, 8u);
    EXPECT_EQ(algo.l0Params.nL0, 16u);
}

TEST_F(ConvArch35ExtraTest, HWmodeHoWoDecisionKL0AdjustFor5162)
{
    TestTilingBase t;
    SetHwBase(t, true);
    t.platformInfo.l0BSize = 18432;
    t.shapeInfo.singleCi1 = 2;
    t.shapeInfo.singleCi = 32;
    t.shapeInfo.singleHo = 2;
    t.shapeInfo.singleWo = 8;
    t.cubeInfo.k0 = 16;
    t.cubeInfo.n0 = 16;
    t.cubeInfo.m0 = 16;
    ConvTilingAlgorithmHWmode algo(&t);
    algo.dbValue.pbAL0 = 2;
    algo.dbValue.pbBL0 = 1;
    algo.dbValue.pbCL0 = 2;
    algo.l0TilingRange.hoL0Range = {2};
    algo.l0TilingRange.woL0Range = {8};
    algo.l0TilingRange.nL0Range = {32};
    algo.l0Params.hoL0Index = 0;
    algo.l0Params.woL0Index = 0;
    algo.l0Params.nL0Index = 0;
    algo.HoWoNL0TilingDecision();
    EXPECT_EQ(algo.l0Params.kL0, 144u);
    EXPECT_EQ(algo.l0Params.hoL0, 2u);
}

TEST_F(ConvArch35ExtraTest, HWmodeUpdateNL0BreakWhenNL0ExceedsTile)
{
    TestTilingBase t;
    SetHwBase(t, false);
    t.platformInfo.l0BSize = 65536;
    t.platformInfo.l0CSize = 262144;
    t.platformInfo.btSize = 4096;
    t.platformInfo.fbSize = 4096;
    ConvTilingAlgorithmHWmode algo(&t);
    algo.l0TilingRange.nL0Range = {16, 32};
    algo.l1Params.nBL1 = 32;
    algo.l0Params.nL0 = 16;
    algo.l0Params.kL0 = 16;
    algo.l0Params.hoL0 = 2;
    algo.l0Params.woL0 = 8;
    algo.UpdateNL0();
    EXPECT_EQ(algo.l0Params.nL0, 32u);
    EXPECT_EQ(algo.l0Params.nL0Index, 1u);
}

TEST_F(ConvArch35ExtraTest, HWmodeKeepL0DoubleBufferDmaThirdCondition)
{
    TestTilingBase t;
    SetHwBase(t, false);
    t.isDmaFlag = true;
    t.hasBias = false;
    t.attrInfo.groups = 1;
    t.shapeInfo.orgCi = 16;
    t.shapeInfo.singleCo = 16;
    t.shapeInfo.singleCo1 = 1;
    t.shapeInfo.orgkH = 3;
    t.shapeInfo.orgkW = 3;
    t.shapeInfo.singleHo = 16;
    t.shapeInfo.singleWo = 18;
    t.shapeInfo.singlekH = 3;
    t.shapeInfo.singlekW = 3;
    t.cubeInfo.k0 = 16;
    t.cubeInfo.n0 = 16;
    t.cubeInfo.m0 = 16;
    t.l1TilingInfo.kAL1 = 144;
    t.l1TilingInfo.kBL1 = 144;
    t.l1TilingInfo.hoAL1 = 16;
    t.l1TilingInfo.woAL1 = 18;
    t.l1TilingInfo.nBL1 = 16;
    t.l0TilingInfo.woL0 = 8;
    t.l0TilingInfo.hoL0 = 2;
    ConvTilingAlgorithmHWmode algo(&t);
    // woL1 full load fails only because singleWo % m0 > 0 and hoL0 > 1 -> third condition
    EXPECT_TRUE(algo.KeepL0DoubleBufferForDma());

    // all five full-load flags true -> keep double buffer (returns false)
    t.shapeInfo.singleWo = 16;
    t.l1TilingInfo.woAL1 = 16;
    t.l0TilingInfo.woL0 = 16;
    t.l0TilingInfo.hoL0 = 1;
    EXPECT_FALSE(algo.KeepL0DoubleBufferForDma());
}

TEST_F(ConvArch35ExtraTest, HWmodeCalcCurUbSizeNonDma)
{
    TestTilingBase t;
    SetHwBase(t, false);
    t.isDmaFlag = false;
    ConvTilingAlgorithmHWmode algo(&t);
    EXPECT_EQ(algo.CalcCurUbSize(16, 16, 3, 3), 0u);
    t.isDmaFlag = true;
    EXPECT_EQ(algo.CalcCurUbSize(2, 4, 3, 3), 2u * 4u * 3u * 3u * 16u * 2u);
}

TEST_F(ConvArch35ExtraTest, HWmodeIterKBL1KernelSplitReturnsEarly)
{
    TestTilingBase t;
    SetHwBase(t, false);
    t.isKernelSplit = true;
    ConvTilingAlgorithmHWmode algo(&t);
    algo.l1TilingRange.kBL1StrictRange = {16, 32};
    algo.l1Params.khL1 = 3;
    algo.l1Params.kwL1 = 3;
    uint64_t kBL1 = 0;
    algo.IterKBL1(16, kBL1, 16, 16, 16);
    EXPECT_EQ(kBL1, 32u);
}

TEST_F(ConvArch35ExtraTest, HWmodeKAL1FullLoadFirstBranches)
{
    TestTilingBase t;
    SetHwBase(t, false);
    ConvTilingAlgorithmHWmode algo(&t);
    algo.l1TilingRange.kAL1StrictRange = {16};
    algo.l1TilingRange.kBL1StrictRange = {16};
    algo.l1TilingRange.hoAL1StrictRange = {16};
    algo.l1TilingRange.woAL1StrictRange = {16};
    algo.l1TilingRange.nBL1StrictRange = {16};
    algo.l1TilingCalc.kAL1MaxSize = 16;
    algo.l1TilingCalc.kBL1MaxSize = 16;
    algo.l0Params.hoL0 = 2;
    algo.l0Params.woL0 = 8;
    algo.l0Params.nL0 = 16;
    algo.l1Params.khL1 = 3;
    algo.l1Params.kwL1 = 3;
    uint64_t kAL1 = 0, kBL1 = 0, hoAL1 = 0, woAL1 = 0, nBL1 = 0;
    algo.KAL1FullLoadFirst(kAL1, kBL1, hoAL1, woAL1, nBL1);
    EXPECT_EQ(algo.l1Flags.iterateMNOrder, IterateMNOrder::ITER_N_FST);

    // kAL1MaxSize too large -> first check fails; second check (kAL1StrictRange[0], kBL1MaxSize) passes.
    algo.l1TilingCalc.kAL1MaxSize = 1000000;
    algo.KAL1FullLoadFirst(kAL1, kBL1, hoAL1, woAL1, nBL1);
    EXPECT_EQ(algo.l1Flags.iterateMNOrder, IterateMNOrder::ITER_M_FST);
    EXPECT_EQ(kBL1, 16u);
}

TEST_F(ConvArch35ExtraTest, HWmodeCheckMinL1TilingC04Branch)
{
    TestTilingBase t;
    SetHwBase(t, false);
    t.isC04Flag = true;
    t.shapeInfo.singlekH = 3;
    t.shapeInfo.singlekW = 3;
    t.shapeInfo.singleWo = 16;
    t.shapeInfo.singleHo = 16;
    t.cubeInfo.k0 = 16;
    t.cubeInfo.n0 = 16;
    t.cubeInfo.m0 = 16;
    ConvTilingAlgorithmHWmode algo(&t);
    algo.l1Flags.isWoL1MustFullLoadFlagC04 = false;
    EXPECT_EQ(algo.CheckMinL1Tiling(), 0);
    algo.l1Flags.isWoL1MustFullLoadFlagC04 = true;
    EXPECT_EQ(algo.CheckMinL1Tiling(), 0);
    t.platformInfo.l1Size = 1;
    EXPECT_EQ(algo.CheckMinL1Tiling(), -1);
}

TEST_F(ConvArch35ExtraTest, HWmodeUpdateNL0BreakOnBufferLimit)
{
    TestTilingBase t;
    SetHwBase(t, false);
    t.platformInfo.l0BSize = 512; // next nL0=32 needs 1024B L0B -> exceeds -> roll back to 16
    t.platformInfo.l0CSize = 262144;
    t.platformInfo.btSize = 4096;
    t.platformInfo.fbSize = 4096;
    ConvTilingAlgorithmHWmode algo(&t);
    algo.l0TilingRange.nL0Range = {16, 32};
    algo.l1Params.nBL1 = 32;
    algo.l0Params.nL0 = 16;
    algo.l0Params.kL0 = 16;
    algo.l0Params.hoL0 = 2;
    algo.l0Params.woL0 = 8;
    algo.UpdateNL0();
    EXPECT_EQ(algo.l0Params.nL0, 16u);
    EXPECT_EQ(algo.l0Params.nL0Index, 0u);
}

TEST_F(ConvArch35ExtraTest, HWmodeIterKBL1MultiSingleKDL1Exceed)
{
    TestTilingBase t;
    SetHwBase(t, false);
    t.shapeInfo.singlekD = 2;     // multi loop runs multi=1,2
    t.platformInfo.l1Size = 9000; // kBL1=16 fits (8704), kBL1=32 exceeds (9216)
    ConvTilingAlgorithmHWmode algo(&t);
    algo.l1TilingRange.kBL1StrictRange = {16};
    algo.l1Params.khL1 = 3;
    algo.l1Params.kwL1 = 3;
    uint64_t kBL1 = 0;
    algo.IterKBL1(16, kBL1, 16, 16, 16);
    EXPECT_EQ(kBL1, 16u);
}

// -------------------- Mmode remaining reachable lines --------------------

TEST_F(ConvArch35ExtraTest, MmodeInitABL1TilingModeAllBranches)
{
    {
        TestTilingBase t;
        SetMmodeBase(t);
        t.platformInfo.l1Size = 1000;
        t.enableInnerBatch = true;
        t.innerBatch = 2;
        t.shapeInfo.singleBatch = 4;
        t.shapeInfo.singleM1 = 1;
        ConvTilingAlgorithmMmode algo(&t);
        SetMmodeAlgo(algo);
        algo.l1TilingCalc.fmapFullLoadL1Size = 100;
        algo.l1TilingCalc.weightFullLoadL1Size = 100;
        algo.l1TilingCalc.biasMinLoadL1Size = 0;
        algo.l1TilingCalc.fixpMinLoadL1Size = 0;
        algo.InitABL1TilingMode();
        EXPECT_EQ(algo.l1TilingFlag.abL1Mode, L1TilingMode::FULL_LOAD_BL1);
        EXPECT_EQ(algo.dbValue.pbAL1, 2u);
    }
    {
        // weight dominant, weight not possible, fmap possible, inner batch -> NONE_FULL_LOAD
        TestTilingBase t;
        SetMmodeBase(t);
        t.platformInfo.l1Size = 200;
        t.platformInfo.abL1mte2BandWidthCof = 1;
        t.enableInnerBatch = true;
        t.innerBatch = 2;
        t.shapeInfo.singleBatch = 4;
        t.shapeInfo.singleM1 = 1;
        ConvTilingAlgorithmMmode algo(&t);
        SetMmodeAlgo(algo);
        algo.l1TilingCalc.fmapFullLoadL1Size = 100;
        algo.l1TilingCalc.weightFullLoadL1Size = 400;
        algo.l1TilingCalc.fmapMinLoadL1Size = 50;
        algo.l1TilingCalc.weightMinLoadL1Size = 50;
        algo.l1TilingCalc.biasMinLoadL1Size = 0;
        algo.l1TilingCalc.fixpMinLoadL1Size = 0;
        algo.InitABL1TilingMode();
        EXPECT_EQ(algo.l1TilingFlag.abL1Mode, L1TilingMode::NONE_FULL_LOAD);
        EXPECT_EQ(algo.dbValue.pbAL1, 2u);
    }
    {
        // fmap full load possible and weight full load possible, inner batch -> FULL_LOAD_BL1
        TestTilingBase t;
        SetMmodeBase(t);
        t.platformInfo.l1Size = 150;
        t.platformInfo.abL1mte2BandWidthCof = 0.5;
        t.enableInnerBatch = true;
        t.innerBatch = 2;
        t.shapeInfo.singleBatch = 4;
        t.shapeInfo.singleM1 = 1;
        ConvTilingAlgorithmMmode algo(&t);
        SetMmodeAlgo(algo);
        algo.l1TilingCalc.fmapFullLoadL1Size = 100;
        algo.l1TilingCalc.weightFullLoadL1Size = 100;
        algo.l1TilingCalc.fmapMinLoadL1Size = 10;
        algo.l1TilingCalc.weightMinLoadL1Size = 10;
        algo.l1TilingCalc.biasMinLoadL1Size = 0;
        algo.l1TilingCalc.fixpMinLoadL1Size = 0;
        algo.InitABL1TilingMode();
        EXPECT_EQ(algo.l1TilingFlag.abL1Mode, L1TilingMode::FULL_LOAD_BL1);
        EXPECT_EQ(algo.dbValue.pbAL1, 2u);
    }
    {
        // fmap full load possible, weight full load NOT possible, inner batch -> NONE_FULL_LOAD
        TestTilingBase t;
        SetMmodeBase(t);
        t.platformInfo.l1Size = 150;
        t.platformInfo.abL1mte2BandWidthCof = 0.1;
        t.enableInnerBatch = true;
        t.innerBatch = 2;
        t.shapeInfo.singleBatch = 4;
        t.shapeInfo.singleM1 = 1;
        ConvTilingAlgorithmMmode algo(&t);
        SetMmodeAlgo(algo);
        algo.l1TilingCalc.fmapFullLoadL1Size = 100;
        algo.l1TilingCalc.weightFullLoadL1Size = 300;
        algo.l1TilingCalc.fmapMinLoadL1Size = 10;
        algo.l1TilingCalc.weightMinLoadL1Size = 10;
        algo.l1TilingCalc.biasMinLoadL1Size = 0;
        algo.l1TilingCalc.fixpMinLoadL1Size = 0;
        algo.InitABL1TilingMode();
        EXPECT_EQ(algo.l1TilingFlag.abL1Mode, L1TilingMode::NONE_FULL_LOAD);
        EXPECT_EQ(algo.dbValue.pbAL1, 2u);
    }
}

TEST_F(ConvArch35ExtraTest, MmodeInitCalcL1FullLoadOverflowGuards)
{
    {
        TestTilingBase t;
        SetMmodeBase(t);
        t.shapeInfo.singlekD = (1ULL << 51) + 1;
        t.shapeInfo.singleCi1 = 16;
        t.shapeInfo.singleCo1 = 1;
        ConvTilingAlgorithmMmode algo(&t);
        SetMmodeAlgo(algo);
        EXPECT_EQ(algo.InitCalcL1FullLoadParams(), -1);
    }
    {
        TestTilingBase t;
        SetMmodeBase(t);
        t.shapeInfo.singlekD = 1;
        t.shapeInfo.singleCi1 = 1;
        t.shapeInfo.singleCo1 = (1ULL << 55) + 1;
        ConvTilingAlgorithmMmode algo(&t);
        SetMmodeAlgo(algo);
        EXPECT_EQ(algo.InitCalcL1FullLoadParams(), -1);
    }
}

TEST_F(ConvArch35ExtraTest, MmodeKAL1FullLoadIterAndFixpOptGroupBuffer)
{
    TestTilingBase t;
    SetMmodeBase(t);
    t.optGroupFlag = true;
    t.shapeInfo.singleGroupOpt = 2;
    t.shapeInfo.channelWiseCoeff = 1.0f;
    t.shapeInfo.singleCo1 = 1;
    ConvTilingAlgorithmMmode algo(&t);
    SetMmodeAlgo(algo);
    algo.l1TilingFlag.isFixpFullLoad = true;
    algo.l1TilingFlag.isBiasFullLoad = false;
    algo.l1TilingRange.mAL1ValueRange = {16, 32};
    algo.l1TilingRange.kAL1Range = {16, 32};
    algo.l1TilingRange.kBL1Range = {16, 32};
    algo.l1TilingRange.nBL1ValueRange = {16, 32};
    algo.l1TilingIdx = {};
    EXPECT_TRUE(algo.CheckL1Buffer());

    t.optGroupFlag = false;
    algo.l1TilingFlag.isFixpFullLoad = false;
    algo.l1TilingIdx = {};
    algo.KAL1FullLoadIter();
    EXPECT_EQ(algo.l1TilingIdx.kBL1Idx, 1u);
    EXPECT_EQ(algo.l1TilingIdx.mAL1Idx, 1u);
    EXPECT_EQ(algo.l1TilingFlag.iterateMNOrder, IterateMNOrder::ITER_N_FST);
}

TEST_F(ConvArch35ExtraTest, MmodeIsKAL1orKBL1FullLoadKal1Wins)
{
    TestTilingBase t;
    SetMmodeBase(t);
    t.shapeInfo.singleCo = 64;
    t.shapeInfo.singleDo = 1;
    ConvTilingAlgorithmMmode algo(&t);
    SetMmodeAlgo(algo);
    algo.l1TilingCalc.kAL1FullLoadSize = 1;
    algo.l1TilingCalc.weightKL1FullLoadSize = 1000;
    algo.l0TilingParams.mL0 = 16;
    algo.l0TilingParams.nL0 = 16;
    SetMmodeRangeSingle(t, algo);
    algo.l1TilingRange.nBL1ValueRange = {16};
    algo.l1TilingFlag.kAL1CanFullLoadFlag = false;
    algo.l1TilingFlag.kBL1CanFullLoadFlag = true;
    algo.l1TilingFlag.kABL1CanFullLoadFlag = false;
    EXPECT_TRUE(algo.IsKAL1orKBL1FullLoad());
}

TEST_F(ConvArch35ExtraTest, MmodeIsKAL1andKBL1FullLoadBoth)
{
    TestTilingBase t;
    SetMmodeBase(t);
    t.shapeInfo.singleCo = 64;
    t.shapeInfo.singleDo = 1;
    ConvTilingAlgorithmMmode algo(&t);
    SetMmodeAlgo(algo);
    algo.l1TilingCalc.kAL1FullLoadSize = 1;
    algo.l1TilingCalc.weightKL1FullLoadSize = 1000;
    algo.l0TilingParams.mL0 = 16;
    algo.l0TilingParams.nL0 = 16;
    SetMmodeRangeSingle(t, algo);
    algo.l1TilingFlag.kAL1CanFullLoadFlag = true;
    algo.l1TilingFlag.kBL1CanFullLoadFlag = true;
    algo.l1TilingFlag.kABL1CanFullLoadFlag = true;
    EXPECT_TRUE(algo.IsKAL1andKBL1FullLoad());
    EXPECT_EQ(algo.l1TilingFlag.iterateMNOrder, IterateMNOrder::ITER_N_FST);
    EXPECT_EQ(algo.l1TilingIdx.mAL1Idx, 1u);
}

TEST_F(ConvArch35ExtraTest, MmodeL1NoFullLoadIterSingleKFullLoad)
{
    {
        TestTilingBase t;
        SetMmodeBase(t);
        ConvTilingAlgorithmMmode algo(&t);
        SetMmodeAlgo(algo);
        SetMmodeRangeSingle(t, algo);
        algo.l1TilingFlag.kAL1CanFullLoadFlag = true;
        algo.l1TilingFlag.kBL1CanFullLoadFlag = false;
        algo.l1TilingFlag.kABL1CanFullLoadFlag = false;
        algo.L1NoFullLoadIter();
        EXPECT_EQ(algo.l1TilingIdx.kAL1Idx, 1u);
    }
    {
        TestTilingBase t;
        SetMmodeBase(t);
        ConvTilingAlgorithmMmode algo(&t);
        SetMmodeAlgo(algo);
        SetMmodeRangeSingle(t, algo);
        algo.l1TilingFlag.kAL1CanFullLoadFlag = false;
        algo.l1TilingFlag.kBL1CanFullLoadFlag = true;
        algo.l1TilingFlag.kABL1CanFullLoadFlag = false;
        algo.L1NoFullLoadIter();
        EXPECT_EQ(algo.l1TilingIdx.kBL1Idx, 1u);
    }
}

TEST_F(ConvArch35ExtraTest, MmodeBiasL1TilingDecisionFallback)
{
    TestTilingBase t;
    SetMmodeBase(t);
    t.hasBias = true;
    t.hasScale = true;
    t.shapeInfo.singleCo1 = 1u << 20;
    ConvTilingAlgorithmMmode algo(&t);
    SetMmodeAlgo(algo);
    algo.l1TilingFlag.isBiasFullLoad = false;
    algo.l1TilingFlag.isFixpFullLoad = false;
    SetMmodeRangeSingle(t, algo);
    algo.BiasL1TilingDecision();
    EXPECT_FALSE(algo.l1TilingFlag.isBiasFullLoad);
    EXPECT_FALSE(algo.l1TilingFlag.isFixpFullLoad);
}

TEST_F(ConvArch35ExtraTest, MmodeGetBatchLimitFromL0ASizeNhwc1x1)
{
    TestTilingBase t;
    SetMmodeBase(t);
    t.descInfo.fMapType = {ConvFormat::NHWC, ConvDtype::FLOAT16, TPosition::GM};
    t.shapeInfo.orgkH = 1;
    t.shapeInfo.orgkW = 1;
    t.shapeInfo.orgWi = 16;
    t.shapeInfo.orgHi = 16;
    t.platformInfo.l0ASize = 65536;
    ConvTilingAlgorithmMmode algo(&t);
    SetMmodeAlgo(algo);
    algo.l0TilingParams.kL0 = 16;
    EXPECT_EQ(algo.GetBatchLimitFromL0ASize(), 4u);
}

TEST_F(ConvArch35ExtraTest, MmodeCalFormulaicInnerBatchBiasFullLoad)
{
    TestTilingBase t;
    SetMmodeBase(t);
    t.hasBias = true;
    t.shapeInfo.singleBatch = 4;
    t.shapeInfo.singleM = 256;
    t.shapeInfo.orgWo = 16;
    t.shapeInfo.orgHo = 16;
    t.shapeInfo.singleCo1 = 1;
    t.platformInfo.l0ASize = 65536;
    t.platformInfo.l0CSize = 262144;
    t.platformInfo.l1Size = 524288;
    ConvTilingAlgorithmMmode algo(&t);
    SetMmodeAlgo(algo);
    algo.l1TilingFlag.isBiasFullLoad = true;
    algo.l0TilingParams.mL0 = 256;
    algo.l0TilingParams.nL0 = 16;
    algo.l0TilingParams.kL0 = 16;
    algo.CalFormulaicInnerBatch();
    EXPECT_TRUE(t.enableInnerBatch);
    EXPECT_EQ(t.innerBatch, 4u);
}

TEST_F(ConvArch35ExtraTest, MmodeCheckL0CDoubleBufferNFst)
{
    TestTilingBase t;
    SetMmodeBase(t);
    t.platformInfo.npuArch = Ops::Base::DAV_9201;
    t.shapeInfo.singlekD = 1;
    t.shapeInfo.singleCi1 = 1;
    t.shapeInfo.singlekH = 3;
    t.shapeInfo.singlekW = 3;
    t.shapeInfo.singleM = 32;
    t.shapeInfo.singleCo = 32;
    t.shapeInfo.singleBatch = 1;
    t.l1TilingInfo.iterateMNOrder = IterateMNOrder::ITER_N_FST;
    ConvTilingAlgorithmMmode algo(&t);
    SetMmodeAlgo(algo);
    algo.l0TilingParams.mL0 = 16;
    algo.l0TilingParams.nL0 = 16;
    algo.l0TilingParams.kL0 = 144;
    algo.l1TilingCalc.ci0HkWk = 144;
    algo.dbValue.pbAL0 = 2;
    algo.dbValue.pbBL0 = 2;
    algo.dbValue.pbCL0 = 1;
    algo.CheckL0CDoubleBuffer();
    EXPECT_EQ(algo.dbValue.pbAL0, 1u);
}

// -------------------- conv_basic_block / BBmode / numblocks --------------------

TEST_F(ConvArch35ExtraTest, BasicBlockExecuteMemoryBoundFWDimDecisionBranches)
{
    StrategyEnv env;
    TestTilingBase t;
    InitBaseTiling(t);
    auto fake = std::make_shared<FakeBBStrategy>();
    BasicBlockInfo bb = MakeValidBBInfo();
    BBCommonParams params{env.sh,   env.desc, env.attr,  env.constP, env.flag, ConvAscendcFeatureFlag::IS_LOAD3D_FLAG,
                          env.plat, 32u,      524288ULL, 262144ULL,  env.ori,  env.opt,
                          env.fixp, &t,       false,     1u};
    ConvBasicBlock flow(params, bb, fake);
    ConvBasicBlock::FWDimCandidate c;
    c.fwDim = {1, 1};
    c.strategy = std::make_tuple(IterateMNOrder::ITER_M_FST, false, false, false, false, false, false, 0.0f);
    c.tileInfo = std::make_tuple(16u, 16u, 1u, 1u, 16u);
    c.total = 1;
    c.util = 1.0f;
    c.fwDimDiff = 0;
    c.l1Score = 1.0;
    std::vector<decltype(c)> cands = {c, c};
    flow.ExecuteMemoryBoundFWDimDecision(cands);
    EXPECT_EQ(bb.mDim, 1u);

    // ORI group type branch
    env.flag.convGroupType = ConvGroupType::ORI_GROUP_CONV;
    env.ori.coPerGroup = 8;
    BBCommonParams paramsOri{
        env.sh,   env.desc, env.attr,  env.constP, env.flag, ConvAscendcFeatureFlag::IS_LOAD3D_FLAG,
        env.plat, 32u,      524288ULL, 262144ULL,  env.ori,  env.opt,
        env.fixp, &t,       false,     1u};
    BasicBlockInfo bbOri = MakeValidBBInfo();
    ConvBasicBlock flowOri(paramsOri, bbOri, fake);
    flowOri.ExecuteMemoryBoundFWDimDecision({c});
    // OPT group type branch
    env.flag.convGroupType = ConvGroupType::OPT_GROUP_CONV;
    env.opt.coutOpt = 16;
    BBCommonParams paramsOpt{
        env.sh,   env.desc, env.attr,  env.constP, env.flag, ConvAscendcFeatureFlag::IS_LOAD3D_FLAG,
        env.plat, 32u,      524288ULL, 262144ULL,  env.ori,  env.opt,
        env.fixp, &t,       false,     1u};
    BasicBlockInfo bbOpt = MakeValidBBInfo();
    ConvBasicBlock flowOpt(paramsOpt, bbOpt, fake);
    flowOpt.ExecuteMemoryBoundFWDimDecision({c});
}

TEST_F(ConvArch35ExtraTest, BasicBlockCalcMDataSizesAndPickBestBranches)
{
    StrategyEnv env;
    env.flag.convGroupType = ConvGroupType::ORI_GROUP_CONV;
    env.ori.coPerGroup = 8;
    TestTilingBase t;
    InitBaseTiling(t);
    auto fake = std::make_shared<FakeBBStrategy>();
    BasicBlockInfo bb = MakeValidBBInfo();
    BBCommonParams params{env.sh,   env.desc, env.attr,  env.constP, env.flag, ConvAscendcFeatureFlag::IS_LOAD3D_FLAG,
                          env.plat, 32u,      524288ULL, 262144ULL,  env.ori,  env.opt,
                          env.fixp, &t,       false,     1u};
    ConvBasicBlock flow(params, bb, fake);
    std::vector<ConvBasicBlock::FWDimCandidate> evaluated(2);
    evaluated[0].fwDim = {1, 1};
    evaluated[0].strategy = std::make_tuple(IterateMNOrder::ITER_M_FST, false, false, false, false, false, false, 0.0f);
    evaluated[0].tileInfo = std::make_tuple(16u, 16u, 1u, 1u, 16u);
    evaluated[1] = evaluated[0];
    auto sizes = flow.CalcMDataSizes(2, evaluated);
    EXPECT_EQ(sizes.size(), 2u);

    // ORI: total smaller
    std::vector<ConvBasicBlock::FWDimCandidate> evA(2);
    evA[0].total = 5;
    evA[0].util = 0.5f;
    evA[1].total = 3;
    evA[1].util = 0.5f;
    EXPECT_EQ(flow.PickBestByMDataSize(evA, {10, 10}), 1u);

    // util lower than best -> continue
    std::vector<ConvBasicBlock::FWDimCandidate> evB(2);
    evB[0].total = 5;
    evB[0].util = 0.5f;
    evB[1].total = 5;
    evB[1].util = 0.2f;
    EXPECT_EQ(flow.PickBestByMDataSize(evB, {10, 10}), 0u);

    // util higher than best -> best updated
    std::vector<ConvBasicBlock::FWDimCandidate> evC(2);
    evC[0].total = 5;
    evC[0].util = 0.2f;
    evC[1].total = 5;
    evC[1].util = 0.5f;
    EXPECT_EQ(flow.PickBestByMDataSize(evC, {10, 10}), 1u);

    // OPT group type branch of CalcMDataSizes (singleCo from optGroupInfo_.coutOpt)
    env.flag.convGroupType = ConvGroupType::OPT_GROUP_CONV;
    env.opt.coutOpt = 16;
    BBCommonParams paramsOpt{
        env.sh,   env.desc, env.attr,  env.constP, env.flag, ConvAscendcFeatureFlag::IS_LOAD3D_FLAG,
        env.plat, 32u,      524288ULL, 262144ULL,  env.ori,  env.opt,
        env.fixp, &t,       false,     1u};
    BasicBlockInfo bbOpt = MakeValidBBInfo();
    ConvBasicBlock flowOpt(paramsOpt, bbOpt, fake);
    auto sizesOpt = flowOpt.CalcMDataSizes(2, evaluated);
    EXPECT_EQ(sizesOpt.size(), 2u);
}

TEST_F(ConvArch35ExtraTest, BBmodeTryOptimizeL0MNTileMFstBranch)
{
    TestTilingBase t;
    InitBaseTiling(t);
    t.platformInfo.npuArch = Ops::Base::DAV_9201;
    t.platformInfo.l0ASize = 65536;
    t.platformInfo.l0BSize = 65536;
    t.platformInfo.l0CSize = 262144;
    t.shapeInfo.singlekD = 1;
    t.shapeInfo.singleCi1 = 1;
    t.shapeInfo.singlekH = 3;
    t.shapeInfo.singlekW = 3;
    t.shapeInfo.singleM = 32;
    t.shapeInfo.singleCo = 16;
    t.shapeInfo.singleBatch = 1;
    t.innerBatch = 1;
    t.cubeInfo.m0 = 16;
    t.cubeInfo.k0 = 16;
    t.cubeInfo.n0 = 16;
    t.l1TilingInfo.mAL1 = 16;
    t.l1TilingInfo.nBL1 = 32;
    BasicBlockInfo bb = MakeValidBBInfo();
    bb.kTile = 144;
    ConvTilingAlgorithmBBmode algo(&t, bb);
    algo.dbValue.pbAL0 = 2;
    algo.dbValue.pbBL0 = 2;
    algo.dbValue.pbCL0 = 1;
    algo.TryOptimizeL0MNTile();
    EXPECT_EQ(bb.mTile, 16u);
    EXPECT_EQ(bb.nTile, 16u);
    EXPECT_EQ(t.l1TilingInfo.iterateMNOrder, IterateMNOrder::ITER_M_FST);
}

TEST_F(ConvArch35ExtraTest, BBmodeConstructWithExplicitApiStrategy)
{
    TestTilingBase t;
    InitBaseTiling(t);
    BasicBlockInfo bb = MakeValidBBInfo();
    auto strategy = std::make_shared<ConvAPIStrategy>();
    ConvTilingAlgorithmBBmode algo(&t, bb, strategy);
    EXPECT_EQ(algo.GetTilingIns(), &t);
}

TEST_F(ConvArch35ExtraTest, CacheInputArgsEqualityAllFields)
{
    // Equal args evaluate the whole operator== chain (hf32Flag/dual_output/quantMode0/quantMode1 lines).
    ConvInputArgs a;
    ConvInputArgs b;
    EXPECT_TRUE(a == b);
    a.hf32Flag = true;
    EXPECT_FALSE(a == b);
    a.hf32Flag = false;
    a.quantMode1 = 1;
    EXPECT_FALSE(a == b);
}

TEST_F(ConvArch35ExtraTest, NumBlocksGetResMsplitAndC04Cost)
{
    ConvBaseDeci deci;
    deci.SetMKN(16, 16, 16);
    deci.aicoreNum_ = 32;
    deci.shapeInfo_.batch = 1;
    deci.shapeInfo_.hi = 16;
    deci.shapeInfo_.wi = 16;
    deci.shapeInfo_.ho = 16;
    deci.shapeInfo_.wo = 16;
    deci.shapeInfo_.ci = 16;
    deci.shapeInfo_.co = 16;
    deci.shapeInfo_.kh = 3;
    deci.shapeInfo_.kw = 3;
    deci.shapeInfo_.kd = 1;
    deci.shapeInfo_.dout = 1;
    deci.attrInfo_.groups = 1;
    deci.attrInfo_.strideH = 1;
    deci.attrInfo_.strideW = 1;
    deci.attrInfo_.dilationH = 1;
    deci.attrInfo_.dilationW = 1;
    deci.descInfo_.fMapDtype = ge::DT_FLOAT16;
    deci.descInfo_.weightDtype = ge::DT_FLOAT16;
    deci.descInfo_.outDtype = ge::DT_FLOAT16;
    deci.descInfo_.fMapFormat = ge::FORMAT_NCHW;
    deci.flagInfo_.convGroupType = ConvGroupType::NORMAL_CONV;
    deci.flagInfo_.mSplitModeFlag = true;
    deci.flagInfo_.enableC04Flag = false;
    deci.featureFlagInfo_ = ConvAscendcFeatureFlag::IS_LOAD3D_FLAG;
    deci.platformInfo_.npuArch = Ops::Base::DAV_3510;
    deci.platformInfo_.aicoreNum = 32;
    deci.platformInfo_.l1Size = 524288;
    deci.platformInfo_.l0aSize = 65536;
    deci.platformInfo_.l0bSize = 65536;
    deci.platformInfo_.l0cSize = 262144;
    deci.platformInfo_.ubSize = 262144;
    deci.nodeInfo_.nodeType = "Conv2DV2";
    deci.GetNumBlocksRes();
    EXPECT_GE(deci.numBlocksRes_.batchDim, 1u);
    EXPECT_GE(deci.numBlocksRes_.mDim, 1u);

    // C04 cost path
    deci.flagInfo_.enableC04Flag = true;
    NumBlocksRes res;
    res.batchDim = 1;
    res.groupDim = 1;
    res.doDim = 1;
    res.hoDim = 1;
    res.woDim = 1;
    res.nDim = 1;
    EXPECT_GT(deci.CalcCostHWsplitMode(res, 1, 16, 1), 0u);

    // HWsplit branch: mSplitModeFlag=false -> NumBlocksDecisionHWsplitMode + log (226,227)
    deci.flagInfo_.enableC04Flag = false;
    deci.flagInfo_.mSplitModeFlag = false;
    deci.numBlocksRanges_ = {};
    deci.numBlocksInit_ = {};
    deci.GetNumBlocksRes();
    EXPECT_GE(deci.numBlocksRes_.hoDim, 1u);
}

// -------------------- basic block strategy header reachable branches --------------------

TEST_F(ConvArch35ExtraTest, BasicBlockStrategyHeaderDirectBranches)
{
    StrategyEnv env;
    TestTilingBase t;
    InitBaseTiling(t);
    BBCommonParams params{env.sh,   env.desc, env.attr,  env.constP, env.flag, ConvAscendcFeatureFlag::IS_LOAD3D_FLAG,
                          env.plat, 32u,      524288ULL, 262144ULL,  env.ori,  env.opt,
                          env.fixp, &t,       false,     1u};
    BasicBlockInfo bb = MakeValidBBInfo();

    // conv2d strategy: GetDoCut / ExecuteBatchMDimDecision / SetCandidateSingleOutputShape
    Conv2DBasicBlockStrategy strat2d;
    EXPECT_EQ(strat2d.GetDoCut(params), 1u);
    bb.fDim = 24;
    bb.mCut = 4;
    env.sh.batch = 4;
    env.sh.ho = 16;
    env.sh.wo = 16;
    strat2d.ExecuteBatchMDimDecision(params, bb);
    EXPECT_GE(bb.mDim, 1u);
    env.flag.convGroupType = ConvGroupType::ORI_GROUP_CONV;
    env.ori.coPerGroup = 8;
    strat2d.SetCandidateSingleOutputShape(params, bb, 1);
    env.flag.convGroupType = ConvGroupType::OPT_GROUP_CONV;
    env.opt.coutOpt = 16;
    strat2d.SetCandidateSingleOutputShape(params, bb, 1);
    env.flag.convGroupType = ConvGroupType::NORMAL_CONV;

    // base strategy: ShouldUseBasicBlockMN with ORI group and ShouldAdjustMnTile default true
    env.flag.convGroupType = ConvGroupType::ORI_GROUP_CONV;
    env.ori.coPerGroup = 8;
    EXPECT_TRUE(strat2d.ShouldUseBasicBlockMN(params, 16, 16));
    env.flag.convGroupType = ConvGroupType::NORMAL_CONV;
    BasicBlockInfo bbAdj = MakeValidBBInfo();
    EXPECT_TRUE(strat2d.ShouldAdjustMnTile(params, bbAdj));
    strat2d.CalcL0InitParams(params, bbAdj, 262144);
    EXPECT_GT(bbAdj.mIn, 0u);

    // conv3d strategy: ExecuteBatchMDimDecision / SetCandidateSingleOutputShape / ShouldAdjustMnTile true
    Conv3DBasicBlockStrategy strat3d;
    BasicBlockInfo bb3 = MakeValidBBInfo();
    bb3.fDim = 8;
    bb3.doCut = 2;
    env.sh.batch = 2;
    env.sh.dout = 2;
    env.sh.ho = 8;
    env.sh.wo = 8;
    env.sh.kh = 3;
    env.sh.kw = 3;
    env.sh.kd = 3;
    strat3d.ExecuteBatchMDimDecision(params, bb3);
    EXPECT_GE(bb3.mDim, 1u);
    env.sh.ho = 0;
    env.sh.wo = 0;
    strat3d.ExecuteBatchMDimDecision(params, bb3);
    env.sh.ho = 16;
    env.sh.wo = 16;
    env.flag.convGroupType = ConvGroupType::ORI_GROUP_CONV;
    strat3d.SetCandidateSingleOutputShape(params, bb3, 1);
    env.flag.convGroupType = ConvGroupType::OPT_GROUP_CONV;
    env.opt.coutOpt = 16;
    strat3d.SetCandidateSingleOutputShape(params, bb3, 1);
    env.flag.convGroupType = ConvGroupType::NORMAL_CONV;
    BasicBlockInfo bb3Adj = MakeValidBBInfo();
    bb3Adj.nTile = 64;
    env.sh.kh = 3;
    env.sh.kw = 3;
    bb3Adj.doCut = 2;
    bb3Adj.mCut = 16;
    EXPECT_TRUE(strat3d.ShouldAdjustMnTile(params, bb3Adj));
    strat3d.CalcL0InitParams(params, bb3Adj, 262144);
}
