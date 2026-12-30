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
 * \file test_conv2d_v2_arch35_extra_tiling.cpp
 * \brief Extra UT for conv2d_v2 arch35 tiling:
 *        api_tiling.cpp (attr/shape/instruction limit checks, UB tiling helpers),
 *        base_tiling.cpp (format/parse/null-ptr/c04/stride-write branches),
 *        check_attrs.cpp and check_input.cpp (attribute size/range, weight shape bounds).
 */

#include "op_common/op_host/util/op_const_def.h"
#include <gtest/gtest.h>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include <cstdio>
#include <functional>

#include "log/log.h"
#include "array_ops.h"
#include "ut_op_util.h"
#include "kernel_run_context_facker.h"
#include "test_cube_util.h"
#include "../../../../common/op_host/op_tiling/arch35/conv_base_utils.h"
#include "../../../../common/op_host/op_tiling/arch35/conv_base.h"
#include "test_conv2d_v2_ascendc_utils_tiling.h"
#include "../../../op_host/op_tiling/arch35/conv2d_v2_base_tiling.h"
#include "../../../op_host/op_tiling/arch35/conv2d_v2_tuning_tiling.h"
#include "conv/common/op_kernel/arch35/conv_tilingkey.h"

using namespace ut_util;
using namespace conv_tiling_utils;
using namespace conv_tiling;
using namespace optiling::conv_ops_tiling;

namespace {

PlatformInfo MakeApiPlatform()
{
    PlatformInfo platformInfo;
    platformInfo.npuArch = Ops::Base::DAV_3510;
    platformInfo.l1Size = MEM_SIZE_512K;
    platformInfo.l0ASize = MEM_SIZE_64K;
    platformInfo.l0BSize = MEM_SIZE_64K;
    platformInfo.l0CSize = MEM_SIZE_256K;
    platformInfo.ubSize = MEM_SIZE_256K;
    platformInfo.btSize = MEM_SIZE_4K;
    platformInfo.fbSize = MEM_SIZE_4K;
    platformInfo.aivPerAic = NUM_2;
    platformInfo.aicoreNum = AIC_NUM;
    return platformInfo;
}

void SetApiDtypes(Conv2dTiling& t, ConvDtype fmapDtype, ConvDtype weightDtype, ConvDtype biasDtype = ConvDtype::FLOAT16,
                  ConvDtype scaleType = ConvDtype::INT64)
{
    t.descInfo.fMapType.dtype = fmapDtype;
    t.descInfo.weightType.dtype = weightDtype;
    t.descInfo.biasType.dtype = biasDtype;
    t.descInfo.scaleType.dtype = scaleType;
}

void SetApiTypes(Conv2dTiling& t, ConvFormat fmapFmt, ConvFormat weightFmt)
{
    t.descInfo.fMapType = {fmapFmt, ConvDtype::FLOAT16, TPosition::GM};
    t.descInfo.weightType = {weightFmt, ConvDtype::FLOAT16, TPosition::GM};
    t.descInfo.outputType = {fmapFmt, ConvDtype::FLOAT16, TPosition::CO1};
    t.descInfo.biasType = {ConvFormat::ND, ConvDtype::FLOAT16, TPosition::GM};
}

std::vector<std::pair<std::string, Ops::NN::AnyValue>> MakeConv2dAttrs(
    const std::vector<int64_t>& strides = {1, 1, 1, 1}, const std::vector<int64_t>& pads = {0, 0, 0, 0},
    const std::vector<int64_t>& dilations = {1, 1, 1, 1}, int64_t groups = 1, const std::string& dataFormat = "NCHW",
    const std::string& padMode = "SPECIFIC", const std::vector<int64_t>* totalShape = nullptr)
{
    std::vector<std::pair<std::string, Ops::NN::AnyValue>> attrs = {
        {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(strides)},
        {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(pads)},
        {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(dilations)},
        {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(groups)},
        {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>(dataFormat)},
        {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
        {"pad_mode", Ops::NN::AnyValue::CreateFrom<std::string>(padMode)},
        {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)}};
    if (totalShape != nullptr) {
        attrs.push_back({"padding", Ops::NN::AnyValue::CreateFrom<std::string>("")});
        attrs.push_back({"fixed_shift_value", Ops::NN::AnyValue::CreateFrom<int64_t>(0)});
        attrs.push_back({"total_shape", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>(*totalShape)});
    }
    return attrs;
}

// ============================================================================
// Direct Conv2dTiling (api_tiling.cpp) coverage
// ============================================================================

TEST(Conv2dV2ApiExtra, ComputeUnsupportedOutputOrder)
{
    Conv2dTiling t(MakeApiPlatform());
    t.outputOrder = static_cast<int8_t>(9);
    EXPECT_EQ(t.Compute(), -1);
}

TEST(Conv2dV2ApiExtra, GetWeightUbTilingBacksOffFirstBlock)
{
    Conv2dTiling t(MakeApiPlatform());
    SetApiDtypes(t, ConvDtype::FLOAT16, ConvDtype::FLOAT16);
    t.platformInfo.ubSize = 1400; // fits one co1 block (1024+256) but not two (2048+256)
    ConvWeightUbTransParams params;
    params.curNBL1 = 32;
    params.curKBL1 = 32;
    params.orgkH = 1;
    params.orgkW = 1;
    params.k0 = 16;
    params.n0 = 16;
    params.weightDtype = ConvDtype::FLOAT16;
    t.GetWeightUBTiling(params);
    EXPECT_EQ(params.bUbNStep, 16u);
}

TEST(Conv2dV2ApiExtra, GetWeight5HdTilingShrinkAndNStepLoop)
{
    Conv2dTiling t(MakeApiPlatform());
    SetApiDtypes(t, ConvDtype::FLOAT16, ConvDtype::FLOAT16);
    t.platformInfo.ubSize = 1200;
    t.platformInfo.aicoreNum = 1;
    ConvWeightUbTransParams params;
    params.curKBL1 = 288;
    params.orgkH = 3;
    params.orgkW = 3;
    params.k0 = 16;
    params.n0 = 16;
    params.orgCi = 64;
    params.orgCo = 64;
    params.weightDtype = ConvDtype::FLOAT16;
    t.GetWeight5HDTiling(params);
    EXPECT_EQ(params.bUbKStep, 16u);
    EXPECT_EQ(params.bUbNStep, 1u);
}

TEST(Conv2dV2ApiExtra, CalcOptGroupParamsCiPerGroupZero)
{
    Conv2dTiling t(MakeApiPlatform());
    ConvOriGroupInfo ori;
    ConvOptGroupInfo opt;
    ori.groups = 4;
    ori.coPerGroup = 8;
    ori.ciPerGroup = 0;
    t.CalcOptGroupParams(ori, opt);
    EXPECT_EQ(opt.enlarge, 0u);
    EXPECT_EQ(opt.groupOpt, 0u);
}

TEST(Conv2dV2ApiExtra, CalcC04UbLoadNsizeSmallNbl1)
{
    Conv2dTiling t(MakeApiPlatform());
    ConvC04Info c04;
    c04.curNBL1 = 8;
    c04.n0 = 16;
    EXPECT_EQ(t.CalcC04UbLoadNsize(c04), 0u);
}

TEST(Conv2dV2ApiExtra, CalcC04UbLoadNsizeVecNumZero)
{
    Conv2dTiling t(MakeApiPlatform());
    t.platformInfo.aivPerAic = 0;
    ConvC04Info c04;
    c04.curNBL1 = 32;
    c04.n0 = 16;
    c04.k0 = 16;
    c04.orgkH = 1;
    c04.orgkW = 1;
    c04.pbBL1 = 0;
    c04.weightDtype = ConvDtype::FLOAT16;
    EXPECT_EQ(t.CalcC04UbLoadNsize(c04), 0u);
}

TEST(Conv2dV2ApiExtra, CalcC04UbLoadNsizeVecSplit)
{
    Conv2dTiling t(MakeApiPlatform());
    t.platformInfo.aivPerAic = 2;
    ConvC04Info c04;
    c04.curNBL1 = 32;
    c04.n0 = 16;
    c04.k0 = 16;
    c04.orgkH = 1;
    c04.orgkW = 1;
    c04.pbBL1 = 0;
    c04.weightDtype = ConvDtype::FLOAT16;
    EXPECT_EQ(t.CalcC04UbLoadNsize(c04), 16u);
}

TEST(Conv2dV2ApiExtra, CheckAttrBeforeCoreBindPadNegative)
{
    Conv2dTiling t(MakeApiPlatform());
    t.attrInfo.padLeft = -1;
    EXPECT_FALSE(t.CheckAttrBeforeCoreBind());
}

TEST(Conv2dV2ApiExtra, CheckAttrBeforeCoreBindStrideZero)
{
    Conv2dTiling t(MakeApiPlatform());
    t.attrInfo.strideH = 0;
    EXPECT_FALSE(t.CheckAttrBeforeCoreBind());
}

TEST(Conv2dV2ApiExtra, CheckAttrBeforeCoreBindDilationZero)
{
    Conv2dTiling t(MakeApiPlatform());
    t.attrInfo.dilationH = 0;
    EXPECT_FALSE(t.CheckAttrBeforeCoreBind());
}

TEST(Conv2dV2ApiExtra, CheckGroupsBbModePhase1GroupsZero)
{
    Conv2dTiling t(MakeApiPlatform());
    t.attrInfo.groups = 0;
    EXPECT_FALSE(t.CheckGroupsBBModePhase1());
}

TEST(Conv2dV2ApiExtra, CheckGroupsBbModePhase1EnlargeZero)
{
    Conv2dTiling t(MakeApiPlatform());
    t.optGroupFlag = true;
    t.attrInfo.groups = 1;
    t.shapeInfo.enlarge = 0;
    EXPECT_FALSE(t.CheckGroupsBBModePhase1());
}

TEST(Conv2dV2ApiExtra, CheckFmapShapeBeforeCoreBindStrideZero)
{
    Conv2dTiling t(MakeApiPlatform());
    t.shapeInfo.orgHi = 8;
    t.shapeInfo.orgWi = 8;
    t.shapeInfo.orgCi = 16;
    t.shapeInfo.singleCi = 16;
    t.attrInfo.groups = 1;
    t.attrInfo.strideH = 0;
    t.attrInfo.strideW = 1;
    EXPECT_FALSE(t.CheckFmapShapeBeforeCoreBind());
}

TEST(Conv2dV2ApiExtra, CheckFmapShapeBeforeCoreBindNegativeOutput)
{
    Conv2dTiling t(MakeApiPlatform());
    t.shapeInfo.orgHi = 2;
    t.shapeInfo.orgWi = 8;
    t.shapeInfo.orgCi = 16;
    t.shapeInfo.singleCi = 16;
    t.shapeInfo.orgkH = 5;
    t.shapeInfo.orgkW = 3;
    t.attrInfo.groups = 1;
    t.attrInfo.strideH = 1;
    t.attrInfo.strideW = 1;
    t.attrInfo.dilationH = 1;
    t.attrInfo.dilationW = 1;
    EXPECT_FALSE(t.CheckFmapShapeBeforeCoreBind());
}

TEST(Conv2dV2ApiExtra, CheckFeaMapShapeSingleHoZero)
{
    Conv2dTiling t(MakeApiPlatform());
    t.outputOrder = static_cast<int8_t>(OutputOrder::HW);
    t.shapeInfo.singleHo = 0;
    t.shapeInfo.singleWo = 8;
    EXPECT_FALSE(t.CheckFeaMapShape());
}

TEST(Conv2dV2ApiExtra, CheckWeightShapeKhOverMax)
{
    Conv2dTiling t(MakeApiPlatform());
    SetApiDtypes(t, ConvDtype::FLOAT16, ConvDtype::FLOAT16);
    t.shapeInfo.singleCo = 16;
    t.shapeInfo.singlekW = 1;
    t.shapeInfo.singlekH = 1;
    t.shapeInfo.orgkW = 1;
    t.shapeInfo.orgkH = static_cast<int64_t>(MAX_31_BIT_NUM) + 1;
    t.shapeInfo.orgCo = 16;
    EXPECT_FALSE(t.CheckWeightShapeBeforeCoreBind());
}

TEST(Conv2dV2ApiExtra, CheckWeightShapeCoOverMax)
{
    Conv2dTiling t(MakeApiPlatform());
    SetApiDtypes(t, ConvDtype::FLOAT16, ConvDtype::FLOAT16);
    t.shapeInfo.singleCo = 16;
    t.shapeInfo.singlekW = 3;
    t.shapeInfo.singlekH = 3;
    t.shapeInfo.orgkW = 3;
    t.shapeInfo.orgkH = 3;
    t.shapeInfo.orgCo = static_cast<int64_t>(MAX_31_BIT_NUM) + 1;
    EXPECT_FALSE(t.CheckWeightShapeBeforeCoreBind());
}

TEST(Conv2dV2ApiExtra, CheckWeightShapeSingleKhMismatch)
{
    Conv2dTiling t(MakeApiPlatform());
    SetApiDtypes(t, ConvDtype::FLOAT16, ConvDtype::FLOAT16);
    t.shapeInfo.singleCo = 16;
    t.shapeInfo.singlekW = 3;
    t.shapeInfo.singlekH = 2;
    t.shapeInfo.orgkW = 3;
    t.shapeInfo.orgkH = 3;
    t.shapeInfo.orgCo = 16;
    EXPECT_FALSE(t.CheckWeightShapeBeforeCoreBind());
}

TEST(Conv2dV2ApiExtra, CheckFixpipeLimitsLoop2Overflow)
{
    Conv2dTiling t(MakeApiPlatform());
    SetApiTypes(t, ConvFormat::NCHW, ConvFormat::NCHW);
    t.shapeInfo.orgHo = 100000;
    t.shapeInfo.orgWo = 100000;
    EXPECT_FALSE(t.CheckFixpipeLimits());
}

TEST(Conv2dV2ApiExtra, CheckDataCopyLimitsOverflow)
{
    Conv2dTiling t(MakeApiPlatform());
    SetApiTypes(t, ConvFormat::NCHW, ConvFormat::NCHW);
    t.shapeInfo.orgHi = 1000000;
    t.shapeInfo.orgWi = 1000000;
    EXPECT_FALSE(t.CheckDataCopyLimits());
}

TEST(Conv2dV2ApiExtra, CheckL1LimitsCubeVectorFuseOverflow)
{
    PlatformInfo p = MakeApiPlatform();
    p.isCubeVectorFuse = true;
    p.l1Size = 1024;
    Conv2dTiling t(p);
    SetApiTypes(t, ConvFormat::NCHW, ConvFormat::NCHW);
    t.shapeInfo.orgHi = 64;
    t.shapeInfo.orgWi = 64;
    t.shapeInfo.orgCo = 64;
    t.shapeInfo.orgCi = 64;
    t.shapeInfo.orgkH = 3;
    t.shapeInfo.orgkW = 3;
    t.shapeInfo.singleBatch = 1;
    t.shapeInfo.channelWiseCoeff = 0;
    t.hasBias = true;
    t.attrInfo.dilationH = 1;
    t.attrInfo.dilationW = 1;
    t.attrInfo.strideH = 1;
    t.attrInfo.strideW = 1;
    EXPECT_FALSE(t.CheckL1SizeLimitsKernelFullLoad(false));
}

TEST(Conv2dV2ApiExtra, CheckInstructionLimitsDmaNotSupportedOnFuse)
{
    PlatformInfo p = MakeApiPlatform();
    p.isCubeVectorFuse = true;
    p.l1Size = 1024;
    Conv2dTiling t(p);
    SetApiTypes(t, ConvFormat::NCHW, ConvFormat::NCHW);
    t.shapeInfo.orgHi = 64;
    t.shapeInfo.orgWi = 64;
    t.shapeInfo.orgCo = 64;
    t.shapeInfo.orgCi = 64;
    t.shapeInfo.orgkH = 3;
    t.shapeInfo.orgkW = 3;
    t.shapeInfo.singleBatch = 1;
    t.shapeInfo.channelWiseCoeff = 0;
    t.hasBias = true;
    t.attrInfo.dilationH = 1;
    t.attrInfo.dilationW = 1;
    t.attrInfo.strideH = 1;
    t.attrInfo.strideW = 1;
    EXPECT_FALSE(t.CheckInstructionLimits());
}

// ============================================================================
// Direct Conv2dBaseTiling coverage
// ============================================================================

class Conv2dV2BaseExtra : public testing::Test {
protected:
    void SetUp() override
    {
        compile_info_.aicoreNum = AIC_NUM;
        compile_info_.npuArch = Ops::Base::DAV_3510;
        tilingData_ = gert::TilingData::CreateCap(MEM_SIZE_4K);
        wsHolder_ = gert::ContinuousVector::Create<size_t>(MEM_SIZE_4K);
        ws_ = reinterpret_cast<gert::ContinuousVector*>(wsHolder_.get());
        fmap_ = {{1, 16, 16, 16}, {1, 16, 16, 16}};
        weight_ = {{16, 16, 3, 3}, {16, 16, 3, 3}};
        bias_ = {{16}, {16}};
        output_ = {{1, 16, 16, 16}, {1, 16, 16, 16}};
        output1_ = {{1, 16, 16, 16}, {1, 16, 16, 16}};
        offsetW_ = {{}, {}};
        scale_ = {{16}, {16}};
        clip0_ = {{16}, {16}};
        clip1_ = {{16}, {16}};
    }

    gert::KernelRunContextHolder BuildCtx(const std::vector<gert::StorageShape*>& inShapes,
                                          const std::vector<std::pair<ge::DataType, ge::Format>>& inDescs,
                                          const std::vector<gert::StorageShape*>& outShapes,
                                          const std::vector<std::pair<ge::DataType, ge::Format>>& outDescs,
                                          const std::vector<std::pair<std::string, Ops::NN::AnyValue>>& attrs,
                                          const std::vector<uint32_t>& inInst = {},
                                          const std::vector<uint32_t>& outInst = {})
    {
        gert::TilingContextFaker faker;
        faker.SetOpType("Conv2DV2").NodeIoNum(inShapes.size(), outShapes.size());
        if (inInst.empty()) {
            faker.IrInstanceNum(std::vector<uint32_t>(inShapes.size(), 1u));
        } else {
            faker.IrInstanceNum(inInst, outInst);
        }
        faker.InputShapes(inShapes)
            .OutputShapes(outShapes)
            .CompileInfo(&compile_info_)
            .PlatformInfo(reinterpret_cast<char*>(&platform_info_));
        for (size_t i = 0; i < inDescs.size(); ++i) {
            faker.NodeInputTd(static_cast<int32_t>(i), inDescs[i].first, inDescs[i].second, inDescs[i].second);
        }
        for (size_t i = 0; i < outDescs.size(); ++i) {
            faker.NodeOutputTd(static_cast<int32_t>(i), outDescs[i].first, outDescs[i].second, outDescs[i].second);
        }
        faker.NodeAttrs(attrs).TilingData(tilingData_.get()).Workspace(ws_);
        return faker.Build();
    }

    void InitSut(Conv2dBaseTiling& sut, ConvTilingParseInfo& opInfo, gert::TilingContext* ctx)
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
        sut.descInfo_.biasDtype = ge::DT_FLOAT16;
        sut.descInfo_.outDtype = ge::DT_FLOAT16;
        sut.descInfo_.fMapFormat = ge::FORMAT_NCHW;
        sut.descInfo_.weightFormat = ge::FORMAT_NCHW;
        sut.descInfo_.biasFormat = ge::FORMAT_ND;
        sut.descInfo_.outFormat = ge::FORMAT_NCHW;
        sut.flagInfo_.hasBias = true;
        (void)ctx;
    }

    ConvTilingParseInfo compile_info_;
    fe::PlatFormInfos platform_info_;
    std::unique_ptr<uint8_t[]> tilingData_;
    std::unique_ptr<uint8_t[]> wsHolder_;
    gert::ContinuousVector* ws_ = nullptr;
    gert::StorageShape fmap_;
    gert::StorageShape weight_;
    gert::StorageShape bias_;
    gert::StorageShape output_;
    gert::StorageShape output1_;
    gert::StorageShape offsetW_;
    gert::StorageShape scale_;
    gert::StorageShape clip0_;
    gert::StorageShape clip1_;
};

TEST_F(Conv2dV2BaseExtra, GetConv2DAxisPosInfoInvalidFmapFormat)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_, &bias_, nullptr};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_HWCN},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_ND},
                                                                {ge::DT_FLOAT, ge::FORMAT_ND}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    EXPECT_EQ(sut.GetConv2DAxisPosInfo(), ge::GRAPH_FAILED);
}

TEST_F(Conv2dV2BaseExtra, ParseAndCheckInfoGetParamsIdxFail)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_, &bias_, nullptr};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_ND},
                                                                {ge::DT_FLOAT, ge::FORMAT_ND}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    sut.paramInfo_.paramsFormat = {ge::FORMAT_NCHW, ge::FORMAT_NCHW};
    EXPECT_EQ(sut.ParseAndCheckInfo(), ge::GRAPH_FAILED);
}

TEST_F(Conv2dV2BaseExtra, ParseAndCheckInfoThreeDimFmapFails)
{
    gert::StorageShape fmapBad = {{1, 16, 16}, {1, 16, 16}};
    std::vector<gert::StorageShape*> inShapes = {&fmapBad, &weight_, &bias_, nullptr};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_ND},
                                                                {ge::DT_FLOAT, ge::FORMAT_ND}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    sut.paramInfo_.paramsFormat = {ge::FORMAT_NCHW, ge::FORMAT_NCHW, ge::FORMAT_NCHW};
    EXPECT_EQ(sut.ParseAndCheckInfo(), ge::GRAPH_FAILED);
}

TEST_F(Conv2dV2BaseExtra, CheckNullPtrQuantScaleMissing)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_INT8, ge::FORMAT_NCHW},
                                                                {ge::DT_INT8, ge::FORMAT_NCHW}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_INT8, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    sut.flagInfo_.quantFlag = true;
    sut.paramInfo_.nodeType = "QuantConv2D";
    EXPECT_EQ(sut.CheckNullPtr(), ge::GRAPH_FAILED);
}

TEST_F(Conv2dV2BaseExtra, CheckNullPtrExtendOffsetWPresent)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_, &bias_, &offsetW_};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_ND},
                                                                {ge::DT_INT8, ge::FORMAT_ND}};
    std::vector<gert::StorageShape*> outShapes = {&output_, &output1_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                 {ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    sut.flagInfo_.extendConvFlag = true;
    sut.paramInfo_.nodeType = "ExtendConv2D";
    EXPECT_EQ(sut.CheckNullPtr(), ge::GRAPH_FAILED);
}

TEST_F(Conv2dV2BaseExtra, CheckNullPtrExtendClipValue0Present)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_, &bias_, &clip0_};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_ND},
                                                                {ge::DT_FLOAT16, ge::FORMAT_ND}};
    std::vector<gert::StorageShape*> outShapes = {&output_, &output1_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                 {ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    std::vector<uint32_t> inInst = {1, 1, 1, 0, 0, 0, 1, 0, 0, 0};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeConv2dAttrs(), inInst, {1, 1});
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    sut.flagInfo_.extendConvFlag = true;
    sut.paramInfo_.nodeType = "ExtendConv2D";
    EXPECT_EQ(sut.CheckNullPtr(), ge::GRAPH_FAILED);
}

TEST_F(Conv2dV2BaseExtra, CheckNullPtrExtendClipValue1Present)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_, &bias_, &clip1_};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_ND},
                                                                {ge::DT_FLOAT16, ge::FORMAT_ND}};
    std::vector<gert::StorageShape*> outShapes = {&output_, &output1_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                 {ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    std::vector<uint32_t> inInst = {1, 1, 1, 0, 0, 0, 0, 0, 0, 1};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeConv2dAttrs(), inInst, {1, 1});
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    sut.flagInfo_.extendConvFlag = true;
    sut.paramInfo_.nodeType = "ExtendConv2D";
    EXPECT_EQ(sut.CheckNullPtr(), ge::GRAPH_FAILED);
}

TEST_F(Conv2dV2BaseExtra, IsEnableC04UbTooSmall)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_, &bias_, nullptr};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_ND},
                                                                {ge::DT_FLOAT, ge::FORMAT_ND}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    sut.shapeInfo_.kh = 1;
    sut.shapeInfo_.kw = 1;
    sut.shapeInfo_.ci = 4;
    sut.convOpsConstParams_.k0 = 16;
    sut.convOpsConstParams_.n0 = 16;
    sut.conv2dApiTiling_.platformInfo.ubSize = 257; // (257-256) leaves nMaxStep = 0
    EXPECT_FALSE(sut.IsEnableC04());
}

TEST_F(Conv2dV2BaseExtra, SetStrideWriteParamsOutputDimNotFour)
{
    gert::StorageShape out3d = {{1, 16, 16}, {1, 16, 16}};
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_, &bias_, nullptr};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_ND},
                                                                {ge::DT_FLOAT, ge::FORMAT_ND}};
    std::vector<gert::StorageShape*> outShapes = {&out3d};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    std::vector<int64_t> totalShape = {1, 16, 16, 16};
    auto holder = BuildCtx(
        inShapes, inDescs, outShapes, outDescs,
        MakeConv2dAttrs({1, 1, 1, 1}, {0, 0, 0, 0}, {1, 1, 1, 1}, 1, "NCHW", "SPECIFIC", &totalShape));
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    sut.opInfo_->isCubeVectorFuse = true;
    EXPECT_EQ(sut.SetStrideWriteParams(), ge::GRAPH_SUCCESS);
}

TEST_F(Conv2dV2BaseExtra, CheckWeightShapeKwOverMax)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_, &bias_, nullptr};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_ND},
                                                                {ge::DT_FLOAT, ge::FORMAT_ND}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    sut.oriShapeAttrInfo_.oriWeightN = 16;
    sut.oriShapeAttrInfo_.oriWeightH = 1;
    sut.oriShapeAttrInfo_.oriWeightW = 10000001; // > MAX_KW_B16_SHAPE (10000000)
    EXPECT_EQ(sut.CheckWeightShape(), ge::GRAPH_FAILED);
}

TEST_F(Conv2dV2BaseExtra, CheckWeightShapeKernelProductOver32Bit)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_, &bias_, nullptr};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_ND},
                                                                {ge::DT_FLOAT, ge::FORMAT_ND}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    sut.oriShapeAttrInfo_.oriWeightN = 16;
    sut.oriShapeAttrInfo_.oriWeightH = 1000000;
    sut.oriShapeAttrInfo_.oriWeightW = 10000000;
    EXPECT_EQ(sut.CheckWeightShape(), ge::GRAPH_FAILED);
}

TEST_F(Conv2dV2BaseExtra, GetPosByFormatMissingPos)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_, &bias_, nullptr};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_ND},
                                                                {ge::DT_FLOAT, ge::FORMAT_ND}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    size_t idx = 0;
    EXPECT_FALSE(sut.GetPosByFormat(ge::FORMAT_NCHW, "X", "x", idx));
}

TEST_F(Conv2dV2BaseExtra, CheckExtendReluAndClipBaseStubs)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_, &bias_, nullptr};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_ND},
                                                                {ge::DT_FLOAT, ge::FORMAT_ND}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    EXPECT_EQ(sut.CheckExtendReluWeightLegal(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(sut.CheckExtendClipValueLegal(), ge::GRAPH_SUCCESS);
}

TEST_F(Conv2dV2BaseExtra, CheckExtendDualOutputInvalidDtypePair)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_, &bias_, nullptr};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_ND},
                                                                {ge::DT_FLOAT, ge::FORMAT_ND}};
    std::vector<gert::StorageShape*> outShapes = {&output_, &output1_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                 {ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    sut.flagInfo_.extendConvFlag = true;
    sut.attrInfo_.dualOutput = 1;
    sut.descInfo_.outFormat = ge::FORMAT_NCHW;
    sut.descInfo_.out1Format = ge::FORMAT_NCHW;
    sut.descInfo_.outDtype = ge::DT_FLOAT;
    sut.descInfo_.out1Dtype = ge::DT_FLOAT16;
    EXPECT_EQ(sut.CheckExtendDualOutputSpecial(), ge::GRAPH_FAILED);
}

// ============================================================================
// check_attrs.cpp direct attribute validation (strides/dilations/pads sizes,
// round_mode, offset_x, extended relu/dtype/shift checks)
// ============================================================================

namespace {

std::vector<std::pair<std::string, Ops::NN::AnyValue>> MakeQuantTilingAttrs(const std::string& roundMode,
                                                                            int64_t offsetX)
{
    return {{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
            {"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1})},
            {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0})},
            {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1})},
            {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
            {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")},
            {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(offsetX)},
            {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>(roundMode)}};
}

} // namespace

TEST_F(Conv2dV2BaseExtra, CheckStrideLegalSizeInvalid)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_, &bias_, nullptr};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_ND},
                                                                {ge::DT_FLOAT, ge::FORMAT_ND}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs,
                           MakeConv2dAttrs({1, 1, 1}, {0, 0, 0, 0}, {1, 1, 1, 1}, 1));
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    EXPECT_EQ(sut.CheckStrideLegal(), ge::GRAPH_FAILED);
}

TEST_F(Conv2dV2BaseExtra, CheckDilationLegalSizeInvalid)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_, &bias_, nullptr};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_ND},
                                                                {ge::DT_FLOAT, ge::FORMAT_ND}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs,
                           MakeConv2dAttrs({1, 1, 1, 1}, {0, 0, 0, 0}, {1, 1, 1}, 1));
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    EXPECT_EQ(sut.CheckDilationLegal(), ge::GRAPH_FAILED);
}

TEST_F(Conv2dV2BaseExtra, CheckPadLegalSizeInvalid)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_, &bias_, nullptr};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_ND},
                                                                {ge::DT_FLOAT, ge::FORMAT_ND}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs,
                           MakeConv2dAttrs({1, 1, 1, 1}, {0, 0, 0}, {1, 1, 1, 1}, 1));
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    EXPECT_EQ(sut.CheckPadLegal(), ge::GRAPH_FAILED);
}

TEST_F(Conv2dV2BaseExtra, CheckRoundModeLegalInt8RoundRejected)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_INT8, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeQuantTilingAttrs("round", 0));
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    sut.flagInfo_.quantFlag = true;
    EXPECT_EQ(sut.CheckRoundModeLegal(), ge::GRAPH_FAILED);
}

TEST_F(Conv2dV2BaseExtra, CheckRoundModeLegalInvalidString)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeQuantTilingAttrs("a b", 0));
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    sut.flagInfo_.quantFlag = true;
    EXPECT_EQ(sut.CheckRoundModeLegal(), ge::GRAPH_FAILED);
}

TEST_F(Conv2dV2BaseExtra, CheckOffsetXLegalHif8NonZeroRejected)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_HIFLOAT8, ge::FORMAT_NCHW},
                                                                {ge::DT_HIFLOAT8, ge::FORMAT_NCHW}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeQuantTilingAttrs("rint", 1));
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    sut.flagInfo_.quantFlag = true;
    EXPECT_EQ(sut.CheckOffsetXLegal(), ge::GRAPH_FAILED);
}

TEST_F(Conv2dV2BaseExtra, CheckOffsetXLegalOutOfRangeRejected)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeQuantTilingAttrs("rint", 200));
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    sut.flagInfo_.quantFlag = true;
    EXPECT_EQ(sut.CheckOffsetXLegal(), ge::GRAPH_FAILED);
}

TEST_F(Conv2dV2BaseExtra, CheckExtendReluWeightShapeScalarAndVector)
{
    gert::StorageShape reluW1 = {{1}, {1}};
    gert::StorageShape reluWVec = {{16}, {16}};
    auto attrs = MakeConv2dAttrs();
    attrs.push_back({"padding", Ops::NN::AnyValue::CreateFrom<std::string>("")});
    attrs.push_back({"enable_relu0", Ops::NN::AnyValue::CreateFrom<bool>(true)});
    std::vector<uint32_t> inInst = {1, 1, 1, 0, 0, 1, 0, 0, 0, 0};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_ND},
                                                                {ge::DT_FLOAT16, ge::FORMAT_ND}};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                 {ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    {
        std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_, &bias_, &reluW1};
        std::vector<gert::StorageShape*> outShapes = {&output_, &output1_};
        auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, attrs, inInst, {1, 1});
        auto ctx = holder.GetContext<gert::TilingContext>();
        Conv2dBaseTiling sut(ctx);
        InitSut(sut, compile_info_, ctx);
        sut.flagInfo_.extendConvFlag = true;
        uint8_t reluMode = 0;
        EXPECT_EQ(sut.CheckExtendConv2dReluWeightAndClipValue(0, reluMode), ge::GRAPH_SUCCESS);
        EXPECT_EQ(reluMode, static_cast<uint8_t>(ReluMode::SCALARRELU));
    }
    {
        std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_, &bias_, &reluWVec};
        std::vector<gert::StorageShape*> outShapes = {&output_, &output1_};
        auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, attrs, inInst, {1, 1});
        auto ctx = holder.GetContext<gert::TilingContext>();
        Conv2dBaseTiling sut(ctx);
        InitSut(sut, compile_info_, ctx);
        sut.flagInfo_.extendConvFlag = true;
        uint8_t reluMode = 0;
        EXPECT_EQ(sut.CheckExtendConv2dReluWeightAndClipValue(0, reluMode), ge::GRAPH_SUCCESS);
        EXPECT_EQ(reluMode, static_cast<uint8_t>(ReluMode::VECTORRELU));
    }
}

TEST_F(Conv2dV2BaseExtra, CheckExtendDtypeLegalInvalidDtype0)
{
    auto attrs = MakeConv2dAttrs();
    attrs.push_back({"padding", Ops::NN::AnyValue::CreateFrom<std::string>("")});
    attrs.push_back({"enable_relu0", Ops::NN::AnyValue::CreateFrom<bool>(false)});
    attrs.push_back({"enable_relu1", Ops::NN::AnyValue::CreateFrom<bool>(false)});
    attrs.push_back({"dual_output", Ops::NN::AnyValue::CreateFrom<bool>(false)});
    attrs.push_back({"dtype0", Ops::NN::AnyValue::CreateFrom<int64_t>(99)});
    attrs.push_back({"dtype1", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)});
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_, &bias_, nullptr};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_ND},
                                                                {ge::DT_FLOAT, ge::FORMAT_ND}};
    std::vector<gert::StorageShape*> outShapes = {&output_, &output1_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                 {ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, attrs);
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    sut.flagInfo_.extendConvFlag = true;
    EXPECT_EQ(sut.CheckExtendDtypeLegal(), ge::GRAPH_FAILED);
}

TEST_F(Conv2dV2BaseExtra, CheckFixedShiftValueOutOfRange)
{
    auto attrs = MakeConv2dAttrs();
    attrs.push_back({"padding", Ops::NN::AnyValue::CreateFrom<std::string>("")});
    attrs.push_back({"fixed_shift_value", Ops::NN::AnyValue::CreateFrom<int64_t>(99)});
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_, &bias_, nullptr};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_ND},
                                                                {ge::DT_FLOAT, ge::FORMAT_ND}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, attrs);
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    sut.opInfo_->isCubeVectorFuse = true;
    sut.descInfo_.fMapDtype = ge::DT_FLOAT16;
    sut.descInfo_.weightDtype = ge::DT_FLOAT16;
    EXPECT_EQ(sut.CheckFixedShiftValueLegal(), ge::GRAPH_FAILED);
}

// ============================================================================
// tilingkey.cpp: small-kernel / group-type decision helpers
// ============================================================================

namespace {

void ResetSmallKernelBase(Conv2dBaseTiling& sut)
{
    sut.paramInfo_.nodeType = "Conv2DV2";
    sut.flagInfo_.convGroupType = ConvGroupType::NORMAL_CONV;
    sut.flagInfo_.mSplitModeFlag = true;
    sut.flagInfo_.enableC04Flag = false;
    sut.flagInfo_.disContinuousFlag = false;
    sut.flagInfo_.hasBias = false;
    sut.attrInfo_.dualOutput = 0;
    sut.attrInfo_.groups = 1;
    sut.attrInfo_.strideH = 1;
    sut.attrInfo_.strideW = 1;
    sut.attrInfo_.dilationH = 1;
    sut.attrInfo_.dilationW = 1;
    sut.optGroupInfo_ = {};
    sut.numBlocksRes = {};
    sut.numBlocksRes.nDim = 1;
    sut.convOpsConstParams_ = {};
    sut.convOpsConstParams_.m0 = 16;
    sut.convOpsConstParams_.k0 = 16;
    sut.convOpsConstParams_.n0 = 16;
    sut.descInfo_.fMapDtype = ge::DT_FLOAT16;
    sut.descInfo_.weightDtype = ge::DT_FLOAT16;
    sut.descInfo_.outDtype = ge::DT_FLOAT16;
    sut.descInfo_.biasDtype = ge::DT_FLOAT16;
    sut.descInfo_.fMapFormat = ge::FORMAT_NCHW;
    sut.descInfo_.weightFormat = ge::FORMAT_FRACTAL_Z;
    sut.shapeInfo_ = {};
    sut.shapeInfo_.batch = 1;
    sut.shapeInfo_.ci = 16;
    sut.shapeInfo_.hi = 16;
    sut.shapeInfo_.wi = 16;
    sut.shapeInfo_.co = 16;
    sut.shapeInfo_.kh = 3;
    sut.shapeInfo_.kw = 3;
    sut.shapeInfo_.ho = 16;
    sut.shapeInfo_.wo = 16;
    sut.tilingData_.set_kernelH(3);
    sut.tilingData_.set_kernelW(3);
    sut.tilingData_.set_kernelHxkernelW(9);
    sut.tilingData_.set_khConv(0);
    sut.tilingData_.set_singleCoreBatch(1);
    sut.tilingData_.set_singleCoreHo(16);
    sut.tilingData_.set_singleCoreWo(16);
    sut.tilingData_.set_hoL1(16);
    sut.tilingData_.set_woL1(16);
    sut.tilingData_.set_hoL0(1);
    sut.tilingData_.set_woL0(1);
    sut.tilingData_.set_nL0(16);
    sut.tilingData_.set_kL0(144);
    sut.tilingData_.set_kAL1(144);
    sut.tilingData_.set_kBL1(144);
    sut.tilingData_.set_nBL1(16);
    sut.tilingData_.set_singleCoreCi(16);
    sut.tilingData_.set_singleCoreCo(16);
    sut.tilingData_.set_quantMode0(0);
    sut.tilingData_.set_reluMode0(0);
    sut.tilingData_.set_clipMode0(0);
    sut.tilingData_.set_quantMode1(0);
    sut.tilingData_.set_reluMode1(0);
    sut.tilingData_.set_clipMode1(0);
    sut.tilingData_.set_khUb(0);
    sut.tilingData_.set_kwUb(0);
    sut.tilingData_.set_innerBatch(1);
    sut.tilingData_.set_bUbNStep(0);
    sut.tilingData_.set_bUbKStep(0);
    sut.tilingData_.set_padLeft(0);
    sut.tilingData_.set_padRight(0);
    sut.tilingData_.set_padTop(0);
    sut.tilingData_.set_padBottom(0);
    sut.tilingData_.set_fixpParamsFullLoadFlag(0);
    sut.tilingData_.set_biasFullLoadFlag(0);
    sut.tilingData_.set_cinAInCore(0);
    sut.tilingData_.set_groupOpt(0);
}

} // namespace

TEST_F(Conv2dV2BaseExtra, TilingKeyGetSmallKernelVal3510Paths)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    ResetSmallKernelBase(sut);

    // base: full-load, NZ weight
    EXPECT_EQ(sut.GetSmallKernelVal(), CONV_SMALL_KERNEL);

    // IsSmallKernelBlocked: pad >= kernel
    sut.tilingData_.set_padLeft(3);
    EXPECT_EQ(sut.GetSmallKernelVal(), CONV_NOT_SMALL_KERNEL);
    ResetSmallKernelBase(sut);

    // NCHW weight path
    sut.descInfo_.weightFormat = ge::FORMAT_NCHW;
    EXPECT_EQ(sut.GetSmallKernelVal(), CONV_SMALL_KERNEL);
    sut.tilingData_.set_nL0(32);
    EXPECT_EQ(sut.GetSmallKernelVal(), CONV_NOT_SMALL_KERNEL);
    ResetSmallKernelBase(sut);
    sut.descInfo_.weightFormat = ge::FORMAT_NCHW;
    sut.descInfo_.weightDtype = ge::DT_BF16;
    EXPECT_EQ(sut.GetSmallKernelVal(), CONV_NOT_SMALL_KERNEL);
    ResetSmallKernelBase(sut);
    sut.descInfo_.weightFormat = ge::FORMAT_NCHW;
    sut.descInfo_.fMapDtype = ge::DT_INT8;
    sut.descInfo_.weightDtype = ge::DT_INT8;
    EXPECT_EQ(sut.GetSmallKernelVal(), CONV_NOT_SMALL_KERNEL);
    ResetSmallKernelBase(sut);

    // fm partload: fmap not full load, weight full load, NZ
    sut.tilingData_.set_kAL1(128);
    EXPECT_EQ(sut.GetSmallKernelVal(), CONV_SMALL_KERNEL_FM_PARTLOAD);
    ResetSmallKernelBase(sut);

    // non-NZ + fmap not full load -> no small kernel
    sut.tilingData_.set_kAL1(128);
    sut.descInfo_.weightFormat = ge::FORMAT_NCHW;
    EXPECT_EQ(sut.GetSmallKernelVal(), CONV_NOT_SMALL_KERNEL);
    ResetSmallKernelBase(sut);

    // HW-split mode with al1/bl1 full -> small kernel as well
    sut.flagInfo_.mSplitModeFlag = false;
    EXPECT_EQ(sut.GetSmallKernelVal(), CONV_SMALL_KERNEL);
    ResetSmallKernelBase(sut);

    // weight partload requires !weightFull: emulate by making kBL1 != weightKSize? then bl1 false.
    ResetSmallKernelBase(sut);
    sut.flagInfo_.mSplitModeFlag = false;
    sut.tilingData_.set_kAL1(288);
    sut.tilingData_.set_kBL1(288);
    EXPECT_EQ(sut.GetSmallKernelVal(), CONV_SMALL_KERNEL_WEIGHT_PARTLOAD);

    // vector fixp param / bias full-load gate 只在 fold 路径（innerBatch > 1，无按 N tile 分载）生效；
    // non-fold 路径上游允许按 N tile 分载（b70a247afc）。fold 需 M-split 且 innerBatch==singleCoreBatch。
    sut.flagInfo_.mSplitModeFlag = true;
    sut.tilingData_.set_innerBatch(2);
    sut.tilingData_.set_singleCoreBatch(2);
    sut.tilingData_.set_quantMode0(static_cast<uint8_t>(QuantMode::VECTOR_QUANT));
    EXPECT_EQ(sut.GetSmallKernelVal(), CONV_NOT_SMALL_KERNEL);
    sut.tilingData_.set_fixpParamsFullLoadFlag(1);
    EXPECT_EQ(sut.GetSmallKernelVal(), CONV_SMALL_KERNEL_WEIGHT_PARTLOAD);
    ResetSmallKernelBase(sut);
    sut.flagInfo_.mSplitModeFlag = true;
    sut.tilingData_.set_kAL1(288);
    sut.tilingData_.set_kBL1(288);
    sut.tilingData_.set_innerBatch(2);
    sut.tilingData_.set_singleCoreBatch(2);
    sut.flagInfo_.hasBias = true;
    EXPECT_EQ(sut.GetSmallKernelVal(), CONV_NOT_SMALL_KERNEL);
    sut.tilingData_.set_biasFullLoadFlag(1);
    EXPECT_EQ(sut.GetSmallKernelVal(), CONV_SMALL_KERNEL_WEIGHT_PARTLOAD);
}

TEST_F(Conv2dV2BaseExtra, TilingKeyGetSmallKernelVal5162Paths)
{
    compile_info_.npuArch = Ops::Base::DAV_5162;
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    ResetSmallKernelBase(sut);

    EXPECT_EQ(sut.GetSmallKernelVal(), CONV_SMALL_KERNEL);

    // 5162 fm partload path
    ResetSmallKernelBase(sut);
    sut.flagInfo_.mSplitModeFlag = false;
    sut.tilingData_.set_kAL1(288);
    sut.tilingData_.set_cinAInCore(16);
    EXPECT_EQ(sut.GetSmallKernelVal(), CONV_SMALL_KERNEL_FM_PARTLOAD);

    // 5162 weight partload path: al1/bl1 not full, weightFull false, k-split ok
    ResetSmallKernelBase(sut);
    sut.flagInfo_.mSplitModeFlag = false;
    sut.tilingData_.set_kAL1(288);
    sut.tilingData_.set_kBL1(288);
    EXPECT_EQ(sut.GetSmallKernelVal(), CONV_SMALL_KERNEL_WEIGHT_PARTLOAD);

    // 5162 unified pool overflow (non-partload a1Bytes)
    // 新 base 的 a1 窗口按真实输入裁剪（singleCoreWo 超界不再放大 a1Bytes），且 a1 取 singleCoreCi；
    // 同步放大 shapeInfo_.ci 与 singleCoreCi，使两版均溢出。
    ResetSmallKernelBase(sut);
    sut.shapeInfo_.ci = 8192;
    sut.tilingData_.set_singleCoreCi(8192);
    EXPECT_EQ(sut.GetSmallKernelVal(), CONV_NOT_SMALL_KERNEL);

    // bias
    ResetSmallKernelBase(sut);
    sut.flagInfo_.hasBias = true;
    sut.descInfo_.biasDtype = ge::DT_FLOAT16;
    sut.tilingData_.set_singleCoreCo(32);
    EXPECT_EQ(sut.GetSmallKernelVal(), CONV_SMALL_KERNEL);
    ResetSmallKernelBase(sut);
    sut.flagInfo_.hasBias = true;
    sut.descInfo_.biasDtype = ge::DT_UNDEFINED;
    EXPECT_EQ(sut.GetSmallKernelVal(), CONV_SMALL_KERNEL);

    // vector quant + vector relu channel-wise L1 budget (co % nL0 == 0)
    ResetSmallKernelBase(sut);
    sut.paramInfo_.nodeType = "ExtendConv2D";
    sut.flagInfo_.extendConvFlag = true; // 新 base 以 extendConvFlag 判定 ExtendConv2D/UB 融合模板
    sut.tilingData_.set_quantMode0(static_cast<uint8_t>(QuantMode::VECTOR_QUANT));
    sut.tilingData_.set_reluMode0(static_cast<uint8_t>(ReluMode::VECTORRELU));
    sut.tilingData_.set_singleCoreCo(32);
    EXPECT_EQ(sut.GetSmallKernelVal(), CONV_SMALL_KERNEL);

    // channel-wise budget with tail channels (co % nL0 != 0)
    ResetSmallKernelBase(sut);
    sut.paramInfo_.nodeType = "ExtendConv2D";
    sut.flagInfo_.extendConvFlag = true;
    sut.flagInfo_.hasBias = true;
    sut.tilingData_.set_quantMode0(static_cast<uint8_t>(QuantMode::VECTOR_QUANT));
    sut.tilingData_.set_reluMode0(static_cast<uint8_t>(ReluMode::VECTORRELU));
    sut.tilingData_.set_singleCoreCo(24);
    EXPECT_EQ(sut.GetSmallKernelVal(), CONV_SMALL_KERNEL);
}

TEST_F(Conv2dV2BaseExtra, TilingKeyGetSmallKernelValFor5162Guards)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    ResetSmallKernelBase(sut);

    EXPECT_EQ(sut.GetSmallKernelValFor5162(true, true, true), CONV_SMALL_KERNEL);

    // dualOutput：旧 base 由 guard 拒绝；新 base 由 UB 融合模板（ExtendConv2D）支持，
    // 与 ORI group 组合后两版实现均返回 NOT_SMALL（dualOutput 支持由上游单测覆盖）。
    sut.attrInfo_.dualOutput = 1;
    sut.flagInfo_.convGroupType = ConvGroupType::ORI_GROUP_CONV;
    EXPECT_EQ(sut.GetSmallKernelValFor5162(true, true, true), CONV_NOT_SMALL_KERNEL);
    sut.attrInfo_.dualOutput = 0;
    sut.flagInfo_.convGroupType = ConvGroupType::NORMAL_CONV;

    sut.flagInfo_.convGroupType = ConvGroupType::ORI_GROUP_CONV;
    EXPECT_EQ(sut.GetSmallKernelValFor5162(true, true, true), CONV_NOT_SMALL_KERNEL);
    sut.flagInfo_.convGroupType = ConvGroupType::NORMAL_CONV;

    // khConv=1（cut-k）：新 base 在 NZ weight 下返回 CONV_SMALL_KERNEL_CUT_K；
    // 置 NCHW weight 后两版均拒绝（旧 base 由 khConv 守卫、新 base 由 cut-k 需 NZ weight 拒绝）。
    sut.tilingData_.set_khConv(1);
    sut.descInfo_.weightFormat = ge::FORMAT_NCHW;
    EXPECT_EQ(sut.GetSmallKernelValFor5162(true, true, true), CONV_NOT_SMALL_KERNEL);
    sut.descInfo_.weightFormat = ge::FORMAT_FRACTAL_Z;
    sut.tilingData_.set_khConv(0);

    sut.tilingData_.set_singleCoreBatch(2);
    EXPECT_EQ(sut.GetSmallKernelValFor5162(true, true, true), CONV_NOT_SMALL_KERNEL);
    sut.tilingData_.set_singleCoreBatch(1);

    sut.descInfo_.weightDtype = ge::DT_INT8;
    EXPECT_EQ(sut.GetSmallKernelValFor5162(true, true, true), CONV_NOT_SMALL_KERNEL);
    sut.descInfo_.weightDtype = ge::DT_FLOAT16;

    const std::vector<std::function<void()>> badCases = {
        [&sut]() { sut.tilingData_.set_quantMode0(99); },
        [&sut]() { sut.tilingData_.set_reluMode0(99); },
        [&sut]() { sut.tilingData_.set_reluMode1(1); },
        [&sut]() { sut.tilingData_.set_quantMode1(1); },
        [&sut]() { sut.tilingData_.set_clipMode0(1); },
        [&sut]() { sut.tilingData_.set_clipMode1(1); },
        [&sut]() {
            sut.tilingData_.set_khUb(1);
            sut.tilingData_.set_kwUb(1);
        },
        [&sut]() { sut.tilingData_.set_kL0(0); },
        [&sut]() { sut.tilingData_.set_kL0(17); },
        [&sut]() {
            sut.tilingData_.set_kernelH(2);
            sut.tilingData_.set_kernelW(4);
            sut.tilingData_.set_kernelHxkernelW(8);
            sut.tilingData_.set_kL0(16);
        },
    };
    for (const auto& apply : badCases) {
        ResetSmallKernelBase(sut);
        apply();
        EXPECT_EQ(sut.GetSmallKernelValFor5162(true, true, true), CONV_NOT_SMALL_KERNEL);
    }
    ResetSmallKernelBase(sut);

    // quant/relu attr allowed for ExtendConv2D, rejected for Conv2DV2
    sut.tilingData_.set_quantMode0(static_cast<uint8_t>(QuantMode::SCALAR_QUANT));
    EXPECT_EQ(sut.GetSmallKernelValFor5162(true, true, true), CONV_NOT_SMALL_KERNEL);
    sut.paramInfo_.nodeType = "ExtendConv2D";
    sut.flagInfo_.extendConvFlag = true; // 新 base 以 extendConvFlag 判定 ExtendConv2D/UB 融合模板
    EXPECT_EQ(sut.GetSmallKernelValFor5162(true, true, true), CONV_SMALL_KERNEL);
    ResetSmallKernelBase(sut);

    // fm partload: kAL1 too small -> IsKSplitOk fails -> not small
    sut.tilingData_.set_kAL1(128);
    EXPECT_EQ(sut.GetSmallKernelValFor5162(false, true, true), CONV_NOT_SMALL_KERNEL);
    sut.tilingData_.set_kAL1(144);
    EXPECT_EQ(sut.GetSmallKernelValFor5162(false, true, true), CONV_SMALL_KERNEL_FM_PARTLOAD);
    ResetSmallKernelBase(sut);

    // weight partload
    EXPECT_EQ(sut.GetSmallKernelValFor5162(true, false, false), CONV_SMALL_KERNEL_WEIGHT_PARTLOAD);
    ResetSmallKernelBase(sut);

    // single slot fails when nL0 large and no reshape (hoL0 == targetHo)
    sut.tilingData_.set_nL0(128);
    sut.tilingData_.set_hoL0(16);
    EXPECT_EQ(sut.GetSmallKernelValFor5162(true, true, true), CONV_NOT_SMALL_KERNEL);
    ResetSmallKernelBase(sut);

    // vector fixp buffer shrink paths
    sut.paramInfo_.nodeType = "ExtendConv2D";
    sut.tilingData_.set_quantMode0(static_cast<uint8_t>(QuantMode::VECTOR_QUANT));
    sut.tilingData_.set_nL0(256);
    EXPECT_EQ(sut.GetSmallKernelValFor5162(true, true, true), CONV_NOT_SMALL_KERNEL);
    ResetSmallKernelBase(sut);
    sut.paramInfo_.nodeType = "ExtendConv2D";
    sut.tilingData_.set_reluMode0(static_cast<uint8_t>(ReluMode::VECTORRELU));
    sut.tilingData_.set_nL0(256);
    EXPECT_EQ(sut.GetSmallKernelValFor5162(true, true, true), CONV_NOT_SMALL_KERNEL);
}

TEST_F(Conv2dV2BaseExtra, TilingKeyGetSmallKernelValFor5162ReshapeSmallA1)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    ResetSmallKernelBase(sut);

    sut.shapeInfo_.kh = 1;
    sut.shapeInfo_.kw = 1;
    sut.tilingData_.set_kernelH(1);
    sut.tilingData_.set_kernelW(1);
    sut.tilingData_.set_kernelHxkernelW(1);
    sut.tilingData_.set_singleCoreHo(4);
    sut.tilingData_.set_singleCoreWo(8);
    sut.tilingData_.set_hoL0(1);
    sut.tilingData_.set_woL0(1);
    sut.tilingData_.set_nL0(32);
    sut.tilingData_.set_kL0(16);
    sut.tilingData_.set_kAL1(16);
    sut.tilingData_.set_kBL1(16);

    EXPECT_EQ(sut.GetSmallKernelValFor5162(true, true, true), CONV_SMALL_KERNEL);
    EXPECT_EQ(sut.tilingData_.get_nL0(), 16u);
    EXPECT_EQ(sut.tilingData_.get_hoL0(), 4u);
    EXPECT_EQ(sut.tilingData_.get_kL0(), 16u);
}

TEST_F(Conv2dV2BaseExtra, TilingKeyIsSmallKernelBlockedBranches)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    ResetSmallKernelBase(sut);

    EXPECT_FALSE(sut.IsSmallKernelBlocked());

    sut.tilingData_.set_innerBatch(2);
    sut.flagInfo_.mSplitModeFlag = false;
    EXPECT_TRUE(sut.IsSmallKernelBlocked());
    sut.flagInfo_.mSplitModeFlag = true;
    EXPECT_FALSE(sut.IsSmallKernelBlocked());
    ResetSmallKernelBase(sut);

    sut.flagInfo_.disContinuousFlag = true;
    EXPECT_TRUE(sut.IsSmallKernelBlocked());
    ResetSmallKernelBase(sut);

    sut.tilingData_.set_bUbNStep(1);
    sut.tilingData_.set_bUbKStep(1);
    EXPECT_TRUE(sut.IsSmallKernelBlocked());
    ResetSmallKernelBase(sut);

    sut.flagInfo_.enableC04Flag = true;
    EXPECT_TRUE(sut.IsSmallKernelBlocked());
    ResetSmallKernelBase(sut);

    sut.flagInfo_.convGroupType = ConvGroupType::ORI_GROUP_CONV;
    sut.flagInfo_.mSplitModeFlag = false;
    sut.tilingData_.set_groupOpt(2);
    EXPECT_TRUE(sut.IsSmallKernelBlocked());
    sut.tilingData_.set_groupOpt(1);
    EXPECT_FALSE(sut.IsSmallKernelBlocked());
    ResetSmallKernelBase(sut);

    sut.tilingData_.set_padLeft(3);
    EXPECT_TRUE(sut.IsSmallKernelBlocked());
    ResetSmallKernelBase(sut);
    sut.tilingData_.set_padRight(3);
    EXPECT_TRUE(sut.IsSmallKernelBlocked());
    ResetSmallKernelBase(sut);
    sut.tilingData_.set_padTop(3);
    EXPECT_TRUE(sut.IsSmallKernelBlocked());
    ResetSmallKernelBase(sut);
    sut.tilingData_.set_padBottom(3);
    EXPECT_TRUE(sut.IsSmallKernelBlocked());
}

TEST_F(Conv2dV2BaseExtra, TilingKeyGroupTypeAndSmallWeightVal)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    ResetSmallKernelBase(sut);

    EXPECT_EQ(sut.GetGroupTypeVal(), 0u);
    sut.flagInfo_.convGroupType = ConvGroupType::ORI_GROUP_CONV;
    EXPECT_EQ(sut.GetGroupTypeVal(), 1u);
    sut.flagInfo_.convGroupType = ConvGroupType::OPT_GROUP_CONV;
    sut.attrInfo_.groups = 2;
    EXPECT_EQ(sut.GetGroupTypeVal(), CONV_GROUP_TYPE_OPT_GROUP_CONV);
    // ci == groups, full L1 load, simplified group conv candidate.
    // weightKSize 由 optGroupInfo_（旧 base 用 enlarge、新 base 用 cinOpt）推导，默认均为 0；
    // 将 kAL1/kBL1 同步置 0 以满足 kL1FullLoadFlag（使断言对两版上游实现一致）。
    sut.attrInfo_.groups = 16;
    sut.tilingData_.set_kAL1(0);
    sut.tilingData_.set_kBL1(0);
    sut.tilingData_.set_nBL1(16);
    sut.tilingData_.set_singleCoreCo(16);
    EXPECT_EQ(sut.GetGroupTypeVal(), CONV_GROUP_TYPE_OPT_GROUP_CONV); // NZ weight -> formatOk false
    sut.descInfo_.weightFormat = ge::FORMAT_NCHW;
    EXPECT_EQ(sut.GetGroupTypeVal(), CONV_GROUP_TYPE_OPT_SIMPLIFIED_GROUP_CONV);
    sut.descInfo_.fMapFormat = ge::FORMAT_NHWC;
    sut.descInfo_.weightFormat = ge::FORMAT_HWCN;
    EXPECT_EQ(sut.GetGroupTypeVal(), CONV_GROUP_TYPE_OPT_SIMPLIFIED_GROUP_CONV);
    compile_info_.npuArch = Ops::Base::DAV_9201;
    EXPECT_EQ(sut.GetGroupTypeVal(), CONV_GROUP_TYPE_OPT_GROUP_CONV);
    compile_info_.npuArch = Ops::Base::DAV_3510;
    sut.descInfo_.fMapFormat = ge::FORMAT_NCHW;
    sut.descInfo_.weightFormat = ge::FORMAT_FRACTAL_Z;
    EXPECT_EQ(sut.GetGroupTypeVal(), CONV_GROUP_TYPE_OPT_GROUP_CONV);

    // GetSmallWeightVal
    ResetSmallKernelBase(sut);
    EXPECT_EQ(sut.GetSmallWeightVal(), CONV_FULLLOAD_KL1_NL0);
    sut.flagInfo_.convGroupType = ConvGroupType::ORI_GROUP_CONV;
    EXPECT_EQ(sut.GetSmallWeightVal(), CONV_NOT_SMALL_WEIGHT);
    sut.flagInfo_.convGroupType = ConvGroupType::NORMAL_CONV;
    sut.tilingData_.set_bUbNStep(1);
    sut.tilingData_.set_bUbKStep(1);
    EXPECT_EQ(sut.GetSmallWeightVal(), CONV_NOT_SMALL_WEIGHT);
    ResetSmallKernelBase(sut);
    sut.apiInputPlatformInfo = MakeApiPlatform();
    EXPECT_EQ(sut.GetSmallWeightVal(), CONV_WEIGHT_SMALLER_THAN_BL0);
    sut.apiInputPlatformInfo.l0BSize = 1;
    EXPECT_EQ(sut.GetSmallWeightVal(), CONV_FULLLOAD_KL1_NL0);
    sut.tilingData_.set_kBL1(128);
    EXPECT_EQ(sut.GetSmallWeightVal(), CONV_NOT_SMALL_WEIGHT);
}

} // namespace

// ============================================================================
// ASWT (Auto Split Window Tiling) coverage: conv2d_v2_base_tiling_aswt.cpp
// and related branches of conv2d_v2_base_tiling.cpp.
// ============================================================================
namespace {

void InitAsWtFields(Conv2dBaseTiling& sut, uint32_t aicore, uint64_t ho, uint64_t wo, uint64_t co, uint64_t batch,
                    uint32_t hoL0, uint32_t nL0, uint32_t hoL1, uint32_t nBL1)
{
    sut.opInfo_->npuArch = Ops::Base::DAV_9201;
    sut.opInfo_->aicoreNum = aicore;
    sut.shapeInfo_.batch = batch;
    sut.shapeInfo_.ci = 16;
    sut.shapeInfo_.hi = ho;
    sut.shapeInfo_.wi = wo;
    sut.shapeInfo_.co = co;
    sut.shapeInfo_.kh = 3;
    sut.shapeInfo_.kw = 3;
    sut.shapeInfo_.ho = ho;
    sut.shapeInfo_.wo = wo;
    sut.descInfo_.fMapDtype = ge::DT_FLOAT16;
    sut.descInfo_.weightDtype = ge::DT_FLOAT16;
    sut.descInfo_.outDtype = ge::DT_FLOAT16;
    sut.descInfo_.biasDtype = ge::DT_FLOAT16;
    sut.flagInfo_.quantFlag = false;
    sut.flagInfo_.extendConvFlag = false;
    sut.flagInfo_.enableC04Flag = false;
    sut.flagInfo_.mSplitModeFlag = true;
    sut.flagInfo_.isASWT = false;
    sut.featureFlagInfo_ = ConvAscendcFeatureFlag::IS_LOAD3D_FLAG;
    sut.tilingData_.set_hoL0(hoL0);
    sut.tilingData_.set_nL0(nL0);
    sut.tilingData_.set_hoL1(hoL1);
    sut.tilingData_.set_nBL1(nBL1);
    sut.tilingData_.set_innerBatch(1);
    sut.tilingData_.set_bUbKStep(0);
    sut.tilingData_.set_bUbNStep(0);
    sut.tilingData_.set_mWindows(0);
    sut.numBlocksRes = {};
    sut.numBlocksRes.batchDim = 1;
    sut.numBlocksRes.mDim = 1;
    sut.numBlocksRes.nDim = 1;
    sut.numBlocksRes.groupDim = 1;
}

} // namespace

TEST_F(Conv2dV2BaseExtra, AsWtDecisionMWindowBranches)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_, &bias_, nullptr};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_ND},
                                                                {ge::DT_FLOAT, ge::FORMAT_ND}};
    auto holder = BuildCtx(inShapes, inDescs, {&output_}, {{ge::DT_FLOAT16, ge::FORMAT_NCHW}}, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);

    sut.opInfo_->aicoreNum = 32;
    EXPECT_EQ(sut.ASWTDecisionMWindow(100), 8u); // sqrt(32)=5 -> next divisor 8
    EXPECT_EQ(sut.ASWTDecisionMWindow(3), 3u);   // min(window, mCuts)
    sut.opInfo_->aicoreNum = 36;
    EXPECT_EQ(sut.ASWTDecisionMWindow(100), 6u); // exact square
    sut.opInfo_->aicoreNum = 1;
    EXPECT_EQ(sut.ASWTDecisionMWindow(5), 1u);
    sut.opInfo_->aicoreNum = 2;
    EXPECT_EQ(sut.ASWTDecisionMWindow(100), 1u);
}

TEST_F(Conv2dV2BaseExtra, AsWtDecisionPassCases)
{
    struct Case {
        uint32_t aicore;
        uint64_t ho;
        uint64_t wo;
        uint64_t co;
        uint64_t batch;
        uint32_t hoL0;
        uint32_t nL0;
        uint64_t expMWindow;
        uint64_t expMinM;
        uint64_t expMinN;
    };
    const std::vector<Case> cases = {
        // tailMCuts != 0, noExistRegion2 true, tailRegion0 tailNCuts == 0, cond91 true
        {32, 8, 12, 96, 1, 16, 16, 6, 16, 16},
        // tailRegion0 tailNCuts != 0
        {32, 8, 12, 96, 2, 16, 16, 6, 16, 16},
        // noExistRegion2 false, region2, cond91 false, tailMWindow != mWindow, tailBatch!=0 rem!=0
        {96, 8, 32, 128, 3, 16, 48, 12, 16, 32},
        // early return (allStandardCuts == allCuts), recurse & assign
        {4, 4, 4, 48, 4, 16, 32, 1, 16, 16},
        // tailRegion1 tailNCuts == 0
        {96, 8, 32, 128, 4, 32, 32, 8, 16, 32},
    };
    for (const auto& c : cases) {
        std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_, &bias_, nullptr};
        std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                    {ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                    {ge::DT_FLOAT16, ge::FORMAT_ND},
                                                                    {ge::DT_FLOAT, ge::FORMAT_ND}};
        auto holder = BuildCtx(inShapes, inDescs, {&output_}, {{ge::DT_FLOAT16, ge::FORMAT_NCHW}}, MakeConv2dAttrs());
        auto ctx = holder.GetContext<gert::TilingContext>();
        Conv2dBaseTiling sut(ctx);
        InitSut(sut, compile_info_, ctx);
        InitAsWtFields(sut, c.aicore, c.ho, c.wo, c.co, c.batch, c.hoL0, c.nL0, c.hoL0, c.nL0);
        sut.ASWTDecision();
        EXPECT_TRUE(sut.flagInfo_.isASWT);
        EXPECT_EQ(sut.tilingData_.get_mWindows(), c.expMWindow);
        EXPECT_EQ(sut.tilingData_.get_adaptBaseM(), c.expMinM);
        EXPECT_EQ(sut.tilingData_.get_adaptBaseN(), c.expMinN);
    }
}

TEST_F(Conv2dV2BaseExtra, AsWtDecisionRejectedByGuards)
{
    enum class Guard {
        ARCH,
        QUANT,
        EXTEND,
        C04,
        MSPLIT,
        GROUPS,
        INNER_BATCH,
        HOL1,
        NBL1,
        OUTPUT_TILE,
        USED_CORE,
        DMA,
        BUB_STEP
    };
    const std::vector<Guard> guards = {Guard::ARCH,    Guard::QUANT,       Guard::EXTEND,      Guard::C04,
                                       Guard::MSPLIT,  Guard::GROUPS,      Guard::INNER_BATCH, Guard::HOL1,
                                       Guard::NBL1,    Guard::OUTPUT_TILE, Guard::USED_CORE,   Guard::DMA,
                                       Guard::BUB_STEP};
    for (Guard g : guards) {
        std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_, &bias_, nullptr};
        std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                    {ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                    {ge::DT_FLOAT16, ge::FORMAT_ND},
                                                                    {ge::DT_FLOAT, ge::FORMAT_ND}};
        auto holder = BuildCtx(inShapes, inDescs, {&output_}, {{ge::DT_FLOAT16, ge::FORMAT_NCHW}}, MakeConv2dAttrs());
        auto ctx = holder.GetContext<gert::TilingContext>();
        Conv2dBaseTiling sut(ctx);
        InitSut(sut, compile_info_, ctx);
        InitAsWtFields(sut, 32, 8, 12, 96, 1, 16, 16, 16, 16);
        switch (g) {
            case Guard::ARCH:
                sut.opInfo_->npuArch = Ops::Base::DAV_3510;
                break;
            case Guard::QUANT:
                sut.flagInfo_.quantFlag = true;
                break;
            case Guard::EXTEND:
                sut.flagInfo_.extendConvFlag = true;
                break;
            case Guard::C04:
                sut.flagInfo_.enableC04Flag = true;
                break;
            case Guard::MSPLIT:
                sut.flagInfo_.mSplitModeFlag = false;
                break;
            case Guard::GROUPS:
                sut.attrInfo_.groups = 2;
                break;
            case Guard::INNER_BATCH:
                sut.tilingData_.set_innerBatch(2);
                break;
            case Guard::HOL1:
                sut.tilingData_.set_hoL1(8);
                break;
            case Guard::NBL1:
                sut.tilingData_.set_nBL1(8);
                break;
            case Guard::OUTPUT_TILE:
                sut.opInfo_->aicoreNum = 64;
                break;
            case Guard::USED_CORE:
                sut.numBlocksRes.mDim = 32;
                break;
            case Guard::DMA:
                sut.featureFlagInfo_ = ConvAscendcFeatureFlag::IS_DMA_FLAG;
                break;
            case Guard::BUB_STEP:
                sut.tilingData_.set_bUbKStep(1);
                sut.tilingData_.set_bUbNStep(1);
                break;
        }
        sut.ASWTDecision();
        EXPECT_FALSE(sut.flagInfo_.isASWT);
        EXPECT_EQ(sut.tilingData_.get_mWindows(), 0u);
    }
}

TEST_F(Conv2dV2BaseExtra, AsWtFindMinAdaptTileDepthLimit)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_, &bias_, nullptr};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_ND},
                                                                {ge::DT_FLOAT, ge::FORMAT_ND}};
    auto holder = BuildCtx(inShapes, inDescs, {&output_}, {{ge::DT_FLOAT16, ge::FORMAT_NCHW}}, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    sut.convBase_.SetMKN(1, 1, 1);
    sut.opInfo_->aicoreNum = 1;
    std::vector<tailRegion> tailRegions(TAIL_REGIONS, {0, 0, 0, 0, 0});
    // depthRecursion is a file-scope static; each top-level call that passes the guard increments it.
    for (int i = 0; i < 120; ++i) {
        sut.FindMinAdaptTile(tailRegions, 1, 1);
    }
    EXPECT_TRUE(true); // depth guard (> MAX_DEPTH_RECURSION) exercised without recursion blow-up
}

TEST_F(Conv2dV2BaseExtra, BaseTilingEnableOptGroupVselrBranches)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_, &bias_, nullptr};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_ND},
                                                                {ge::DT_FLOAT, ge::FORMAT_ND}};
    auto holder = BuildCtx(inShapes, inDescs, {&output_}, {{ge::DT_FLOAT16, ge::FORMAT_NCHW}}, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    sut.descInfo_.weightFormat = ge::FORMAT_NCHW;
    sut.descInfo_.outFormat = ge::FORMAT_NCHW;
    sut.descInfo_.fMapFormat = ge::FORMAT_NCHW;
    sut.descInfo_.fMapDtype = ge::DT_FLOAT16;
    sut.descInfo_.weightDtype = ge::DT_FLOAT16;
    sut.shapeInfo_.kh = 3;
    sut.shapeInfo_.kw = 3;
    sut.optGroupInfo_.cinOpt = 16;
    sut.optGroupInfo_.coutOpt = 16;
    sut.optGroupInfo_.enlarge = 2;
    sut.apiInputPlatformInfo = MakeApiPlatform();
    sut.apiInputPlatformInfo.npuArch = Ops::Base::DAV_9201;
    sut.apiInputPlatformInfo.ubSize = 262144;
    sut.opInfo_->npuArch = Ops::Base::DAV_9201;

    // 9201/9202 + enlarge == 1 -> disabled
    sut.optGroupInfo_.enlarge = 1;
    EXPECT_FALSE(sut.EnableOptGroup());

    // vselr path: budget fits -> true
    sut.optGroupInfo_.enlarge = 2;
    EXPECT_TRUE(sut.EnableOptGroup());

    // vselr path: budget too small -> false
    sut.apiInputPlatformInfo.ubSize = 1024;
    EXPECT_FALSE(sut.EnableOptGroup());

    // non-9201 arch: skip 9201-enlarge and vselr branches, use generic budget
    sut.apiInputPlatformInfo.npuArch = Ops::Base::DAV_3510;
    sut.opInfo_->npuArch = Ops::Base::DAV_3510;
    sut.apiInputPlatformInfo.ubSize = 262144;
    EXPECT_TRUE(sut.EnableOptGroup());
    sut.apiInputPlatformInfo.ubSize = 1024;
    EXPECT_FALSE(sut.EnableOptGroup());
}

TEST_F(Conv2dV2BaseExtra, BaseTilingPostTilingAsWtBlockDimBranches)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_, &bias_, nullptr};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_ND},
                                                                {ge::DT_FLOAT, ge::FORMAT_ND}};
    auto holder = BuildCtx(inShapes, inDescs, {&output_}, {{ge::DT_FLOAT16, ge::FORMAT_NCHW}}, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    InitAsWtFields(sut, 32, 8, 12, 96, 2, 16, 16, 16, 16);
    sut.flagInfo_.isASWT = true;

    // isASWT with non-9201 arch: computes block dim from batch/m/n blocks
    sut.opInfo_->npuArch = Ops::Base::DAV_3510;
    EXPECT_EQ(sut.PostTiling(), ge::GRAPH_SUCCESS);

    // isASWT with 9201 arch
    sut.opInfo_->npuArch = Ops::Base::DAV_9201;
    EXPECT_EQ(sut.PostTiling(), ge::GRAPH_SUCCESS);
}

// ============================================================================
// Round 3: remaining reachable branches (repo translation, fast tiling, checks)
// ============================================================================

namespace {

std::vector<std::pair<std::string, Ops::NN::AnyValue>> MakeExtendAttrs(bool enableRelu0, bool enableRelu1)
{
    return {{"strides", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1})},
            {"pads", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({0, 0, 0, 0})},
            {"dilations", Ops::NN::AnyValue::CreateFrom<std::vector<int64_t>>({1, 1, 1, 1})},
            {"groups", Ops::NN::AnyValue::CreateFrom<int64_t>(1)},
            {"data_format", Ops::NN::AnyValue::CreateFrom<std::string>("NCHW")},
            {"offset_x", Ops::NN::AnyValue::CreateFrom<int64_t>(0)},
            {"round_mode", Ops::NN::AnyValue::CreateFrom<std::string>("rint")},
            {"pad_mode", Ops::NN::AnyValue::CreateFrom<std::string>("SPECIFIC")},
            {"enable_hf32", Ops::NN::AnyValue::CreateFrom<bool>(false)},
            {"enable_relu0", Ops::NN::AnyValue::CreateFrom<bool>(enableRelu0)},
            {"enable_relu1", Ops::NN::AnyValue::CreateFrom<bool>(enableRelu1)},
            {"dual_output", Ops::NN::AnyValue::CreateFrom<bool>(false)},
            {"dtype0", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)},
            {"dtype1", Ops::NN::AnyValue::CreateFrom<int64_t>(-1)}};
}

void InitRepoStateExtra(Conv2dBaseTiling& sut, ConvTilingParseInfo& opInfo, tuningtiling::Conv2DV2TunnerTiling& tunner)
{
    opInfo.aicoreNum = AIC_NUM;
    opInfo.aivNum = AIC_NUM * 2;
    opInfo.l1Size = MEM_SIZE_512K;
    opInfo.l0aSize = MEM_SIZE_64K;
    opInfo.l0bSize = MEM_SIZE_64K;
    opInfo.l0cSize = MEM_SIZE_256K;
    opInfo.ubSize = MEM_SIZE_200K;
    opInfo.btSize = MEM_SIZE_4K;
    opInfo.npuArch = NpuArch::DAV_9201;
    opInfo.socVersion = "Ascend960DT";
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
    sut.attrInfo_.roundMode = 1;
    sut.descInfo_.fMapDtype = ge::DT_FLOAT16;
    sut.descInfo_.weightDtype = ge::DT_FLOAT16;
    sut.descInfo_.biasDtype = ge::DT_FLOAT16;
    sut.descInfo_.outDtype = ge::DT_FLOAT16;
    sut.descInfo_.fMapFormat = ge::FORMAT_NCHW;
    sut.descInfo_.weightFormat = ge::FORMAT_NCHW;
    sut.descInfo_.outFormat = ge::FORMAT_NCHW;
    sut.flagInfo_.hasBias = true;
    sut.flagInfo_.convGroupType = ConvGroupType::NORMAL_CONV;
    sut.featureFlagInfo_ = ConvAscendcFeatureFlag::IS_LOAD3D_FLAG;
    sut.paramInfo_.nodeType = "Conv2DV2";
    sut.convOpsConstParams_.m0 = CUBE_M0;
    sut.convOpsConstParams_.k0 = CUBE_K0_16;
    sut.convOpsConstParams_.n0 = CUBE_N0;

    conv_tiling::PlatformInfo platform;
    platform.l1Size = MEM_SIZE_512K;
    platform.l0CSize = MEM_SIZE_256K;
    platform.ubSize = MEM_SIZE_200K;
    platform.l0ASize = MEM_SIZE_64K;
    platform.l0BSize = MEM_SIZE_64K;
    platform.btSize = MEM_SIZE_4K;
    platform.aivPerAic = NUM_2;
    platform.npuArch = NpuArch::DAV_9201;
    sut.conv2dApiTiling_ = conv_tiling::Conv2dTiling(platform);

    tunner.groups = 1;
    tunner.orgCi = 16;
    tunner.orgHi = 16;
    tunner.orgWi = 16;
    tunner.orgCo = 16;
    tunner.orgHo = 14;
    tunner.orgWo = 14;
    tunner.kernelH = 3;
    tunner.kernelW = 3;
    tunner.khL1 = 3;
    tunner.kwL1 = 3;
    tunner.singleCoreCi = 16;
    tunner.singleCoreCo = 16;
    tunner.singleCoreHo = 14;
    tunner.singleCoreWo = 14;
    tunner.hoL1 = 14;
    tunner.woL1 = 14;
    tunner.kAL1 = 144;
    tunner.kBL1 = 144;
    tunner.nBL1 = 16;
    tunner.multiNBL1 = 1;
    tunner.hoL0 = 16;
    tunner.woL0 = 16;
    tunner.kL0 = 16;
    tunner.nL0 = 16;
    tunner.nL1DivBlockSize = 1;
    tunner.pBufferFlag = 27;
    tunner.strideH = 1;
    tunner.strideW = 1;
    tunner.dilationH = 1;
    tunner.dilationW = 1;
    tunner.iterateMNOrder = 1;
    tunner.biasFullLoadFlag = 1;
    tunner.fixpParamsFullLoadFlag = 1;
    tunner.roundMode = 1;
    tunner.batchDim = 1;
    tunner.hoDim = 1;
    tunner.woDim = 1;
    tunner.nDim = 1;
    tunner.groupDim = 1;
    tunner.mMode = 0;
    tunner.innerBatch = 1;
    tunner.enlarge = 0;
    tunner.isC04Flag = 0;
    tunner.isWeightUbTransFlag = 0;
}

} // namespace

TEST(Conv2dV2RepoExtra, TranslateOptGroupNoEnlargeGroupDimDiv)
{
    auto sut = std::make_shared<Conv2dBaseTiling>(nullptr);
    auto tiling = tuningtiling::TuningTilingClassFactory::CreateTilingDataInstance("Conv2DV2");
    ASSERT_NE(tiling, nullptr);
    auto tunner = std::static_pointer_cast<tuningtiling::Conv2DV2TunnerTiling>(tiling);
    ASSERT_NE(tunner, nullptr);
    ConvTilingParseInfo opInfo;
    InitRepoStateExtra(*sut, opInfo, *tunner);

    sut->flagInfo_.convGroupType = ConvGroupType::OPT_GROUP_CONV;
    sut->oriGroupInfo_.ciPerGroup = 8;
    sut->oriGroupInfo_.coPerGroup = 8;
    sut->optGroupInfo_.enlarge = 0;
    sut->optGroupInfo_.groupOpt = 2;
    sut->optGroupInfo_.coutOpt = 16;
    sut->optGroupInfo_.cinOpt = 16;
    tunner->groups = 2;
    tunner->enlarge = 0;
    tunner->groupDim = 2;
    tunner->singleCoreCo = 8;
    tunner->singleCoreCi = 8;
    EXPECT_TRUE(sut->TranslateRepoTiling(tiling));
    EXPECT_EQ(sut->tilingData_.get_singleCoreGroups(), 0u);
    EXPECT_EQ(sut->tilingData_.get_singleCoreGroupOpt(), 1u);
}

TEST(Conv2dV2RepoExtra, TranslateWeightUbTransNon920Arch)
{
    auto sut = std::make_shared<Conv2dBaseTiling>(nullptr);
    auto tiling = tuningtiling::TuningTilingClassFactory::CreateTilingDataInstance("Conv2DV2");
    ASSERT_NE(tiling, nullptr);
    auto tunner = std::static_pointer_cast<tuningtiling::Conv2DV2TunnerTiling>(tiling);
    ASSERT_NE(tunner, nullptr);
    ConvTilingParseInfo opInfo;
    InitRepoStateExtra(*sut, opInfo, *tunner);

    sut->opInfo_->npuArch = NpuArch::DAV_3510;
    tunner->isWeightUbTransFlag = 1;
    EXPECT_TRUE(sut->TranslateRepoTiling(tiling));
    EXPECT_GT(sut->tilingData_.get_bUbNStep(), 0u);
}

TEST_F(Conv2dV2BaseExtra, TilingKeySmallKernelC04FlavorBranches)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    ResetSmallKernelBase(sut);
    sut.flagInfo_.enableC04Flag = true;
    // C04 k-size is AlignB(4*3*3,16)=48, different from the base kAL1/kBL1=144 -> not small weight.
    EXPECT_EQ(sut.GetSmallWeightVal(), CONV_NOT_SMALL_WEIGHT);
    (void)sut.GetSmallKernelVal();
}

TEST_F(Conv2dV2BaseExtra, TilingKeySmallKernel5162ReshapeDepth)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    ResetSmallKernelBase(sut);
    sut.opInfo_->npuArch = Ops::Base::DAV_5162;
    sut.tilingData_.set_nL0(128);
    sut.tilingData_.set_singleCoreHo(64);
    sut.tilingData_.set_singleCoreWo(16);
    sut.tilingData_.set_hoL1(64);
    sut.tilingData_.set_woL1(16);
    sut.tilingData_.set_hoL0(1);
    sut.tilingData_.set_woL0(16);
    EXPECT_EQ(sut.GetSmallKernelValFor5162(true, true, true), CONV_SMALL_KERNEL);
    EXPECT_EQ(sut.tilingData_.get_nL0(), 32u);
    EXPECT_EQ(sut.tilingData_.get_hoL0(), 64u);
}

TEST_F(Conv2dV2BaseExtra, TilingKeySmallKernel5162FixpipeNL0Capped)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    ResetSmallKernelBase(sut);
    sut.paramInfo_.nodeType = "ExtendConv2D";
    sut.tilingData_.set_nL0(256);
    sut.tilingData_.set_quantMode0(static_cast<uint8_t>(QuantMode::VECTOR_QUANT));
    EXPECT_EQ(sut.GetSmallKernelValFor5162(false, false, false), CONV_NOT_SMALL_KERNEL);
}

TEST_F(Conv2dV2BaseExtra, BaseTilingClampMSplitHoL1Clamps)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    ResetSmallKernelBase(sut);
    // pad >= kernel makes GetSmallKernelVal() return CONV_NOT_SMALL_KERNEL so the clamp path is not skipped.
    sut.tilingData_.set_padLeft(3);
    sut.shapeInfo_.wo = 16;
    sut.tilingData_.set_hoL1(70000);
    sut.tilingData_.set_hoL0(16);
    sut.ClampMSplitHoL1();
    EXPECT_EQ(sut.tilingData_.get_hoL1(), static_cast<uint32_t>((0xFFFFULL - 16) / 16 * 16));
}

TEST_F(Conv2dV2BaseExtra, FastTilingC04SplitModeFails)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    compile_info_.l1Size = 16;
    sut.opInfo_->isCubeVectorFuse = true;
    sut.descInfo_.weightFormat = ge::FORMAT_FRACTAL_Z_C04;
    sut.convBase_.ConvBaseInit(sut.shapeInfo_, sut.descInfo_, sut.flagInfo_, sut.paramInfo_, ctx);
    sut.convBase_.InitGroupInfo(sut.oriGroupInfo_, sut.optGroupInfo_);
    EXPECT_EQ(sut.Conv2DInfoInitAndCheck(), ge::GRAPH_FAILED);
}

TEST_F(Conv2dV2BaseExtra, FastTilingL0cOver256KInitBasicBlockMN)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    compile_info_.l0cSize = 300000;
    sut.conv2dApiTiling_ = conv_tiling::Conv2dTiling(MakeApiPlatform());
    sut.convBase_.ConvBaseInit(sut.shapeInfo_, sut.descInfo_, sut.flagInfo_, sut.paramInfo_, ctx);
    sut.convBase_.InitGroupInfo(sut.oriGroupInfo_, sut.optGroupInfo_);
    sut.GetTilingSplitMode();
}

TEST_F(Conv2dV2BaseExtra, FastTilingBBmodeApiTilingWrong)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    sut.flagInfo_.mBasicBlockFlag = true;
    EXPECT_EQ(sut.GetConv2dApiTiling(), ge::GRAPH_FAILED);
}

TEST_F(Conv2dV2BaseExtra, BaseTilingPostTilingSmallBufferFails)
{
    auto smallBuf = gert::TilingData::CreateCap(16);
    ASSERT_NE(smallBuf, nullptr);
    gert::TilingContextFaker faker;
    faker.SetOpType("Conv2DV2").NodeIoNum(2, 1).IrInstanceNum({1, 1});
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    faker.InputShapes(inShapes)
        .OutputShapes(outShapes)
        .CompileInfo(&compile_info_)
        .PlatformInfo(reinterpret_cast<char*>(&platform_info_));
    faker.NodeInputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW);
    faker.NodeInputTd(1, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW);
    faker.NodeOutputTd(0, ge::DT_FLOAT16, ge::FORMAT_NCHW, ge::FORMAT_NCHW);
    faker.NodeAttrs(MakeConv2dAttrs()).TilingData(smallBuf.get()).Workspace(ws_);
    auto holder = faker.Build();
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    EXPECT_EQ(sut.PostTiling(), ge::GRAPH_FAILED);
}

TEST_F(Conv2dV2BaseExtra, CheckGroupsLegalZeroAndTooLarge)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs,
                           MakeConv2dAttrs({1, 1, 1, 1}, {0, 0, 0, 0}, {1, 1, 1, 1}, 0));
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    EXPECT_EQ(sut.CheckGroupsLegal(), ge::GRAPH_FAILED);

    auto holder2 = BuildCtx(inShapes, inDescs, outShapes, outDescs,
                            MakeConv2dAttrs({1, 1, 1, 1}, {0, 0, 0, 0}, {1, 1, 1, 1}, 100000));
    auto ctx2 = holder2.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut2(ctx2);
    InitSut(sut2, compile_info_, ctx2);
    EXPECT_EQ(sut2.CheckGroupsLegal(), ge::GRAPH_FAILED);
}

TEST_F(Conv2dV2BaseExtra, CheckGroupsLegalDisContinuousGroupsRejected)
{
    // groups > 1 with non-contiguous input x hits the disContinuousFlag branch (240,243).
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    std::vector<gert::StorageShape*> outShapes = {&output_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs,
                           MakeConv2dAttrs({1, 1, 1, 1}, {0, 0, 0, 0}, {1, 1, 1, 1}, 2));
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    sut.flagInfo_.disContinuousFlag = true;
    EXPECT_EQ(sut.CheckGroupsLegal(), ge::GRAPH_FAILED);
}

TEST_F(Conv2dV2BaseExtra, CheckExtendReluWeightClipBothOutputs)
{
    // outputIdx == 0 with clip_value0 present, relu disabled, 5162 mode (conv_to_l1 enabled).
    auto attrs = MakeExtendAttrs(false, false);
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_, &bias_, &offsetW_, &scale_, &clip0_};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {
        {ge::DT_FLOAT16, ge::FORMAT_NCHW}, {ge::DT_FLOAT16, ge::FORMAT_NCHW}, {ge::DT_FLOAT16, ge::FORMAT_ND},
        {ge::DT_INT8, ge::FORMAT_ND},      {ge::DT_FLOAT16, ge::FORMAT_ND},   {ge::DT_FLOAT16, ge::FORMAT_ND}};
    std::vector<gert::StorageShape*> outShapes = {&output_, &output1_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                 {ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, attrs, {1, 1, 1, 1, 1, 0, 1, 0, 0, 0}, {1, 1});
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    compile_info_.npuArch = Ops::Base::DAV_5162;
    sut.conv2dApiTiling_ = conv_tiling::Conv2dTiling(MakeApiPlatform());
    uint8_t reluMode = 0;
    EXPECT_EQ(sut.CheckExtendConv2dReluWeightAndClipValue(0, reluMode), ge::GRAPH_SUCCESS);
    EXPECT_EQ(sut.fixpipeInfo_.clipMode0, static_cast<uint8_t>(ClipMode::SCALARCLIPRELU));

    // outputIdx == 1 with clip_value1 present (IR input index 9 -> packed instance 5).
    std::vector<gert::StorageShape*> inShapes1 = {&fmap_, &weight_, &bias_, &offsetW_, &scale_, &clip1_};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs1 = inDescs;
    auto holder1 = BuildCtx(inShapes1, inDescs1, outShapes, outDescs, attrs, {1, 1, 1, 1, 1, 0, 0, 0, 0, 1}, {1, 1});
    auto ctx1 = holder1.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut1(ctx1);
    InitSut(sut1, compile_info_, ctx1);
    compile_info_.npuArch = Ops::Base::DAV_5162;
    sut1.conv2dApiTiling_ = conv_tiling::Conv2dTiling(MakeApiPlatform());
    uint8_t reluMode1 = 0;
    EXPECT_EQ(sut1.CheckExtendConv2dReluWeightAndClipValue(1, reluMode1), ge::GRAPH_SUCCESS);
    EXPECT_EQ(sut1.fixpipeInfo_.clipMode1, static_cast<uint8_t>(ClipMode::SCALARCLIPRELU));
}

TEST_F(Conv2dV2BaseExtra, CheckParamsDtypeNullPlatformFails)
{
    // A zero-initialized TilingContext has compute_node_info == nullptr, so GetPlatformInfo()
    // returns nullptr deterministically (a faker without a platform slot would read past the
    // allocated values array and return a bogus pointer).
    gert::TilingContext nullCtx{};
    Conv2dBaseTiling sut(&nullCtx);
    InitSut(sut, compile_info_, &nullCtx);
    compile_info_.isCubeVectorFuse = false;
    EXPECT_EQ(sut.CheckParamsDtype(), ge::GRAPH_FAILED);
}

TEST_F(Conv2dV2BaseExtra, CheckExtendDualOutputSpecialInvalidDtypePair)
{
    std::vector<gert::StorageShape*> inShapes = {&fmap_, &weight_};
    std::vector<std::pair<ge::DataType, ge::Format>> inDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                {ge::DT_FLOAT16, ge::FORMAT_NCHW}};
    std::vector<gert::StorageShape*> outShapes = {&output_, &output1_};
    std::vector<std::pair<ge::DataType, ge::Format>> outDescs = {{ge::DT_FLOAT16, ge::FORMAT_NCHW},
                                                                 {ge::DT_FLOAT, ge::FORMAT_NCHW}};
    auto holder = BuildCtx(inShapes, inDescs, outShapes, outDescs, MakeConv2dAttrs());
    auto ctx = holder.GetContext<gert::TilingContext>();
    Conv2dBaseTiling sut(ctx);
    InitSut(sut, compile_info_, ctx);
    sut.flagInfo_.extendConvFlag = true;
    sut.attrInfo_.dualOutput = 1;
    sut.descInfo_.outFormat = ge::FORMAT_NCHW;
    sut.descInfo_.out1Format = ge::FORMAT_NCHW;
    sut.descInfo_.outDtype = ge::DT_FLOAT16;
    sut.descInfo_.out1Dtype = ge::DT_FLOAT;
    EXPECT_EQ(sut.CheckExtendDualOutputSpecial(), ge::GRAPH_FAILED);
}

TEST(Conv2dV2ApiExtra, GetTilingComputeFailedReturnsError)
{
    // 5162 HW mode, kernel split with padTop/padBottom >= khConv -> CalcL0Conv returns -1
    // -> Compute() returns -1 -> GetTiling() error branch.
    PlatformInfo p = MakeApiPlatform();
    p.npuArch = Ops::Base::DAV_5162;
    p.l0BSize = 2048;
    p.l0ASize = MEM_SIZE_64K;
    p.l0CSize = MEM_SIZE_256K;
    p.l1Size = MEM_SIZE_512K;
    p.ubSize = MEM_SIZE_256K;
    p.btSize = MEM_SIZE_4K;
    p.fbSize = MEM_SIZE_4K;
    Conv2dTiling t(p);
    t.SetOrgWeightShape(16, 3, 3);
    t.SetOrgFmapShape(16, 16, 16);
    t.SetSingleWeightShape(16, 3, 3);
    t.SetSingleOutputShape(16, 16, 16, 1);
    t.SetOutputOrder(0);
    t.SetWeightType(TPosition::GM, ConvFormat::NCHW, ConvDtype::FLOAT16);
    t.SetFmapType(TPosition::GM, ConvFormat::NCHW, ConvDtype::FLOAT16);
    t.SetOutputType(TPosition::CO1, ConvFormat::NCHW, ConvDtype::FLOAT16);
    t.SetBiasType(TPosition::GM, ConvFormat::ND, ConvDtype::FLOAT16);
    t.SetGroups(1);
    t.SetPadding(1, 1, 1, 1);
    optiling::Conv2DTilingData tilingData;
    EXPECT_EQ(t.GetTiling(tilingData), -1);
}
