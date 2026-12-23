/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <gtest/gtest.h>
#include <limits>
#include <algorithm>
#include <utility>
#include "conv/conv3d_v2/op_host/op_tiling/arch92/conv3d_v2_tm_tiling_cost.h"
#include "conv/conv3d_v2/op_host/op_tiling/arch92/conv3d_v2_tm_tiling_plan.h"
#include "conv/conv3d_v2/op_host/op_tiling/arch92/conv3d_v2_tm_tiling_search.h"

namespace optiling::conv_ops_tiling::w5hd_mmode_9201 {
namespace {
constexpr int64_t KIB = 1024;

PlanParams MakeParams(int64_t cin = 65, int64_t cout = 80)
{
    PlanParams params{};
    params.batch = 1;
    params.cin = cin;
    params.cout = cout;
    params.din = 3;
    params.hin = 8;
    params.win = 16;
    params.dout = 1;
    params.hout = 6;
    params.wout = 14;
    params.cores = 64;
    params.ubSize = 384 * KIB;
    params.l1Size = 512 * KIB;
    params.l0aSize = 64 * KIB;
    params.l0bSize = 64 * KIB;
    params.l0cSize = 256 * KIB;
    return params;
}

class Conv3dV2TmTiling : public testing::Test {
protected:
    void SetUp() override
    {
        platform_.npuArch = Ops::Base::DAV_9201;
        platform_.aicoreNum = 64;
        platform_.aivPerAic = 1;
        platform_.ubSize = 384 * KIB;
        platform_.l1Size = 512 * KIB;
        platform_.l0ASize = 64 * KIB;
        platform_.l0BSize = 64 * KIB;
        platform_.l0CSize = 256 * KIB;
        platform_.btSize = 4096;
        platform_.fbSize = 2048;
        shape_.batch = 1;
        shape_.ci = 65;
        shape_.co = 80;
        shape_.di = 3;
        shape_.hi = 8;
        shape_.wi = 16;
        shape_.kd = 3;
        shape_.kh = 3;
        shape_.kw = 3;
        shape_.dout = 1;
        shape_.ho = 6;
        shape_.wo = 14;
        attrs_.groups = 1;
        attrs_.strideD = 1;
        attrs_.strideH = 1;
        attrs_.strideW = 1;
        attrs_.dilationD = 1;
        attrs_.dilationH = 1;
        attrs_.dilationW = 1;
        desc_.fMapFormat = ge::FORMAT_NCDHW;
        desc_.weightFormat = ge::FORMAT_NCDHW;
        desc_.outFormat = ge::FORMAT_NCDHW;
        SetDtype(ge::DT_FLOAT16);
        flags_.mSplitModeFlag = true;
    }

    void SetDtype(ge::DataType dtype)
    {
        desc_.fMapDtype = dtype;
        desc_.weightDtype = dtype;
        desc_.outDtype = dtype;
        desc_.biasDtype = dtype;
    }

    void ExpectFallback()
    {
        conv_tiling::Conv3dTiling api(platform_);
        NumBlocksRes blocks{};
        blocks.mDim = 99;
        api.l0TilingInfo.kL0 = 77;
        api.l1TilingInfo.kBL1 = 55;
        api.dbValue.pBufferFlag = 31;
        EXPECT_FALSE(TryPlan(shape_, attrs_, desc_, flags_, api, blocks));
        EXPECT_EQ(blocks.mDim, 99U);
        EXPECT_EQ(api.l0TilingInfo.kL0, 77U);
        EXPECT_EQ(api.l1TilingInfo.kBL1, 55U);
        EXPECT_EQ(api.dbValue.pBufferFlag, 31U);
    }

    conv_tiling::PlatformInfo platform_{};
    ConvAscendcShapesInfo shape_{};
    ConvAscendcAttrInfo attrs_{};
    ConvAscendcDescInfo desc_{};
    ConvAscendcTilingFlag flags_{};
};

TEST_F(Conv3dV2TmTiling, PlanWritesSelectedTile)
{
    for (auto dtype : {ge::DT_FLOAT16, ge::DT_BF16, ge::DT_FLOAT}) {
        SCOPED_TRACE(dtype);
        SetDtype(dtype);
        for (bool bias : {false, true}) {
            flags_.hasBias = bias;
            attrs_.hf32Mode = dtype == ge::DT_FLOAT && bias;
            conv_tiling::Conv3dTiling api(platform_);
            NumBlocksRes blocks{};
            ASSERT_TRUE(TryPlan(shape_, attrs_, desc_, flags_, api, blocks));
            auto params = MakeParams();
            params.weightDtype = dtypeMap.at(dtype);
            params.elem = conv_tiling::DTYPE_SIZE_TAB.at(params.weightDtype);
            params.biasFull = bias;
            params.biasSize = bias ? params.elem : 0;
            params.hf32 = attrs_.hf32Mode == 1;
            TileConfig tile{};
            ASSERT_TRUE(Search(params, tile));
            EXPECT_EQ(blocks.batchDim, tile.batchDim);
            EXPECT_EQ(blocks.doDim, tile.doDim);
            EXPECT_EQ(blocks.mDim, tile.mDim);
            EXPECT_EQ(blocks.nDim, tile.nDim);
            EXPECT_EQ(blocks.groupDim, 1U);
            EXPECT_EQ(api.l1TilingInfo.mAL1, tile.mAl1);
            EXPECT_EQ(api.l1TilingInfo.nBL1, tile.nBl1);
            EXPECT_EQ(api.l1TilingInfo.kAL1, tile.kAl1);
            EXPECT_EQ(api.l1TilingInfo.kBL1, tile.kBl1);
            EXPECT_EQ(api.l1TilingInfo.biasFullLoadFlag, bias);
            EXPECT_EQ(api.l0TilingInfo.mL0, tile.mL0);
            EXPECT_EQ(api.l0TilingInfo.nL0, tile.nL0);
            EXPECT_EQ(api.l0TilingInfo.kL0, tile.kL0);
            EXPECT_EQ(api.dbValue.pBufferFlag, tile.GetBufferFlag());
        }
    }
}

TEST_F(Conv3dV2TmTiling, RejectUnsupportedConvolution)
{
    const auto original = attrs_;
    for (auto field :
         {&ConvAscendcAttrInfo::strideD, &ConvAscendcAttrInfo::strideH, &ConvAscendcAttrInfo::strideW,
          &ConvAscendcAttrInfo::dilationD, &ConvAscendcAttrInfo::dilationH, &ConvAscendcAttrInfo::dilationW}) {
        attrs_.*field = 2;
        ExpectFallback();
        attrs_ = original;
    }
    for (auto field : {&ConvAscendcShapesInfo::kd, &ConvAscendcShapesInfo::kh, &ConvAscendcShapesInfo::kw}) {
        shape_.*field = 1;
        ExpectFallback();
        shape_.*field = 3;
    }
    attrs_.groups = 2;
    ExpectFallback();
}

TEST_F(Conv3dV2TmTiling, RejectUnsupportedRoute)
{
    flags_.mSplitModeFlag = false;
    ExpectFallback();
    flags_.mSplitModeFlag = true;
    flags_.quantFlag = true;
    ExpectFallback();
    flags_.quantFlag = false;
    flags_.isConv3dDequant = true;
    ExpectFallback();
    flags_.isConv3dDequant = false;
    flags_.isKernelSplit = true;
    ExpectFallback();
    flags_.isKernelSplit = false;
    platform_.npuArch = Ops::Base::DAV_3510;
    ExpectFallback();
}

TEST_F(Conv3dV2TmTiling, RejectFormatAndDtypeMismatch)
{
    for (auto field :
         {&ConvAscendcDescInfo::fMapFormat, &ConvAscendcDescInfo::weightFormat, &ConvAscendcDescInfo::outFormat}) {
        desc_.*field = ge::FORMAT_NDHWC;
        ExpectFallback();
        desc_.*field = ge::FORMAT_NCDHW;
    }
    SetDtype(ge::DT_INT8);
    ExpectFallback();
    SetDtype(ge::DT_FLOAT16);
    desc_.weightDtype = ge::DT_FLOAT;
    ExpectFallback();
    SetDtype(ge::DT_FLOAT16);
    desc_.outDtype = ge::DT_FLOAT;
    ExpectFallback();
    SetDtype(ge::DT_FLOAT16);
    flags_.hasBias = true;
    desc_.biasDtype = ge::DT_FLOAT;
    ExpectFallback();
}

TEST_F(Conv3dV2TmTiling, RejectInvalidShapeAndInsufficientResources)
{
    const auto original = shape_;
    shape_.ci = 64;
    ExpectFallback();
    shape_ = original;
    shape_.ho = 0;
    ExpectFallback();
    shape_.ho = UINT32_MAX;
    ExpectFallback();
    shape_ = original;
    shape_.co = UINT32_MAX;
    ExpectFallback();
    shape_ = original;
    shape_.batch = UINT32_MAX;
    shape_.dout = 65536;
    ExpectFallback();
    shape_ = original;
    platform_.l1Size = 1;
    ExpectFallback();
    platform_.l1Size = 512 * KIB;
    flags_.hasBias = true;
    platform_.btSize = 1;
    ExpectFallback();
}

TEST_F(Conv3dV2TmTiling, SearchPaddedTailsAndLargeK)
{
    for (int64_t channels : {65, 128, 257, 2448}) {
        SCOPED_TRACE(channels);
        auto params = MakeParams(channels, 131);
        params.batch = 2;
        params.din = 5;
        params.dout = 5;
        params.hin = 17;
        params.hout = 17;
        params.win = 23;
        params.wout = 23;
        params.padHead = 1;
        params.padTop = 1;
        params.cores = 32;
        params.l1Size = 128 * KIB;
        TileConfig tile{};
        ASSERT_TRUE(Search(params, tile));
        const auto derived = Derive(params, tile);
        EXPECT_TRUE(IsValidTile(params, tile, derived));
        EXPECT_LE(derived.l1Need, params.l1Size);
        EXPECT_LE(tile.batchDim * tile.doDim * tile.mDim * tile.nDim, params.cores);
        EXPECT_EQ(tile.kAl1 % tile.kL0, 0);
        EXPECT_EQ(tile.kBl1 % tile.kL0, 0);
    }
}

TEST_F(Conv3dV2TmTiling, ValidateResourceBoundaries)
{
    auto params = MakeParams();
    TileConfig tile{};
    ASSERT_TRUE(Search(params, tile));
    auto derived = Derive(params, tile);
    params.l1Size = derived.l1Need;
    params.l0aSize = derived.l0aBytes;
    params.l0bSize = derived.l0bBytes;
    params.l0cSize = derived.l0cBytes;
    ASSERT_TRUE(IsValidTile(params, tile, derived));
    for (auto field : {&PlanParams::l1Size, &PlanParams::l0aSize, &PlanParams::l0bSize, &PlanParams::l0cSize}) {
        --(params.*field);
        EXPECT_FALSE(IsValidTile(params, tile, derived));
        ++(params.*field);
    }
    for (auto field : {&TileConfig::mDim, &TileConfig::nDim, &TileConfig::mL0, &TileConfig::nL0, &TileConfig::kL0}) {
        auto bad = tile;
        bad.*field = 0;
        EXPECT_FALSE(IsValidTile(params, bad, derived));
    }
    for (auto field : {&TileConfig::kAl1, &TileConfig::kBl1, &TileConfig::kL0, &TileConfig::nBl1, &TileConfig::mAl1}) {
        auto bad = tile;
        ++(bad.*field);
        EXPECT_FALSE(IsValidTile(params, bad, derived));
    }
    params.ubSize = 1;
    EXPECT_FALSE(IsValidTile(params, tile, derived));
    params.cin = 0;
    EXPECT_FALSE(IsValidTile(params, tile, derived));
}

TEST_F(Conv3dV2TmTiling, BufferFlagBitOrder)
{
    TileConfig tile{};
    for (auto l1 : {DB_NONE, DB_A, DB_B, DB_BOTH}) {
        for (auto l0 : {DB_NONE, DB_A, DB_B, DB_BOTH}) {
            for (int cl0 : {0, 1}) {
                tile.l1Pingpong = l1;
                tile.l0Pingpong = l0;
                tile.l0cPingpong = cl0;
                const auto expected = (static_cast<uint32_t>(l1) << 3) | (cl0 << 2) | static_cast<uint32_t>(l0);
                EXPECT_EQ(tile.GetBufferFlag(), expected);
            }
        }
    }
}

TEST_F(Conv3dV2TmTiling, FrontierPrefersCleanCandidatesWithinTieBand)
{
    search::CandidateFrontier frontier;
    TileConfig chosen{};
    EXPECT_FALSE(frontier.Select(chosen));
    TileConfig tile{};
    frontier.Offer(tile, {std::numeric_limits<double>::infinity(), 1.0, false});
    EXPECT_FALSE(frontier.Select(chosen));
    tile.mL0 = 16;
    frontier.Offer(tile, {10.0, 1.0, true});
    ASSERT_TRUE(frontier.Select(chosen));
    EXPECT_EQ(chosen.mL0, 16);
    tile.mL0 = 32;
    frontier.Offer(tile, {11.0, 2.0, false});
    ASSERT_TRUE(frontier.Select(chosen));
    EXPECT_EQ(chosen.mL0, 32);
    tile.mL0 = 64;
    frontier.Offer(tile, {11.1, 0.5, false});
    ASSERT_TRUE(frontier.Select(chosen));
    EXPECT_EQ(chosen.mL0, 32);
}

TEST_F(Conv3dV2TmTiling, RejectUnregisteredBufferModesEvenWhenMemoryFits)
{
    const auto params = MakeParams();
    TileConfig tile{};
    tile.batchDim = 1;
    tile.doDim = 1;
    tile.mDim = 6;
    tile.nDim = 5;
    tile.mAl1 = detail::BLOCK;
    tile.mL0 = detail::BLOCK;
    tile.nBl1 = detail::BLOCK;
    tile.nL0 = detail::BLOCK;
    tile.kAl1 = params.K0() * detail::FILTER_HW;
    tile.kL0 = tile.kAl1;
    tile.kBl1 = params.TotalK();
    tile.l0Pingpong = DB_BOTH;
    tile.l0cPingpong = 1;
    // BL1 is fully loaded: only AL1 may be double buffered.
    for (auto mode : {DB_NONE, DB_A, DB_B, DB_BOTH}) {
        tile.l1Pingpong = mode;
        const auto derived = Derive(params, tile);
        ASSERT_LE(derived.l1Need, params.l1Size);
        EXPECT_EQ(IsValidTile(params, tile, derived), mode == DB_NONE || mode == DB_A);
    }
    // Neither input is fully loaded, and M spans multiple tiles.
    tile.mDim = 1;
    tile.kBl1 = tile.kAl1;
    tile.l1Pingpong = DB_NONE;
    tile.l0Pingpong = DB_NONE;
    EXPECT_FALSE(IsValidTile(params, tile, Derive(params, tile)));
    tile.l0Pingpong = DB_BOTH;
    EXPECT_TRUE(IsValidTile(params, tile, Derive(params, tile)));
}

TEST_F(Conv3dV2TmTiling, FullKSingleSidedBufferRequiresAllKSlices)
{
    const auto params = MakeParams();
    TileConfig tile{};
    tile.batchDim = 1;
    tile.doDim = 1;
    tile.mDim = 6;
    tile.nDim = 5;
    tile.mAl1 = detail::BLOCK;
    tile.mL0 = detail::BLOCK;
    tile.nBl1 = detail::BLOCK;
    tile.nL0 = detail::BLOCK;
    tile.kAl1 = params.TotalK();
    tile.kBl1 = params.TotalK();
    tile.kL0 = params.TotalK();
    tile.iterateMnOrder = -1;
    auto large = params;
    large.l0aSize = 256 * KIB;
    large.l0bSize = 256 * KIB;
    for (auto mode : {DB_A, DB_B}) {
        tile.l0Pingpong = mode;
        const auto derived = Derive(large, tile);
        EXPECT_EQ(derived.iterateMnOrder, mode == DB_A ? 0 : 1);
        ASSERT_TRUE(IsValidTile(large, tile, derived));
        for (auto field : {&TileConfig::kAl1, &TileConfig::kBl1, &TileConfig::kL0}) {
            auto partial = tile;
            partial.*field = params.K0() * detail::FILTER_HW;
            EXPECT_FALSE(IsValidTile(large, partial, Derive(large, partial)));
        }
    }
    tile.l0Pingpong = DB_NONE;
    EXPECT_EQ(Derive(large, tile).iterateMnOrder, 0);
    tile.kBl1 = params.K0() * detail::FILTER_HW;
    tile.kL0 = tile.kBl1;
    EXPECT_EQ(Derive(large, tile).iterateMnOrder, 1);
    tile.kAl1 = tile.kBl1;
    EXPECT_EQ(Derive(large, tile).iterateMnOrder, 0);
}

TEST_F(Conv3dV2TmTiling, InsufficientBuffersLeaveNoCandidate)
{
    for (auto field : {&PlanParams::l0aSize, &PlanParams::l0bSize, &PlanParams::l0cSize, &PlanParams::ubSize}) {
        auto params = MakeParams();
        params.*field = 1;
        TileConfig tile{};
        EXPECT_FALSE(Search(params, tile));
    }
}

TEST_F(Conv3dV2TmTiling, SearchFullKAndUnpaddedRows)
{
    auto params = MakeParams(128, 128);
    params.batch = 5;
    params.din = 9;
    params.dout = 7;
    params.win = 18;
    params.wout = 16;
    params.l0aSize = 256 * KIB;
    params.l0bSize = 256 * KIB;
    params.biasSize = params.elem;
    TileConfig tile{};
    ASSERT_TRUE(Search(params, tile));
    const auto derived = Derive(params, tile);
    EXPECT_TRUE(IsValidTile(params, tile, derived));
    EXPECT_GT(derived.biasBytes, 0);
    EXPECT_FALSE(derived.biasFullLoadFlag);
    EXPECT_GT(MakeCandidateTerms(params, tile, derived, 0.0).loads, 0);
}

TEST_F(Conv3dV2TmTiling, WideSpatialAndChannelSplits)
{
    auto params = MakeParams(128, 512);
    params.hin = 66;
    params.hout = 64;
    params.win = 66;
    params.wout = 64;
    params.cores = 16;
    TileConfig tile{};
    ASSERT_TRUE(Search(params, tile));
    EXPECT_TRUE(IsValidTile(params, tile, Derive(params, tile)));
    params.hin = 69;
    params.hout = 67;
    params.win = 71;
    params.wout = 69;
    params.l1Size = 128 * KIB;
    ASSERT_TRUE(Search(params, tile));
    EXPECT_TRUE(IsValidTile(params, tile, Derive(params, tile)));
}

TEST_F(Conv3dV2TmTiling, LoadAndStorePenaltyThresholds)
{
    auto params = MakeParams(128, 256);
    params.hout = 128;
    params.wout = 256;
    TileConfig tile{};
    tile.mL0 = 128;
    tile.nL0 = 256;
    tile.nBl1 = 256;
    DerivedInfo derived{};
    derived.firstWeightBytes = 4096;
    derived.firstFmapBytes = 4096;
    derived.kTot = params.TotalK();
    derived.nStepAlign = tile.nL0;
    constexpr int64_t storeBytes = 64 * KIB;
    const auto aligned = cost_model::InstructionLoss(params, tile, derived, storeBytes);
    EXPECT_FALSE(aligned.avoid);
    EXPECT_DOUBLE_EQ(aligned.mte2, 1.0);
    EXPECT_DOUBLE_EQ(aligned.fixpipe, 1.0);
    derived.aL1InputSpan = 2048;
    EXPECT_FALSE(cost_model::InstructionLoss(params, tile, derived, storeBytes).avoid);
    derived.aL1InputSpan = 48;
    const auto irregular = cost_model::InstructionLoss(params, tile, derived, storeBytes);
    EXPECT_DOUBLE_EQ(irregular.mte2, cost_model::BAD_FACTOR);
    EXPECT_FALSE(irregular.avoid);
    EXPECT_TRUE(cost_model::InstructionLoss(params, tile, derived, storeBytes - 1).avoid);
    --tile.mL0;
    EXPECT_TRUE(cost_model::InstructionLoss(params, tile, derived, storeBytes).avoid);
    ++tile.mL0;
    --tile.nL0;
    EXPECT_TRUE(cost_model::InstructionLoss(params, tile, derived, storeBytes).avoid);
    ++tile.nL0;
    --derived.nStepAlign;
    EXPECT_TRUE(cost_model::InstructionLoss(params, tile, derived, storeBytes).avoid);
}

TEST_F(Conv3dV2TmTiling, FrontierChecksTimeAndScalarDominance)
{
    search::CandidateFrontier frontier;
    TileConfig tile{};
    frontier.Offer(tile, {10.0, 1.0, true});
    EXPECT_FALSE(frontier.Dominated(10.5, true, 0));
    frontier.Offer(tile, {10.5, 2.0, false});
    EXPECT_FALSE(frontier.Dominated(10.25, true, 0));
    EXPECT_TRUE(frontier.Dominated(10.75, true, 0));
    EXPECT_FALSE(frontier.Dominated(10.75, false, search::ISSUE_SCALE));
    EXPECT_TRUE(frontier.Dominated(10.75, false, 2 * search::ISSUE_SCALE));
    EXPECT_FALSE(frontier.Dominated(10.0, true, 0));
}

TEST_F(Conv3dV2TmTiling, RejectIncompatibleKSlicesAndMissingUbSteps)
{
    auto params = MakeParams();
    TileConfig tile{};
    ASSERT_TRUE(Search(params, tile));
    const auto derived = Derive(params, tile);
    for (auto field : {&DerivedInfo::bUbKStep, &DerivedInfo::bUbNStep}) {
        auto invalid = derived;
        invalid.*field = 0;
        EXPECT_FALSE(IsValidTile(params, tile, invalid));
    }
    // Zero capacity means no UB limit when validating an already derived tile.
    params.ubSize = 0;
    EXPECT_TRUE(IsValidTile(params, tile, derived));
    const auto slice = detail::FILTER_HW * params.K0();
    tile.kL0 = 2 * params.K0();
    tile.kAl1 = slice;
    tile.kBl1 = 2 * slice;
    EXPECT_FALSE(IsValidTile(params, tile, derived));
    std::swap(tile.kAl1, tile.kBl1);
    EXPECT_FALSE(IsValidTile(params, tile, derived));
}

TEST_F(Conv3dV2TmTiling, RowCacheHandlesShortAndPaddedBlocks)
{
    auto params = MakeParams();
    params.wout = 16;
    params.win = 18;
    TileConfig tile{};
    tile.mAl1 = 16;
    tile.mL0 = 16;
    DerivedInfo shape{};
    shape.mTotal = params.hout * params.wout;
    for (int64_t block : {64, 128}) {
        detail::MCache cache{};
        const auto& stats = cache.Get(params, tile, shape, block);
        EXPECT_EQ(stats.first.size, std::min(block, shape.mTotal));
        EXPECT_EQ(stats.tail.size, block > shape.mTotal ? 0 : shape.mTotal % block);
    }
    for (int64_t top : {0, 1}) {
        params.padTop = top;
        params.hout = 7;
        shape.mTotal = params.hout * params.wout;
        detail::MCache cache{};
        const auto& stats = cache.Get(params, tile, shape, 16);
        EXPECT_EQ(stats.first.rows, detail::FILTER_HEIGHT - top);
    }
}

TEST_F(Conv3dV2TmTiling, FixpipeBoundHasNoResidualStore)
{
    const auto params = MakeParams();
    TileConfig tile{};
    ASSERT_TRUE(Search(params, tile));
    auto derived = Derive(params, tile);
    derived.fixpipeBytes = 1LL << 40;
    const auto terms = MakeCandidateTerms(params, tile, derived, 0.0);
    EXPECT_DOUBLE_EQ(terms.fixResidual, 0.0);
    EXPECT_GT(terms.base, 0.0);
}

TEST_F(Conv3dV2TmTiling, DepthTailWithLeadingPadding)
{
    auto params = MakeParams(128, 128);
    params.din = 3;
    params.padHead = 2;
    params.dout = 3;
    params.padTop = 2;
    params.hout = 8;
    params.win = 10;
    params.wout = 8;
    params.biasSize = params.elem;
    params.biasFull = true;
    for (int64_t cores : {2, 5, 16}) {
        params.cores = cores;
        TileConfig tile{};
        ASSERT_TRUE(Search(params, tile));
        const auto derived = Derive(params, tile);
        EXPECT_TRUE(IsValidTile(params, tile, derived));
        EXPECT_GT(derived.firstBiasBytes, 0);
    }
}

TEST_F(Conv3dV2TmTiling, EqualTrafficPrefersLargerOutput)
{
    const auto params = MakeParams();
    TileConfig tile{};
    tile.mAl1 = detail::BLOCK;
    tile.nBl1 = detail::BLOCK;
    tile.nL0 = detail::BLOCK;
    DerivedInfo derived{};
    derived.kTot = params.TotalK();
    const detail::Core core{1, 1, 0, 3, detail::BLOCK};
    const auto nProfile = detail::ProfileN(tile, core.channels);
    detail::MProfile mProfile{8, 1, 3, 3};
    detail::Accumulate(params, tile, core, mProfile, nProfile, derived);
    const auto traffic = derived.mte2Bytes;
    const auto output = derived.fixpipeBytes;
    mProfile.size = 16;
    detail::Accumulate(params, tile, core, mProfile, nProfile, derived);
    EXPECT_EQ(derived.mte2Bytes, traffic);
    EXPECT_EQ(derived.fixpipeBytes, 2 * output);
    EXPECT_EQ(derived.singleCoreM, 16);
}

TEST_F(Conv3dV2TmTiling, BiasMustFitAlongsideMinimumL1Buffers)
{
    auto params = MakeParams();
    // A 16-element M tile can span three output rows at width 14, plus two halo rows.
    constexpr int64_t inputRows = 5;
    params.l1Size = (inputRows * params.win + detail::FILTER_HW * detail::BLOCK) * detail::ROW_BYTES;
    TileConfig tile{};
    ASSERT_TRUE(Search(params, tile));
    EXPECT_EQ(Derive(params, tile).l1Need, params.l1Size);
    params.biasFull = true;
    params.biasSize = params.elem;
    EXPECT_FALSE(Search(params, tile));
}

TEST_F(Conv3dV2TmTiling, NarrowWeightTransfersRequirePhaseAlignment)
{
    const auto params = MakeParams();
    TileConfig tile{};
    DerivedInfo derived{};
    derived.kTot = 3456;
    derived.firstWeightBytes = 8192;
    tile.nBl1 = 64;
    EXPECT_DOUBLE_EQ(cost_model::InstructionLoss(params, tile, derived, 0).mte2, 1.0);
    tile.nBl1 = 48;
    EXPECT_DOUBLE_EQ(cost_model::InstructionLoss(params, tile, derived, 0).mte2, cost_model::BAD_FACTOR);
}

} // namespace
} // namespace optiling::conv_ops_tiling::w5hd_mmode_9201
