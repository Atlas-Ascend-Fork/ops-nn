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
 * \file test_quant_batch_matmul_v3_arch92_tiling.cpp
 * \brief DAV_9201/DAV_9202 tiling internals and CSV regression registration.
 */

#include <array>
#include <limits>
#include <map>
#include <memory>
#include <string>
#include <gtest/gtest.h>
#include "tiling_context_faker.h"

#define private public
#define protected public
#include "../test_quant_batch_matmul_v3_tiling.h"
#include "../../../../op_kernel/arch35/quant_batch_matmul_v3_apt_tiling_key.h"
#include "../../../../op_host/op_tiling/arch35/qbmm_streamk_tiling_960.h"
#include "../../../../op_host/op_tiling/arch35/quant_batch_matmul_v3_checker.h"
#include "../../../../op_host/op_tiling/arch35/tiling_cost_evaluator.h"
#include "../../../../op_host/op_tiling/arch35/l1_tiling_data_calculator.h"
#include "../../../../op_host/op_tiling/arch35/adaptive_sliding_window_mx_basic_api_tiling.h"
#include "../../../../op_host/op_tiling/arch35/adaptive_sliding_window_perblock_basic_api_tiling.h"
#include "../../../../op_host/op_tiling/arch35/quant_batch_matmul_v3_tiling_util.h"
#include "../../../../op_host/op_tiling/quant_batch_matmul_v3_tiling_cache_key.h"
#undef protected
#undef private

namespace optiling {
namespace {
constexpr uint64_t HIF4_GROUP_SIZE = 64UL;
constexpr int64_t HIF4_SCALE_LAST_DIM = 1L;

gert::ContinuousVector* ToContinuousVector(uint8_t* data)
{
    return static_cast<gert::ContinuousVector*>(static_cast<void*>(data));
}

TEST(QuantBatchMatmulV3Perblock960, KeepsFixedBlockAndTailWindowForBothArchitectures)
{
    for (auto arch : {NpuArch::DAV_9201, NpuArch::DAV_9202}) {
        AdaptiveSlidingWindowPerblockBasicAPITiling tiling(nullptr);
        tiling.compileInfo_.npuArch = arch;
        tiling.adaptiveWin_.baseM = tiling.adaptiveWin_.baseN = tiling.adaptiveWin_.baseK = 256;
        tiling.adaptiveWin_.useTailWinLogic = false;
        ASSERT_TRUE(tiling.CalcBasicBlock());
        EXPECT_EQ(tiling.adaptiveWin_.baseM, 128U);
        EXPECT_EQ(tiling.adaptiveWin_.baseN, 128U);
        EXPECT_EQ(tiling.adaptiveWin_.baseK, 128U);
        EXPECT_TRUE(tiling.adaptiveWin_.useTailWinLogic);
    }
}

class QuantBatchMatmulV3LoadBalance : public testing::Test {
protected:
    void SetUp() override
    {
        params.Reset();
        params.opName = "QuantBatchMatmulV3LoadBalance";
        params.mSize = 768;
        params.nSize = 1024;
        params.kSize = 4096;
        params.batchA = params.batchB = params.batchC = 1;
        params.aDtype = params.bDtype = ge::DT_INT8;
        params.cDtype = ge::DT_BF16;
        params.scaleDtype = ge::DT_FLOAT;
        info.npuArch = NpuArch::DAV_9201;
        info.aicNum = info.aivNum = 32;
        info.l0aSize = info.l0bSize = 64 * 1024;
        info.l0cSize = 256 * 1024;
        info.l1Size = 512 * 1024;
        platform.Init();
    }

    void SetSpecs(const std::string& cores, const std::string& ddr, const std::string& l2, const std::string& freq)
    {
        std::map<std::string, std::string> soc{{"ai_core_cnt", cores}};
        std::map<std::string, std::string> rates{{"ddr_rate", ddr}, {"l2_rate", l2}};
        std::map<std::string, std::string> core{{"cube_freq", freq}};
        platform.SetPlatformRes("SoCInfo", soc);
        platform.SetPlatformRes("AICoreMemoryRates", rates);
        platform.SetPlatformRes("AICoreSpec", core);
    }

    QuantBatchMatmulInfo params;
    QuantBatchMatmulV3CompileInfo info{};
    fe::PlatFormInfos platform;
};

TEST_F(QuantBatchMatmulV3LoadBalance, MissingPlatformDoesNotOverwriteSpecs)
{
    params.mSize = 2048; // One full round avoids the small-shape tile adjustment.
    BaseBlockCalculator calculator(params, info);
    SocSpecifyParams specs;
    specs.freq = 7.0;
    EXPECT_FALSE(calculator.GetSocSpecAdjustBalanceInfo(specs));
    EXPECT_DOUBLE_EQ(specs.freq, 7.0);
    ASSERT_TRUE(calculator.Compute(BaseBlockMode::LOAD_BALANCE));
    EXPECT_EQ(calculator.GetOutput().baseM, 256);
    EXPECT_EQ(calculator.GetOutput().baseN, 256);
    EXPECT_EQ(calculator.GetOutput().baseK, 128);
}

TEST_F(QuantBatchMatmulV3LoadBalance, ReadsBandwidthAndComputePowerInExpectedUnits)
{
    SetSpecs("24", "40", "120", "2000");
    FillSocSpecifyParamsFromPlatform(&platform, info.socSpec);
    BaseBlockCalculator calculator(params, info, 1);
    SocSpecifyParams specs;
    ASSERT_TRUE(calculator.GetSocSpecAdjustBalanceInfo(specs));
    EXPECT_DOUBLE_EQ(specs.freq, 2.0);
    EXPECT_DOUBLE_EQ(specs.hbmBw, 1.875);
    EXPECT_DOUBLE_EQ(specs.l2Bw, 5.625);
    EXPECT_DOUBLE_EQ(specs.singleCoreComputePower, 16.0);
}

TEST_F(QuantBatchMatmulV3LoadBalance, InvalidPlatformValuesUsePositiveDefaults)
{
    // Include missing, zero, negative, trailing garbage, invalid and overflowing values.
    for (const std::string value : {"", "0", "-1", "12MHz", "bad", "999999999999999999999999"}) {
        SCOPED_TRACE(value);
        SetSpecs(value, value, value, value);
        FillSocSpecifyParamsFromPlatform(&platform, info.socSpec);
        BaseBlockCalculator calculator(params, info, 1);
        SocSpecifyParams specs;
        ASSERT_TRUE(calculator.GetSocSpecAdjustBalanceInfo(specs));
        EXPECT_DOUBLE_EQ(specs.freq, 1.65);
        EXPECT_DOUBLE_EQ(specs.hbmBw, 1.65 * 32 * 31 / 1024);
        EXPECT_DOUBLE_EQ(specs.l2Bw, 1.65 * 32 * 100 / 1024);
        EXPECT_DOUBLE_EQ(specs.singleCoreComputePower, 13.2);
        EXPECT_TRUE(std::isfinite(specs.l2Bw / specs.singleCoreComputePower));
    }
}

TEST_F(QuantBatchMatmulV3LoadBalance, Only9202FourBitGroupsDoubleMmadN)
{
    const ge::DataType inputDtypes[] = {ge::DT_INT8, ge::DT_FLOAT4_E2M1, Ops::NN::DT_HIFLOAT4};
    const ge::DataType scaleDtypes[] = {ge::DT_FLOAT, ge::DT_FLOAT8_E8M0, Ops::NN::DT_HIFLOAT4_SCALE};
    for (const auto arch : {NpuArch::DAV_9201, NpuArch::DAV_9202}) {
        const double fourBitComputePower = arch == NpuArch::DAV_9202 ? 52.8 : 26.4;
        for (int mode = 0; mode < 3; ++mode) {
            SCOPED_TRACE(mode);
            SCOPED_TRACE(static_cast<int>(arch));
            info.npuArch = arch;
            params.isMxPerGroup = mode == 1;
            params.isHif4PerGroup = mode == 2;
            params.aDtype = params.bDtype = inputDtypes[mode];
            params.perTokenScaleDtype = params.scaleDtype = scaleDtypes[mode];
            FillSocSpecifyParamsFromPlatform(&platform, info.socSpec);
            BaseBlockCalculator calculator(params, info, 1);
            SocSpecifyParams specs;
            ASSERT_TRUE(calculator.GetSocSpecAdjustBalanceInfo(specs));
            const bool doubled = arch == NpuArch::DAV_9202 && mode != 0;
            EXPECT_EQ(specs.mmadFracN, doubled ? 32 : 16);
            EXPECT_EQ(specs.mmadFracK, 32UL); // Shared with the cost evaluator in bytes.
            EXPECT_DOUBLE_EQ(specs.singleCoreComputePower, mode == 0 ? 13.2 : fourBitComputePower);
        }
    }
}

TEST_F(QuantBatchMatmulV3LoadBalance, PlainTileRespectsSplitL0Buffers)
{
    info.l0cSize = 512 * 1024;
    params.kSize = 128;
    for (bool tall : {false, true}) {
        params.mSize = tall ? 1024 : 768;
        params.nSize = tall ? 768 : 1024;
        BaseBlockCalculator calculator(params, info);
        params.transA = false;
        auto split = calculator.ComputeBaseBlockPlain();
        EXPECT_EQ(split.baseM, 256);
        EXPECT_EQ(split.baseN, 256);
        params.transA = true;
        params.transB = false;
        auto outerK = calculator.ComputeBaseBlockPlain();
        EXPECT_EQ(outerK.baseM, tall ? 512 : 256);
        EXPECT_EQ(outerK.baseN, tall ? 256 : 512);
    }
}

TEST_F(QuantBatchMatmulV3LoadBalance, PertokenWithoutSmallShapeExpansion)
{
    params.mSize = params.nSize = 256;
    params.isPertoken = true;
    BaseBlockCalculator calculator(params, info);
    ASSERT_TRUE(calculator.Compute(BaseBlockMode::LOAD_BALANCE));
    EXPECT_EQ(calculator.GetOutput().baseM, 256);
    EXPECT_EQ(calculator.GetOutput().baseN, 256);
}

TEST_F(QuantBatchMatmulV3LoadBalance, ManyRoundsKeepPlainTile)
{
    params.mSize = params.nSize = 8192;
    FillSocSpecifyParamsFromPlatform(&platform, info.socSpec);
    BaseBlockCalculator calculator(params, info, 1);
    const auto plain = calculator.ComputeBaseBlockPlain();
    ASSERT_TRUE(calculator.Compute(BaseBlockMode::LOAD_BALANCE));
    EXPECT_EQ(calculator.GetOutput().baseM, plain.baseM);
    EXPECT_EQ(calculator.GetOutput().baseN, plain.baseN);
    EXPECT_EQ(calculator.GetOutput().baseK, plain.baseK);
}

TEST_F(QuantBatchMatmulV3LoadBalance, RejectsUnsupportedArchitectureAndEmptySearchBounds)
{
    FillSocSpecifyParamsFromPlatform(&platform, info.socSpec);
    BaseBlockCalculator calculator(params, info, 1);
    info.npuArch = NpuArch::DAV_3510;
    EXPECT_FALSE(calculator.Compute(BaseBlockMode::LOAD_BALANCE));
    info.npuArch = NpuArch::DAV_9201;
    info.l0aSize = 1024;
    EXPECT_FALSE(calculator.Compute(BaseBlockMode::LOAD_BALANCE));
    info.l0aSize = 64 * 1024;
    info.l0bSize = 1024;
    EXPECT_FALSE(calculator.Compute(BaseBlockMode::LOAD_BALANCE));
}

TEST_F(QuantBatchMatmulV3LoadBalance, SearchPreservesAlignmentAndL0CForBothArchitectures)
{
    for (const auto arch : {NpuArch::DAV_9201, NpuArch::DAV_9202}) {
        for (bool transA : {false, true}) {
            for (bool transB : {false, true}) {
                SCOPED_TRACE(static_cast<int>(arch));
                SCOPED_TRACE(transA);
                SCOPED_TRACE(transB);
                info.npuArch = arch;
                params.transA = transA;
                params.transB = transB;
                FillSocSpecifyParamsFromPlatform(&platform, info.socSpec);
                BaseBlockCalculator calculator(params, info, 1);
                ASSERT_TRUE(calculator.Compute(BaseBlockMode::LOAD_BALANCE));
                const auto& tile = calculator.GetOutput();
                EXPECT_GT(tile.baseM, 0);
                EXPECT_GT(tile.baseN, 0);
                EXPECT_GT(tile.baseK, 0);
                EXPECT_EQ(tile.baseM % calculator.GetBaseMAlignSize(), 0);
                EXPECT_EQ(tile.baseN % calculator.GetBaseNAlignSize(32), 0);
                EXPECT_EQ(tile.baseK % calculator.GetBaseKAlignSize(), 0);
                EXPECT_LE(tile.baseM * tile.baseN * 4, info.l0cSize);
            }
        }
    }
}

TEST_F(QuantBatchMatmulV3LoadBalance, AFullLoadRequiresReusableBatchEvenMxKAndWindow)
{
    params.mSize = 256;
    params.nSize = 4096;
    params.kSize = 512;
    BaseBlockCalculator calculator(params, info);
    EXPECT_TRUE(calculator.IsBalanceAFullLoad(128, 256));
    params.batchA = 2;
    EXPECT_FALSE(calculator.IsBalanceAFullLoad(128, 256));
    params.batchA = 1;
    params.scaleDtype = ge::DT_FLOAT8_E8M0;
    params.kSize = 32;
    EXPECT_TRUE(calculator.IsMxKOdd());
    EXPECT_FALSE(calculator.IsBalanceAFullLoad(128, 256));
    params.kSize = 64;
    EXPECT_FALSE(calculator.IsMxKOdd());
    params.scaleDtype = ge::DT_FLOAT;
    params.kSize = 8192;
    EXPECT_FALSE(calculator.IsBalanceAFullLoad(128, 256));
    params.kSize = 512;
    params.mSize = 768; // six M blocks cannot divide a 32-core ASW window.
    EXPECT_FALSE(calculator.IsBalanceAFullLoad(128, 256));
    params.mSize = 4096;
    params.nSize = 256;
    EXPECT_FALSE(calculator.IsBalanceAFullLoad(128, 256));
}

TEST_F(QuantBatchMatmulV3LoadBalance, MaxBlockCombinesShapeL0L1AndSplitLimits)
{
    BaseBlockCalculator calculator(params, info);
    EXPECT_EQ(calculator.CalMaxBasicBlockLimited(33, 16, info.l0aSize, false), 48);
    EXPECT_EQ(calculator.CalMaxBasicBlockLimited(1024, 16, info.l0aSize, false), 256);
    info.l1Size = 128 * 1024;
    EXPECT_EQ(calculator.CalMaxBasicBlockLimited(1024, 16, info.l0aSize, false), 128);
    params.transA = true;
    params.transB = false;
    EXPECT_EQ(calculator.CalMaxBasicBlockLimited(1024, 16, info.l0aSize, false), 256);
    info.l0cSize = 512 * 1024;
    EXPECT_EQ(calculator.CalMaxBasicBlockLimited(1024, 16, info.l0aSize, true), 512);
}

TEST_F(QuantBatchMatmulV3LoadBalance, BaseKUsesAlignedShapeOrLargestLegalCandidate)
{
    BaseBlockCalculator calculator(params, info);
    BaseBlockRes tile;
    tile.baseM = tile.baseN = 256;
    params.kSize = 33;
    calculator.GetBaseK(tile);
    EXPECT_EQ(tile.baseK, 64);
    params.kSize = 4096;
    calculator.GetBaseK(tile);
    EXPECT_EQ(tile.baseK, 128);
    tile.baseM = 512;
    calculator.GetBaseK(tile);
    EXPECT_EQ(tile.baseK, 64);
    tile.baseM = 1024;
    calculator.GetBaseK(tile);
    EXPECT_EQ(tile.baseK, 32);
    tile.baseM = 128;
    tile.baseN = 128;
    calculator.GetBaseK(tile);
    EXPECT_EQ(tile.baseK, 256);
    info.l0cSize = 512 * 1024;
    tile.baseM = 512;
    calculator.GetBaseK(tile);
    EXPECT_EQ(tile.baseK, 128);
}

TEST_F(QuantBatchMatmulV3LoadBalance, BaseKHalvesOversizedShapeAndOuterKCapacity)
{
    params.kSize = 8192;
    info.l0aSize = 256 * 1024;
    BaseBlockCalculator calculator(params, info);
    BaseBlockRes tile;
    tile.baseM = tile.baseN = 16;
    calculator.GetBaseK(tile);
    EXPECT_EQ(tile.baseK, 4096);
    params.kSize = 16384;
    calculator.GetBaseK(tile);
    EXPECT_EQ(tile.baseK, 4096);
    params.transA = true;
    calculator.GetBaseK(tile);
    EXPECT_EQ(tile.baseK, 4096);
}

TEST_F(QuantBatchMatmulV3LoadBalance, BaseKRejects32ForMxAndFourBitInputs)
{
    BaseBlockCalculator calculator(params, info);
    for (auto dtype : {ge::DT_INT8, ge::DT_INT4, Ops::NN::DT_HIFLOAT4}) {
        SCOPED_TRACE(static_cast<int>(dtype));
        params.aDtype = dtype;
        params.scaleDtype = ge::DT_FLOAT8_E8M0;
        params.isMxPerGroup = true;
        BaseBlockRes tile;
        tile.baseM = dtype == ge::DT_INT8 ? 1024 : 2048;
        tile.baseN = 16;
        tile.baseK = 64;
        calculator.GetBaseK(tile);
        EXPECT_EQ(tile.baseK, 64); // no legal candidate: preserve the previously valid K.
    }
    params.scaleDtype = ge::DT_FLOAT;
    EXPECT_TRUE(calculator.IsBaseK64Aligned(ge::DT_INT4));
    EXPECT_TRUE(calculator.IsBaseK64Aligned(Ops::NN::DT_HIFLOAT4));
    EXPECT_FALSE(calculator.IsBaseK64Aligned(ge::DT_INT8));
    EXPECT_TRUE(calculator.IsDoubleEqual(1.0, 1.0 + 0.000001));
    EXPECT_FALSE(calculator.IsDoubleEqual(1.0, 1.1));
}

TEST_F(QuantBatchMatmulV3LoadBalance, Dav9201OuterKInnerAlignSizeFollowsShapeAlignment)
{
    // 档位由该维 shapeSize 的字节对齐性决定：128B 对齐 → 128B 档，
    // 其余（含仅 64B 对齐）→ 32B 档；返回档位元素数（4bit 类型 ×2）
    params.transA = true;
    params.transB = false;
    params.aDtype = params.bDtype = ge::DT_FLOAT8_E4M3FN;
    params.kSize = 1024;

    // fp8：3072B（128 整除）取 128 元素；192B（仅 64 整除）与 100B → 32 元素
    BaseBlockCalculator alignCalc(params, info, 1);
    EXPECT_EQ(alignCalc.GetLoadBalanceOuterKInnerAlignSize(3072, ge::DT_FLOAT8_E4M3FN), 128UL);
    EXPECT_EQ(alignCalc.GetLoadBalanceOuterKInnerAlignSize(192, ge::DT_FLOAT8_E4M3FN), 32UL);
    EXPECT_EQ(alignCalc.GetLoadBalanceOuterKInnerAlignSize(100, ge::DT_FLOAT8_E4M3FN), 32UL);

    // hif4（0.5B/元素）：512 元素 = 256B（128B 整除）取 256 元素；
    // 128 元素 = 64B（仅 64B 整除）与 100 元素 = 50B → 64 元素（32B 档）
    EXPECT_EQ(alignCalc.GetLoadBalanceOuterKInnerAlignSize(512, Ops::NN::DT_HIFLOAT4), 256UL);
    EXPECT_EQ(alignCalc.GetLoadBalanceOuterKInnerAlignSize(128, Ops::NN::DT_HIFLOAT4), 64UL);
    EXPECT_EQ(alignCalc.GetLoadBalanceOuterKInnerAlignSize(100, Ops::NN::DT_HIFLOAT4), 64UL);
}

TEST_F(QuantBatchMatmulV3LoadBalance, Dav9201OuterKKeepsNonZeroBaseForTinyShape)
{
    // K 外轴 mxfp8 且 M=4：maxBaseM 受 CUBE_BLOCK=16 封顶低于对齐档位，
    // 对齐粒度须降级到候选本身，避免 FloorAlign 归零（修复前直接报 maxBase 为零）
    params.transA = true;
    params.transB = false;
    params.aDtype = params.bDtype = ge::DT_FLOAT8_E4M3FN;
    params.scaleDtype = params.perTokenScaleDtype = ge::DT_FLOAT8_E8M0;
    params.isMxPerGroup = true;
    params.mSize = 4;
    params.nSize = 3072;
    params.kSize = 1024;
    BaseBlockCalculator calculator(params, info, 1);
    EXPECT_TRUE(calculator.Compute(BaseBlockMode::LOAD_BALANCE));
    const BaseBlockRes& res = calculator.GetOutput();
    EXPECT_GT(res.baseM, 0UL);
    EXPECT_GT(res.baseN, 0UL);
    EXPECT_GT(res.baseK, 0UL);
}

TEST_F(QuantBatchMatmulV3LoadBalance, Dav9201OuterKPerOperandAlign)
{
    // K 外轴按操作数独立判定：非 transB 的 B（baseN 为 MTE2 搬运内轴）与 transA 的 A
    // （baseM 为搬运内轴）各自优先 128B 对齐，单侧外轴组合（transA/transB 同真假）同样生效
    params.aDtype = params.bDtype = Ops::NN::DT_HIFLOAT4;
    params.scaleDtype = params.perTokenScaleDtype = Ops::NN::DT_HIFLOAT4_SCALE;
    params.isHif4PerGroup = true;
    FillSocSpecifyParamsFromPlatform(&platform, info.socSpec);

    // B 单侧外轴（transA=false, transB=false）：N=1024 整除 128B 档（hif4 256 元素），baseN 取 256
    params.transA = false;
    params.transB = false;
    params.mSize = 2048;
    params.nSize = 1024;
    params.kSize = 512;
    BaseBlockCalculator bOuterCalc(params, info, 1);
    ASSERT_TRUE(bOuterCalc.Compute(BaseBlockMode::LOAD_BALANCE));
    EXPECT_EQ(bOuterCalc.GetOutput().baseN, 256UL);
    EXPECT_EQ(bOuterCalc.GetOutput().baseN * 2UL % 128UL, 0UL);

    // A 单侧外轴（transA=true, transB=true）：M=1024 整除 128B 档，baseM 取 256
    params.transA = true;
    params.transB = true;
    params.mSize = 1024;
    params.nSize = 512;
    BaseBlockCalculator aOuterCalc(params, info, 1);
    ASSERT_TRUE(aOuterCalc.Compute(BaseBlockMode::LOAD_BALANCE));
    EXPECT_EQ(aOuterCalc.GetOutput().baseM, 256UL);
    EXPECT_EQ(aOuterCalc.GetOutput().baseM * 2UL % 128UL, 0UL);
}

class QuantBatchMatmulV3L1Tiling : public QuantBatchMatmulV3LoadBalance {};

TEST_F(QuantBatchMatmulV3L1Tiling, RejectsZeroBaseAndInsufficientBiasOrScaleReservation)
{
    for (const auto& block : {std::array<uint64_t, 3>{0, 128, 64}, {128, 0, 64}, {128, 128, 0}}) {
        L1TilingDataCalculator calculator(params, info, block[0], block[1], block[2]);
        EXPECT_FALSE(calculator.Compute(L1TilingMode::DEFAULT));
        EXPECT_EQ(calculator.GetOutput().stepKa_, 0);
        EXPECT_EQ(calculator.GetOutput().stepKb_, 0);
    }
    params.hasBias = true;
    params.biasDtype = ge::DT_INT32;
    params.isPerChannel = true;
    for (uint64_t l1Size : {1023UL, 2047UL}) {
        info.l1Size = l1Size;
        L1TilingDataCalculator calculator(params, info, 128, 128, 64);
        EXPECT_FALSE(calculator.Compute(L1TilingMode::DEFAULT));
    }
}

TEST_F(QuantBatchMatmulV3L1Tiling, MxDefaultRejectsSpaceBelowOneDoubleBufferedBlock)
{
    params.aDtype = params.bDtype = ge::DT_FLOAT8_E4M3FN;
    params.scaleDtype = params.perTokenScaleDtype = ge::DT_FLOAT8_E8M0;
    params.isMxPerGroup = true;
    info.l1Size = 16 * 1024;
    L1TilingDataCalculator calculator(params, info, 128, 128, 64);
    EXPECT_FALSE(calculator.Compute(L1TilingMode::DEFAULT));
}

TEST_F(QuantBatchMatmulV3L1Tiling, BwSaturatingSizeStepKMeetsMinLoadOn9201PergroupQuant)
{
    // 门控：仅 9201 的 mxfp4/mxfp8/hif4 per-group 量化启用打满带宽数据量模式（A8W4 不启用）
    params.aDtype = params.bDtype = ge::DT_FLOAT8_E4M3FN;
    params.scaleDtype = params.perTokenScaleDtype = ge::DT_FLOAT8_E8M0;
    params.isMxPerGroup = true;
    EXPECT_TRUE(UseBwSaturatingSizeL1Tiling(params, info));
    info.npuArch = NpuArch::DAV_9202;
    EXPECT_TRUE(UseBwSaturatingSizeL1Tiling(params, info));
    info.npuArch = NpuArch::DAV_9201;
    params.isMxPerGroup = false;
    params.isHif4PerGroup = true;
    EXPECT_TRUE(UseBwSaturatingSizeL1Tiling(params, info));
    params.isHif4PerGroup = false;
    params.isMxA8W4 = true;
    EXPECT_FALSE(UseBwSaturatingSizeL1Tiling(params, info));
    params.isMxA8W4 = false;
    params.isMxPerGroup = true;

    // mxfp8：单步搬运量（不含 scale）= 128*128 = 16384B，stepK = ceil(32KB/16384B) = 2，
    // kL1=256 时 scaleKL1 上限 CeilAlign(4096,256)=4096 → scaleFactor=16
    L1TilingDataCalculator fp8Calc(params, info, 128, 128, 128);
    ASSERT_TRUE(fp8Calc.Compute(L1TilingMode::BW_SATURATING_SIZE));
    const auto& fp8Res = fp8Calc.GetOutput();
    EXPECT_EQ(fp8Res.stepKa_, 2UL);
    EXPECT_EQ(fp8Res.stepKb_, 2UL);
    EXPECT_EQ(fp8Res.depthKa_, 4UL);
    EXPECT_EQ(fp8Res.depthKb_, 4UL);
    EXPECT_EQ(fp8Res.scaleFactorA_, 16UL);
    EXPECT_EQ(fp8Res.scaleFactorB_, 16UL);

    // mxfp4：单步搬运量（不含 scale）= ceil(128*128/2) = 8192B，stepK = ceil(32KB/8192B) = 4
    params.aDtype = params.bDtype = ge::DT_FLOAT4_E2M1;
    L1TilingDataCalculator fp4Calc(params, info, 128, 128, 128);
    ASSERT_TRUE(fp4Calc.Compute(L1TilingMode::BW_SATURATING_SIZE));
    const auto& fp4Res = fp4Calc.GetOutput();
    EXPECT_EQ(fp4Res.stepKa_, 4UL);
    EXPECT_EQ(fp4Res.stepKb_, 4UL);
    EXPECT_EQ(fp4Res.depthKa_, 8UL);
    EXPECT_EQ(fp4Res.depthKb_, 8UL);
    EXPECT_GT(fp4Res.scaleFactorA_, 0UL);

    // 非对称基块（baseM=248/baseN=256）：A 数据 15872B、B 数据 16384B（均不含 scaleA/scaleB），
    // 按较大一侧求 stepK = ceil(32KB/16384B) = 2，较大侧单次数据量满足 32KB 最小搬运量
    L1TilingDataCalculator asymCalc(params, info, 248, 256, 128);
    ASSERT_TRUE(asymCalc.Compute(L1TilingMode::BW_SATURATING_SIZE));
    const auto& asymRes = asymCalc.GetOutput();
    EXPECT_EQ(asymRes.stepKa_, 2UL);
    EXPECT_EQ(asymRes.stepKb_, 2UL);
    EXPECT_EQ(asymRes.depthKa_, 4UL);
    EXPECT_EQ(asymRes.depthKb_, 4UL);
    EXPECT_GE(asymRes.stepKb_ * 16384UL, 32768UL);

    // kSize 覆盖钳制保持：stepK*baseK 不得超过 kSize
    params.kSize = 384;
    L1TilingDataCalculator clampCalc(params, info, 128, 128, 128);
    ASSERT_TRUE(clampCalc.Compute(L1TilingMode::BW_SATURATING_SIZE));
    const auto& clampRes = clampCalc.GetOutput();
    EXPECT_LE(clampRes.stepKa_ * 128UL, 384UL);
    EXPECT_LE(clampRes.stepKb_ * 128UL, 384UL);

    // 紧 L1：带宽步长按共享容量直接整除钳制，优雅退化为 stepK=1（不追求占满 L1，也不做
    // 最大占用搜索）；同规格下 DEFAULT 因容量搜索失败而拒绝
    params.kSize = 4096;
    info.l1Size = 60 * 1024;
    L1TilingDataCalculator tightBw(params, info, 128, 128, 128);
    ASSERT_TRUE(tightBw.Compute(L1TilingMode::BW_SATURATING_SIZE));
    EXPECT_EQ(tightBw.GetOutput().stepKa_, 1UL);
    EXPECT_EQ(tightBw.GetOutput().stepKb_, 1UL);
    L1TilingDataCalculator tightDefault(params, info, 128, 128, 128);
    EXPECT_FALSE(tightDefault.Compute(L1TilingMode::DEFAULT));
}

TEST_F(QuantBatchMatmulV3L1Tiling, StreamKRelaxesTailAlignmentButNeverExceedsL1)
{
    params.kSize = 96;
    for (bool transA : {false, true}) {
        SCOPED_TRACE(transA);
        params.transA = transA;
        params.transB = false;
        info.l1Size = 32 * 1024;
        L1TilingDataCalculator calculator(params, info, 128, 128, 64, 96);
        ASSERT_TRUE(calculator.Compute(L1TilingMode::STREAMK));
        const auto& result = calculator.GetOutput();
        EXPECT_EQ(result.stepKa_, 1);
        EXPECT_EQ(result.stepKb_, 1);
        EXPECT_EQ(result.depthKa_, 2);
        EXPECT_EQ(result.depthKb_, 2);
        EXPECT_LE((result.depthKa_ + result.depthKb_) * 128 * 64, info.l1Size);
        --info.l1Size;
        L1TilingDataCalculator insufficient(params, info, 128, 128, 64, 96);
        EXPECT_FALSE(insufficient.Compute(L1TilingMode::STREAMK));
    }
}

TEST_F(QuantBatchMatmulV3L1Tiling, StreamKScaleInitializationRejectsZeroDivisors)
{
    L1TilingDataCalculator calculator(params, info, 128, 128, 64);
    auto& data = calculator.l1TilingData_;
    data.stepKa_ = data.stepKb_ = 1;
    EXPECT_FALSE(calculator.InitStreamKScaleFactors(0, 256, 4096));
    EXPECT_FALSE(calculator.InitStreamKScaleFactors(256, 0, 4096));
    EXPECT_FALSE(calculator.InitStreamKScaleFactors(256, 256, 0));
    data.stepKa_ = 0;
    EXPECT_FALSE(calculator.InitStreamKScaleFactors(256, 256, 4096));
    data.stepKa_ = 1;
    data.stepKb_ = 0;
    EXPECT_FALSE(calculator.InitStreamKScaleFactors(256, 256, 4096));
}

TEST_F(QuantBatchMatmulV3L1Tiling, ScaleSpaceChecksEachSubtractionBeforeSubtracting)
{
    L1TilingDataCalculator calculator(params, info, 128, 128, 64);
    calculator.leftL1Size_ = 1024;
    calculator.l1TilingData_.depthKa_ = calculator.l1TilingData_.depthKb_ = 2;
    uint64_t left = 0;
    EXPECT_FALSE(calculator.GetStreamKScaleLeftL1Size(600, 100, left));
    EXPECT_FALSE(calculator.GetStreamKScaleLeftL1Size(400, 200, left));
    ASSERT_TRUE(calculator.GetStreamKScaleLeftL1Size(100, 200, left));
    EXPECT_EQ(left, 424);
}

TEST_F(QuantBatchMatmulV3L1Tiling, ScaleLimitRejectsZeroAndOverflowWithoutChangingFactors)
{
    L1TilingDataCalculator calculator(params, info, 128, 128, 64);
    auto& data = calculator.l1TilingData_;
    data.scaleFactorA_ = 3;
    data.scaleFactorB_ = 7;
    const auto max = std::numeric_limits<uint64_t>::max();
    for (const auto& divisor : {std::array<uint64_t, 2>{0, 64}, {64, 0}, {max, 1}, {max, 2}}) {
        EXPECT_FALSE(calculator.ApplyStreamKScaleFactorL1Limit(1024, divisor[0], divisor[1]));
        EXPECT_EQ(data.scaleFactorA_, 3);
        EXPECT_EQ(data.scaleFactorB_, 7);
    }
}

TEST_F(QuantBatchMatmulV3L1Tiling, ScaleLimitReusesUnusedSpaceWithoutGrowingRequestedFactors)
{
    L1TilingDataCalculator calculator(params, info, 128, 128, 64);
    // A scale factor costs 32 bytes, B costs 64 bytes; total capacity is 640 bytes.
    for (const auto& factors : {std::array<uint64_t, 4>{2, 12, 2, 9}, {20, 2, 16, 2}, {20, 20, 8, 6}, {2, 3, 2, 3}}) {
        auto& data = calculator.l1TilingData_;
        data.scaleFactorA_ = factors[0];
        data.scaleFactorB_ = factors[1];
        ASSERT_TRUE(calculator.ApplyStreamKScaleFactorL1Limit(640, 32, 64));
        EXPECT_EQ(data.scaleFactorA_, factors[2]);
        EXPECT_EQ(data.scaleFactorB_, factors[3]);
        EXPECT_LE(data.scaleFactorA_, factors[0]);
        EXPECT_LE(data.scaleFactorB_, factors[1]);
        EXPECT_LE(data.scaleFactorA_ * 32 + data.scaleFactorB_ * 64, 640);
    }
}

TEST_F(QuantBatchMatmulV3L1Tiling, FullLoadDepthUsesRemainingSpaceAndRoundsGroupedK)
{
    L1TilingDataCalculator calculator(params, info, 128, 128, 64);
    EXPECT_EQ(calculator.GetDepthB1AfullLoad(32 * 1024), 4);
    EXPECT_EQ(calculator.GetDepthA1BfullLoad(32 * 1024), 4);
    params.kSize = 65;
    params.isMxPerGroup = true;
    params.aDtype = params.bDtype = ge::DT_FLOAT4_E2M1;
    // Full-load buffers must hold two complete 64-element groups of four-bit data.
    EXPECT_EQ(calculator.GetSingleCoreAFullLoadSize(), 128 * 128 / 2);
    EXPECT_EQ(calculator.GetSingleCoreBFullLoadSize(), 128 * 128 / 2);
}

TEST_F(QuantBatchMatmulV3L1Tiling, StepAdjustmentHonorsOtherOperandReservation)
{
    params.kSize = 128;
    for (bool adjustA : {false, true}) {
        for (bool fullLoad : {false, true}) {
            SCOPED_TRACE(adjustA);
            SCOPED_TRACE(fullLoad);
            L1TilingDataCalculator calculator(params, info, 64, 128, 64);
            calculator.isAFullLoad_ = !adjustA && fullLoad;
            calculator.isBFullLoad_ = adjustA && fullLoad;
            uint64_t stepA = 2;
            uint64_t stepB = 2;
            calculator.AdjustStepK(0, stepA, stepB, adjustA);
            EXPECT_EQ(stepA, 2);
            EXPECT_EQ(stepB, 2);
            calculator.AdjustStepK(64 * 1024, stepA, stepB, adjustA);
            EXPECT_TRUE(calculator.CheckL1Size(64 * 1024, stepA, stepB));
            EXPECT_FALSE(calculator.CheckL1Size(64 * 1024, stepA + (adjustA ? 1 : 0), stepB + (adjustA ? 0 : 1)));
        }
    }
}

TEST_F(QuantBatchMatmulV3L1Tiling, CarryPassKeepsExistingStepWhenCapacityWouldShrinkIt)
{
    L1TilingDataCalculator calculator(params, info, 64, 64, 64);
    calculator.l1TilingData_.stepKa_ = 4;
    calculator.l1TilingData_.stepKb_ = 1;
    calculator.CarryDataSizePass(24 * 1024, 16);
    EXPECT_EQ(calculator.GetOutput().stepKa_, 4);
    EXPECT_EQ(calculator.GetOutput().stepKb_, 1);
}

TEST_F(QuantBatchMatmulV3L1Tiling, BalancePassImprovesDivisibleStepsWithinCapacity)
{
    for (bool largerA : {false, true}) {
        L1TilingDataCalculator calculator(params, info, 64, 64, 64);
        calculator.l1TilingData_.stepKa_ = largerA ? 8 : 2;
        calculator.l1TilingData_.stepKb_ = largerA ? 2 : 8;
        calculator.BalanceStepKPass(12 * 8192);
        EXPECT_EQ(calculator.GetOutput().stepKa_, largerA ? 8 : 4);
        EXPECT_EQ(calculator.GetOutput().stepKb_, largerA ? 4 : 8);
        EXPECT_TRUE(calculator.CheckL1Size(12 * 8192, calculator.GetOutput().stepKa_, calculator.GetOutput().stepKb_));
    }
}

TEST_F(QuantBatchMatmulV3L1Tiling, CacheLinePassRejectsZeroAndPreservesFullLoadedOperand)
{
    L1TilingDataCalculator calculator(params, info, 64, 64, 64);
    uint64_t stepA = 1;
    uint64_t stepB = 2;
    for (const auto& cacheLine : {std::array<uint64_t, 2>{0, 128}, {64, 0}}) {
        calculator.L1FullLoadCacheLinePass(stepA, stepB, cacheLine[0], cacheLine[1]);
        calculator.NONL1FullLoadCacheLinePass(stepA, stepB, cacheLine[0], cacheLine[1]);
        EXPECT_EQ(stepA, 1);
        EXPECT_EQ(stepB, 2);
    }
    params.transA = false;
    calculator.isBFullLoad_ = true;
    calculator.L1FullLoadCacheLinePass(stepA, stepB, 64, 128);
    EXPECT_EQ(stepA, 8);
    EXPECT_EQ(stepB, 2);
    calculator.isBFullLoad_ = false;
    params.transB = true;
    stepA = 1;
    stepB = 2;
    calculator.NONL1FullLoadCacheLinePass(stepA, stepB, 64, 128);
    EXPECT_EQ(stepA, 4);
    EXPECT_EQ(stepB, 8);
}

class QuantBatchMatmulV3CostEvaluator : public QuantBatchMatmulV3LoadBalance {};

TEST_F(QuantBatchMatmulV3CostEvaluator, BandwidthScalesWithCores)
{
    FillSocSpecifyParamsFromPlatform(&platform, info.socSpec);
    BaseBlockCalculator calculator(params, info, 1);
    SocSpecifyParams specs;
    ASSERT_TRUE(calculator.GetSocSpecAdjustBalanceInfo(specs));
    TilingCostEvaluator evaluator(specs);
    CaseInfo tile{256, 256, 4096, 128, 128, 128, 32, 512, 2};
    EXPECT_DOUBLE_EQ(evaluator.GetRealL2Bw(tile, info), specs.l2Bw);
    EXPECT_DOUBLE_EQ(evaluator.GetRealHbmBw(tile, info), specs.hbmBw);
    tile.usedCoreNum = 16;
    EXPECT_DOUBLE_EQ(evaluator.GetRealL2Bw(tile, info), specs.l2Bw / 2);
    EXPECT_DOUBLE_EQ(evaluator.GetRealHbmBw(tile, info), specs.hbmBw / 2);
    // 未对齐 burst 的拆包开销由 EstimateMte2TimeWithBurstMisalign 按实际搬运流量建模，带宽不再折损
    tile.baseM = 96;
    EXPECT_DOUBLE_EQ(evaluator.GetRealL2Bw(tile, info), specs.l2Bw / 2);
    EXPECT_DOUBLE_EQ(evaluator.GetRealHbmBw(tile, info), specs.hbmBw / 2);
}

TEST_F(QuantBatchMatmulV3CostEvaluator, Mte2TimeAmplifiesWithUnalignedBurstOrStride)
{
    // burst/行距全 128B 对齐：实际搬运量等于名义量
    EXPECT_DOUBLE_EQ(TilingCostEvaluator::CalcMte2BurstMovedBytesRatio(128, 384, 4), 1.0);
    EXPECT_DOUBLE_EQ(TilingCostEvaluator::CalcMte2BurstMovedBytesRatio(256, 4096, 8), 1.0);
    // burst_len 未对齐：每笔尾部按 128B 粒度补齐（96B -> 128B）
    EXPECT_DOUBLE_EQ(TilingCostEvaluator::CalcMte2BurstMovedBytesRatio(96, 384, 4), 128.0 / 96.0);
    // src_stride 未对齐：burst 起始相位逐笔漂移，跨行 burst 按覆盖行数整行搬运；
    // step=200B 时 d=72、g=8、周期 16，一个周期内仅相位 0 搬 128B、其余各搬 256B，
    // 32 笔为 2 个整周期：实际 2*(128+15*256)=7936B，名义 4096B
    EXPECT_DOUBLE_EQ(TilingCostEvaluator::CalcMte2BurstMovedBytesRatio(128, 200, 32), 7936.0 / 4096.0);
    // 尾笔不足一个周期时按真实相位序列累加：前 3 笔相位 0/72/16，实际 128+256+256=640B
    EXPECT_DOUBLE_EQ(TilingCostEvaluator::CalcMte2BurstMovedBytesRatio(128, 200, 3), 640.0 / 384.0);

    // 集成验证：K 外轴下 A 沿 M 突发，mSize=384 时 baseM=128/96 的 tile 覆盖相同（lhsM 均为 384），
    // baseM=96 的 96B burst 补齐至 128B，mte2 总耗时高于对齐基线
    FillSocSpecifyParamsFromPlatform(&platform, info.socSpec);
    BaseBlockCalculator calculator(params, info, 1);
    SocSpecifyParams specs;
    ASSERT_TRUE(calculator.GetSocSpecAdjustBalanceInfo(specs));
    TilingCostEvaluator evaluator(specs);
    params.transA = true;
    params.transB = false;
    params.mSize = 384;
    params.nSize = 256;
    params.kSize = 4096;
    AicTimeCost aligned{};
    evaluator.EvaluateAicTime(CaseInfo{384, 256, 4096, 128, 128, 128, 32, 512, 2}, params, info, aligned);
    AicTimeCost misaligned{};
    evaluator.EvaluateAicTime(CaseInfo{384, 256, 4096, 96, 128, 128, 32, 512, 2}, params, info, misaligned);
    EXPECT_GT(misaligned.mte2TotalTime, aligned.mte2TotalTime);
    EXPECT_TRUE(std::isfinite(misaligned.totalTime));
}

TEST_F(QuantBatchMatmulV3CostEvaluator, Mte2TimeUsesContiguousBlockSplitForFullRowCoverage)
{
    // dn2nz/nd2nz 连续整块拆分：整个矩阵按一个连续数据块拆分，仅尾部一次补齐
    EXPECT_DOUBLE_EQ(TilingCostEvaluator::CalcMte2ContiguousBlockRatio(0), 1.0);
    EXPECT_DOUBLE_EQ(TilingCostEvaluator::CalcMte2ContiguousBlockRatio(128), 1.0);
    EXPECT_DOUBLE_EQ(TilingCostEvaluator::CalcMte2ContiguousBlockRatio(256), 1.0);
    EXPECT_DOUBLE_EQ(TilingCostEvaluator::CalcMte2ContiguousBlockRatio(100), 128.0 / 100.0);

    FillSocSpecifyParamsFromPlatform(&platform, info.socSpec);
    BaseBlockCalculator calculator(params, info, 1);
    SocSpecifyParams specs;
    ASSERT_TRUE(calculator.GetSocSpecAdjustBalanceInfo(specs));
    TilingCostEvaluator evaluator(specs);
    params.transA = true;
    params.transB = false;
    params.aDtype = params.bDtype = ge::DT_FLOAT8_E4M3FN;
    params.scaleDtype = ge::DT_FLOAT8_E8M0;
    params.mSize = 200;
    params.nSize = 128;
    params.kSize = 4096;
    // K 外轴行距 200B（<=256B）且 baseM>=mSize：nd2nz 把 A[K,M] 整个矩阵按一个连续块拆分（放大 1.0），
    // baseM<mSize 时走逐笔补齐+相位漂移模型（burst=128B、行距 200B，放大 1.9375），耗时显著更高
    AicTimeCost contiguous{};
    evaluator.EvaluateAicTime(CaseInfo{200, 128, 4096, 200, 128, 128, 32, 512, 2}, params, info, contiguous);
    AicTimeCost strided{};
    evaluator.EvaluateAicTime(CaseInfo{200, 128, 4096, 128, 128, 128, 32, 512, 2}, params, info, strided);
    EXPECT_GT(strided.mte2TotalTime, contiguous.mte2TotalTime);
    EXPECT_TRUE(std::isfinite(contiguous.totalTime));

    // dn2nz（per-group scale）整块拆分：整行覆盖时 scale 行距（数据行距/32）远小于 128B 上限，
    // scale 侧放大≈1，叠加 MX scale 仅按流量比例增加耗时
    params.isMxPerGroup = true;
    AicTimeCost withScale{};
    evaluator.EvaluateAicTime(CaseInfo{200, 128, 4096, 200, 128, 128, 32, 512, 2}, params, info, withScale);
    EXPECT_GT(withScale.mte2TotalTime, contiguous.mte2TotalTime);
    EXPECT_TRUE(std::isfinite(withScale.totalTime));
}

TEST_F(QuantBatchMatmulV3CostEvaluator, Mte2ScaleInstructionFollowsTransposeDirection)
{
    FillSocSpecifyParamsFromPlatform(&platform, info.socSpec);
    BaseBlockCalculator calculator(params, info, 1);
    SocSpecifyParams specs;
    ASSERT_TRUE(calculator.GetSocSpecAdjustBalanceInfo(specs));
    TilingCostEvaluator evaluator(specs);
    params.transA = false;
    params.transB = false;
    params.aDtype = params.bDtype = ge::DT_FLOAT8_E4M3FN;
    params.scaleDtype = ge::DT_FLOAT8_E8M0;
    // mCnt/nCnt 均为 1，L2 复用流量为 0，mte2 耗时增量即 scale 流量独占贡献，可精确断言
    params.mSize = 128;
    params.nSize = 128;

    // K 内轴 scaleA（dn2nz）：行距 = burst = K/32（scaleVolumeRatio 字节口径）。
    // kSize=scaleKL1=4096 时 128B、kSize=scaleKL1=6400 时 200B，burst 覆盖整行且 <=256B
    // 均整块拆分。K 外轴 scaleB（nd2nz，两个 e8m0 打包一个 half）：行距 = nSize*2=256B、
    // burst = 2*baseN=256B，整块拆分。
    params.kSize = 4096;
    CaseInfo aligned{128, 128, 4096, 128, 128, 128, 32, 512, 2, 4096};
    double baseAligned = evaluator.EstimateMte2TimeWithBurstMisalign(aligned, params, info);
    params.isMxPerGroup = true;
    double withScaleAligned = evaluator.EstimateMte2TimeWithBurstMisalign(aligned, params, info);
    const double scaleVolumeRatio = 1.0 / 32.0;
    const double hbmTimePerByte = 1.0 / (specs.hbmBw * 1e6);
    double aScaleBytes = 128.0 * 4096 * scaleVolumeRatio;
    double bScaleBytes = 128.0 * 4096 * scaleVolumeRatio;
    double expectedAligned = aScaleBytes *
                                 TilingCostEvaluator::CalcMte2ContiguousBlockRatio(static_cast<uint64_t>(aScaleBytes)) +
                             bScaleBytes *
                                 TilingCostEvaluator::CalcMte2ContiguousBlockRatio(static_cast<uint64_t>(bScaleBytes));
    EXPECT_NEAR(withScaleAligned - baseAligned, expectedAligned * hbmTimePerByte, 1e-9);

    params.kSize = 6400;
    CaseInfo misaligned{128, 128, 6400, 128, 128, 128, 32, 512, 2, 6400};
    params.isMxPerGroup = false;
    double baseMisaligned = evaluator.EstimateMte2TimeWithBurstMisalign(misaligned, params, info);
    params.isMxPerGroup = true;
    double withScaleMisaligned = evaluator.EstimateMte2TimeWithBurstMisalign(misaligned, params, info);
    // A 侧 K 内轴 scale：行距 = burst = 200B <= 256B 整块拆分；B 侧 K 外轴 scale 整块拆分
    double expectedMisaligned = aScaleBytes * 6400.0 / 4096.0 *
                                    TilingCostEvaluator::CalcMte2ContiguousBlockRatio(
                                        static_cast<uint64_t>(aScaleBytes * 6400.0 / 4096.0)) +
                                bScaleBytes * 6400.0 / 4096.0 *
                                    TilingCostEvaluator::CalcMte2ContiguousBlockRatio(
                                        static_cast<uint64_t>(bScaleBytes * 6400.0 / 4096.0));
    EXPECT_NEAR(withScaleMisaligned - baseMisaligned, expectedMisaligned * hbmTimePerByte, 1e-9);
    EXPECT_GT(withScaleMisaligned - baseMisaligned, withScaleAligned - baseAligned);
}

TEST_F(QuantBatchMatmulV3CostEvaluator, Hif4ScaleFollowsB16InstructionPath)
{
    FillSocSpecifyParamsFromPlatform(&platform, info.socSpec);
    BaseBlockCalculator calculator(params, info, 1);
    SocSpecifyParams specs;
    ASSERT_TRUE(calculator.GetSocSpecAdjustBalanceInfo(specs));
    TilingCostEvaluator evaluator(specs);
    params.transA = false;
    params.transB = false;
    params.aDtype = params.bDtype = Ops::NN::DT_HIFLOAT4;
    params.scaleDtype = Ops::NN::DT_HIFLOAT4_SCALE;
    // mCnt/nCnt 均为 1，L2 复用流量为 0，mte2 耗时增量即 scale 流量独占贡献，可精确断言。
    // hif4 scale 单元素 4B，仍按 B16 粒度 nd2nz/dn2nz 指令搬运（两个 scale 打包一个 half）：
    // K 内轴 scaleA（dn2nz）：行距 = burst = K*scaleVolumeRatio = K/16（scale 字节口径）；
    // K 外轴 scaleB（nd2nz）：行距 = nSize*2 = 256B、burst = 2*baseN = 256B，整块拆分
    params.mSize = 128;
    params.nSize = 128;
    const double scaleVolumeRatio = 1.0 / 16.0;
    const double hbmTimePerByte = 1.0 / (specs.hbmBw * 1e6);
    auto scaleDelta = [this, &evaluator](const CaseInfo& tile) {
        params.isHif4PerGroup = false;
        double withoutScale = evaluator.EstimateMte2TimeWithBurstMisalign(tile, params, info);
        params.isHif4PerGroup = true;
        return evaluator.EstimateMte2TimeWithBurstMisalign(tile, params, info) - withoutScale;
    };

    // kSize=scaleKL1=6400：K 内轴 dn2nz 行距 = burst = K/16 = 400B>256B，逐笔评估
    // （burst=步进=400B、笔数=baseM=128）
    params.kSize = 6400;
    CaseInfo wide{128, 128, 6400, 128, 128, 128, 32, 512, 2, 6400};
    double aScaleBytes = 128.0 * 6400 * 0.5 * scaleVolumeRatio;
    double bScaleBytes = 128.0 * 6400 * 0.5 * scaleVolumeRatio;
    double expectedWide = aScaleBytes * TilingCostEvaluator::CalcMte2BurstMovedBytesRatio(400U, 400U, 128U) +
                          bScaleBytes;
    double deltaWide = scaleDelta(wide);
    EXPECT_DOUBLE_EQ(deltaWide, expectedWide * hbmTimePerByte);

    // kSize=scaleKL1=2560：K 内轴 dn2nz 行距 = burst = K/16 = 160B<=256B 整块拆分
    params.kSize = 2560;
    CaseInfo narrow{128, 128, 2560, 128, 128, 128, 32, 512, 2, 2560};
    aScaleBytes = 128.0 * 2560 * 0.5 * scaleVolumeRatio;
    bScaleBytes = 128.0 * 2560 * 0.5 * scaleVolumeRatio;
    double expectedNarrow = aScaleBytes *
                                TilingCostEvaluator::CalcMte2ContiguousBlockRatio(static_cast<uint64_t>(aScaleBytes)) +
                            bScaleBytes;
    double deltaNarrow = scaleDelta(narrow);
    EXPECT_NEAR(deltaNarrow, expectedNarrow * hbmTimePerByte, 1e-9);
    EXPECT_GT(deltaWide, deltaNarrow);
}

TEST_F(QuantBatchMatmulV3CostEvaluator, Hif4ScaleTrafficIncreasesCostWithoutChangingMmadWork)
{
    FillSocSpecifyParamsFromPlatform(&platform, info.socSpec);
    BaseBlockCalculator calculator(params, info, 1);
    SocSpecifyParams specs;
    ASSERT_TRUE(calculator.GetSocSpecAdjustBalanceInfo(specs));
    TilingCostEvaluator evaluator(specs);
    // A partial K block and 63 M/N tiles exercise both the full and final rounds.
    CaseInfo tile{769, 1025, 514, 128, 128, 64, 32, 256, 2};
    params.mSize = tile.mSize;
    params.nSize = tile.nSize;
    params.kSize = tile.kSize;
    params.aDtype = params.bDtype = Ops::NN::DT_HIFLOAT4;
    params.transA = true;
    params.transB = false;
    AicTimeCost withoutScale{};
    evaluator.EvaluateAicTime(tile, params, info, withoutScale);
    params.isHif4PerGroup = true;
    AicTimeCost withScale{};
    evaluator.EvaluateAicTime(tile, params, info, withScale);
    EXPECT_DOUBLE_EQ(withScale.mmadTotalTime, withoutScale.mmadTotalTime);
    EXPECT_GT(withScale.mte1TotalTime, withoutScale.mte1TotalTime);
    EXPECT_GT(withScale.mte2TotalTime, withoutScale.mte2TotalTime);
    EXPECT_GT(withScale.mmadTotalTime, withScale.mmadLastRoundMaxtime);
    EXPECT_GT(withScale.mte1TotalTime, withScale.mte1LastRoundMaxtime);
    EXPECT_GT(withScale.mte2TotalTime, withScale.mte2LastRoundMaxtime);
    EXPECT_GT(withScale.fixpipeTotalTime, withScale.fixpipeLastRoundMaxtime);
    EXPECT_TRUE(std::isfinite(withScale.totalTime));
    EXPECT_GE(withScale.totalTime, withoutScale.totalTime);
}

TEST_F(QuantBatchMatmulV3CostEvaluator, StreamKSeparatesDataParallelWorkAndReductionCost)
{
    FillSocSpecifyParamsFromPlatform(&platform, info.socSpec);
    BaseBlockCalculator calculator(params, info, 1);
    SocSpecifyParams specs;
    ASSERT_TRUE(calculator.GetSocSpecAdjustBalanceInfo(specs));
    TilingCostEvaluator evaluator(specs);
    for (bool hasDataParallel : {false, true}) {
        SCOPED_TRACE(hasDataParallel);
        // 33 tiles leave one reduction tile after a full 32-core DP round.
        CaseInfo tile{127, hasDataParallel ? 4223UL : 127UL, 8192, 128, 128, 128, 32, 512, 2};
        params.mSize = tile.mSize;
        params.nSize = tile.nSize;
        params.kSize = tile.kSize;
        StreamKTimeCost cost{};
        ASSERT_TRUE(evaluator.EvaluateStreamkCost(tile, 1024, params, info, cost));
        EXPECT_TRUE(std::isfinite(cost.totalTime));
        EXPECT_GT(cost.skAicCost.totalTime, 0);
        EXPECT_GT(cost.aivTotalTime, 0);
        EXPECT_GT(cost.workspace2UBCost, 0);
        EXPECT_GT(cost.ub2GMCost, 0);
        EXPECT_DOUBLE_EQ(cost.aicCost, cost.dpAicCost.totalTime + cost.skAicCost.totalTime);
        EXPECT_GE(cost.totalTime, cost.aicCost);
        EXPECT_LE(cost.totalTime, cost.aicCost + cost.aivTotalTime);
        if (hasDataParallel) {
            EXPECT_GT(cost.dpAicCost.totalTime, 0);
        } else {
            EXPECT_DOUBLE_EQ(cost.dpAicCost.totalTime, 0);
            EXPECT_DOUBLE_EQ(cost.totalTime, cost.aicCost + cost.aivTotalTime);
        }
    }
}

TEST_F(QuantBatchMatmulV3CostEvaluator, RejectsZeroDivisorsWithoutEvaluating)
{
    // 除零防护：CaseInfo 基块尺寸/核数、compileInfo 核数、SocParams 带宽/频率、StreamK
    // 单核 K 任一作为除数的参数为零时，评估接口保守返回 false，不产生除零耗时。
    FillSocSpecifyParamsFromPlatform(&platform, info.socSpec);
    BaseBlockCalculator calculator(params, info, 1);
    SocSpecifyParams specs;
    ASSERT_TRUE(calculator.GetSocSpecAdjustBalanceInfo(specs));
    TilingCostEvaluator evaluator(specs);
    const CaseInfo tile{127, 127, 8192, 128, 128, 128, 32, 512, 2};
    params.mSize = tile.mSize;
    params.nSize = tile.nSize;
    params.kSize = tile.kSize;
    AicTimeCost aicCost{};
    StreamKTimeCost skCost{};
    ASSERT_TRUE(evaluator.EvaluateAicTime(tile, params, info, aicCost));
    ASSERT_TRUE(evaluator.EvaluateStreamkCost(tile, 1024, params, info, skCost));

    // CaseInfo 关键除数逐一置零：两个评估接口均校验失败。
    for (size_t field = 0; field < 7UL; ++field) {
        SCOPED_TRACE(field);
        CaseInfo zero = tile;
        switch (field) {
            case 0:
                zero.baseM = 0UL;
                break;
            case 1:
                zero.baseN = 0UL;
                break;
            case 2:
                zero.baseK = 0UL;
                break;
            case 3:
                zero.usedCoreNum = 0UL;
                break;
            case 4:
                zero.mSize = 0UL;
                break;
            case 5:
                zero.nSize = 0UL;
                break;
            default:
                zero.kSize = 0UL;
                break;
        }
        AicTimeCost cost{};
        EXPECT_FALSE(evaluator.EvaluateAicTime(zero, params, info, cost));
        StreamKTimeCost streamKCost{};
        EXPECT_FALSE(evaluator.EvaluateStreamkCost(zero, 1024, params, info, streamKCost));
    }

    // compileInfo 核数与 StreamK 单核 K 为零。
    QuantBatchMatmulV3CompileInfo zeroCores = info;
    zeroCores.aicNum = 0;
    AicTimeCost cost{};
    EXPECT_FALSE(evaluator.EvaluateAicTime(tile, params, zeroCores, cost));
    EXPECT_FALSE(evaluator.EvaluateStreamkCost(tile, 1024, params, zeroCores, skCost));
    zeroCores.aicNum = info.aicNum;
    zeroCores.aivNum = 0;
    EXPECT_FALSE(evaluator.EvaluateStreamkCost(tile, 1024, params, zeroCores, skCost));
    StreamKTimeCost zeroKCcost{};
    EXPECT_FALSE(evaluator.EvaluateStreamkCost(tile, 0, params, info, zeroKCcost));

    // SocParams 关键除数（带宽/频率）逐一置零。
    for (size_t field = 0; field < 6UL; ++field) {
        SCOPED_TRACE(field);
        SocSpecifyParams zeroSpecs = specs;
        switch (field) {
            case 0:
                zeroSpecs.freq = 0.0;
                break;
            case 1:
                zeroSpecs.l2Bw = 0.0;
                break;
            case 2:
                zeroSpecs.hbmBw = 0.0;
                break;
            case 3:
                zeroSpecs.l0Bw = 0.0;
                break;
            case 4:
                zeroSpecs.l0mxBw = 0.0;
                break;
            default:
                zeroSpecs.l0BwB4KoutterAxis = 0.0;
                break;
        }
        TilingCostEvaluator zeroEvaluator(zeroSpecs);
        AicTimeCost aicResult{};
        EXPECT_FALSE(zeroEvaluator.EvaluateAicTime(tile, params, info, aicResult));
        StreamKTimeCost skResult{};
        EXPECT_FALSE(zeroEvaluator.EvaluateStreamkCost(tile, 1024, params, info, skResult));
    }
}

gert::StorageShape MakeStorageShape(const gert::Shape& shape)
{
    gert::StorageShape storage;
    storage.MutableOriginShape() = shape;
    storage.MutableStorageShape() = shape;
    return storage;
}

QuantBatchMatmulInfo MakeHif4Info()
{
    QuantBatchMatmulInfo input;
    input.Reset();
    input.opName = "QuantBatchMatmulV3Hif4Checker";
    input.aDtype = input.bDtype = Ops::NN::DT_HIFLOAT4;
    input.scaleDtype = input.perTokenScaleDtype = Ops::NN::DT_HIFLOAT4_SCALE;
    input.mSize = 16;
    input.nSize = 48;
    input.kSize = 130;
    input.groupSizeM = input.groupSizeN = 1;
    input.groupSizeK = 64;
    input.isHif4PerGroup = true;
    return input;
}

TEST(QuantBatchMatmulV3Checker960, Hif4ScaleShapesRespectTransposeAndBroadcast)
{
    auto input = MakeHif4Info();
    for (bool transpose : {false, true}) {
        SCOPED_TRACE(transpose);
        input.transA = input.transB = transpose;
        QuantBatchMatmulV3Checker checker(nullptr, input, NpuArch::DAV_9201);
        gert::Shape scale = transpose ? gert::Shape({48, 3, 1}) : gert::Shape({3, 48, 1});
        gert::Shape token = transpose ? gert::Shape({3, 16, 1}) : gert::Shape({16, 3, 1});
        auto tokenStorage = MakeStorageShape(token);
        EXPECT_TRUE(checker.CheckPerGroupScaleShapeCheck(scale, HIF4_GROUP_SIZE, HIF4_SCALE_LAST_DIM, "hif4", false));
        EXPECT_TRUE(
            checker.CheckPerGroupPertokenScaleShapeCheck(&tokenStorage, HIF4_GROUP_SIZE, HIF4_SCALE_LAST_DIM, "hif4"));
        for (const auto& broadcast : {gert::Shape({1, 3, 1}), gert::Shape({3, 1, 1})}) {
            auto storage = MakeStorageShape(broadcast);
            EXPECT_TRUE(
                checker.CheckPerGroupScaleShapeCheck(broadcast, HIF4_GROUP_SIZE, HIF4_SCALE_LAST_DIM, "hif4", false));
            EXPECT_TRUE(
                checker.CheckPerGroupPertokenScaleShapeCheck(&storage, HIF4_GROUP_SIZE, HIF4_SCALE_LAST_DIM, "hif4"));
        }
        for (const auto& broadcast : {gert::Shape({1, 48, 1}), gert::Shape({48, 1, 1})}) {
            EXPECT_TRUE(
                checker.CheckPerGroupScaleShapeCheck(broadcast, HIF4_GROUP_SIZE, HIF4_SCALE_LAST_DIM, "hif4", false));
        }
        for (const auto& broadcast : {gert::Shape({1, 16, 1}), gert::Shape({16, 1, 1})}) {
            auto storage = MakeStorageShape(broadcast);
            EXPECT_TRUE(
                checker.CheckPerGroupPertokenScaleShapeCheck(&storage, HIF4_GROUP_SIZE, HIF4_SCALE_LAST_DIM, "hif4"));
        }
        scale.SetDim(transpose ? 1 : 0, 2); // ceil(130/64) is three, not two.
        EXPECT_FALSE(checker.CheckPerGroupScaleShapeCheck(scale, HIF4_GROUP_SIZE, HIF4_SCALE_LAST_DIM, "hif4", false));
        token.SetDim(transpose ? 0 : 1, 2);
        tokenStorage = MakeStorageShape(token);
        EXPECT_FALSE(
            checker.CheckPerGroupPertokenScaleShapeCheck(&tokenStorage, HIF4_GROUP_SIZE, HIF4_SCALE_LAST_DIM, "hif4"));
    }
}

TEST(QuantBatchMatmulV3Checker960, Hif4ScaleShapesRejectMalformedRankTailAndMn)
{
    QuantBatchMatmulV3Checker checker(nullptr, MakeHif4Info(), NpuArch::DAV_9201);
    for (const auto& shape : {gert::Shape({3, 48}), gert::Shape({3, 48, 2}), gert::Shape({3, 47, 1})}) {
        EXPECT_FALSE(checker.CheckPerGroupScaleShapeCheck(shape, HIF4_GROUP_SIZE, HIF4_SCALE_LAST_DIM, "hif4", false));
    }
    for (const auto& shape : {gert::Shape({16, 3}), gert::Shape({16, 3, 2}), gert::Shape({15, 3, 1})}) {
        auto storage = MakeStorageShape(shape);
        EXPECT_FALSE(
            checker.CheckPerGroupPertokenScaleShapeCheck(&storage, HIF4_GROUP_SIZE, HIF4_SCALE_LAST_DIM, "hif4"));
    }
}

TEST(QuantBatchMatmulV3Checker960, Hif4GroupValidationRejectsMissingScaleAndWrongGroupAxes)
{
    auto input = MakeHif4Info();
    const gert::Shape scale({3, 48, 1});
    const gert::StorageShape token({16, 3, 1}, {16, 3, 1});
    const gert::Shape x1Shape({16, 130});
    const gert::Shape x2Shape({130, 48});
    QuantBatchMatmulV3Checker valid(nullptr, input, NpuArch::DAV_9201);
    EXPECT_TRUE(valid.CheckInputValidInHif4PerGroupMode(scale, &token, x1Shape, x2Shape, {130, 16, 130, 48}));
    EXPECT_FALSE(valid.CheckInputValidInHif4PerGroupMode(scale, nullptr, x1Shape, x2Shape, {130, 16, 130, 48}));
    for (int axis = 0; axis < 3; ++axis) {
        auto invalid = input;
        if (axis == 0) {
            invalid.groupSizeM = 2;
        }
        if (axis == 1) {
            invalid.groupSizeN = 2;
        }
        if (axis == 2) {
            invalid.groupSizeK = 32;
        }
        QuantBatchMatmulV3Checker checker(nullptr, invalid, NpuArch::DAV_9201);
        EXPECT_FALSE(checker.CheckInputValidInHif4PerGroupMode(scale, &token, x1Shape, x2Shape, {130, 16, 130, 48}));
    }
    EXPECT_FALSE(valid.CheckInputValidInHif4PerGroupMode(scale, &token, x1Shape, x2Shape, {129, 16, 130, 48}));
    EXPECT_FALSE(valid.CheckInputValidInHif4PerGroupMode(scale, &token, x1Shape, x2Shape, {130, 16, 129, 48}));
}

gert::Shape MakeHif4BatchShape(const std::vector<int64_t>& batch, int64_t dim0, int64_t dim1)
{
    gert::Shape shape;
    for (const auto dim : batch) {
        shape.AppendDim(dim);
    }
    shape.AppendDim(dim0);
    shape.AppendDim(dim1);
    shape.AppendDim(1);
    return shape;
}

gert::Shape MakeHif4InputShape(const std::vector<int64_t>& batch, int64_t dim0, int64_t dim1)
{
    gert::Shape shape;
    for (const auto dim : batch) {
        shape.AppendDim(dim);
    }
    shape.AppendDim(dim0);
    shape.AppendDim(dim1);
    return shape;
}

TEST(QuantBatchMatmulV3Checker960, Hif4ScaleShapesAcceptBatchDimsUpToSevenD)
{
    auto input = MakeHif4Info();
    // Scale/pertoken ranks 4D~7D carry one to four leading batch dims.
    const std::vector<std::vector<int64_t>> batchDims{{2}, {2, 3}, {2, 3, 4}, {2, 3, 4, 5}};
    for (bool transpose : {false, true}) {
        SCOPED_TRACE(transpose);
        input.transA = input.transB = transpose;
        QuantBatchMatmulV3Checker checker(nullptr, input, NpuArch::DAV_9201);
        for (const auto& batch : batchDims) {
            gert::Shape scale = MakeHif4BatchShape(batch, transpose ? 48 : 3, transpose ? 3 : 48);
            gert::Shape token = MakeHif4BatchShape(batch, transpose ? 3 : 16, transpose ? 16 : 3);
            auto tokenStorage = MakeStorageShape(token);
            EXPECT_TRUE(
                checker.CheckPerGroupScaleShapeCheck(scale, HIF4_GROUP_SIZE, HIF4_SCALE_LAST_DIM, "hif4", false));
            EXPECT_TRUE(checker.CheckPerGroupPertokenScaleShapeCheck(&tokenStorage, HIF4_GROUP_SIZE,
                                                                     HIF4_SCALE_LAST_DIM, "hif4"));
            gert::Shape x1Shape = MakeHif4InputShape(batch, transpose ? 130 : 16, transpose ? 16 : 130);
            gert::Shape x2Shape = MakeHif4InputShape(batch, transpose ? 48 : 130, transpose ? 130 : 48);
            EXPECT_TRUE(
                checker.CheckInputValidInHif4PerGroupMode(scale, &tokenStorage, x1Shape, x2Shape, {130, 16, 130, 48}));
        }
    }
}

TEST(QuantBatchMatmulV3Checker960, Hif4BatchValidationRejectsMismatchedBatchDims)
{
    auto input = MakeHif4Info();
    const gert::Shape scale({2, 3, 48, 1});
    const gert::StorageShape token({2, 16, 3, 1}, {2, 16, 3, 1});
    const gert::Shape x1Shape({2, 16, 130});
    const gert::Shape x2Shape({2, 130, 48});
    QuantBatchMatmulV3Checker checker(nullptr, input, NpuArch::DAV_9201);
    EXPECT_TRUE(checker.CheckInputValidInHif4PerGroupMode(scale, &token, x1Shape, x2Shape, {130, 16, 130, 48}));

    const gert::StorageShape tokenExtraBatch({2, 2, 16, 3, 1}, {2, 2, 16, 3, 1});
    EXPECT_FALSE(
        checker.CheckInputValidInHif4PerGroupMode(scale, &tokenExtraBatch, x1Shape, x2Shape, {130, 16, 130, 48}));
    const gert::StorageShape tokenWrongBatch({3, 16, 3, 1}, {3, 16, 3, 1});
    EXPECT_FALSE(
        checker.CheckInputValidInHif4PerGroupMode(scale, &tokenWrongBatch, x1Shape, x2Shape, {130, 16, 130, 48}));

    const gert::Shape scaleExtraBatch({2, 2, 3, 48, 1});
    EXPECT_FALSE(
        checker.CheckInputValidInHif4PerGroupMode(scaleExtraBatch, &token, x1Shape, x2Shape, {130, 16, 130, 48}));
    const gert::Shape scaleWrongBatch({3, 3, 48, 1});
    EXPECT_FALSE(
        checker.CheckInputValidInHif4PerGroupMode(scaleWrongBatch, &token, x1Shape, x2Shape, {130, 16, 130, 48}));
}

gert::Shape MakeHif4NzStorageShape(int64_t n, int64_t k, bool transB, int64_t c0 = 64)
{
    gert::Shape storage;
    const int64_t outer = transB ? k : n;
    const int64_t inner = transB ? n : k;
    storage.AppendDim(ops::CeilDiv(outer, c0));
    storage.AppendDim((inner + 15) / 16);
    storage.AppendDim(16);
    storage.AppendDim(c0);
    return storage;
}

struct Hif4NzContextOptions {
    int64_t m = 16;
    int64_t n = 48;
    int64_t k = 130;
    bool transB = false;
    bool hasBias = false;
    bool hasPertoken = true;
    ge::DataType biasDtype = ge::DT_FLOAT;
    ge::DataType x1Dtype = Ops::NN::DT_HIFLOAT4;
    ge::DataType x2Dtype = Ops::NN::DT_HIFLOAT4;
    ge::DataType scaleDtype = Ops::NN::DT_HIFLOAT4_SCALE;
    ge::DataType tokenDtype = Ops::NN::DT_HIFLOAT4_SCALE;
    ge::DataType yDtype = ge::DT_BF16;
    ge::Format x2Format = ge::FORMAT_FRACTAL_NZ;
    gert::Shape x2Storage;
};

// Keeps every fake-context buffer alive so the tiling objects can outlive the builder call.
class Hif4NzContext {
public:
    explicit Hif4NzContext(const Hif4NzContextOptions& opt)
    {
        platform_.Init();
        rawTilingData_ = gert::TilingData::CreateCap(4096);
        workspace_ = gert::ContinuousVector::Create<size_t>(1);
        x1Shape_ = gert::StorageShape({opt.m, opt.k}, {opt.m, opt.k});
        const gert::Shape x2Origin = opt.transB ? gert::Shape({opt.n, opt.k}) : gert::Shape({opt.k, opt.n});
        x2Shape_.MutableOriginShape() = x2Origin;
        x2Shape_.MutableStorageShape() = opt.x2Storage;
        const int64_t groups = (opt.k + 63) / 64;
        const gert::Shape scaleShape = opt.transB ? gert::Shape({opt.n, groups, 1}) : gert::Shape({groups, opt.n, 1});
        scaleShape_.MutableOriginShape() = scaleShape;
        scaleShape_.MutableStorageShape() = scaleShape;
        const gert::Shape tokenShape({opt.m, groups, 1});
        tokenShape_.MutableOriginShape() = tokenShape;
        tokenShape_.MutableStorageShape() = tokenShape;
        biasShape_ = gert::StorageShape({opt.n}, {opt.n});
        outShape_ = gert::StorageShape({opt.m, opt.n}, {opt.m, opt.n});
        holder_ = gert::TilingContextFaker()
                      .SetOpType("QuantBatchMatmulV3")
                      .NodeIoNum(6, 1)
                      .IrInstanceNum({1, 1, 1, 1, 1, 1})
                      .InputShapes({&x1Shape_, &x2Shape_, &scaleShape_, nullptr, opt.hasBias ? &biasShape_ : nullptr,
                                    opt.hasPertoken ? &tokenShape_ : nullptr})
                      .OutputShapes({&outShape_})
                      .NodeInputTd(0, opt.x1Dtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(1, opt.x2Dtype, ge::FORMAT_ND, opt.x2Format)
                      .NodeInputTd(2, opt.scaleDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(3, ge::DT_FLOAT, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(4, opt.biasDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeInputTd(5, opt.tokenDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeOutputTd(0, opt.yDtype, ge::FORMAT_ND, ge::FORMAT_ND)
                      .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(opt.yDtype)},
                                  {"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                  {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(opt.transB)},
                                  {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(4295032896LL)}})
                      .PlatformInfo(&platform_)
                      .CompileInfo(&compileInfo_)
                      .TilingData(rawTilingData_.get())
                      .Workspace(ToContinuousVector(workspace_.get()))
                      .Build();
    }

    gert::TilingContext* Context() { return holder_.GetContext<gert::TilingContext>(); }

private:
    fe::PlatFormInfos platform_;
    QuantBatchMatmulV3CompileInfo compileInfo_{};
    std::unique_ptr<uint8_t[]> rawTilingData_;
    std::unique_ptr<uint8_t[]> workspace_;
    gert::StorageShape x1Shape_;
    gert::StorageShape x2Shape_;
    gert::StorageShape scaleShape_;
    gert::StorageShape tokenShape_;
    gert::StorageShape biasShape_;
    gert::StorageShape outShape_;
    gert::KernelRunContextHolder holder_;
};

void PrepareHif4NzInputParams(QuantBatchMatmulInfo& input, const Hif4NzContextOptions& opt)
{
    input.Reset();
    input.opName = "QuantBatchMatmulV3Hif4Nz";
    input.aDtype = opt.x1Dtype;
    input.bDtype = opt.x2Dtype;
    input.cDtype = opt.yDtype;
    input.hasBias = opt.hasBias;
    input.biasDtype = opt.biasDtype;
    input.scaleDtype = opt.scaleDtype;
    input.perTokenScaleDtype = opt.tokenDtype;
    input.mSize = static_cast<uint64_t>(opt.m);
    input.nSize = static_cast<uint64_t>(opt.n);
    input.kSize = static_cast<uint64_t>(opt.k);
    input.transB = opt.transB;
    input.bFormat = opt.x2Format;
    input.isHif4PerGroup = true;
    input.groupSizeM = 1UL;
    input.groupSizeN = 1UL;
    input.groupSizeK = 64UL;
}

bool RunHif4NzStorageCheck(const gert::Shape& x2Storage, bool transB, int64_t n = 48, int64_t k = 130)
{
    Hif4NzContextOptions opt;
    opt.transB = transB;
    opt.n = n;
    opt.k = k;
    opt.x2Storage = x2Storage;
    Hif4NzContext context(opt);
    AdaptiveSlidingWindowMXBasicAPITiling tiling(context.Context());
    PrepareHif4NzInputParams(tiling.inputParams_, opt);
    tiling.compileInfo_.npuArch = NpuArch::DAV_9201;
    tiling.compileInfo_.supportMmadS8S4 = true;
    return tiling.CheckShape4WeightNz();
}

// U-F01/U-E01: HIF4 NZ storage layout is [.., ceil(outer/64), ceil(inner/16), 16, 64].
TEST(QuantBatchMatmulV3Hif4Nz960, StorageShapeAcceptsC064ForBothTransposes)
{
    for (bool transB : {false, true}) {
        SCOPED_TRACE(transB);
        EXPECT_TRUE(RunHif4NzStorageCheck(MakeHif4NzStorageShape(48, 130, transB), transB));
        EXPECT_TRUE(RunHif4NzStorageCheck(MakeHif4NzStorageShape(64, 64, transB), transB, 64, 64));
        EXPECT_TRUE(RunHif4NzStorageCheck(MakeHif4NzStorageShape(16, 16, transB), transB, 16, 16));
    }
}

TEST(QuantBatchMatmulV3Hif4Nz960, StorageShapeRejectsWrongC0PenultimateAndTailBlocks)
{
    for (bool transB : {false, true}) {
        SCOPED_TRACE(transB);
        for (int64_t c0 : {32, 16}) {
            EXPECT_FALSE(RunHif4NzStorageCheck(MakeHif4NzStorageShape(48, 130, transB, c0), transB));
        }
        for (int64_t penultimate : {8, 32}) {
            auto storage = MakeHif4NzStorageShape(48, 130, transB);
            storage.SetDim(2, penultimate);
            EXPECT_FALSE(RunHif4NzStorageCheck(storage, transB));
        }
        auto wrongThird = MakeHif4NzStorageShape(48, 130, transB);
        wrongThird.SetDim(1, wrongThird.GetDim(1) + 1);
        EXPECT_FALSE(RunHif4NzStorageCheck(wrongThird, transB));
        auto wrongFourth = MakeHif4NzStorageShape(48, 130, transB);
        wrongFourth.SetDim(0, wrongFourth.GetDim(0) + 1);
        EXPECT_FALSE(RunHif4NzStorageCheck(wrongFourth, transB));
    }
    gert::Shape tooSmall({9, 9, 16});
    EXPECT_FALSE(RunHif4NzStorageCheck(tooSmall, false));
    gert::Shape tooLarge;
    for (int64_t i = 0; i < 9; ++i) {
        tooLarge.AppendDim(1);
    }
    EXPECT_FALSE(RunHif4NzStorageCheck(tooLarge, false));
}

// U-F02/U-E04: HIF4 NZ dtype/group gating in the host checker.
TEST(QuantBatchMatmulV3Hif4Nz960, HostDtypeCheckAcceptsHif4NzAndRejectsWrongScaleOrPair)
{
    Hif4NzContextOptions opt;
    opt.x2Storage = MakeHif4NzStorageShape(48, 130, false);
    auto makeInput = [](ge::Format bFormat) {
        auto input = MakeHif4Info();
        input.bFormat = bFormat;
        input.cDtype = ge::DT_BF16;
        return input;
    };
    {
        Hif4NzContext context(opt);
        QuantBatchMatmulV3Checker checker(context.Context(), makeInput(ge::FORMAT_FRACTAL_NZ), NpuArch::DAV_9201);
        EXPECT_TRUE(checker.CheckDtype());
    }
    {
        auto badOpt = opt;
        badOpt.scaleDtype = ge::DT_FLOAT;
        Hif4NzContext context(badOpt);
        auto input = makeInput(ge::FORMAT_FRACTAL_NZ);
        input.scaleDtype = ge::DT_FLOAT;
        QuantBatchMatmulV3Checker checker(context.Context(), input, NpuArch::DAV_9201);
        EXPECT_FALSE(checker.CheckDtype());
    }
    {
        auto badOpt = opt;
        badOpt.x1Dtype = ge::DT_INT8;
        Hif4NzContext context(badOpt);
        auto input = makeInput(ge::FORMAT_FRACTAL_NZ);
        input.aDtype = ge::DT_INT8;
        QuantBatchMatmulV3Checker checker(context.Context(), input, NpuArch::DAV_9201);
        EXPECT_FALSE(checker.CheckDtype());
    }
    {
        auto noTokenOpt = opt;
        noTokenOpt.hasPertoken = false;
        Hif4NzContext context(noTokenOpt);
        QuantBatchMatmulV3Checker checker(context.Context(), makeInput(ge::FORMAT_FRACTAL_NZ), NpuArch::DAV_9201);
        EXPECT_FALSE(checker.CheckDtype());
    }
}

TEST(QuantBatchMatmulV3Hif4Nz960, HostDtypeCheckAcceptsFp16Output)
{
    Hif4NzContextOptions opt;
    opt.x2Storage = MakeHif4NzStorageShape(48, 130, false);
    opt.yDtype = ge::DT_FLOAT16;
    Hif4NzContext context(opt);
    auto input = MakeHif4Info();
    input.bFormat = ge::FORMAT_FRACTAL_NZ;
    input.cDtype = ge::DT_FLOAT16;
    QuantBatchMatmulV3Checker checker(context.Context(), input, NpuArch::DAV_9201);
    EXPECT_TRUE(checker.CheckDtype());
}

// U-F03/U-E03: HIF4 now accepts a FLOAT bias and still rejects other bias dtypes.
TEST(QuantBatchMatmulV3Checker960, Hif4BiasAcceptsFloatForNdAndNzAndRejectsOtherDtypes)
{
    for (bool weightNz : {false, true}) {
        SCOPED_TRACE(weightNz);
        auto input = MakeHif4Info();
        input.bFormat = weightNz ? ge::FORMAT_FRACTAL_NZ : ge::FORMAT_ND;
        input.hasBias = true;
        input.biasDtype = ge::DT_FLOAT;
        QuantBatchMatmulV3Checker checker(nullptr, input, NpuArch::DAV_9201);
        EXPECT_TRUE(checker.CheckBiasDtype());
        for (ge::DataType biasDtype : {ge::DT_INT32, ge::DT_BF16, ge::DT_FLOAT16}) {
            auto invalid = input;
            invalid.biasDtype = biasDtype;
            QuantBatchMatmulV3Checker invalidChecker(nullptr, invalid, NpuArch::DAV_9201);
            EXPECT_FALSE(invalidChecker.CheckBiasDtype());
        }
    }
}

// U-F04: switching x2 to NZ must not change the HIF4 scale layout checks.
TEST(QuantBatchMatmulV3Checker960, Hif4ScaleLayoutIsIndependentOfWeightNz)
{
    for (bool weightNz : {false, true}) {
        SCOPED_TRACE(weightNz);
        auto input = MakeHif4Info();
        input.bFormat = weightNz ? ge::FORMAT_FRACTAL_NZ : ge::FORMAT_ND;
        for (bool transpose : {false, true}) {
            input.transA = input.transB = transpose;
            QuantBatchMatmulV3Checker transposedChecker(nullptr, input, NpuArch::DAV_9201);
            const gert::Shape scale = transpose ? gert::Shape({48, 3, 1}) : gert::Shape({3, 48, 1});
            const gert::Shape token = transpose ? gert::Shape({3, 16, 1}) : gert::Shape({16, 3, 1});
            auto tokenStorage = MakeStorageShape(token);
            EXPECT_TRUE(transposedChecker.CheckPerGroupScaleShapeCheck(scale, HIF4_GROUP_SIZE, HIF4_SCALE_LAST_DIM,
                                                                       "hif4", false));
            EXPECT_TRUE(transposedChecker.CheckPerGroupPertokenScaleShapeCheck(&tokenStorage, HIF4_GROUP_SIZE,
                                                                               HIF4_SCALE_LAST_DIM, "hif4"));
        }
    }
}

// U-F07: bias reaches the tiling data fields consumed by the kernel.
TEST(QuantBatchMatmulV3Hif4Nz960, TilingDataCarriesBiasDtypeAndThreeDimFlag)
{
    QuantBatchMatmulInfo info;
    info.Reset();
    info.hasBias = true;
    info.biasDtype = ge::DT_FLOAT;
    info.batchBias = 2UL;
    DequantBmm::QuantBatchMatmulV3TilingDataParams batched{};
    QuantBatchMatMulV3TilingUtil::SetCommonTilingData(info, batched);
    EXPECT_EQ(batched.params.biasDtype, static_cast<uint32_t>(ge::DT_FLOAT));
    EXPECT_EQ(batched.params.biasThreeDim, 1U);
    info.batchBias = 1UL;
    DequantBmm::QuantBatchMatmulV3TilingDataParams broadcast{};
    QuantBatchMatMulV3TilingUtil::SetCommonTilingData(info, broadcast);
    EXPECT_EQ(broadcast.params.biasThreeDim, 0U);
}

// U-F08: the tiling cache key already distinguishes ND/NZ, bias presence and bias shape.
TEST(QuantBatchMatmulV3Hif4Nz960, TilingCacheKeySeparatesFormatBiasAndBiasShape)
{
    QuantBatchMatmulInfo info;
    info.Reset();
    info.aDtype = info.bDtype = Ops::NN::DT_HIFLOAT4;
    info.scaleDtype = info.perTokenScaleDtype = Ops::NN::DT_HIFLOAT4_SCALE;
    info.mSize = 16;
    info.nSize = 48;
    info.kSize = 130;
    info.isHif4PerGroup = true;
    Ops::NN::Optiling::AiCoreParams aicore{};
    QuantBatchMatmulV3HashInput nd(info, aicore);
    EXPECT_EQ(nd.bitField.bFormatNd, 1U);
    EXPECT_EQ(nd.bitField.hasBias, 0U);

    auto nzInfo = info;
    nzInfo.bFormat = ge::FORMAT_FRACTAL_NZ;
    QuantBatchMatmulV3HashInput nz(nzInfo, aicore);
    EXPECT_EQ(nz.bitField.bFormatNd, 0U);

    auto bias1dInfo = nzInfo;
    bias1dInfo.hasBias = true;
    bias1dInfo.biasDtype = ge::DT_FLOAT;
    bias1dInfo.batchBias = 1UL;
    QuantBatchMatmulV3HashInput bias1d(bias1dInfo, aicore);
    EXPECT_EQ(bias1d.bitField.hasBias, 1U);
    EXPECT_EQ(bias1d.batchBias, 1U);

    auto bias3dInfo = bias1dInfo;
    bias3dInfo.batchBias = 2UL;
    QuantBatchMatmulV3HashInput bias3d(bias3dInfo, aicore);
    EXPECT_EQ(bias3d.batchBias, 2U);

    auto int32BiasInfo = bias1dInfo;
    int32BiasInfo.biasDtype = ge::DT_INT32;
    QuantBatchMatmulV3HashInput int32Bias(int32BiasInfo, aicore);
    EXPECT_NE(int32Bias.biasDtype, bias1d.biasDtype);
}

TEST(QuantBatchMatmulV3Checker960, Hif4BatchUsesBlazeBatchTilingKeyOn9201)
{
    using namespace QuantBatchMatmulV3Arch35TilingKey;
    for (bool transpose : {false, true}) {
        SCOPED_TRACE(transpose);
        const auto trans = static_cast<uint64_t>(transpose);
        AdaptiveSlidingWindowMXBasicAPITiling tiling(nullptr);
        auto& input = tiling.inputParams_;
        input.Reset();
        input.opName = "QuantBatchMatmulV3Hif4BatchTiling";
        input.aDtype = input.bDtype = Ops::NN::DT_HIFLOAT4;
        input.scaleDtype = input.perTokenScaleDtype = Ops::NN::DT_HIFLOAT4_SCALE;
        input.mSize = 268;
        input.nSize = 3680;
        input.kSize = 160;
        input.batchA = input.batchB = input.batchC = 2;
        input.batchA1 = input.batchB1 = input.batchC1 = 2;
        input.groupSizeM = input.groupSizeN = 1;
        input.groupSizeK = 64;
        input.isHif4PerGroup = true;
        input.transA = input.transB = transpose;
        tiling.compileInfo_.npuArch = NpuArch::DAV_9201;
        tiling.isAFullLoad_ = false;
        // baseK=64 used to force the HIF4 CMCT fallback; the API level must no longer depend on it.
        tiling.basicTiling_.baseK = static_cast<uint32_t>(qmmv3_tiling_const::MXFP_DIVISOR_SIZE);

        EXPECT_FALSE(tiling.IsWithoutBatchTilingData());
        EXPECT_EQ(tiling.GetBatchMode(), static_cast<uint64_t>(TPL_WITH_BATCH));
        EXPECT_EQ(tiling.GetApiLevel(), static_cast<uint64_t>(TPL_API_LEVEL_BLAZE));
        EXPECT_EQ(tiling.GetKernelType(), static_cast<uint64_t>(TPL_NO_VEC_EPILOGUE_WITH_MMAPI));
        EXPECT_EQ(tiling.GetTilingKey(), GET_TPL_TILING_KEY(trans, trans, static_cast<uint64_t>(TPL_WITH_BATCH),
                                                            static_cast<uint64_t>(TPL_NO_VEC_EPILOGUE_WITH_MMAPI),
                                                            static_cast<uint64_t>(TPL_API_LEVEL_BLAZE)));

        // 9202 follows 9201 onto the Blaze batch path for the same batched HIF4 shape.
        tiling.compileInfo_.npuArch = NpuArch::DAV_9202;
        EXPECT_EQ(tiling.GetApiLevel(), static_cast<uint64_t>(TPL_API_LEVEL_BLAZE));
        EXPECT_EQ(tiling.GetTilingKey(), GET_TPL_TILING_KEY(trans, trans, static_cast<uint64_t>(TPL_WITH_BATCH),
                                                            static_cast<uint64_t>(TPL_NO_VEC_EPILOGUE_WITH_MMAPI),
                                                            static_cast<uint64_t>(TPL_API_LEVEL_BLAZE)));

        // A single batch on 9201 uses the compact Blaze tiling data and key.
        tiling.compileInfo_.npuArch = NpuArch::DAV_9201;
        input.batchA = input.batchB = input.batchC = 1;
        input.batchA1 = input.batchB1 = input.batchC1 = 1;
        EXPECT_TRUE(tiling.IsWithoutBatchTilingData());
        EXPECT_EQ(tiling.GetBatchMode(), static_cast<uint64_t>(TPL_WITHOUT_BATCH));
        EXPECT_EQ(tiling.GetTilingKey(), GET_TPL_TILING_KEY(trans, trans, static_cast<uint64_t>(TPL_WITHOUT_BATCH),
                                                            static_cast<uint64_t>(TPL_NO_VEC_EPILOGUE_WITH_MMAPI),
                                                            static_cast<uint64_t>(TPL_API_LEVEL_BLAZE)));
    }
}

// U-F05/U-F10: ND and NZ rely on the same Blaze tiling key fields (no FORMAT field is added).
TEST(QuantBatchMatmulV3Checker960, Hif4WeightNzKeepsBlazeTilingKey)
{
    using namespace QuantBatchMatmulV3Arch35TilingKey;
    for (bool transpose : {false, true}) {
        SCOPED_TRACE(transpose);
        const auto trans = static_cast<uint64_t>(transpose);
        AdaptiveSlidingWindowMXBasicAPITiling tiling(nullptr);
        auto& input = tiling.inputParams_;
        input.Reset();
        input.opName = "QuantBatchMatmulV3Hif4WeightNzTiling";
        input.aDtype = input.bDtype = Ops::NN::DT_HIFLOAT4;
        input.scaleDtype = input.perTokenScaleDtype = Ops::NN::DT_HIFLOAT4_SCALE;
        input.mSize = 268;
        input.nSize = 3680;
        input.kSize = 160;
        input.batchA = input.batchB = input.batchC = 2;
        input.batchA1 = input.batchB1 = input.batchC1 = 2;
        input.groupSizeM = input.groupSizeN = 1UL;
        input.groupSizeK = 64UL;
        input.isHif4PerGroup = true;
        input.transA = input.transB = transpose;
        input.bFormat = ge::FORMAT_FRACTAL_NZ;
        tiling.compileInfo_.npuArch = NpuArch::DAV_9201;
        tiling.isAFullLoad_ = false;

        EXPECT_TRUE(IsHif4BasicApiCapable(input));
        auto unsupportedFormat = input;
        unsupportedFormat.bFormat = ge::FORMAT_NCHW;
        EXPECT_FALSE(IsHif4BasicApiCapable(unsupportedFormat));

        EXPECT_EQ(tiling.GetBatchMode(), static_cast<uint64_t>(TPL_WITH_BATCH));
        EXPECT_EQ(tiling.GetApiLevel(), static_cast<uint64_t>(TPL_API_LEVEL_BLAZE));
        EXPECT_EQ(tiling.GetKernelType(), static_cast<uint64_t>(TPL_NO_VEC_EPILOGUE_WITH_MMAPI));
        EXPECT_EQ(tiling.GetTilingKey(), GET_TPL_TILING_KEY(trans, trans, static_cast<uint64_t>(TPL_WITH_BATCH),
                                                            static_cast<uint64_t>(TPL_NO_VEC_EPILOGUE_WITH_MMAPI),
                                                            static_cast<uint64_t>(TPL_API_LEVEL_BLAZE)));

        input.batchA = input.batchB = input.batchC = 1;
        input.batchA1 = input.batchB1 = input.batchC1 = 1;
        EXPECT_TRUE(tiling.IsWithoutBatchTilingData());
        EXPECT_EQ(tiling.GetBatchMode(), static_cast<uint64_t>(TPL_WITHOUT_BATCH));
        EXPECT_EQ(tiling.GetTilingKey(), GET_TPL_TILING_KEY(trans, trans, static_cast<uint64_t>(TPL_WITHOUT_BATCH),
                                                            static_cast<uint64_t>(TPL_NO_VEC_EPILOGUE_WITH_MMAPI),
                                                            static_cast<uint64_t>(TPL_API_LEVEL_BLAZE)));
    }
}

// 9201 的 MX L0C ping-pong 走入公共夹具：mxfp8 cube bound 用例的平台规格与 shape。
class Dav9201PingpongProbe : public testing::Test {
protected:
    void FillSocFromConfig(QuantBatchMatmulV3CompileInfo& info)
    {
        const std::string coreCnt = "40";
        std::map<std::string, std::string> soc{{"ai_core_cnt", coreCnt}};
        std::map<std::string, std::string> rates{{"ddr_rate", "40"}, {"l2_rate", "104"}};
        std::map<std::string, std::string> spec{{"cube_freq", "1650"}};
        fe::PlatFormInfos platform;
        platform.Init();
        platform.SetPlatformRes("SoCInfo", soc);
        platform.SetPlatformRes("AICoreMemoryRates", rates);
        platform.SetPlatformRes("AICoreSpec", spec);
        FillSocSpecifyParamsFromPlatform(&platform, info.socSpec);
        info.aicNum = static_cast<uint32_t>(std::stoul(coreCnt));
    }

    void SetUpDav9201Pingpong(AdaptiveSlidingWindowMXBasicAPITiling& tiling)
    {
        auto& input = tiling.inputParams_;
        input.Reset();
        input.opName = "Dav9201PingpongProbe";
        input.mSize = input.nSize = 4096;
        input.kSize = 8192;
        input.aDtype = input.bDtype = ge::DT_FLOAT8_E4M3FN;
        input.cDtype = ge::DT_BF16;
        input.scaleDtype = input.perTokenScaleDtype = ge::DT_FLOAT8_E8M0;
        input.isMxPerGroup = true;
        tiling.compileInfo_.npuArch = NpuArch::DAV_9201;
        FillSocFromConfig(tiling.compileInfo_);
    }
};

TEST_F(Dav9201PingpongProbe, UsesExplicitL0TilePlanForMultiRoundCases)
{
    // 9201 的 mxfp8 cube bound 且每核多轮的用例走入 L0C ping-pong：显式 L0 tile 规划
    // （explicitPlan）与 legacy 尾路径同时开放，单轮用例由轮数判定统一收敛。
    AdaptiveSlidingWindowMXBasicAPITiling tiling(nullptr);
    SetUpDav9201Pingpong(tiling);
    const auto eligibility = optiling::GetMxL0CPingpongEligibility(tiling.inputParams_, tiling.compileInfo_);
    ASSERT_TRUE(eligibility.legacyTail);
    EXPECT_TRUE(eligibility.explicitPlan);

    // 每核仅单轮：Eligibility 收敛 explicitPlan/legacyTail，回退常规 blaze 模板。
    tiling.adaptiveWin_.totalWinCnt = 1U;
    const auto singleRound = optiling::GetMxL0CPingpongEligibility(tiling.inputParams_, tiling.compileInfo_,
                                                                   tiling.adaptiveWin_.totalWinCnt);
    EXPECT_FALSE(singleRound.explicitPlan);
    EXPECT_FALSE(singleRound.legacyTail);
    tiling.mxL0CPingpongEligibility_ = singleRound;
    ASSERT_TRUE(tiling.ApplyMxL0CPingpongPlan());
    EXPECT_EQ(tiling.GetKernelType(), static_cast<uint64_t>(optiling::QMMKernelType::NO_VEC_EPILOGUE_WITH_MMAPI));

    // 每核多轮且基块可规划：显式 L0 tile 规划生效，保留上游选择的 L0C 缓冲数。
    tiling.adaptiveWin_.totalWinCnt = 2U;
    const auto multiRound = optiling::GetMxL0CPingpongEligibility(tiling.inputParams_, tiling.compileInfo_,
                                                                  tiling.adaptiveWin_.totalWinCnt);
    EXPECT_TRUE(multiRound.explicitPlan);
    EXPECT_TRUE(multiRound.legacyTail);
    tiling.mxL0CPingpongEligibility_ = multiRound;
    auto& cube = tiling.tilingData_.matmulTiling;
    cube.baseM = cube.baseN = 128U;
    cube.kBL1 = 256U;
    cube.dbL0C = optiling::qmmv3_tiling_const::DOUBLE_BUFFER_NUM;
    tiling.compileInfo_.l0aSize = tiling.compileInfo_.l0bSize = 64UL * 1024UL;
    tiling.compileInfo_.l0cSize = 256UL * 1024UL;
    cube.dbL0C = 1U;
    cube.baseK = 64U;
    ASSERT_TRUE(tiling.ApplyMxL0CPingpongPlan());
    EXPECT_EQ(tiling.tilingData_.adaptiveSlidingWin.mL0, 128U);
    EXPECT_EQ(tiling.tilingData_.adaptiveSlidingWin.nL0, 128U);
    EXPECT_EQ(cube.baseK, 128U);
    EXPECT_EQ(cube.dbL0C, 1U);
    EXPECT_EQ(tiling.GetKernelType(),
              static_cast<uint64_t>(optiling::QMMKernelType::NO_VEC_EPILOGUE_WITH_MMAPI_MX_L0C_PINGPONG));

    // 基块不可规划（baseM 为 0）时规划失败退回 legacy 尾路径，模板选择不变。
    tiling.mxL0CPingpongEligibility_ = multiRound;
    cube.baseM = cube.baseN = 0U;
    ASSERT_TRUE(tiling.ApplyMxL0CPingpongPlan());
    EXPECT_EQ(tiling.tilingData_.adaptiveSlidingWin.mL0, 0U);
    EXPECT_EQ(tiling.GetKernelType(),
              static_cast<uint64_t>(optiling::QMMKernelType::NO_VEC_EPILOGUE_WITH_MMAPI_MX_L0C_PINGPONG));
}
TEST_F(Dav9201PingpongProbe, RequiresCubeBoundCases)
{
    // socSpec 未填充或 memory bound 用例保守回退常规 blaze 模板（显式规划与 legacy 尾一并关闭）。
    AdaptiveSlidingWindowMXBasicAPITiling tiling(nullptr);
    SetUpDav9201Pingpong(tiling);

    // socSpec 未填充时保守不进。
    tiling.compileInfo_.socSpec = {};
    const auto emptyEligibility = optiling::GetMxL0CPingpongEligibility(tiling.inputParams_, tiling.compileInfo_);
    EXPECT_FALSE(emptyEligibility.explicitPlan);
    EXPECT_FALSE(emptyEligibility.legacyTail);

    // 平台配置解析填充后 4096x4096x8192 为 cube bound，显式 L0 tile 规划与 legacy 尾路径同时开放。
    FillSocFromConfig(tiling.compileInfo_);
    const auto cubeBoundEligibility = optiling::GetMxL0CPingpongEligibility(tiling.inputParams_, tiling.compileInfo_);
    EXPECT_TRUE(cubeBoundEligibility.explicitPlan);
    EXPECT_TRUE(cubeBoundEligibility.legacyTail);

    // 碎小 shape 计算量远小于搬运量，为 memory bound，回退常规模板。
    tiling.inputParams_.mSize = tiling.inputParams_.nSize = 64;
    tiling.inputParams_.kSize = 4096;
    tiling.inputParams_.transB = true; // 内轴对齐前提
    const auto memoryBoundEligibility = optiling::GetMxL0CPingpongEligibility(tiling.inputParams_, tiling.compileInfo_);
    EXPECT_FALSE(memoryBoundEligibility.explicitPlan);
    EXPECT_FALSE(memoryBoundEligibility.legacyTail);
}

TEST_F(Dav9201PingpongProbe, SkipsMxfp4AndHif4InputCases)
{
    // 9201 上 mxfp4/hif4（A/B 均 4bit dtype）输入在 ping-pong 模板下性能未达预期或未适配，
    // 前置排除回退常规 blaze 模板；恢复 mxfp8（E4M3FN）后回到 shape 级判定。
    AdaptiveSlidingWindowMXBasicAPITiling tiling(nullptr);
    SetUpDav9201Pingpong(tiling);
    tiling.inputParams_.aDtype = tiling.inputParams_.bDtype = ge::DT_FLOAT4_E2M1;
    const auto mxfp4Eligibility = optiling::GetMxL0CPingpongEligibility(tiling.inputParams_, tiling.compileInfo_);
    EXPECT_FALSE(mxfp4Eligibility.explicitPlan);
    EXPECT_FALSE(mxfp4Eligibility.legacyTail);

    tiling.inputParams_.aDtype = tiling.inputParams_.bDtype = Ops::NN::DT_HIFLOAT4;
    const auto hif4Eligibility = optiling::GetMxL0CPingpongEligibility(tiling.inputParams_, tiling.compileInfo_);
    EXPECT_FALSE(hif4Eligibility.explicitPlan);
    EXPECT_FALSE(hif4Eligibility.legacyTail);

    tiling.inputParams_.aDtype = tiling.inputParams_.bDtype = ge::DT_FLOAT8_E4M3FN;
    EXPECT_TRUE(optiling::GetMxL0CPingpongEligibility(tiling.inputParams_, tiling.compileInfo_).legacyTail);
}

TEST_F(Dav9201PingpongProbe, DerivesScaleKL1WithoutLegacyConvergence)
{
    // 9201 走入 ping-pong 模板，但 DeriveScaleKL1 直接返回 L1 切分得到的 scaleKL1，
    // 不做 3510 模板配套的 scale 窗口收敛（factor 不回写）。
    AdaptiveSlidingWindowMXBasicAPITiling tiling(nullptr);
    SetUpDav9201Pingpong(tiling);
    tiling.mxL0CPingpongEligibility_ = optiling::GetMxL0CPingpongEligibility(tiling.inputParams_, tiling.compileInfo_);
    ASSERT_TRUE(tiling.mxL0CPingpongEligibility_.legacyTail);
    uint32_t factorA = 64;
    uint32_t factorB = 32;
    EXPECT_EQ(tiling.DeriveScaleKL1(factorA, 1, factorB, 2, 128), 8192U);
    EXPECT_EQ(factorA, 64U);
    EXPECT_EQ(factorB, 32U);
}

TEST_F(Dav9201PingpongProbe, SkipsMisalignedInnerAxisCases)
{
    // 9201 走入 l0cDB 的条件为 mxfp8 + cube bound + 每核多轮的完整条件集：K 方向搬运
    // burst 非 128B 对齐、或 scale 非 E8M0/输出非 FP16-BF16 的用例整体关闭；
    // 3510 保持 master 行为（门槛仅关闭 legacy 尾，explicitPlan 可走）。
    AdaptiveSlidingWindowMXBasicAPITiling tiling(nullptr);
    SetUpDav9201Pingpong(tiling);
    tiling.inputParams_.kSize = 8196; // 8196 % 128 != 0，K 内轴不对齐
    const auto misaligned = optiling::GetMxL0CPingpongEligibility(tiling.inputParams_, tiling.compileInfo_);
    EXPECT_FALSE(misaligned.explicitPlan);
    EXPECT_FALSE(misaligned.legacyTail);

    // FP32 输出（如 quant_batch_matmul_inplace_add）过不了 cDtype 门槛，9201 保守回退常规。
    tiling.inputParams_.kSize = 8192;
    tiling.inputParams_.cDtype = ge::DT_FLOAT;
    const auto fp32Out = optiling::GetMxL0CPingpongEligibility(tiling.inputParams_, tiling.compileInfo_);
    EXPECT_FALSE(fp32Out.explicitPlan);
    EXPECT_FALSE(fp32Out.legacyTail);

    // 3510 同场景不受影响：explicitPlan 保持开放。
    tiling.inputParams_.kSize = 8196;
    tiling.inputParams_.cDtype = ge::DT_BF16;
    tiling.compileInfo_.npuArch = Ops::Base::DAV_3510;
    const auto arch3510 = optiling::GetMxL0CPingpongEligibility(tiling.inputParams_, tiling.compileInfo_);
    EXPECT_TRUE(arch3510.explicitPlan);
    EXPECT_FALSE(arch3510.legacyTail);
}

TEST_F(Dav9201PingpongProbe, CapsStepKWhenEnteringPingpong)
{
    // 走入 ping-pong（splitN）的调用方（qbmm-v3 MX tiling 构造时传 capStepKForPingpong=true）在 9201 上
    // stepK 收敛到 2；仅复用计算器、不选 ping-pong 模板的算子（如 transpose_quant_batch_mat_mul）
    // 保持 master 行为（上限 4）；3510 无论开关均不做收敛。
    QuantBatchMatmulInfo input;
    input.Reset();
    input.opName = "Dav9201PingpongStepKCap";
    input.mSize = input.nSize = 4096;
    input.kSize = 8192;
    input.aDtype = input.bDtype = ge::DT_FLOAT8_E4M3FN;
    input.cDtype = ge::DT_BF16;
    input.scaleDtype = input.perTokenScaleDtype = ge::DT_FLOAT8_E8M0;
    input.isMxPerGroup = true;
    QuantBatchMatmulV3CompileInfo info{};
    info.npuArch = NpuArch::DAV_9201;
    info.l1Size = 512UL * 1024UL;
    FillSocFromConfig(info);

    // 9201 的 mxfp8 cube bound 用例 shape 级可走 ping-pong。
    ASSERT_TRUE(optiling::GetMxL0CPingpongEligibility(input, info).legacyTail);

    // 未显式声明走 ping-pong 模板（默认 false）时保持 master 上限 4：复用算子不被收敛波及。
    L1TilingDataCalculator calcNoCap(input, info, 64UL, 64UL, 256UL);
    ASSERT_TRUE(calcNoCap.Compute(L1TilingMode::DEFAULT));
    EXPECT_EQ(calcNoCap.GetOutput().stepKa_, 4UL);
    EXPECT_EQ(calcNoCap.GetOutput().stepKb_, 4UL);

    // 显式声明走 ping-pong 模板时：深度搜索到 8（stepK=4），9201 的 ping-pong 收敛将其压到 2。
    L1TilingDataCalculator calc(input, info, 64UL, 64UL, 256UL, 0UL, true);
    ASSERT_TRUE(calc.Compute(L1TilingMode::DEFAULT));
    const auto& l1 = calc.GetOutput();
    ASSERT_GT(l1.stepKa_, 0UL);
    ASSERT_GT(l1.stepKb_, 0UL);
    EXPECT_LE(l1.stepKa_, 2UL);
    EXPECT_LE(l1.stepKb_, 2UL);

    // 3510 同 shape 即使声明走 ping-pong 也不做 stepK 收敛：上限保持 4。
    info.npuArch = Ops::Base::DAV_3510;
    L1TilingDataCalculator calc3510(input, info, 64UL, 64UL, 256UL, 0UL, true);
    ASSERT_TRUE(calc3510.Compute(L1TilingMode::DEFAULT));
    EXPECT_EQ(calc3510.GetOutput().stepKa_, 4UL);
    EXPECT_EQ(calc3510.GetOutput().stepKb_, 4UL);
}

class QuantBatchMatmulV3StreamK960 : public testing::Test {
protected:
    void SetUp() override
    {
        platform.Init();
        raw = gert::TilingData::CreateCap(1024);
        workspace = gert::ContinuousVector::Create<size_t>(1);
        gert::StorageShape shape({16, 16}, {16, 16});
        holder = gert::TilingContextFaker()
                     .SetOpType("QuantBatchMatmulV3")
                     .NodeIoNum(1, 1)
                     .InputShapes({&shape})
                     .OutputShapes({&shape})
                     .NodeInputTd(0, ge::DT_INT8, ge::FORMAT_ND, ge::FORMAT_ND)
                     .NodeOutputTd(0, ge::DT_BF16, ge::FORMAT_ND, ge::FORMAT_ND)
                     .PlatformInfo(&platform)
                     .CompileInfo(&compileInfo)
                     .NodeAttrs({{"dtype", Ops::NN::AnyValue::CreateFrom<int64_t>(ge::DT_BF16)},
                                 {"transpose_x1", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                 {"transpose_x2", Ops::NN::AnyValue::CreateFrom<bool>(false)},
                                 {"group_size", Ops::NN::AnyValue::CreateFrom<int64_t>(0)}})
                     .TilingData(raw.get())
                     .Workspace(ToContinuousVector(workspace.get()))
                     .Build();
        ASSERT_NE(holder.GetContext<gert::TilingContext>(), nullptr);
        tiling = std::make_unique<QBMMV3StreamKTiling960>(holder.GetContext<gert::TilingContext>());
        auto& input = tiling->inputParams_;
        input.opName = "QuantBatchMatmulV3StreamK960";
        input.aFormat = input.bFormat = input.cFormat = ge::FORMAT_ND;
        input.aDtype = input.bDtype = ge::DT_INT8;
        input.cDtype = ge::DT_BF16;
        input.scaleDtype = ge::DT_UINT64;
        input.mSize = 256;
        input.nSize = 256;
        input.kSize = 8192;
        input.batchA = input.batchB = input.batchC = 1;
        input.isPerTensor = true;
        auto& info = tiling->compileInfo_;
        info.npuArch = NpuArch::DAV_9201;
        info.aicNum = info.aivNum = 32;
        info.l0aSize = info.l0bSize = 64 * 1024;
        info.l0cSize = 256 * 1024;
        info.l1Size = 512 * 1024;
        tiling->aicoreParams_.aicNum = 32;
        tiling->aicoreParams_.l0cSize = info.l0cSize;
    }

    std::unique_ptr<uint8_t[]> raw;
    std::unique_ptr<uint8_t[]> workspace;
    fe::PlatFormInfos platform;
    QuantBatchMatmulV3CompileInfo compileInfo{};
    gert::KernelRunContextHolder holder;
    std::unique_ptr<QBMMV3StreamKTiling960> tiling;
};

TEST_F(QuantBatchMatmulV3StreamK960, StreamKKeyUsesBlazeWithoutBatchOnBothArchitectures)
{
    using namespace QuantBatchMatmulV3Arch35TilingKey;
    tiling->inputParams_.transA = false;
    tiling->inputParams_.transB = true;
    for (auto arch : {NpuArch::DAV_9201, NpuArch::DAV_9202}) {
        tiling->compileInfo_.npuArch = arch;
        EXPECT_EQ(tiling->GetBatchMode(), static_cast<uint64_t>(TPL_WITHOUT_BATCH));
        EXPECT_EQ(tiling->GetKernelType(), static_cast<uint64_t>(TPL_VEC_EPILOGUE_STREAMK_WITH_MMAPI));
        EXPECT_EQ(tiling->GetApiLevel(), static_cast<uint64_t>(TPL_API_LEVEL_BLAZE));
        EXPECT_EQ(tiling->GetTilingKey(), GET_TPL_TILING_KEY(0UL, 1UL, static_cast<uint64_t>(TPL_WITHOUT_BATCH),
                                                             static_cast<uint64_t>(TPL_VEC_EPILOGUE_STREAMK_WITH_MMAPI),
                                                             static_cast<uint64_t>(TPL_API_LEVEL_BLAZE)));
    }
}

TEST_F(QuantBatchMatmulV3StreamK960, CapabilityRequiresMatchingCoresAndSingleBatch)
{
    EXPECT_TRUE(tiling->IsCapable());
    tiling->compileInfo_.aivNum = 64;
    EXPECT_FALSE(tiling->IsCapable());
    tiling->compileInfo_.aivNum = 32;
    tiling->inputParams_.batchC = 2;
    EXPECT_FALSE(tiling->IsCapable());
    tiling->inputParams_.batchC = 1;
    tiling->inputParams_.isPertoken = true;
    EXPECT_FALSE(tiling->IsCapable());
}

TEST_F(QuantBatchMatmulV3StreamK960, CapabilityAcceptsHif4PerGroupWithoutBatch)
{
    auto& input = tiling->inputParams_;
    // HIF4 per-group is the only enabled quant mode here, so IsCapable goes through the HIF4 branch.
    input.isPerTensor = false;
    input.isHif4PerGroup = true;
    EXPECT_FALSE(tiling->IsPertensorStreamKInput());
    EXPECT_EQ(tiling->compileInfo_.aicNum, tiling->compileInfo_.aivNum);
    EXPECT_EQ(input.batchC, 1U);
    EXPECT_TRUE(tiling->IsCapable());
    tiling->compileInfo_.aivNum = 64;
    EXPECT_FALSE(tiling->IsCapable());
    tiling->compileInfo_.aivNum = 32;
    input.batchC = 2;
    EXPECT_FALSE(tiling->IsCapable());
    input.batchC = 1;
    input.isHif4PerGroup = false;
    EXPECT_FALSE(tiling->IsCapable());
}

// U-F05: StreamK must stay selectable for HIF4 WeightNZ (still batchC == 1 only).
TEST_F(QuantBatchMatmulV3StreamK960, CapabilityAcceptsHif4WeightNz)
{
    auto& input = tiling->inputParams_;
    input.isPerTensor = false;
    input.isHif4PerGroup = true;
    input.bFormat = ge::FORMAT_FRACTAL_NZ;
    EXPECT_TRUE(tiling->IsCapable());
    tiling->compileInfo_.aivNum = 64;
    EXPECT_FALSE(tiling->IsCapable());
    tiling->compileInfo_.aivNum = tiling->compileInfo_.aicNum;
    input.batchC = 2;
    EXPECT_FALSE(tiling->IsCapable());
    input.batchC = 1;
    input.isHif4PerGroup = false;
    EXPECT_FALSE(tiling->IsCapable());
}

// U-F07: HIF4 NZ + FLOAT bias writes isBias/biasDtype/biasThreeDim into the StreamK tiling data.
TEST_F(QuantBatchMatmulV3StreamK960, Hif4WeightNzBiasWritesTilingDataFields)
{
    auto& input = tiling->inputParams_;
    input.aDtype = input.bDtype = Ops::NN::DT_HIFLOAT4;
    input.scaleDtype = input.perTokenScaleDtype = Ops::NN::DT_HIFLOAT4_SCALE;
    input.isPerTensor = false;
    input.isHif4PerGroup = true;
    input.bFormat = ge::FORMAT_FRACTAL_NZ;
    input.hasBias = true;
    input.biasDtype = ge::DT_FLOAT;
    input.batchBias = 1UL;
    ASSERT_EQ(tiling->DoLibApiTiling(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling->tilingData_.matmulTiling.isBias, 1);
    tiling->tilingDataSize_ = sizeof(tiling->tilingData_);
    tiling->SetTilingData();
    EXPECT_EQ(tiling->tilingData_.params.biasDtype, static_cast<uint32_t>(ge::DT_FLOAT));
    EXPECT_EQ(tiling->tilingData_.params.biasThreeDim, 0U);
    EXPECT_EQ(tiling->tilingData_.params.x1QuantMode, static_cast<uint32_t>(BasicQuantMode::HIF4_PERGROUP_MODE));
    EXPECT_EQ(tiling->tilingData_.params.x2QuantMode, static_cast<uint32_t>(BasicQuantMode::HIF4_PERGROUP_MODE));
    input.hasBias = false;
    ASSERT_EQ(tiling->DoLibApiTiling(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling->tilingData_.matmulTiling.isBias, 0);
}

TEST_F(QuantBatchMatmulV3StreamK960, TilingKeyUsesBlazeApiLevel)
{
    using namespace QuantBatchMatmulV3Arch35TilingKey;
    auto& input = tiling->inputParams_;
    for (bool transA : {false, true}) {
        for (bool transB : {false, true}) {
            input.transA = transA;
            input.transB = transB;
            EXPECT_EQ(tiling->GetApiLevel(), static_cast<uint64_t>(TPL_API_LEVEL_BLAZE));
            EXPECT_EQ(tiling->GetTilingKey(),
                      GET_TPL_TILING_KEY(static_cast<uint64_t>(transA), static_cast<uint64_t>(transB),
                                         static_cast<uint64_t>(TPL_WITHOUT_BATCH),
                                         static_cast<uint64_t>(TPL_VEC_EPILOGUE_STREAMK_WITH_MMAPI),
                                         static_cast<uint64_t>(TPL_API_LEVEL_BLAZE)));
        }
    }
}

TEST_F(QuantBatchMatmulV3StreamK960, FloatingBiasMustMatchScaleAndAccumulationDomain)
{
    auto& input = tiling->inputParams_;
    input.hasBias = true;
    for (auto dtype : {ge::DT_FLOAT, ge::DT_BF16}) {
        input.scaleDtype = input.biasDtype = dtype;
        EXPECT_TRUE(tiling->IsPostDequantBiasInput());
        EXPECT_TRUE(tiling->IsPertensorStreamKInput());
        input.biasDtype = ge::DT_FLOAT16;
        EXPECT_FALSE(tiling->IsPostDequantBiasInput());
        EXPECT_FALSE(tiling->IsPertensorStreamKInput());
    }
    input.aDtype = ge::DT_FLOAT8_E4M3FN;
    input.bDtype = ge::DT_HIFLOAT8;
    EXPECT_FALSE(tiling->IsPertensorStreamKInput());
    input.bDtype = ge::DT_FLOAT8_E5M2;
    input.scaleDtype = input.perTokenScaleDtype = input.biasDtype = ge::DT_FLOAT;
    input.isDoubleScale = true;
    EXPECT_TRUE(tiling->IsPostDequantBiasInput());
    EXPECT_TRUE(tiling->IsPertensorStreamKInput());
    input.aFormat = ge::FORMAT_FRACTAL_NZ;
    EXPECT_FALSE(tiling->IsPertensorStreamKInput());
}

TEST_F(QuantBatchMatmulV3StreamK960, PostDequantBiasRequiresAllSkSchedule)
{
    // 非 post-dequant bias 输入：调度不受限，任意 mnCnt 均可走入 SK。
    EXPECT_TRUE(tiling->IsAllSkScheduleSupported(1));
    EXPECT_TRUE(tiling->IsAllSkScheduleSupported(32));
    EXPECT_TRUE(tiling->IsAllSkScheduleSupported(4096));

    // post-dequant bias 输入：DP+SK 混合（mnCnt >= aicNum，DP tiles = mnCnt - mnCnt % aicNum
    // 非零）有精度问题，仅 all-SK（mnCnt < aicNum，DP tiles 恰为 0）放行。
    auto& input = tiling->inputParams_;
    input.hasBias = true;
    input.scaleDtype = input.biasDtype = ge::DT_FLOAT;
    EXPECT_TRUE(tiling->IsPostDequantBiasInput());
    EXPECT_FALSE(tiling->IsAllSkScheduleSupported(32));   // mnCnt == aicNum：DP tiles = 32。
    EXPECT_FALSE(tiling->IsAllSkScheduleSupported(4096)); // mnCnt > aicNum：混合调度。
    EXPECT_TRUE(tiling->IsAllSkScheduleSupported(31));    // mnCnt < aicNum：纯 all-SK。
    EXPECT_TRUE(tiling->IsAllSkScheduleSupported(1));

    // aicNum == 0 防护：post-dequant bias 下不误放行。
    tiling->compileInfo_.aicNum = 0;
    EXPECT_FALSE(tiling->IsAllSkScheduleSupported(1));
}

TEST_F(QuantBatchMatmulV3StreamK960, SplitKPartitionsCoverKAndStayWithinCoreCount)
{
    ASSERT_TRUE(tiling->CalcBasicBlockV2());
    const auto& sk = tiling->tilingData_.streamKTiling;
    EXPECT_GT(sk.kCnt, 1);
    EXPECT_GT(sk.singleCoreK, 0);
    EXPECT_EQ(sk.singleCoreK % 256, 0);
    EXPECT_GE(sk.singleCoreK * sk.kCnt, tiling->inputParams_.kSize);
    EXPECT_LT(sk.singleCoreK * (sk.kCnt - 1), tiling->inputParams_.kSize);
    EXPECT_LE(sk.usedCoreNum, tiling->compileInfo_.aicNum);
    ASSERT_TRUE(tiling->CalL1Tiling());
    EXPECT_GT(sk.kL1, 0);
    EXPECT_EQ(sk.kL1 % tiling->tilingData_.matmulTiling.baseK, 0);
    // At this shape the default bandwidth model favors the ASW schedule.
    EXPECT_FALSE(tiling->IsProfilingBetter());
    tiling->tilingData_.streamKTiling.kCnt = 1;
    EXPECT_FALSE(tiling->IsProfilingBetter());
}

TEST_F(QuantBatchMatmulV3StreamK960, WorkspaceAndSerializedDataMatchKernelContract)
{
    tiling->inputParams_.hasBias = true;
    tiling->inputParams_.biasDtype = ge::DT_INT32;
    ASSERT_EQ(tiling->DoLibApiTiling(), ge::GRAPH_SUCCESS);
    ASSERT_EQ(tiling->GetWorkspaceSize(), ge::GRAPH_SUCCESS);
    EXPECT_EQ(tiling->workspaceSize_, 24 * 1024 * 1024); // 16 MiB overhead + 32 FP32 256x256 tiles.
    tiling->tilingData_.streamKTiling.usedCoreNum = 24;
    tiling->tilingDataSize_ = sizeof(tiling->tilingData_);
    tiling->SetTilingData();
    ASSERT_EQ(tiling->PostTiling(), ge::GRAPH_SUCCESS);
    auto* context = holder.GetContext<gert::TilingContext>();
    EXPECT_EQ(context->GetBlockDim(), 24);
    EXPECT_EQ(context->GetScheduleMode(), 1U);
    EXPECT_EQ(context->GetRawTilingData()->GetDataSize(), sizeof(tiling->tilingData_));
    EXPECT_EQ(context->GetWorkspaceSizes(1)[0], tiling->workspaceSize_);
    const auto* data = static_cast<const DequantBmm::QuantBatchMatmulV3StreamKBasicAPITilingData*>(
        static_cast<const void*>(context->GetRawTilingData()->GetData()));
    EXPECT_EQ(data->matmulTiling.m, 256);
    EXPECT_EQ(data->matmulTiling.n, 256);
    EXPECT_EQ(data->matmulTiling.k, 8192);
    EXPECT_EQ(data->matmulTiling.isBias, 1);
    EXPECT_EQ(data->params.biasDtype, static_cast<uint32_t>(ge::DT_INT32));
    EXPECT_EQ(data->adaptiveSlidingWin.windowLen, 4);
    EXPECT_EQ(data->params.x2QuantMode, static_cast<uint32_t>(BasicQuantMode::PERTENSOR_MODE));
}

TEST_F(QuantBatchMatmulV3StreamK960, PostTilingRejectsUnalignedAndOversizedPayload)
{
    tiling->tilingDataSize_ = 1;
    EXPECT_EQ(tiling->PostTiling(), ge::GRAPH_PARAM_INVALID);
    tiling->tilingDataSize_ = 2048;
    EXPECT_EQ(tiling->PostTiling(), ge::GRAPH_PARAM_INVALID);
    EXPECT_EQ(holder.GetContext<gert::TilingContext>()->GetRawTilingData()->GetDataSize(), 0);
}
} // namespace
} // namespace optiling

static const auto kCasesDav9201 = GetParams("Dav9201");
static const auto kCasesDav9202 = GetParams("Dav9202");

INSTANTIATE_TEST_CASE_P(QUANTMM_DAV_9201, TestQuantBatchMatmulV3Tiling, testing::ValuesIn(kCasesDav9201));
INSTANTIATE_TEST_CASE_P(QUANTMM_DAV_9202, TestQuantBatchMatmulV3Tiling, testing::ValuesIn(kCasesDav9202));
