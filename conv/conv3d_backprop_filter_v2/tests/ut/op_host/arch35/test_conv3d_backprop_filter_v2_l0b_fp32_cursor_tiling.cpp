/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_conv3d_backprop_filter_v2_l0b_fp32_cursor_tiling.cpp
 * \brief fp32 L0B 装载源游标 (wrap 倒数计数) 的 host 侧 UT：与原取模规则逐条 load3d 比对源游标。
 *        本仓 op_host UT 源文件按 test_*_tiling.cpp 命名收集, 文件名中的 tiling 仅表示归属 op_host UT 目录。
 */
#include <cstdint>
#include <vector>
#include <gtest/gtest.h>
// 被测的游标函数与使用它的装载代码同处 conv_bp_filter_sub_func_load_l1_to_l0.h。host 侧 UT 用普通 g++ 编译该头文件：
// __aicore__ 属性在 host 侧为空；头文件在定义处按名字用到的模板与接口（不被 UT 实例化或调用）在此提供最小桩
#define __aicore__
template <typename T, typename U>
struct IsSameType {
    static constexpr bool value = false;
};
template <typename T>
struct IsSameType<T, T> {
    static constexpr bool value = true;
};
template <typename T>
struct LocalTensor {};
template <class Intf>
static inline uint64_t ShiftDivChannelSize(uint64_t a, uint32_t channelSize)
{
    return a >> 3; // fp32: channelSize = 8
}
template <class Intf>
static inline uint64_t ShiftCeilChannelSize(uint64_t a, uint32_t channelSize)
{
    return (a + 7) >> 3;
}
struct LoadDataRepeatParam {
    uint16_t repeatStride;
    uint8_t repeatTimes;
    uint8_t repeatMode;
    uint16_t dstStride;
};
inline void SetLoadDataRepeat(const LoadDataRepeatParam&) {}
constexpr uint8_t DOUBLE = 2;
#include "../../../../op_kernel/arch35/conv3d_backprop/impl/conv_bp_filter_sub_func_load_l1_to_l0.h"
#undef __aicore__

namespace {
using ConvolutionBackpropFunc::AdvanceL0bFp32Cursor;
using ConvolutionBackpropFunc::GetL0bFp32WrapCntInit;
using ConvolutionBackpropFunc::L0B_FP32_WRAP_CIN_THRESHOLD;

constexpr uint32_t FP32_CHANNEL_SIZE = 8; // fp32 的 dwTiling.channelSize (= k0)
constexpr uint32_t CIN_REPEAT_TWICE = 16; // singleCoreCin > 8 时 repeat 读 c0 / c1 各 8 个数
constexpr uint32_t CIN_REPEAT_ONCE = 8;   // singleCoreCin <= 8 时不跨 c1

// 改前规则（LoadL12L0bFp32 原实现）的逐条复刻：每条 load3d 后加 channelSize，对 hwK*channelSize 取模判断是否跳过
std::vector<uint32_t> LegacyLoadSeq(uint32_t kStartPtInit, uint32_t channelSize, uint32_t hwK, uint32_t singleCoreCin,
                                    uint32_t dstStride)
{
    std::vector<uint32_t> seq;
    uint32_t kStartPt = kStartPtInit;
    for (uint32_t i = 0; i < dstStride; ++i) {
        seq.push_back(kStartPt);
        kStartPt += channelSize;
        if (singleCoreCin > L0B_FP32_WRAP_CIN_THRESHOLD && kStartPt % (hwK * channelSize) == 0) {
            kStartPt += hwK * channelSize;
        }
    }
    return seq;
}

// 被测实现：倒数计数初值 + 游标推进，与 LoadL12L0bFp32 改后的循环一一对应
std::vector<uint32_t> NewLoadSeq(uint32_t kStartPtInit, uint32_t channelSize, uint32_t hwK, uint32_t singleCoreCin,
                                 uint32_t dstStride)
{
    std::vector<uint32_t> seq;
    uint32_t kStartPt = kStartPtInit;
    uint32_t wrapCount = GetL0bFp32WrapCntInit(kStartPtInit, channelSize, hwK, singleCoreCin);
    for (uint32_t i = 0; i < dstStride; ++i) {
        seq.push_back(kStartPt);
        AdvanceL0bFp32Cursor(kStartPt, wrapCount, channelSize, hwK * channelSize, hwK);
    }
    return seq;
}

// n-tile 级状态：对应 CalcParamsL12L0b 每个 n-tile 写入 ctx 的两项（fp32 装载路径），k-step 期间只读
struct TileCursorState {
    uint32_t kStartPtInit; // ctx.load3d_.kStartPt
    uint32_t wrapCntInit;  // ctx.l0bFp32WrapCntInit_
};

// 与 LoadL12L0bFp32 一一对应：每个 k-step 从 tile 级状态出发；循环中写 ctx.load3d_.kStartPt，结束后恢复初值；
// wrap 计数只用局部副本推进，不改写 ctx.l0bFp32WrapCntInit_
std::vector<uint32_t> LoadStepFromTileState(TileCursorState& ctx, uint32_t channelSize, uint32_t hwK,
                                            uint32_t dstStride)
{
    const uint32_t kStartPtInit = ctx.kStartPtInit;
    uint32_t kStartPt = kStartPtInit;
    uint32_t wrapCount = ctx.wrapCntInit;
    std::vector<uint32_t> seq;
    for (uint32_t i = 0; i < dstStride; ++i) {
        ctx.kStartPtInit = kStartPt;
        seq.push_back(ctx.kStartPtInit);
        AdvanceL0bFp32Cursor(kStartPt, wrapCount, channelSize, hwK * channelSize, hwK);
    }
    ctx.kStartPtInit = kStartPtInit; // 出口恢复，下一个 k-step 仍从初值出发
    return seq;
}

// 一个 k-step 内是否发生影响后续 load3d 的 wrap（跳转之后还有 load3d 要发）
bool HasEffectiveWrap(const std::vector<uint32_t>& seq, uint32_t channelSize)
{
    for (size_t i = 1; i < seq.size(); ++i) {
        if (seq[i] - seq[i - 1] != channelSize) {
            return true;
        }
    }
    return false;
}

TEST(Conv3DBackpropFilterV2L0bFp32Cursor, MatchesLegacyRuleOverReachableParams)
{
    // 初值由 CalcParamsL12L0b 得到：先对 hwK*n0 取余再除以 2，必为 channelSize 的整数倍
    uint64_t checked = 0;
    for (uint32_t channelSize : {FP32_CHANNEL_SIZE, uint32_t{16}}) {
        for (uint32_t hwK = 2; hwK <= 40; ++hwK) {
            for (uint32_t dstStride = 1; dstStride <= 40; ++dstStride) {
                for (uint32_t a = 0; a <= 4 * hwK + 4; ++a) {
                    uint32_t kStartPtInit = a * channelSize;
                    for (uint32_t singleCoreCin : {uint32_t{4}, CIN_REPEAT_ONCE, CIN_REPEAT_TWICE, uint32_t{32}}) {
                        EXPECT_EQ(NewLoadSeq(kStartPtInit, channelSize, hwK, singleCoreCin, dstStride),
                                  LegacyLoadSeq(kStartPtInit, channelSize, hwK, singleCoreCin, dstStride))
                            << "channelSize=" << channelSize << " hwK=" << hwK << " dstStride=" << dstStride
                            << " kStartPtInit=" << kStartPtInit << " singleCoreCin=" << singleCoreCin;
                        ++checked;
                    }
                }
            }
        }
    }
    EXPECT_GT(checked, 0);
}

TEST(Conv3DBackpropFilterV2L0bFp32Cursor, WrapOnlyAfterLastLoadWhenOneChannelGroup)
{
    // baseN=144（3x3 卷积核，一个通道组）：每个 k-step 9 条 load3d，hwK=9，只在第 9 条之后 wrap，不影响任何 load3d
    uint32_t hwK = 9;
    uint32_t dstStride = 9;
    EXPECT_EQ(GetL0bFp32WrapCntInit(0, FP32_CHANNEL_SIZE, hwK, CIN_REPEAT_TWICE), hwK);
    std::vector<uint32_t> seq = NewLoadSeq(0, FP32_CHANNEL_SIZE, hwK, CIN_REPEAT_TWICE, dstStride);
    std::vector<uint32_t> expected = {0, 8, 16, 24, 32, 40, 48, 56, 64};
    EXPECT_EQ(seq, expected);
    EXPECT_FALSE(HasEffectiveWrap(seq, FP32_CHANNEL_SIZE));
    EXPECT_EQ(seq, LegacyLoadSeq(0, FP32_CHANNEL_SIZE, hwK, CIN_REPEAT_TWICE, dstStride));
}

TEST(Conv3DBackpropFilterV2L0bFp32Cursor, WrapInsideStepWhenTwoChannelGroups)
{
    // baseN=128（2x2 卷积核，两个通道组）：每个 k-step 8 条 load3d，hwK=4，第 4 条之后 wrap
    uint32_t hwK = 4;
    uint32_t dstStride = 8;
    EXPECT_EQ(GetL0bFp32WrapCntInit(0, FP32_CHANNEL_SIZE, hwK, CIN_REPEAT_TWICE), hwK);
    std::vector<uint32_t> seq = NewLoadSeq(0, FP32_CHANNEL_SIZE, hwK, CIN_REPEAT_TWICE, dstStride);
    // 第 4 条之后：24 + 8 = 32，命中 wrap，再跳 hwK*channelSize = 32，到 64
    std::vector<uint32_t> expected = {0, 8, 16, 24, 64, 72, 80, 88};
    EXPECT_EQ(seq, expected);
    EXPECT_TRUE(HasEffectiveWrap(seq, FP32_CHANNEL_SIZE));
    EXPECT_EQ(seq, LegacyLoadSeq(0, FP32_CHANNEL_SIZE, hwK, CIN_REPEAT_TWICE, dstStride));
}

TEST(Conv3DBackpropFilterV2L0bFp32Cursor, FirstWrapOffsetWhenInitNotMultipleOfHwKChannelSize)
{
    // baseN=160（3x3 卷积核，第二个 N 块）：初值 8，hwK=9，每个 k-step 10 条 load3d，第 8 条之后 wrap
    uint32_t hwK = 9;
    uint32_t kStartPtInit = 8;
    uint32_t dstStride = 10;
    EXPECT_EQ(GetL0bFp32WrapCntInit(kStartPtInit, FP32_CHANNEL_SIZE, hwK, CIN_REPEAT_TWICE), 8);
    std::vector<uint32_t> seq = NewLoadSeq(kStartPtInit, FP32_CHANNEL_SIZE, hwK, CIN_REPEAT_TWICE, dstStride);
    // 第 8 条之后：64 + 8 = 72，命中 wrap，再跳 72，到 144
    std::vector<uint32_t> expected = {8, 16, 24, 32, 40, 48, 56, 64, 144, 152};
    EXPECT_EQ(seq, expected);
    EXPECT_TRUE(HasEffectiveWrap(seq, FP32_CHANNEL_SIZE));
    EXPECT_EQ(seq, LegacyLoadSeq(kStartPtInit, FP32_CHANNEL_SIZE, hwK, CIN_REPEAT_TWICE, dstStride));
}

TEST(Conv3DBackpropFilterV2L0bFp32Cursor, MultipleWrapsInOneStep)
{
    // 三个通道组：每个 k-step 27 条 load3d，hwK=9，第 9 条和第 18 条之后各 wrap 一次
    uint32_t hwK = 9;
    uint32_t dstStride = 27;
    std::vector<uint32_t> seq = NewLoadSeq(0, FP32_CHANNEL_SIZE, hwK, CIN_REPEAT_TWICE, dstStride);
    ASSERT_EQ(seq.size(), dstStride);
    EXPECT_EQ(seq[8], 64);
    EXPECT_EQ(seq[9], 144);
    EXPECT_EQ(seq[17], 208);
    EXPECT_EQ(seq[18], 288);
    EXPECT_EQ(seq, LegacyLoadSeq(0, FP32_CHANNEL_SIZE, hwK, CIN_REPEAT_TWICE, dstStride));
}

TEST(Conv3DBackpropFilterV2L0bFp32Cursor, NoWrapWhenSingleCoreCinNotGreaterThan8)
{
    // singleCoreCin <= 8：repeat 不跨 c1，没有需要跳过的数据，游标逐条加 channelSize
    uint32_t hwK = 9;
    uint32_t dstStride = 27;
    EXPECT_EQ(GetL0bFp32WrapCntInit(0, FP32_CHANNEL_SIZE, hwK, CIN_REPEAT_ONCE), 0);
    std::vector<uint32_t> seq = NewLoadSeq(0, FP32_CHANNEL_SIZE, hwK, CIN_REPEAT_ONCE, dstStride);
    for (uint32_t i = 0; i < dstStride; ++i) {
        EXPECT_EQ(seq[i], i * FP32_CHANNEL_SIZE);
    }
    EXPECT_FALSE(HasEffectiveWrap(seq, FP32_CHANNEL_SIZE));
    EXPECT_EQ(seq, LegacyLoadSeq(0, FP32_CHANNEL_SIZE, hwK, CIN_REPEAT_ONCE, dstStride));
}

TEST(Conv3DBackpropFilterV2L0bFp32Cursor, UnalignedInitNeverWraps)
{
    // 初值不是 channelSize 的整数倍（当前 tiling 规则下不可达，作为保护分支）：取模永不为 0，新实现返回 0
    uint32_t hwK = 3;
    for (uint32_t kStartPtInit : {uint32_t{1}, uint32_t{3}, uint32_t{7}, uint32_t{9}, uint32_t{19}}) {
        EXPECT_EQ(GetL0bFp32WrapCntInit(kStartPtInit, FP32_CHANNEL_SIZE, hwK, CIN_REPEAT_TWICE), 0);
        EXPECT_EQ(NewLoadSeq(kStartPtInit, FP32_CHANNEL_SIZE, hwK, CIN_REPEAT_TWICE, 12),
                  LegacyLoadSeq(kStartPtInit, FP32_CHANNEL_SIZE, hwK, CIN_REPEAT_TWICE, 12));
    }
}

TEST(Conv3DBackpropFilterV2L0bFp32Cursor, InitValueRangeAndInvalidParams)
{
    // 启用时初值在 [1, hwK] 之间
    for (uint32_t hwK = 2; hwK <= 40; ++hwK) {
        for (uint32_t a = 0; a < 4 * hwK; ++a) {
            uint32_t init = GetL0bFp32WrapCntInit(a * FP32_CHANNEL_SIZE, FP32_CHANNEL_SIZE, hwK, CIN_REPEAT_TWICE);
            EXPECT_GE(init, 1);
            EXPECT_LE(init, hwK);
        }
    }
    EXPECT_EQ(GetL0bFp32WrapCntInit(0, 0, 9, CIN_REPEAT_TWICE), 0);
    EXPECT_EQ(GetL0bFp32WrapCntInit(0, FP32_CHANNEL_SIZE, 0, CIN_REPEAT_TWICE), 0);
}

TEST(Conv3DBackpropFilterV2L0bFp32Cursor, AdvanceKeepsDisabledCountAtZero)
{
    // 不 wrap 时计数保持 0，游标只加 channelSize
    uint32_t kStartPt = 40;
    uint32_t wrapCount = 0;
    for (uint32_t i = 1; i <= 50; ++i) {
        AdvanceL0bFp32Cursor(kStartPt, wrapCount, FP32_CHANNEL_SIZE, 9 * FP32_CHANNEL_SIZE, 9);
        EXPECT_EQ(kStartPt, 40 + i * FP32_CHANNEL_SIZE);
        EXPECT_EQ(wrapCount, 0);
    }
}

TEST(Conv3DBackpropFilterV2L0bFp32Cursor, ConsecutiveKStepsReuseTileStateAndResetCursor)
{
    // 同一 n-tile 内连续多个 k-step：初值与 wrap 计数只在 CalcParamsL12L0b 算一次，每个 k-step 的装载序列
    // 都要与改前一致；k-step 结束后 ctx.load3d_.kStartPt 恢复为初值，ctx.l0bFp32WrapCntInit_ 不被改写
    struct Case {
        uint32_t kStartPtInit;
        uint32_t hwK;
        uint32_t singleCoreCin;
        uint32_t dstStride;
    };
    const Case cases[] = {
        {0, 9, CIN_REPEAT_TWICE, 9},  // baseN=144：只在最后一条 load3d 之后 wrap
        {0, 4, CIN_REPEAT_TWICE, 8},  // baseN=128：k-step 内部 wrap
        {8, 9, CIN_REPEAT_TWICE, 10}, // 第二个 N 块：首次 wrap 提前
        {0, 9, CIN_REPEAT_TWICE, 27}, // 一个 k-step 内 wrap 两次
        {0, 9, CIN_REPEAT_ONCE, 27},  // singleCoreCin <= 8：不 wrap
    };
    for (const Case& c : cases) {
        TileCursorState ctx = {c.kStartPtInit,
                               GetL0bFp32WrapCntInit(c.kStartPtInit, FP32_CHANNEL_SIZE, c.hwK, c.singleCoreCin)};
        const TileCursorState tileInit = ctx;
        const std::vector<uint32_t> expected = LegacyLoadSeq(c.kStartPtInit, FP32_CHANNEL_SIZE, c.hwK, c.singleCoreCin,
                                                             c.dstStride);
        for (uint32_t step = 0; step < 4; ++step) {
            EXPECT_EQ(LoadStepFromTileState(ctx, FP32_CHANNEL_SIZE, c.hwK, c.dstStride), expected)
                << "step=" << step << " kStartPtInit=" << c.kStartPtInit << " hwK=" << c.hwK
                << " singleCoreCin=" << c.singleCoreCin;
            EXPECT_EQ(ctx.kStartPtInit, tileInit.kStartPtInit) << "step=" << step;
            EXPECT_EQ(ctx.wrapCntInit, tileInit.wrapCntInit) << "step=" << step;
        }
    }
}

TEST(Conv3DBackpropFilterV2L0bFp32Cursor, NTileSwitchUsesOnlyCurrentTileState)
{
    // 切换 N 块：每个 n-tile 都重新执行 CalcParamsL12L0b 得到本块的初值与 wrap 计数，
    // 上一块启用（或不启用）的 wrap 不能沿用到下一块
    const uint32_t hwK = 9;
    const uint32_t dstStride = 27;
    // 第 1 块：wrap 启用，k-step 内 wrap 两次
    TileCursorState ctx = {0, GetL0bFp32WrapCntInit(0, FP32_CHANNEL_SIZE, hwK, CIN_REPEAT_TWICE)};
    std::vector<uint32_t> seq = LoadStepFromTileState(ctx, FP32_CHANNEL_SIZE, hwK, dstStride);
    EXPECT_TRUE(HasEffectiveWrap(seq, FP32_CHANNEL_SIZE));
    EXPECT_EQ(seq, LegacyLoadSeq(0, FP32_CHANNEL_SIZE, hwK, CIN_REPEAT_TWICE, dstStride));
    // 第 2 块：singleCoreCin <= 8，wrap 计数必须重新判为 0，装载位置逐条加 channelSize
    ctx = {72, GetL0bFp32WrapCntInit(72, FP32_CHANNEL_SIZE, hwK, CIN_REPEAT_ONCE)};
    EXPECT_EQ(ctx.wrapCntInit, 0);
    seq = LoadStepFromTileState(ctx, FP32_CHANNEL_SIZE, hwK, dstStride);
    EXPECT_FALSE(HasEffectiveWrap(seq, FP32_CHANNEL_SIZE));
    EXPECT_EQ(seq, LegacyLoadSeq(72, FP32_CHANNEL_SIZE, hwK, CIN_REPEAT_ONCE, dstStride));
    // 第 3 块：初值 8，wrap 再次启用，首次 wrap 在第 8 条 load3d 之后
    ctx = {8, GetL0bFp32WrapCntInit(8, FP32_CHANNEL_SIZE, hwK, CIN_REPEAT_TWICE)};
    EXPECT_EQ(ctx.wrapCntInit, 8);
    seq = LoadStepFromTileState(ctx, FP32_CHANNEL_SIZE, hwK, dstStride);
    EXPECT_TRUE(HasEffectiveWrap(seq, FP32_CHANNEL_SIZE));
    EXPECT_EQ(seq, LegacyLoadSeq(8, FP32_CHANNEL_SIZE, hwK, CIN_REPEAT_TWICE, dstStride));
}
} // namespace
