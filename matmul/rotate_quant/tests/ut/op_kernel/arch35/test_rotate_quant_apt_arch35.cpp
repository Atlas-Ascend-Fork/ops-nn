/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <memory>
#include "gtest/gtest.h"
#include "tikicpulib.h"

#define rotate_quant RQ_UT_ENTRY
#include "arch35/rotate_quant.cpp"
#undef rotate_quant

namespace {
using RotateQuantAptOpt::RotateQuantAptTilingData;
constexpr size_t GUARD = 32;
constexpr uint8_t SENTINEL = 0xa5;
constexpr size_t CLAMP_GROUP_SIZE = 32;
constexpr uint32_t L0B_SLOT_BYTES = 32 * 1024;
constexpr bool HIF4 = Blaze::Gemm::IsHif4<DTYPE_Y>();
constexpr bool PACKED = HIF4 || AscendC::IsSameType<DTYPE_Y, fp4x2_e2m1_t>::value;

struct GmDeleter {
    void operator()(uint8_t* ptr) const { AscendC::GmFree(ptr); }
};

auto Alloc(size_t bytes) { return std::unique_ptr<uint8_t, GmDeleter>(static_cast<uint8_t*>(AscendC::GmAlloc(bytes))); }

// Within alternating 64-value groups, reverse the four-value subgroups and double the input.
// This changes the E6M2 exponent and moves both levels of flag bits to opposite ends of the record.
uint32_t Subgroup(size_t group, size_t col) { return group % 2 == 0 ? col / 4 : 15 - col / 4; }

int InputMagnitude(size_t i)
{
    if constexpr (HIF4) {
        const size_t group = i / 64;
        const uint32_t sub = Subgroup(group, i % 64);
        constexpr int magnitudes[] = {7, 2, 2};
        return (sub < 3 ? magnitudes[sub] : 1) * (group % 2 == 0 ? 1 : 2);
    }
    return 1 + (i / 32) % 2;
}

// The grouped fixture covers rows [0, 3) and [3, 21) with groups 0 and 2. Group 1 is empty.
constexpr uint32_t FIRST_GROUP_ROWS = 3;
constexpr uint32_t COVERED_ROWS = 21;

void CheckOutputs(const uint8_t* y, size_t yBytes, const uint8_t* scale, size_t scaleBytes, uint32_t k,
                  uint32_t segments, bool perSegment, bool grouped)
{
    for (size_t i = 0; i < GUARD; ++i) {
        ASSERT_EQ(y[i], SENTINEL);
        ASSERT_EQ(y[GUARD + yBytes + i], SENTINEL);
        ASSERT_EQ(scale[i], SENTINEL);
        ASSERT_EQ(scale[GUARD + scaleBytes + i], SENTINEL);
    }
    y += GUARD;
    scale += GUARD;
    const uint32_t n = segments * k;
    const size_t blocksPerRow = n / 64;
    const size_t scaleBytesPerBlock = HIF4 ? 4 : 2;
    const size_t yBytesPerBlock = PACKED ? 32 : 64;
    constexpr std::array<std::array<uint8_t, 4>, 2> scales{{{0xc0, 0x01, 0x05, 0x00}, {0xc4, 0x80, 0x00, 0xa0}}};
    for (size_t block = 0; block < scaleBytes / scaleBytesPerBlock; ++block) {
        const size_t row = block / blocksPerRow;
        const size_t segment = (block % blocksPerRow) * 64 / k;
        const size_t group = grouped && row >= FIRST_GROUP_ROWS ? 2 : 0;
        const size_t matrix = group * (perSegment ? segments : 1) + (perSegment ? segment : 0);
        const bool untouched = grouped && row >= COVERED_ROWS;
        for (size_t i = 0; i < scaleBytesPerBlock; ++i) {
            uint8_t expected;
            if constexpr (HIF4) {
                // Multiplying by 2^matrix adds four per exponent step in E6M2.
                expected = scales[block % 2][i] + (i == 0 ? 4 * matrix : 0);
            } else {
                constexpr int emax = PACKED ? 2 : (AscendC::IsSameType<DTYPE_Y, fp8_e4m3fn_t>::value ? 8 : 15);
                expected = 127 - emax + i + matrix;
            }
            ASSERT_EQ(scale[block * scaleBytesPerBlock + i], untouched ? SENTINEL : expected) << block << ", " << i;
        }
        for (size_t i = 0; i < yBytesPerBlock; ++i) {
            uint8_t expected;
            if constexpr (HIF4) {
                expected = Subgroup(block, 2 * i) == 0 ? 0xf7 : 0xc4;
            } else {
                expected = PACKED ? 0xe6 : (i % 2 == 0 ? 0x78 : 0xf8);
            }
            if (matrix % 2 != 0) {
                expected ^= PACKED ? 0x88 : 0x80;
            }
            ASSERT_EQ(y[block * yBytesPerBlock + i], untouched ? SENTINEL : expected) << block << ", " << i;
        }
    }
}

void RunRotation(uint32_t m, uint32_t k, uint32_t segments, bool perSegment = false, int groupListType = -1,
                 bool applyClamp = false)
{
    const uint32_t n = segments * k;
    const size_t elements = static_cast<size_t>(m) * n;
    const size_t yBytes = PACKED ? elements / 2 : elements;
    const size_t scaleBytes = HIF4 ? elements / 64 * 4 : elements / 32;
    auto x = Alloc(elements * sizeof(DTYPE_X));
    const bool grouped = groupListType >= 0;
    const uint32_t matrices = (grouped ? 3 : 1) * (perSegment ? segments : 1);
    auto rotation = Alloc(matrices * k * k * sizeof(DTYPE_X));
    std::unique_ptr<uint8_t, GmDeleter> groups;
    if (grouped) {
        groups = Alloc(3 * sizeof(int64_t));
    }
    auto y = Alloc(yBytes + 2 * GUARD);
    auto scale = Alloc(scaleBytes + 2 * GUARD);
    auto tiling = Alloc(sizeof(RotateQuantAptTilingData));
    ASSERT_TRUE(x && rotation && y && scale && tiling && (!grouped || groups));

    std::unique_ptr<uint8_t, GmDeleter> alpha;
    if (applyClamp) {
        alpha = Alloc(sizeof(bfloat16_t));
        ASSERT_TRUE(alpha);
        *reinterpret_cast<bfloat16_t*>(alpha.get()) = static_cast<bfloat16_t>(0.5f);
    }
    auto* values = reinterpret_cast<DTYPE_X*>(x.get());
    for (size_t groupStart = 0; groupStart < elements; groupStart += CLAMP_GROUP_SIZE) {
        const size_t groupEnd = groupStart + CLAMP_GROUP_SIZE;
        int maxMagnitude = 0;
        if (applyClamp) {
            for (size_t i = groupStart; i < groupEnd; ++i) {
                maxMagnitude = std::max(maxMagnitude, InputMagnitude(i));
            }
        }
        for (size_t i = groupStart; i < groupEnd; ++i) {
            int value = InputMagnitude(i);
            // Doubling the group maxima makes alpha=0.5 restore the values used by CheckOutputs.
            if (applyClamp && value == maxMagnitude) {
                value *= 2;
            }
            values[i] = static_cast<DTYPE_X>(static_cast<float>(i % 2 == 0 ? value : -value));
        }
    }
    auto* rot = reinterpret_cast<DTYPE_X*>(rotation.get());
    std::fill_n(rot, matrices * k * k, static_cast<DTYPE_X>(0.0f));
    for (uint32_t matrix = 0; matrix < matrices; ++matrix) {
        const float diagonal = static_cast<float>(1U << matrix) * (matrix % 2 == 0 ? 1.0f : -1.0f);
        auto* rotMatrix = rot + matrix * k * k;
        const auto weight = static_cast<DTYPE_X>(k == 256 ? diagonal * 0.5f : diagonal);
        for (uint32_t i = 0; i < k; ++i) {
            rotMatrix[i * k + i] = weight;
            if (k == 256) {
                // The fixture repeats every 128 values. Each output now sums two different K tiles.
                const uint32_t pairedRow = (i + k / 2) % k;
                rotMatrix[pairedRow * k + i] = weight;
            }
        }
    }
    if (grouped) {
        ASSERT_GE(m, COVERED_ROWS);
        auto* list = reinterpret_cast<int64_t*>(groups.get());
        list[0] = FIRST_GROUP_ROWS;
        list[1] = groupListType == 0 ? FIRST_GROUP_ROWS : 0;
        list[2] = groupListType == 0 ? COVERED_ROWS : COVERED_ROWS - FIRST_GROUP_ROWS;
    }
    std::memset(y.get(), SENTINEL, yBytes + 2 * GUARD);
    std::memset(scale.get(), SENTINEL, scaleBytes + 2 * GUARD);

    RotateQuantAptTilingData data{};
    data.M = m;
    data.N = n;
    data.K = data.kL1 = data.nL1 = data.baseN = k;
    const uint32_t maxBaseK = L0B_SLOT_BYTES / (k * sizeof(DTYPE_X));
    data.baseK = std::min(k, maxBaseK);
    data.B = perSegment ? segments : 1;
    data.groupMode = grouped;
    data.groupNum = grouped ? 3 : 0;
    data.groupListType = grouped ? groupListType : 0;
    data.nKRatio = segments;
    data.baseM = 16384 / k;
    const uint32_t tileRows = perSegment ? m : m * segments;
    data.mL1 = grouped ? 16 : std::min(data.baseM, (tileRows + 15) / 16 * 16);
    data.tailML1 = grouped ? data.mL1 : (tileRows - 1) % data.mL1 + 1;
    data.axis = -1;
    data.roundMode = 4;
    data.hasAlpha = applyClamp;
    data.ubDB = 1;
    data.aivNumRatio = 1;
    std::memcpy(tiling.get(), &data, sizeof(data));
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    ICPU_SET_TILING_KEY(grouped ? 1 : 0);
    ICPU_RUN_KF(RQ_UT_ENTRY, 1, x.get(), rotation.get(), alpha.get(), groups.get(), y.get() + GUARD,
                scale.get() + GUARD, nullptr, tiling.get());
    CheckOutputs(y.get(), yBytes, scale.get(), scaleBytes, k, segments, perSegment, grouped);
}

#define RQ_TEST(suite, name) TEST(suite, name)
RQ_TEST(RQ_UT_SUITE, SingleGroup) { RunRotation(1, 64, 1); }
RQ_TEST(RQ_UT_SUITE, FullTileAndFiveGroupTail) { RunRotation(87, 64, 3); }
RQ_TEST(RQ_UT_SUITE, K128FullTileAndOneRowTail) { RunRotation(43, 128, 3); }
RQ_TEST(RQ_UT_SUITE, PerSegmentOddRowTail) { RunRotation(257, 64, 3, true); }
RQ_TEST(RQ_UT_SUITE, K256SharedAndPerSegmentRotation)
{
    RunRotation(22, 256, 3);
    RunRotation(65, 256, 3, true);
}
RQ_TEST(RQ_UT_SUITE, GroupedRotationWithEmptyGroupAndUntouchedSuffix)
{
    for (int type : {0, 1}) {
        RunRotation(23, 64, 3, false, type);
        RunRotation(23, 64, 3, true, type);
        RunRotation(23, 128, 3, true, type);
        RunRotation(23, 256, 3, false, type);
        RunRotation(23, 256, 3, true, type);
    }
}
RQ_TEST(RQ_UT_SUITE, ClampBeforeQuantization)
{
    if constexpr (HIF4) {
        GTEST_SKIP() << "Clamp is only supported for MX output";
    }
    RunRotation(3, 64, 1, false, -1, true);
    RunRotation(23, 256, 3, true, 0, true);
}
} // namespace
