/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <vector>

#include "gtest/gtest.h"
#include "tikicpulib.h"
// tiling 结构体须先于算子入口定义。
#include "inplace_add_rms_norm_arch35_tiling.h"
#include "inplace_add_rms_norm_apt.cpp"

#if !defined(__CCE_AICORE__) || __CCE_AICORE__ != 310
#error "InplaceAddRmsNorm kernel tests must execute the Ascend 950 kernel branch"
#endif

namespace {
struct GmDeleter {
    void operator()(uint8_t* pointer) const { AscendC::GmFree(pointer); }
};
using GmBuffer = std::unique_ptr<uint8_t, GmDeleter>;

GmBuffer AllocateGm(size_t bytes) { return GmBuffer(reinterpret_cast<uint8_t*>(AscendC::GmAlloc(bytes))); }

class InplaceAddRmsNormKernel950 : public testing::Test {};

// 空归约（tiling key 5000）：各字段按 host 侧 TilingReduceEmpty 的切分规则给出，rowsPerCore 向上取整，尾核承接余数。
TEST_F(InplaceAddRmsNormKernel950, reduce_empty_writes_nan_rstd_only)
{
    struct Case {
        uint64_t rows;
        uint32_t cores;
        uint64_t rowsPerCore;
        uint64_t rowsPerTailCore;
        uint64_t tailCoreStartIndex;
        uint64_t rowsPerLoop;
    };
    // 单行、整块、UB 内尾轮、多核尾核、UB 容量限制下的多轮循环。
    const Case cases[] = {{1, 1, 1, 1, 0, 1},
                          {16, 1, 16, 16, 0, 16},
                          {19, 1, 19, 19, 0, 16},
                          {8193, 2, 4097, 4096, 1, 4096},
                          {130000, 2, 65000, 65000, 1, 61440}};
    constexpr size_t GUARD_ELEMENTS = 8;
    constexpr float SENTINEL = 12345.0f;
    constexpr size_t UNUSED_BUFFER_BYTES = 32;
    constexpr uint8_t UNUSED_SENTINEL = 0x5A;
    for (const auto& testCase : cases) {
        SCOPED_TRACE(testCase.rows);
        auto rstd = AllocateGm((testCase.rows + 2 * GUARD_ELEMENTS) * sizeof(float));
        auto unused = AllocateGm(5 * UNUSED_BUFFER_BYTES);
        auto workspace = AllocateGm(32);
        auto tiling = AllocateGm(sizeof(AddRMSNormRegbaseReduceEmptyTilingData));
        ASSERT_NE(rstd.get(), nullptr);
        ASSERT_NE(unused.get(), nullptr);
        ASSERT_NE(workspace.get(), nullptr);
        ASSERT_NE(tiling.get(), nullptr);
        auto* output = reinterpret_cast<float*>(rstd.get());
        std::fill_n(output, testCase.rows + 2 * GUARD_ELEMENTS, SENTINEL);
        std::fill_n(unused.get(), 5 * UNUSED_BUFFER_BYTES, UNUSED_SENTINEL);

        auto* tilingData = reinterpret_cast<AddRMSNormRegbaseReduceEmptyTilingData*>(tiling.get());
        *tilingData = {};
        tilingData->numRow = testCase.rows;
        tilingData->usedCoreNum = testCase.cores;
        tilingData->rowsPerCore = testCase.rowsPerCore;
        tilingData->rowsPerTailCore = testCase.rowsPerTailCore;
        tilingData->tailCoreStartIndex = testCase.tailCoreStartIndex;
        tilingData->rowsPerLoop = testCase.rowsPerLoop;

        auto* x1 = unused.get();
        auto* x2 = x1 + UNUSED_BUFFER_BYTES;
        auto* gamma = x2 + UNUSED_BUFFER_BYTES;
        auto* y = gamma + UNUSED_BUFFER_BYTES;
        auto* x = y + UNUSED_BUFFER_BYTES;
        auto* rstdData = reinterpret_cast<uint8_t*>(output + GUARD_ELEMENTS);
        ICPU_SET_TILING_KEY(5000);
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_RUN_KF(inplace_add_rms_norm, testCase.cores, x1, x2, gamma, y, rstdData, x, workspace.get(), tiling.get());

        for (uint64_t row = 0; row < testCase.rows; ++row) {
            ASSERT_TRUE(std::isnan(output[GUARD_ELEMENTS + row])) << "row=" << row;
        }
        for (size_t i = 0; i < GUARD_ELEMENTS; ++i) {
            EXPECT_EQ(output[i], SENTINEL) << "prefix guard=" << i;
            EXPECT_EQ(output[GUARD_ELEMENTS + testCase.rows + i], SENTINEL) << "suffix guard=" << i;
        }
        for (size_t i = 0; i < 5 * UNUSED_BUFFER_BYTES; ++i) {
            EXPECT_EQ(unused.get()[i], UNUSED_SENTINEL) << "unused buffer byte=" << i;
        }
    }
}

// 整行加载（tiling key 1000）：numCol=64、FLOAT16；覆盖单核多轮、多核整除与多核不整除末核余数分支，并校验输出保护区。
TEST_F(InplaceAddRmsNormKernel950, full_load_matches_reference)
{
    struct Case {
        uint64_t numRow;
        uint32_t cores;
        uint64_t blockFactor;
        uint64_t rowFactor;
    };
    const Case cases[] = {{4, 1, 4, 1}, {4, 2, 2, 2}, {5, 2, 3, 2}};
    constexpr uint64_t numCol = 64;
    constexpr float epsilon = 1e-6f;
    constexpr size_t HALF_GUARD_ELEMENTS = 16; // 32 字节对齐
    constexpr size_t FLOAT_GUARD_ELEMENTS = 8; // 32 字节对齐
    const half HALF_SENTINEL = static_cast<half>(123.5f);
    constexpr float FLOAT_SENTINEL = 12345.0f;
    for (const auto& testCase : cases) {
        const uint64_t numRow = testCase.numRow;
        const size_t xElements = numRow * numCol;
        SCOPED_TRACE(testCase.cores);
        SCOPED_TRACE(numRow);
        auto x1 = AllocateGm(xElements * sizeof(half));
        auto x2 = AllocateGm(xElements * sizeof(half));
        auto gamma = AllocateGm(numCol * sizeof(half));
        auto y = AllocateGm((xElements + 2 * HALF_GUARD_ELEMENTS) * sizeof(half));
        auto rstd = AllocateGm((numRow + 2 * FLOAT_GUARD_ELEMENTS) * sizeof(float));
        auto x = AllocateGm((xElements + 2 * HALF_GUARD_ELEMENTS) * sizeof(half));
        auto workspace = AllocateGm(32);
        auto tiling = AllocateGm(sizeof(AddRMSNormRegbaseRFullLoadTilingData));
        ASSERT_NE(x1.get(), nullptr);
        ASSERT_NE(x2.get(), nullptr);
        ASSERT_NE(gamma.get(), nullptr);
        ASSERT_NE(y.get(), nullptr);
        ASSERT_NE(rstd.get(), nullptr);
        ASSERT_NE(x.get(), nullptr);
        ASSERT_NE(workspace.get(), nullptr);
        ASSERT_NE(tiling.get(), nullptr);

        auto* yBuf = reinterpret_cast<half*>(y.get());
        auto* xBuf = reinterpret_cast<half*>(x.get());
        auto* rstdBuf = reinterpret_cast<float*>(rstd.get());
        std::fill_n(yBuf, xElements + 2 * HALF_GUARD_ELEMENTS, HALF_SENTINEL);
        std::fill_n(xBuf, xElements + 2 * HALF_GUARD_ELEMENTS, HALF_SENTINEL);
        std::fill_n(rstdBuf, numRow + 2 * FLOAT_GUARD_ELEMENTS, FLOAT_SENTINEL);

        std::vector<float> sumRef(xElements);
        std::vector<float> rstdRef(numRow);
        auto* x1Data = reinterpret_cast<half*>(x1.get());
        auto* x2Data = reinterpret_cast<half*>(x2.get());
        auto* gammaData = reinterpret_cast<half*>(gamma.get());
        for (size_t i = 0; i < xElements; ++i) {
            float a = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.25f;
            float b = static_cast<float>(static_cast<int>((i * 7) % 11) - 5) * 0.5f;
            x1Data[i] = static_cast<half>(a);
            x2Data[i] = static_cast<half>(b);
            sumRef[i] = static_cast<float>(x1Data[i]) + static_cast<float>(x2Data[i]);
        }
        for (uint64_t j = 0; j < numCol; ++j) {
            gammaData[j] = static_cast<half>(0.5f + 0.01f * static_cast<float>(j));
        }
        for (uint64_t row = 0; row < numRow; ++row) {
            float squareSum = 0.0f;
            for (uint64_t col = 0; col < numCol; ++col) {
                float value = sumRef[row * numCol + col];
                squareSum += value * value;
            }
            rstdRef[row] = 1.0f / std::sqrt(squareSum / static_cast<float>(numCol) + epsilon);
        }

        // numColAlign 按 32 字节数据块对齐，binAddQuotient 取不超过归约长度的最大 2 次幂的一半。
        auto* tilingData = reinterpret_cast<AddRMSNormRegbaseRFullLoadTilingData*>(tiling.get());
        *tilingData = {};
        tilingData->numRow = numRow;
        tilingData->numCol = numCol;
        tilingData->numColAlign = numCol;
        tilingData->blockFactor = testCase.blockFactor;
        tilingData->rowFactor = testCase.rowFactor;
        tilingData->binAddQuotient = numCol / 2;
        tilingData->epsilon = epsilon;
        tilingData->avgFactor = 1.0f / static_cast<float>(numCol);

        auto* yData = yBuf + HALF_GUARD_ELEMENTS;
        auto* xData = xBuf + HALF_GUARD_ELEMENTS;
        auto* rstdData = rstdBuf + FLOAT_GUARD_ELEMENTS;
        ICPU_SET_TILING_KEY(1000);
        AscendC::SetKernelMode(KernelMode::AIV_MODE);
        ICPU_RUN_KF(inplace_add_rms_norm, testCase.cores, x1.get(), x2.get(), gamma.get(),
                    reinterpret_cast<uint8_t*>(yData), reinterpret_cast<uint8_t*>(rstdData),
                    reinterpret_cast<uint8_t*>(xData), workspace.get(), tiling.get());

        for (uint64_t row = 0; row < numRow; ++row) {
            EXPECT_NEAR(rstdData[row], rstdRef[row], 2e-6f * rstdRef[row]) << "row=" << row;
            for (uint64_t col = 0; col < numCol; ++col) {
                size_t idx = row * numCol + col;
                float sum = sumRef[idx];
                // x、y 均以 FLOAT32 计算后一次舍入到 FLOAT16，期望值按同样的方式得到。
                EXPECT_EQ(static_cast<float>(xData[idx]), static_cast<float>(static_cast<half>(sum))) << "idx=" << idx;
                float yRef = sum * rstdRef[row] * static_cast<float>(gammaData[col]);
                EXPECT_NEAR(static_cast<float>(yData[idx]), yRef, 2e-3f * std::fabs(yRef) + 1e-4f) << "idx=" << idx;
            }
        }
        for (size_t i = 0; i < HALF_GUARD_ELEMENTS; ++i) {
            EXPECT_EQ(static_cast<float>(yBuf[i]), static_cast<float>(HALF_SENTINEL)) << "y prefix guard=" << i;
            EXPECT_EQ(static_cast<float>(yBuf[HALF_GUARD_ELEMENTS + xElements + i]), static_cast<float>(HALF_SENTINEL))
                << "y suffix guard=" << i;
            EXPECT_EQ(static_cast<float>(xBuf[i]), static_cast<float>(HALF_SENTINEL)) << "x prefix guard=" << i;
            EXPECT_EQ(static_cast<float>(xBuf[HALF_GUARD_ELEMENTS + xElements + i]), static_cast<float>(HALF_SENTINEL))
                << "x suffix guard=" << i;
        }
        for (size_t i = 0; i < FLOAT_GUARD_ELEMENTS; ++i) {
            EXPECT_EQ(rstdBuf[i], FLOAT_SENTINEL) << "rstd prefix guard=" << i;
            EXPECT_EQ(rstdBuf[FLOAT_GUARD_ELEMENTS + numRow + i], FLOAT_SENTINEL) << "rstd suffix guard=" << i;
        }
    }
}
} // namespace
