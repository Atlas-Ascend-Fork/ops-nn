/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <array>
#include <algorithm>
#include <memory>
#include <vector>

#include "gtest/gtest.h"

#ifdef __CCE_KT_TEST__
#include <iostream>
#include <sstream>
#include <string>

#include "data_utils.h"
#include "string.h"
#include "tikicpulib.h"
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "blaze_kernel_stub.h"
#endif
#include "dual_level_quant_batch_matmul_tiling_key.h"
#include "arch35/dual_level_quant_batch_matmul.cpp"
#endif

#include <cstdint>

using namespace std;

template <int SOC_VERSION_TYPE, int SUB_SOC_VERSION_TYPE, int TEMPLATE_CUSTOM, int LEVEL1_QUANT_TYPE,
          int LEVEL0_QUANT_TYPE, bool TRANS_A, bool TRANS_B, bool HAS_BIAS, bool IS_WEIGHT_NZ>
__global__ __aicore__ void dual_level_quant_batch_matmul(GM_ADDR x1, GM_ADDR x2, GM_ADDR x1Level0Scale,
                                                         GM_ADDR x1Level1Scale, GM_ADDR x2Level0Scale,
                                                         GM_ADDR x2Level1Scale, GM_ADDR bias, GM_ADDR y,
                                                         GM_ADDR workspace, GM_ADDR tiling);

class TestDualLevelQuantBatchMatmul : public testing::Test {};

#if defined(__CCE_KT_TEST__) && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
namespace {
// Own CPU-debug GM buffers even when a numerical assertion fails.
struct GmDeleter {
    void operator()(uint8_t* address) const { AscendC::GmFree(address); }
};
using GmBuffer = std::unique_ptr<uint8_t, GmDeleter>;

GmBuffer AllocateGm(size_t bytes) { return GmBuffer(reinterpret_cast<uint8_t*>(AscendC::GmAlloc(bytes))); }

template <bool HasBias>
void RunBlazeCase(uint32_t m, uint32_t n, uint32_t k, uint32_t baseM, uint32_t baseN)
{
    const uint32_t groups = (k + 511U) / 512U;
    const uint32_t alignedK = (k + 63U) / 64U * 64U;
    const uint32_t alignedN = (n + 15U) / 16U * 16U;
    const size_t aBytes = static_cast<size_t>(m) * alignedK / 2U;
    const size_t bBytes = static_cast<size_t>(alignedN) * alignedK / 2U;
    const size_t saBytes = static_cast<size_t>(m) * alignedK / 32U;
    const size_t sbBytes = static_cast<size_t>(n) * alignedK / 32U;
    auto a = AllocateGm(aBytes);
    auto b = AllocateGm(bBytes);
    auto sa = AllocateGm(saBytes);
    auto sb = AllocateGm(sbBytes);
    auto scaleA = AllocateGm(static_cast<size_t>(m) * groups * sizeof(float));
    auto scaleB = AllocateGm(static_cast<size_t>(groups) * n * sizeof(float));
    auto bias = AllocateGm(n * sizeof(float));
    auto output = AllocateGm((static_cast<size_t>(m) * n + 16U) * sizeof(DTYPE_Y));
    auto tilingGm = AllocateGm(sizeof(DualLevelQuantBatchMatmulBasicTilingData));
    auto workspace = AllocateGm(1);
    ASSERT_TRUE(a && b && sa && sb && scaleA && scaleB && bias && output && tilingGm && workspace);
    // E2M1 code 2 is 1.0; identical values also fill the NZ physical padding.
    memset(a.get(), 0x22, aBytes);
    memset(b.get(), 0x22, bBytes);
    memset(sa.get(), 0x7f, saBytes); // E8M0 exponent 127 = 1.0
    memset(sb.get(), 0x7f, sbBytes);
    auto* s0a = reinterpret_cast<float*>(scaleA.get());
    auto* s0b = reinterpret_cast<float*>(scaleB.get());
    auto* biasValues = reinterpret_cast<float*>(bias.get());
    auto* y = reinterpret_cast<DTYPE_Y*>(output.get());
    for (uint32_t row = 0; row < m; ++row) {
        for (uint32_t group = 0; group < groups; ++group) {
            s0a[row * groups + group] = (row % 3U + 1U) * (group + 1U) * 0.25f;
        }
    }
    for (uint32_t group = 0; group < groups; ++group) {
        for (uint32_t col = 0; col < n; ++col) {
            s0b[group * n + col] = (col % 5U + 1U) * 0.125f;
        }
    }
    for (uint32_t col = 0; col < n; ++col) {
        biasValues[col] = static_cast<float>(col) * 0.25f;
    }
    std::fill(y, y + static_cast<size_t>(m) * n + 16U, static_cast<DTYPE_Y>(-128.0f));
    DualLevelQuantBatchMatmulBasicTilingData tiling{};
    tiling.mSize = m;
    tiling.nSize = n;
    tiling.kSize = k;
    tiling.mL1Size = baseM;
    tiling.nL1Size = baseN;
    tiling.kL1Size = 512U;
    tiling.level0GroupSize = 512U;
    tiling.hasBias = HasBias;
    tiling.usedCoreNum = 1U;
    tiling.mTailTile = tiling.nTailTile = 1U;
    memcpy(tilingGm.get(), &tiling, sizeof(tiling));
    auto wrapper = [](GM_ADDR x1, GM_ADDR x2, GM_ADDR s0a, GM_ADDR s1a, GM_ADDR s0b, GM_ADDR s1b, GM_ADDR bias,
                      GM_ADDR y, GM_ADDR workspaceAddr, GM_ADDR tilingAddr) {
        ::dual_level_quant_batch_matmul<DLQBMM_SOC_MIX_AIC_1_2, DLQBMM_DEFAULT, DLQBMM_TEMPLATE_CUBEBOUND,
                                        DLQBMM_QUANT_TYPE_MX, DLQBMM_QUANT_TYPE_PER_GROUP, false, true, HasBias, true>(
            x1, x2, s0a, s1a, s0b, s1b, bias, y, workspaceAddr, tilingAddr);
    };
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    ICPU_RUN_KF(wrapper, 1, a.get(), b.get(), scaleA.get(), sa.get(), scaleB.get(), sb.get(),
                HasBias ? bias.get() : nullptr, output.get(), workspace.get(), tilingGm.get());
    // Independent formula for A=B=1: each group contributes its true K length times both L0 scales.
    for (uint32_t row = 0; row < m; ++row) {
        for (uint32_t col = 0; col < n; ++col) {
            float expected = 0.0f;
            for (uint32_t group = 0; group < groups; ++group) {
                const uint32_t groupK = std::min(512U, k - group * 512U);
                expected += groupK * (s0a[row * groups + group] * s0b[group * n + col]);
            }
            if (HasBias) {
                expected += biasValues[col];
            }
            ASSERT_EQ(static_cast<float>(y[row * n + col]), static_cast<float>(static_cast<DTYPE_Y>(expected)))
                << "row=" << row << " col=" << col;
        }
    }
    for (uint32_t i = 0; i < 16U; ++i) {
        EXPECT_EQ(static_cast<float>(y[static_cast<size_t>(m) * n + i]), -128.0f);
    }
}
} // namespace

TEST_F(TestDualLevelQuantBatchMatmul, blazeMultipleGroupsAndSubtiles) { RunBlazeCase<true>(256, 256, 1024, 256, 256); }
#endif
