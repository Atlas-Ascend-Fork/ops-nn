/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once
#include "kernel_operator.h"

namespace FastArch35 {
using namespace AscendC;

// 'packed' means the GM matrix is already [outer, K]: A or transposed B.
// Otherwise perform the transpose in the L1 -> L0 load.
template <typename T, bool packed>
__aicore__ inline void CopyMatrix(const LocalTensor<T>& l1, const GlobalTensor<T>& src, uint32_t outer, uint32_t k,
                                  uint32_t stride)
{
    Nd2NzParams p{};
    p.ndNum = 1;
    p.nValue = packed ? outer : k;
    p.dValue = packed ? k : outer;
    p.srcDValue = stride;
    p.dstNzC0Stride = (p.nValue + 15) & ~15U;
    p.dstNzNStride = 1;
    DataCopy(l1, src, p);
}

template <typename T, bool packed>
__aicore__ inline void LoadPanel(const LocalTensor<T>& dst, const LocalTensor<T>& src, uint32_t outer, uint32_t k)
{
    constexpr uint32_t c0 = 32 / sizeof(T);
    // Round the physical L1/L0 panels only. MMAD and Fixpipe use the logical sizes.
    k = (k + 15) & ~15U;
    outer = (outer + 15) & ~15U;
    LoadData2DParamsV2 p{};
    p.mStep = (packed ? outer : k) / 16;
    p.kStep = (packed ? k : outer) / c0;
    p.srcStride = (packed ? outer : k) / 16;
    p.dstStride = outer / 16;
    p.ifTranspose = !packed;
    LoadData(dst, src, p);
}

template <typename T, bool transA, bool transB, bool singlePanel, bool grid = false, bool oneWave = false>
__aicore__ inline void RunTiles(GM_ADDR a, GM_ADDR b, GM_ADDR c, const BatchMatMulFastTilingData& t)
{
    const uint32_t tileM = grid ? t.gridSize : t.m;
    const uint32_t fullN = t.n;
    const uint32_t k = t.k;
    const uint32_t blocks = GetBlockNum();
    const uint32_t tasks = t.tasks;
    // Each L1 slot holds two panels of up to 32 KiB.
    constexpr uint32_t matrix = 128 * 128;
    constexpr uint32_t halfL0 = 32768 / sizeof(T);
    GlobalTensor<T> ga;
    GlobalTensor<T> gb;
    GlobalTensor<T> gc;
    ga.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(a));
    gb.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(b));
    gc.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(c));
    if (!oneWave && t.bypassL2) {
        ga.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
        gb.SetL2CacheHint(AscendC::CacheMode::CACHE_MODE_DISABLE);
    }
    // With one panel per task MTE2 can run four tasks ahead. Keep the
    // two L0 slots independent so MTE1 can consume L1 in issue order.
    constexpr uint32_t depth = singlePanel && !oneWave ? 4 : 2;
    LocalTensor<T> l1{TPosition::A1, 0, 2 * depth * halfL0};
    LocalTensor<T> la{TPosition::A2, 0, 2 * halfL0};
    LocalTensor<T> lb{TPosition::B2, 0, 2 * halfL0};
    LocalTensor<float> lc{TPosition::CO1, 0, matrix};

    DataCopyCO12DstParams store{};
    store.dstStride = fullN;
    store.nz2ndEn = true;
    // Unit flags order the final MMAD and Fixpipe on a single L0C slot.
    constexpr uint32_t partial = 2;
    constexpr uint32_t finalPanel = 3;
    store.unitFlag = finalPanel;
    if constexpr (IsSameType<T, bfloat16_t>::value) {
        store.quantPre = QuantMode_t::F322BF16;
    }
    SetFixpipeNz2ndFlag(1, 1, 1);
    MmadParams mm{};
    mm.disableGemv = true;
    // The full-load key launches exactly one block per task.
    uint32_t panel = 0;
    for (uint32_t task = GetBlockIdx(); oneWave || task < tasks; task += blocks) {
        uint32_t batch = task;
        uint32_t row = 0;
        uint32_t col = 0;
        uint32_t n = fullN;
        uint32_t m = tileM;
        uint32_t stepK = singlePanel ? k : t.panelK;
        if constexpr (grid) {
            // The grid is restricted to complete, untransposed square tiles.
            const uint32_t cols = fullN / m;
            col = (task % cols) * m;
            row = ((task / cols) % (t.m / m)) * m;
            batch = task / (cols * (t.m / m));
            n = m;
        } else if (task >= t.whole) {
            const uint32_t stripe = (task - t.whole) % t.stripes;
            batch = t.whole + (task - t.whole) / t.stripes;
            stepK = singlePanel ? k : t.stripeK;
            if (!singlePanel && t.stripes == FAST_BATCH_ROW_TILES) {
                // Four equal tiles in the upper rows, then three covering the lower rows.
                const uint32_t top = t.m == 128 ? 80 : 32;
                row = stripe < 4 ? 0 : top;
                m = stripe < 4 ? top : t.m - top;
                col = stripe < 4 ? stripe * 32 : (stripe - 4) * 48;
                n = stripe < 4 || stripe + 1 == FAST_BATCH_ROW_TILES ? 32 : 48;
            } else {
                col = stripe * t.width;
                n = stripe + 1 == t.stripes ? fullN - col : t.width;
            }
        }
        const uint32_t alignedM = (m + 15) & ~15U;
        mm.m = m;
        store.mSize = m;
        store.srcStride = alignedM;
        store.nSize = n;
        mm.n = n;
        for (uint32_t start = 0; singlePanel || start < k; start += stepK, ++panel) {
            const uint32_t len = singlePanel ? k : (k - start < stepK ? k - start : stepK);
            const uint32_t ping = panel & 1;
            // L0A and L0B are reused after two panels. L1 can have a longer queue.
            const bool nextTask = task + blocks < tasks;
            const bool nextTwoTasks = task + 2 * blocks < tasks;
            const bool reuseL0 = !oneWave && (nextTwoTasks ||
                                              (!singlePanel && (start + 2 * stepK < k ||
                                                                (nextTask && (start + stepK < k || t.stripeK < k)))));
            const bool reuseL1 = !oneWave && (singlePanel ? task + depth * blocks < tasks : reuseL0);
            const uint32_t slot = panel % depth;
            auto a1 = l1[slot * 2 * halfL0];
            auto b1 = l1[slot * 2 * halfL0 + halfL0];
            auto a2 = la[ping * halfL0];
            auto b2 = lb[ping * halfL0];
            if (panel >= depth) {
                WaitFlag<HardEvent::MTE1_MTE2>(slot);
            }
            const uint64_t aOffset = static_cast<uint64_t>(batch) * t.pitchA +
                                     (transA ? start * t.m + row : row * k + start);
            const uint32_t bOffset = batch * fullN * k + (transB ? col * k + start : start * fullN + col);
            CopyMatrix<T, !transA>(a1, ga[aOffset], m, len, transA ? t.m : k);
            SetFlag<HardEvent::MTE2_MTE1>(2 * slot);
            CopyMatrix<T, transB>(b1, gb[bOffset], n, len, transB ? k : fullN);
            SetFlag<HardEvent::MTE2_MTE1>(2 * slot + 1);
            if (panel >= 2) {
                WaitFlag<HardEvent::M_MTE1>(ping);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(2 * slot);
            LoadPanel<T, !transA>(a2, a1, alignedM, len);
            WaitFlag<HardEvent::MTE2_MTE1>(2 * slot + 1);
            LoadPanel<T, transB>(b2, b1, n, len);
            SetFlag<HardEvent::MTE1_M>(ping);
            if (reuseL1) {
                SetFlag<HardEvent::MTE1_MTE2>(slot);
            }
            WaitFlag<HardEvent::MTE1_M>(ping);
            mm.unitFlag = start + stepK >= k ? finalPanel : partial;
            mm.k = len;
            mm.cmatrixInitVal = (start == 0);
            Mmad(lc, a2, b2, mm);
            if (reuseL0) {
                SetFlag<HardEvent::M_MTE1>(ping);
            }
            if constexpr (singlePanel) {
                ++panel;
                break;
            }
        }
        DataCopy(gc[(batch * t.m + row) * fullN + col], lc, store);
        if constexpr (oneWave) {
            break;
        }
    }
    PipeBarrier<PIPE_ALL>();
}

template <typename T, bool transA, bool transB>
__aicore__ inline void Run(GM_ADDR a, GM_ADDR b, GM_ADDR c, const BatchMatMulFastTilingData& t)
{
    constexpr bool bf16 = IsSameType<T, bfloat16_t>::value;
    if constexpr (!transA && !transB) {
        if (t.gridSize) {
            RunTiles<T, false, false, bf16, true>(a, b, c, t);
            return;
        }
    }
    if (bf16 || t.panelK == t.k) {
        RunTiles<T, transA, transB, true>(a, b, c, t);
    } else {
        RunTiles<T, transA, transB, false>(a, b, c, t);
    }
}
} // namespace FastArch35
