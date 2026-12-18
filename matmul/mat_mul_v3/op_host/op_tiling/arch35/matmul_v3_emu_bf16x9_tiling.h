/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file matmul_v3_emu_bf16x9_tiling.h
 * \brief FP32 emulated BF16x9 high-precision matmul tiling template (arch3510).
 *        AIV split -> wks GM -> AIC 9-mmad -> wks GM -> AIV merge (MIX 1:2).
 */
#pragma once

#include "matmul_v3_base_tiling_advanced.h"

namespace optiling {
namespace matmul_v3_advanced {

class MatMulV3EmuBf16x9Tiling : public MatMulV3BaseTiling {
public:
    MatMulV3EmuBf16x9Tiling(gert::TilingContext* context, MatMulTilingCfg& cfg) : MatMulV3BaseTiling(context, cfg) {};

    ~MatMulV3EmuBf16x9Tiling() override = default;

protected:
    bool IsCapable() override;

    ge::graphStatus DoOpTiling() override;

    uint64_t GetTilingKey() const override;

    ge::graphStatus GetTilingData(TilingResult& tiling) const override;

    std::vector<size_t> GetWorkspaceSize() const override;

    ge::graphStatus GetTilingDataProcess(MatMulEmuBf16x9TilingData& tilingData) const override;

private:
    // IsCapable routing floor: bf16x9 only for K >= ROUTE_MIN_K and min(M, N) >= ROUTE_MIN_MN,
    // smaller shapes fall through to the vector templates (TO_MUL / FMA_MUL)
    static constexpr uint64_t ROUTE_MIN_K = 256UL;
    static constexpr uint64_t ROUTE_MIN_MN = 64UL;
    // Tile geometry (rules on the emu kernel budgets, see
    // block_mmad_matmul_fp32_emu_bf16x9.h): 16-mult baseM/baseN/kL1, 16-mult baseK dividing kL1.
    //   L0C: ACC_COUNT fp32 buckets -> baseM*baseN*4B <= l0CSize
    //   L0A/L0B: COMPONENT_COUNT beat slots
    //        -> baseM*baseK*2B / baseK*baseN*2B <= l0ASize/l0BSize
    //   L1: (components x 2) segment slots
    //        -> 2*COMPONENT_COUNT*(baseM+baseN)*kL1*2B <= l1Size
    //   UB: prologue fp32+bf16 -> PROLOGUE_BYTES_PER_ELEM*max(baseM,baseN)*baseK <= ubSize
    // baseM/baseN cap: a larger tile leaves less L0/L1 room for baseK and kL1.
    static constexpr uint64_t TILE_CAP = 128UL;
    static constexpr uint64_t BASIC_BLOCK = 16UL;    // cube fractal edge of the tile geometry
    static constexpr uint64_t COMPONENT_COUNT = 3UL; // BF16 components per FP32 operand
    static constexpr uint64_t DOUBLE_BUFFER = 2UL;   // the gemm block double-buffers its L1 segment slots
    // L0C/acc bucket count of the lossless normalized split (the 9 mmads fold
    // into the scale buckets 1 / 2^8 / 2^16); must match the kernel
    // (ops-tensor common_utils.h MATMUL_FP32_EMU_BF16_WKS_ACC_COUNT).
    static constexpr uint64_t ACC_COUNT = 3UL;
    static constexpr uint64_t BF16_SIZE = 2UL;
    static constexpr uint64_t FP32_SIZE = 4UL;
    static constexpr uint64_t PROLOGUE_BYTES_PER_ELEM = 6UL;           // fp32 in + bf16 out
    static constexpr uint64_t BASEK_MAX = 64UL;                        // L0 beat cap (3 resident slots per side)
    static constexpr uint64_t BASEK_ALIGN_BYTES = 256UL;               // baseK floor alignment (256B of bf16)
    static constexpr uint64_t BASEK_CANDIDATES[] = {64UL, 32UL, 16UL}; // baseK ladder below the alignment
    static constexpr uint64_t STEPK_MAX = 8UL;                         // ASWT stepK cap (CalL1Tiling maxStepK)
    static constexpr uint64_t KL1_MAX = 128UL;  // larger kL1 adds L1 and copy pressure for little gain
    static constexpr uint64_t KSPLIT_MAX = 8UL; // K group cap of the split-K schedule
    static constexpr uint64_t
        SINGLE_CORE_K_MIN = 512UL; // L0C chunk floor in K elements (below it the chunk count dominates the error)
    static constexpr uint64_t SINGLE_CORE_K_MAX = 4096UL; // L0C chunk cap (2*sqrt(groupK) rounded up, see CalcSingleKT)
    // Optimal chunk length is CHUNK_K_FACTOR*sqrt(groupK): compared as
    // singleCoreK^2 < CHUNK_K_FACTOR^2 * groupK to stay in integers.
    static constexpr uint64_t CHUNK_K_FACTOR = 2UL;
    static constexpr uint64_t ACC_CNT_MAX = 8UL; // interleaved GM chains per (bucket, group, tile), long chains only
    static constexpr uint64_t ACC_CNT_HALVING = 2UL; // accCnt halves while the acc region exceeds its cap
    // accCnt ladder: the chain-count gain only pays off for long chains, so
    // accCnt steps up with the chunk count of a K group (2 / 4 / 8 chains).
    static constexpr uint64_t ACC_CNT_CHUNKS_2 = 16UL;
    static constexpr uint64_t ACC_CNT_CHUNKS_4 = 32UL;
    static constexpr uint64_t ACC_CNT_CHUNKS_8 = 64UL;
    static constexpr uint64_t ACC_REGION_MAX = 64UL * 1024UL * 1024UL; // accumulator region (= merge traffic) cap
    static constexpr uint64_t WORKSPACE_ALIGN = 512UL;
    // Merge row strips per output tile; must match the kernel
    // (ops-tensor common_utils.h MATMUL_FP32_EMU_BF16_WKS_STRIPS_PER_TILE).
    static constexpr uint64_t MERGE_STRIPS_PER_TILE = 2UL;

    // Tile geometry.
    uint64_t baseM_ = 0;
    uint64_t baseN_ = 0;
    uint64_t kL1_ = 0;           // K per L1 segment (one GM -> L1 load) = baseK * stepK
    uint64_t baseK_ = BASEK_MAX; // K per L0 beat (L1 -> L0A/L0B)
    uint64_t stepK_ = 1UL;       // L0 beats per L1 segment = kL1 / baseK
    // Work-unit decode quantities of the kernel scheduler (host-precomputed and
    // passed as-is, the ops-tensor BlockSchedulerMatmulFp32EmuBf16 params): tile
    // counts and tails, K split, L0C chunk schedule, workspace strides/bases.
    uint64_t mCnt_ = 0;           // output tiles along M = ceil(M/baseM)
    uint64_t nCnt_ = 0;           // output tiles along N = ceil(N/baseN)
    uint64_t kCnt_ = 0;           // K segments = ceil(K/kL1)
    uint64_t mTail_ = 0;          // rows of the last M tile (baseM when M divides)
    uint64_t nTail_ = 0;          // columns of the last N tile (baseN when N divides)
    uint64_t kTail_ = 0;          // K of the last segment (kL1 when K divides)
    uint64_t kLen_ = 0;           // kL1 segments per K group
    uint64_t kLastLen_ = 0;       // kL1 segments of the last K group (may be shorter)
    uint64_t gCnt_ = 0;           // K groups
    uint64_t accCnt_ = 1UL;       // interleaved GM chains, exact (TwoSum) merge
    uint64_t singleKT_ = 1UL;     // kL1 segments per L0C chunk = singleCoreK / kL1 (before the group clamp)
    uint64_t chunkSegs_ = 0;      // singleKT clamped to kLen
    uint64_t chunkCount_ = 0;     // L0C chunks of a full group
    uint64_t lastChunkSegs_ = 0;  // singleKT clamped to kLastLen
    uint64_t lastChunkCount_ = 0; // L0C chunks of the last group
    uint64_t teA_ = 0;            // elements per A component tile = baseM*kL1
    uint64_t teB_ = 0;            // elements per B component tile = kL1*baseN
    uint64_t teC_ = 0;            // elements per acc tile = baseM*baseN
    uint64_t gSpan_ = 0;          // fp32 elements per (chain, group) = mCnt*nCnt*teC
    uint64_t chainSpan_ = 0;      // fp32 elements per chain = gCnt*gSpan
    uint64_t compStrideA_ = 0;    // bf16 elements between A components = mCnt*kCnt*teA
    uint64_t compStrideB_ = 0;    // bf16 elements between B components = kCnt*nCnt*teB
    uint64_t stripRows_ = 0;      // rows of one merge strip = baseM/MERGE_STRIPS_PER_TILE
    uint64_t stripElems_ = 0;     // fp32 elements per merge strip = stripRows*baseN
    uint64_t lastStrip0Rows_ = 0; // rows of the last M tile's first strip
    uint64_t lastStrip1Rows_ = 0; // rows of the last M tile's second strip (0 when the tile is <= stripRows)
    uint64_t offA0_ = 0;          // A component-0 region base (bf16 elements)
    uint64_t offB0_ = 0;          // B component-0 region base (bf16 elements)
    uint64_t offAcc0_ = 0;        // scale bucket 0 region base (fp32 elements)
    uint64_t offAcc1_ = 0;        // scale bucket 1 region base (fp32 elements)
    uint64_t offAcc2_ = 0;        // scale bucket 2 region base (fp32 elements)
    uint64_t workspaceBytes_ = 0UL;

    void PickTileMN();
    uint64_t PickBaseK() const;
    uint64_t PickKL1(uint64_t baseK) const;
    void CalcLayout();
    void CalcSingleKT();
    void CalcChunkSchedule();
    void CalcAccOffsets();
    uint64_t CalcAccCnt() const;
    uint64_t CalcWorkspaceBytes() const;
};

} // namespace matmul_v3_advanced
} // namespace optiling
