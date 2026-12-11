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
 * \file modulate_grad.cpp
 * \brief modulate_grad kernel for arch35 (ascend950, regbase path)
 */

#include "kernel_operator.h"
#include <type_traits>
#include "modulate_grad_struct.h"
#include "modulate_grad_regbase_tiling_key.h"

namespace AscendC {
template <typename T, uint8_t tilingStrategy, bool isScale, bool isShift>
class ModulateGradKernel {
private:
    static constexpr uint32_t MAX_TILE_LENGTH = 12 * 1024 / sizeof(T);
    static constexpr uint32_t COMPUTE_CHUNK = 2048;
    // Fast tile path constants: one vector repeat covers 256B (64 fp32), and the
    // broadcast scale pattern is one full repeat (256B = M padded rows).
    static constexpr uint32_t FAST_REPEAT_ELEMS = 64;
    static constexpr uint32_t FAST_MAX_D = 64;
    // D==1 flat tiles hold whole rows of fp32 data, so the row count is set by the UB
    // budget instead of the 32B row-pitched MAX_TILE_LENGTH.
    static constexpr uint32_t FLAT_ONE_D_ROWS = 6144;
    // Multi-batch tile: fp32 elements per tile-sized working buffer. Batches whose L*D is
    // small are packed many per tile so DMA and vector instructions are paid per tile, not
    // per batch. The batch count of a tile is also bounded by the UB budget: the per-batch
    // buffers (scale, sums, results) grow with it.
    static constexpr uint32_t BATCH_TILE_FLOATS = 6144;
    static constexpr uint32_t BATCH_TILE_BUDGET_BYTES = 176u * 1024u;
    // A pure copy streams the tensors through two such buffers per queue.
    static constexpr uint32_t COPY_CHUNK_BYTES = 40u * 1024u;

    // GlobalTensor
    GlobalTensor<T> inputGm_, gradOutputGm_, scaleGm_;
    GlobalTensor<T> gradInputGm_, gradScaleGm_, gradShiftGm_;
    GlobalTensor<float> wsGm_;

    // QUEUE
    TPipe pipe;

    TQue<TPosition::VECIN, 1> inputQueue_;
    TQue<TPosition::VECIN, 1> gradOutputQueue_;
    TQue<TPosition::VECIN, 1> scaleQueue_;

    TQue<TPosition::VECOUT, 1> gradInputQueue_;

    // fp32 accumulators and cast scratch (dtype-aware addressing with fp32 internal
    // compute for 2-byte dtypes, matching the documented upcast semantics)
    TBuf<TPosition::VECCALC> accScaleF_;
    TBuf<TPosition::VECCALC> accShiftF_;
    TBuf<TPosition::VECCALC> scaleF_;
    TBuf<TPosition::VECCALC> gradOutF_;
    TBuf<TPosition::VECCALC> inputF_;
    TBuf<TPosition::VECCALC> prodF_;
    TBuf<TPosition::VECCALC> castOutScaleT_;
    TBuf<TPosition::VECCALC> castOutShiftT_;
    TBuf<TPosition::VECCALC> goT_, inT_, giT_, scaleT_, sumsF_, sumsT_, reduceF_;

    // 分块参数
    uint64_t B_, L_, D_;
    // 有效策略与存在性以 tiling 运行时标志为准(模板参数用于变体选择/ABI 绑定;
    // 在线编译若误选变体,运行时标志仍保证正确路由与缺席参数不被读写)。
    bool splitByD_ = false;
    bool has_scale_ = false;
    bool has_shift_ = false;
    uint32_t coresPerB_, formerNum_, formerLength_;
    uint32_t tailNum_, tailLength_, maxRowsPerTile_;
    // L-split (lSplit_ > 1): rows [lBegin_, lEnd_) of every batch belong to this core;
    // per-core partial sums meet in the workspace after SyncAll.
    uint32_t lSplit_ = 1;
    uint32_t lBegin_ = 0;
    uint32_t lEnd_ = 0;
    uint32_t wsStrideRows_ = 0;
    // Multi-batch tile geometry: btNb_ consecutive batches per tile, each keeping its L rows.
    // btPitchF_ is the fp32 row pitch; the raw row of a 2-byte tile holds twice as many
    // elements in the same number of bytes, so casts keep the row boundaries.
    bool batchTile_ = false;
    uint32_t btNb_ = 0;
    uint32_t btPitchF_ = 0;
    // D==1 batch tiles: btSlot_ rows of 8 consecutive elements per batch.
    bool btFlat_ = false;
    uint32_t btSlot_ = 0;
    // Contiguous batch tiles (fp32, 2 <= D <= 8): a batch is L*D contiguous floats, so
    // every tensor is copied as one DMA block per batch. btSlot_ is then the number of
    // 32B words per batch slot.
    bool btContig_ = false;
    uint32_t ctRegs_ = 0;
    uint32_t ctKs_ = 0;
    uint32_t ctRes_ = 0;
    uint32_t ctN2_ = 0;
    uint32_t ctLev2_ = 0;
    uint32_t ctLev4_ = 0;
    uint64_t ctMask_[8][8];
    uint64_t ctMask1_[8];
    TBuf<TPosition::VECCALC> colT_, scT_, resT_, levT_, rowT_, tmpF_;

    // Elements of one buffer of the pure-copy queues (0: row-sized queue tiles).
    uint32_t copyChunkElems_ = 0;

    // 当前核心处理的相关参数
    uint32_t coreId_, b_index_, d_start_, totalD_, totalcutD_;
    uint32_t currentL_, currentD_, len_, num, cores_;
    uint32_t b_start, tileNumB_, rowBytes, alignedRowBytes;
    uint8_t rowPadElements;
    bool isDOverflow;
    // Small-d tall-thin tiles (rows*64 elems fit few vector repeats) process the
    // whole L-tile flat instead of one Kahan chain per row.
    bool fastTilePath_ = false;
    // Rows and floats of the fast tile broadcast pattern (see BroadcastMulScale).
    uint32_t fastPatRows_ = 1;
    uint32_t fastPatElems_ = FAST_REPEAT_ELEMS;
    // D==1 tall-thin: the per-core L range is contiguous in GM, so copies go as
    // one flat block per tile and reductions use the hardware ReduceSum.
    bool flatOneD_ = false;
    float flatScale0_ = 0.0f;
    uint32_t tileLIndex = 0;
    uint32_t tileDIndex = 0;
    uint32_t tileBIndex = 0;
    // D分块参数
    uint32_t tileNumD_;
    uint32_t lastTileLengthD_;
    uint32_t d_size;
    // L分行参数
    uint32_t tileNumL_;
    uint32_t lastTileLengthL_;

public:
    __aicore__ inline ModulateGradKernel() {}

    __aicore__ inline void Init(const ModulateGradRegbaseTilingData& tiling, GM_ADDR inputGm, GM_ADDR gradOutputGm,
                                GM_ADDR gradInputGm, GM_ADDR scaleGm, GM_ADDR gradScaleGm, GM_ADDR gradShiftGm,
                                GM_ADDR workspace)
    {
        InitTilingParams(tiling);
        InitGlobalTensors(inputGm, gradOutputGm, gradInputGm, scaleGm, gradScaleGm, gradShiftGm);
        if (lSplit_ > 1) {
            // The runtime keeps its system area (sync mailbox, printf buffers) at the head of
            // the workspace; partials must start at the user area behind it.
            wsGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(GetUserWorkspace(workspace)));
        }
        InitCoreSpecificParams(tiling);
        InitTileParams();
        InitPipeBuffers();
    }

    __aicore__ inline void CopyGradInputFlat()
    {
        uint64_t total = B_ * L_ * D_;
        if (total == 0) {
            return;
        }
        const uint32_t alignElems = 32u / static_cast<uint32_t>(sizeof(T));
        uint64_t slab = (total + cores_ - 1) / cores_;
        slab = ((slab + alignElems - 1) / alignElems) * alignElems;
        uint64_t start = static_cast<uint64_t>(coreId_) * slab;
        if (start >= total) {
            return;
        }
        uint64_t end = (start + slab < total) ? (start + slab) : total;
        uint64_t count = end - start;
        // Two buffers per queue keep the loads and stores of consecutive chunks in
        // flight together; the queues order the MTE2 -> V -> MTE3 hand-over.
        const uint32_t chunk = copyChunkElems_;
        for (uint64_t off = 0; off < count; off += chunk) {
            uint64_t rem = count - off;
            uint32_t n = (rem > chunk) ? chunk : static_cast<uint32_t>(rem);
            uint32_t nBytes = n * static_cast<uint32_t>(sizeof(T));
            uint32_t padElems = (alignElems - (n % alignElems)) % alignElems;
            uint32_t nPad = n + padElems;
            LocalTensor<T> gradOutputLocal = gradOutputQueue_.AllocTensor<T>();
            DataCopyExtParams inParams{1, nBytes, 0, 0, 0};
            DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(padElems), static_cast<T>(0)};
            DataCopyPad(gradOutputLocal[0], gradOutputGm_[start + off], inParams, padParams);
            gradOutputQueue_.EnQue(gradOutputLocal);
            LocalTensor<T> srcLocal = gradOutputQueue_.DeQue<T>();
            LocalTensor<T> gradInputLocal = gradInputQueue_.AllocTensor<T>();
            DataCopy(gradInputLocal[0], srcLocal[0], nPad);
            gradInputQueue_.EnQue(gradInputLocal);
            gradOutputQueue_.FreeTensor(srcLocal);
            LocalTensor<T> outLocal = gradInputQueue_.DeQue<T>();
            DataCopyExtParams outParams{1, nBytes, 0, 0, 0};
            DataCopyPad(gradInputGm_[start + off], outLocal[0], outParams);
            gradInputQueue_.FreeTensor(outLocal);
        }
    }

    __aicore__ inline void CopyIn(uint32_t tileLIndex)
    {
        PipeBarrier<PIPE_ALL>();
        uint64_t allOffset, scaleOffset;
        uint32_t LenD, lenD;
        CalculateOffsets(tileLIndex, allOffset, scaleOffset, LenD, lenD);
        PipeBarrier<PIPE_ALL>();
        CopyInInput(allOffset, LenD, lenD);
        PipeBarrier<PIPE_ALL>();
        CopyInGradOutput(allOffset, LenD, lenD);
        PipeBarrier<PIPE_ALL>();
        if (has_scale_) {
            CopyInScale(scaleOffset, lenD);
        }
    }

    __aicore__ inline void Compute(uint32_t tileLIndex)
    {
        LocalTensor<T> computeinputLocal = inputQueue_.DeQue<T>();
        LocalTensor<T> computegradOutputLocal = gradOutputQueue_.DeQue<T>();
        LocalTensor<T> computescaleLocal;
        if (has_scale_) {
            computescaleLocal = scaleQueue_.DeQue<T>();
        }
        LocalTensor<T> computegradInputLocal = gradInputQueue_.AllocTensor<T>();
        computegradInputLocal.SetSize(currentL_ * currentD_);

        ComputeGradients(computeinputLocal, computegradOutputLocal, computescaleLocal, computegradInputLocal);
        gradInputQueue_.EnQue(computegradInputLocal);
        PipeBarrier<PIPE_ALL>();
        inputQueue_.FreeTensor(computeinputLocal);
        gradOutputQueue_.FreeTensor(computegradOutputLocal);
        if (has_scale_) {
            scaleQueue_.FreeTensor(computescaleLocal);
        }
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void CopyOut(uint32_t tileIndex)
    {
        uint64_t allOffset, scaleOffset;
        uint32_t LenD, lenD;
        CalculateOffsets(tileLIndex, allOffset, scaleOffset, LenD, lenD);
        PipeBarrier<PIPE_ALL>();
        CopyOutGradInput(allOffset, LenD, lenD);
        PipeBarrier<PIPE_ALL>();
        if (tileLIndex == tileNumL_ - 1 && (has_scale_ || has_shift_)) {
            if (lSplit_ > 1) {
                StorePartials();
            } else {
                CopyOutScaleShift(scaleOffset);
            }
        }
    }

    __aicore__ inline void Process()
    {
        if (coreId_ >= cores_)
            return;
        if (L_ == 0) {
            // L==0 leaves grad_scale/grad_shift ([B,D] sums over an empty L) defined as
            // zeros; grad_input ([B,0,D]) is empty and needs no write.
            if (B_ > 0 && D_ > 0 && coreId_ == 0) {
                ZeroFillScaleShift();
            }
            return;
        }
        if (!has_scale_ && !has_shift_) {
            // grad_input equals grad_output element-wise: reinterpret the launched
            // cores as flat contiguous slabs over B*L*D instead of the (b, d) row
            // split, so each core DMA-carries one aligned chunk (2-16B strided rows
            // would cost one DMA block per row). The input tensor needs no load.
            // Small copies stay on the row loops: the flat path's queue round-trips
            // cost ~3us fixed, which loses below ~512 elements per core.
            uint64_t totalElems = B_ * L_ * D_;
            uint64_t slab = (totalElems + cores_ - 1) / cores_;
            if (slab >= 512u) {
                CopyGradInputFlat();
                return;
            }
        }
        if (batchTile_) {
            ProcessBatchTiles();
            return;
        }
        for (tileBIndex = 0; tileBIndex < tileNumB_; ++tileBIndex) {
            for (tileDIndex = 0; tileDIndex < tileNumD_; ++tileDIndex) {
                UpdatetileParamsDsize();
                for (tileLIndex = 0; tileLIndex < tileNumL_; ++tileLIndex) {
                    CopyIn(tileLIndex);
                    PipeBarrier<PIPE_ALL>();
                    Compute(tileLIndex);
                    PipeBarrier<PIPE_ALL>();
                    CopyOut(tileLIndex);
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
        if (lSplit_ > 1) {
            // Every launched core reaches the barrier, including cores with an empty
            // L share; one core per batch group then folds the per-core partials.
            SyncAll();
            if ((has_scale_ || has_shift_) && (coreId_ % lSplit_) == 0) {
                for (tileBIndex = 0; tileBIndex < tileNumB_; ++tileBIndex) {
                    CombinePartials();
                }
            }
        }
    }

private:
    __aicore__ inline void InitGlobalTensors(GM_ADDR inputGm, GM_ADDR gradOutputGm, GM_ADDR gradInputGm,
                                             GM_ADDR scaleGm, GM_ADDR gradScaleGm, GM_ADDR gradShiftGm)
    {
        inputGm_.SetGlobalBuffer((__gm__ T*)inputGm);
        gradOutputGm_.SetGlobalBuffer((__gm__ T*)gradOutputGm);
        if (has_scale_) {
            scaleGm_.SetGlobalBuffer((__gm__ T*)scaleGm);
        }
        gradInputGm_.SetGlobalBuffer((__gm__ T*)gradInputGm);
        if (has_scale_) {
            gradScaleGm_.SetGlobalBuffer((__gm__ T*)gradScaleGm);
        }
        if (has_shift_) {
            gradShiftGm_.SetGlobalBuffer((__gm__ T*)gradShiftGm);
        }
    }

    __aicore__ inline void SetTileRowLayout(uint32_t width)
    {
        d_size = width;
        rowBytes = d_size * sizeof(T);
        uint32_t rowPadBytes = (32 - (rowBytes % 32)) % 32;
        alignedRowBytes = rowBytes + rowPadBytes;
        currentD_ = alignedRowBytes / sizeof(T);
        rowPadElements = rowPadBytes / sizeof(T);
    }

    __aicore__ inline void UpdatetileParamsDsize()
    {
        if (isDOverflow) {
            SetTileRowLayout((tileDIndex == tileNumD_ - 1) ? lastTileLengthD_ : totalcutD_);
            len_ = currentL_ * alignedRowBytes;
        }
    }
    __aicore__ inline void InitTilingParams(const ModulateGradRegbaseTilingData& tiling)
    {
        B_ = tiling.B;
        L_ = tiling.L;
        D_ = tiling.D;
        splitByD_ = tiling.split_by_d != 0;
        has_scale_ = tiling.has_scale != 0;
        has_shift_ = tiling.has_shift != 0;

        coresPerB_ = tiling.coresPerB;
        formerNum_ = tiling.formerNum;
        formerLength_ = tiling.formerLength;
        tailNum_ = tiling.tailNum;
        tailLength_ = tiling.tailLength;
        lSplit_ = tiling.lSplit;
        wsStrideRows_ = tiling.wsStrideRows;
    }
    __aicore__ inline void InitCoreSpecificParams(const ModulateGradRegbaseTilingData& tiling)
    {
        coreId_ = GetBlockIdx();
        lBegin_ = 0;
        lEnd_ = static_cast<uint32_t>(L_);
        if (splitByD_) {
            b_index_ = coreId_ / tiling.coresPerB;
            uint32_t groupId = coreId_ % tiling.coresPerB;
            tileNumB_ = 1;

            if (b_index_ >= tiling.usedCores) {
                totalD_ = 0;
                tileNumL_ = 0;
                return;
            }

            if (groupId < formerNum_) {
                d_start_ = groupId * formerLength_;
                totalD_ = formerLength_;
            } else {
                d_start_ = formerNum_ * formerLength_ + (groupId - formerNum_) * tailLength_;
                totalD_ = tailLength_;
            }
            cores_ = tiling.usedCores;
        } else {
            d_start_ = 0;
            // Cores are numbered batch-group major: group = coreId / lSplit, L share = coreId % lSplit.
            const uint32_t groupIdx = (lSplit_ > 1) ? (coreId_ / lSplit_) : coreId_;
            if (groupIdx < formerNum_) {
                b_index_ = groupIdx * formerLength_;
                tileNumB_ = formerLength_;
            } else {
                b_index_ = formerNum_ * formerLength_ + (groupIdx - formerNum_) * tailLength_;
                tileNumB_ = tailLength_;
            }
            totalD_ = D_;
            cores_ = tiling.usedCores;
            if (lSplit_ > 1) {
                const uint32_t rowsPerSplit = (static_cast<uint32_t>(L_) + lSplit_ - 1) / lSplit_;
                lBegin_ = (coreId_ - groupIdx * lSplit_) * rowsPerSplit;
                if (lBegin_ > L_) {
                    lBegin_ = static_cast<uint32_t>(L_);
                }
                lEnd_ = (lBegin_ + rowsPerSplit < L_) ? (lBegin_ + rowsPerSplit) : static_cast<uint32_t>(L_);
            }
        }
    }

    __aicore__ inline void InitTileParams()
    {
        if (totalD_ == 0) {
            // No feature elements for this core (D==0 or an empty D-split share);
            // keep every derived parameter safe and skip all tile loops.
            isDOverflow = false;
            totalcutD_ = 0;
            tileNumD_ = 0;
            tileNumL_ = 0;
            SetTileRowLayout(16);
            maxRowsPerTile_ = 1;
            currentL_ = 1;
            len_ = alignedRowBytes;
            return;
        }
        maxRowsPerTile_ = MAX_TILE_LENGTH / totalD_;
        isDOverflow = (maxRowsPerTile_ == 0);
        bool flatOne = false;

        if (isDOverflow) {
            totalcutD_ = MAX_TILE_LENGTH;
            constexpr uint32_t standardRowBytes = MAX_TILE_LENGTH * sizeof(T);
            constexpr uint32_t standardWidth = ((standardRowBytes + 31) / 32) * 32 / sizeof(T);
            tileNumD_ = (totalD_ + standardWidth - 1) / standardWidth;
            lastTileLengthD_ = totalD_ - (tileNumD_ - 1) * standardWidth;
            maxRowsPerTile_ = 1;
            currentL_ = 1;
            tileNumL_ = L_;
            UpdatetileParamsDsize();
        } else {
            SetTileRowLayout(totalD_);
            flatOne = (d_size == 1) && (D_ == 1) && (has_scale_ || has_shift_);
            maxRowsPerTile_ = flatOne ? FLAT_ONE_D_ROWS : (MAX_TILE_LENGTH / currentD_);
            tileNumD_ = 1;
            const uint32_t rows = lEnd_ - lBegin_;
            tileNumL_ = (rows + maxRowsPerTile_ - 1) / maxRowsPerTile_;
            lastTileLengthL_ = (tileNumL_ == 0) ? 0 : (rows - (tileNumL_ - 1) * maxRowsPerTile_);
            currentL_ = (tileNumL_ == 0) ? 0 : ((tileLIndex == tileNumL_ - 1) ? lastTileLengthL_ : maxRowsPerTile_);
            len_ = currentL_ * alignedRowBytes;
        }
        // d_size is the per-core D share here; small rows keep the per-row Kahan
        // chain (15 vector ops + 8 barriers per row) from filling a single repeat,
        // so such tiles switch to flat whole-tile compute (see ComputeGradientsTileFlat).
        fastTilePath_ = !isDOverflow && d_size <= FAST_MAX_D;
        if (fastTilePath_) {
            // The broadcast pattern must hold a whole number of padded rows and a whole
            // number of 64-float repeats, so its length is the least common multiple of
            // the padded row and one repeat.
            uint32_t g = FAST_REPEAT_ELEMS;
            for (uint32_t r = currentD_; r != 0u;) {
                const uint32_t t = g % r;
                g = r;
                r = t;
            }
            fastPatRows_ = FAST_REPEAT_ELEMS / g;
            fastPatElems_ = fastPatRows_ * currentD_;
        }
        // The flat CopyIn/Out pair belongs to the compute path only: the pure-copy
        // fallback bulk-copies the row-pitched tile and would read the flat layout
        // past its valid elements.
        flatOneD_ = fastTilePath_ && flatOne;
        // Batch tiles need whole rows of consecutive batches and final (not partial) sums,
        // so they exclude the D-split and the L-split layouts.
        // fp32 columns per tile row: the row of D floats padded to 32B, independent of the
        // GM dtype (a raw row holds pitchF * 4 / sizeof(T) elements).
        const uint32_t pitchF = (static_cast<uint32_t>(D_) + 7u) & ~7u;
        // A flat (D==1) batch is copied contiguously, so its raw rows are fully packed: one
        // 32B raw word of elements per row.
        const uint32_t pitchFlat = 32u / sizeof(T);
        const uint32_t rowsCap = BATCH_TILE_FLOATS / ((D_ == 1) ? pitchFlat : pitchF);
        batchTile_ = (has_scale_ || has_shift_) && !isDOverflow && !splitByD_ && lSplit_ == 1 && L_ < rowsCap &&
                     tileNumB_ >= 2;
        if (batchTile_) {
            const uint32_t batchRows = static_cast<uint32_t>(L_);
            btFlat_ = (D_ == 1);
            // Buffers per tile: tile-sized ones (fp32 image count, plus raw tiles for
            // 2-byte dtypes) and per-batch ones (scale, sums and results).
            const uint32_t tileBuffers = std::is_same<T, float>::value ? 4u : 6u;
            const uint32_t batchBuffers = (btFlat_ || !std::is_same<T, float>::value) ? 6u : 4u;
            const uint32_t rowsPerBatch = btFlat_ ? ((batchRows + pitchFlat - 1u) / pitchFlat) : batchRows;
            const uint32_t pitch = btFlat_ ? pitchFlat : pitchF;
            const uint32_t rowBytes = pitch * static_cast<uint32_t>(sizeof(float));
            const uint32_t byRows = rowsCap / rowsPerBatch;
            const uint32_t byBudget = BATCH_TILE_BUDGET_BYTES /
                                      ((tileBuffers * rowsPerBatch + batchBuffers) * rowBytes);
            btPitchF_ = pitch;
            btSlot_ = rowsPerBatch;
            btNb_ = (byRows < byBudget ? byRows : byBudget);
        }
        // Contiguous batch tiles: one DMA block per batch instead of the 3L+3 blocks of
        // the row-pitched tile. Their column work costs about 14*D*registers vector
        // repeats per batch, so they only replace the row-pitched tile when their
        // estimated cost stays 25% below it (DMA blocks, one block per 17.5 repeats:
        // 4.2L + 3 for the row-pitched tile against 6 for the contiguous one).
        const uint32_t d = static_cast<uint32_t>(D_);
        const uint32_t slot = (static_cast<uint32_t>(L_) * d + 7u) / 8u;
        if (batchTile_ && !btFlat_ && std::is_same<T, float>::value && d >= 2u && d <= 8u) {
            ctRegs_ = (slot + 7u) / 8u;
            ctKs_ = (d < 4u) ? d : 4u;
            const uint32_t vec = (slot == 1u) ? (4u * d + 12u) : (14u * d * ctRegs_ + 20u);
            btContig_ = 4u * (147u * static_cast<uint32_t>(L_) + 105u) > 5u * (210u + 2u * vec);
            if (btContig_) {
                const uint32_t perBatch = 32u * (4u * slot + 1u) + 72u * ctKs_ + 4u * d + 136u;
                // 24KB stays free for the fixed slacks and for rounding nb up to whole
                // 32-element streams.
                const uint32_t nb = (BATCH_TILE_BUDGET_BYTES - 24576u) / perBatch;
                btSlot_ = slot;
                btNb_ = (nb < 1020u) ? nb : 1020u;
            }
        }
    }

    __aicore__ inline void InitPipeBuffers()
    {
        if (batchTile_) {
            if (btContig_) {
                InitContigBuffers();
            } else {
                InitBatchTileBuffers();
            }
            return;
        }
        // A large pure copy (no scale, no shift) streams through 40KB buffers instead
        // of the row-sized queue tiles, one chunk of which costs three full barriers.
        if (!has_scale_ && !has_shift_ && (B_ * L_ * D_ + cores_ - 1) / cores_ >= 512u) {
            copyChunkElems_ = COPY_CHUNK_BYTES / static_cast<uint32_t>(sizeof(T));
            pipe.InitBuffer(gradOutputQueue_, 2, COPY_CHUNK_BYTES);
            pipe.InitBuffer(gradInputQueue_, 2, COPY_CHUNK_BYTES);
            return;
        }
        // flatOneD computes on ceil64(currentL_) elements of the fp32 queue tiles,
        // which exceeds the single-row len_ (L==1) layout; raise the floor.
        if (flatOneD_) {
            // The tile is one flat run of fp32 values, not 32B-pitched rows; sizing it by
            // the pitched layout overflows the UB once the tile holds thousands of rows.
            len_ = ((maxRowsPerTile_ + 63u) & ~63u) * sizeof(float);
        }
        pipe.InitBuffer(inputQueue_, 1, len_);
        pipe.InitBuffer(gradOutputQueue_, 1, len_);
        pipe.InitBuffer(scaleQueue_, 1, alignedRowBytes);
        pipe.InitBuffer(gradInputQueue_, 1, len_);
        // TBuf allocations are kept at 32-byte granularity to avoid sub-block
        // placement hazards for tiny rows.
        uint32_t accBytes = (d_size * sizeof(float) + 31u) & ~31u;
        uint32_t chunkBytes = (COMPUTE_CHUNK * sizeof(float) + 31u) & ~31u;
        uint32_t castElems = (d_size > COMPUTE_CHUNK) ? d_size : COMPUTE_CHUNK;
        uint32_t castBytes = (castElems * sizeof(T) + 31u) & ~31u;
        uint32_t compensationBytes = (d_size * sizeof(float) + 255u) & ~255u;
        uint32_t reductionBytes = (compensationBytes > castBytes) ? compensationBytes : castBytes;
        pipe.InitBuffer(accScaleF_, accBytes);
        pipe.InitBuffer(accShiftF_, accBytes);
        // The output-cast buffers hold the fp32 Kahan compensation while reducing.
        // They are reused for the final dtype cast after the compensation is no longer needed.
        pipe.InitBuffer(castOutScaleT_, reductionBytes);
        pipe.InitBuffer(castOutShiftT_, reductionBytes);
        if (!std::is_same<T, float>::value) {
            // Fast tile path upcasts the whole L-tile (rows*currentD_ <= MAX_TILE_LENGTH
            // floats) at once, so the cast scratch grows from one COMPUTE_CHUNK.
            uint32_t tileElems = flatOneD_ ? (maxRowsPerTile_ + 64u) : (MAX_TILE_LENGTH + 64u);
            uint32_t fastBytes = fastTilePath_ ? tileElems * sizeof(float) : 0u;
            uint32_t vecBytes = (chunkBytes > fastBytes) ? chunkBytes : fastBytes;
            pipe.InitBuffer(scaleF_, chunkBytes);
            pipe.InitBuffer(gradOutF_, vecBytes);
            pipe.InitBuffer(inputF_, vecBytes);
            pipe.InitBuffer(prodF_, vecBytes);
        } else {
            // 256-byte (64-float) granularity matches the compensation buffers, so the
            // ceil64(n) NaN-clear scratch access never crosses the allocation end.
            uint32_t scratchBytes = (d_size * sizeof(float) + 255u) & ~255u;
            // Fast tile path: prod holds one whole fp32 L-tile; scaleF holds the
            // broadcast pattern; gradOutF/inputF stay Kahan-temp scratch.
            uint32_t tileElems = flatOneD_ ? (maxRowsPerTile_ + 64u) : (MAX_TILE_LENGTH + 64u);
            uint32_t fastBytes = fastTilePath_ ? tileElems * sizeof(float) : 0u;
            uint32_t prodBytes = (scratchBytes > fastBytes) ? scratchBytes : fastBytes;
            pipe.InitBuffer(prodF_, prodBytes);
            pipe.InitBuffer(gradOutF_, scratchBytes);
            pipe.InitBuffer(inputF_, scratchBytes);
            if (fastTilePath_) {
                pipe.InitBuffer(scaleF_, chunkBytes);
            }
        }
    }

    __aicore__ inline void CalculateOffsets(uint32_t tileLIndex, uint64_t& allOffset, uint64_t& scaleOffset,
                                            uint32_t& LenD, uint32_t& lenD)
    {
        LenD = D_;
        if (isDOverflow) {
            lenD = (tileDIndex == tileNumD_ - 1) ? lastTileLengthD_ : MAX_TILE_LENGTH;
            uint32_t d_block_offset;
            if (tileDIndex == 0) {
                d_block_offset = 0;
            } else {
                d_block_offset = tileDIndex * MAX_TILE_LENGTH;
                if (d_block_offset + lenD > totalD_) {
                    d_block_offset = totalD_ - lenD;
                }
            }
            uint64_t offset = tileLIndex;
            allOffset = (b_index_ + tileBIndex) * L_ * D_ + offset * D_ + d_start_ + d_block_offset;
            scaleOffset = (b_index_ + tileBIndex) * D_ + d_start_ + d_block_offset;
        } else {
            lenD = totalD_;
            uint64_t offset;
            if (tileLIndex == tileNumL_ - 1) {
                currentL_ = lastTileLengthL_;
                offset = lEnd_ - lastTileLengthL_;
            } else {
                currentL_ = maxRowsPerTile_;
                offset = lBegin_ + tileLIndex * maxRowsPerTile_;
            }
            allOffset = (b_index_ + tileBIndex) * L_ * D_ + offset * D_ + d_start_;
            scaleOffset = (b_index_ + tileBIndex) * D_ + d_start_;
        }
    }

    __aicore__ inline void CopyInInput(uint64_t allOffset, uint32_t LenD, uint32_t lenD)
    {
        LocalTensor<T> inputLocal = inputQueue_.AllocTensor<T>();

        if (flatOneD_) {
            // D==1: the tile is one contiguous GM range; a single padded block
            // replaces one 2-byte DMA block per row.
            uint32_t nBytes = currentL_ * static_cast<uint32_t>(sizeof(T));
            uint32_t alignElems = 32u / static_cast<uint32_t>(sizeof(T));
            uint32_t padElems = (alignElems - (currentL_ % alignElems)) % alignElems;
            DataCopyExtParams flatParams{1, nBytes, 0, 0, 0};
            DataCopyPadExtParams<T> flatPad{true, 0, static_cast<uint8_t>(padElems), static_cast<T>(0)};
            DataCopyPad(inputLocal[0], inputGm_[allOffset], flatParams, flatPad);
            inputQueue_.EnQue(inputLocal);
            PipeBarrier<PIPE_ALL>();
            return;
        }
        DataCopyExtParams inputCopyParams{static_cast<uint16_t>(currentL_), static_cast<uint32_t>(rowBytes),
                                          static_cast<uint32_t>((LenD - lenD) * sizeof(T)), 0, 0};
        DataCopyPadExtParams<T> inputpadParams{true, 0, rowPadElements, static_cast<T>(0)};

        DataCopyPad(inputLocal[0], inputGm_[allOffset], inputCopyParams, inputpadParams);
        inputQueue_.EnQue(inputLocal);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void CopyInGradOutput(uint64_t allOffset, uint32_t LenD, uint32_t lenD)
    {
        LocalTensor<T> gradOutputLocal = gradOutputQueue_.AllocTensor<T>();

        if (flatOneD_) {
            uint32_t nBytes = currentL_ * static_cast<uint32_t>(sizeof(T));
            uint32_t alignElems = 32u / static_cast<uint32_t>(sizeof(T));
            uint32_t padElems = (alignElems - (currentL_ % alignElems)) % alignElems;
            DataCopyExtParams flatParams{1, nBytes, 0, 0, 0};
            DataCopyPadExtParams<T> flatPad{true, 0, static_cast<uint8_t>(padElems), static_cast<T>(0)};
            DataCopyPad(gradOutputLocal[0], gradOutputGm_[allOffset], flatParams, flatPad);
            gradOutputQueue_.EnQue(gradOutputLocal);
            PipeBarrier<PIPE_ALL>();
            return;
        }
        DataCopyExtParams gradOutputCopyParams{static_cast<uint16_t>(currentL_), static_cast<uint32_t>(rowBytes),
                                               static_cast<uint32_t>((LenD - lenD) * sizeof(T)), 0, 0};
        DataCopyPadExtParams<T> gradOutputCopypadParams{true, 0, rowPadElements, static_cast<T>(0)};

        DataCopyPad(gradOutputLocal[0], gradOutputGm_[allOffset], gradOutputCopyParams, gradOutputCopypadParams);
        gradOutputQueue_.EnQue(gradOutputLocal);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void CopyInScale(uint64_t scaleOffset, uint32_t lenD)
    {
        LocalTensor<T> scaleLocal = scaleQueue_.AllocTensor<T>();
        if (has_scale_) {
            DataCopyExtParams scaleParams{static_cast<uint16_t>(1), static_cast<uint32_t>(rowBytes), 0, 0, 0};
            DataCopyPadExtParams<T> scalePadParams{true, 0, rowPadElements, static_cast<T>(0)};
            DataCopyPad(scaleLocal, scaleGm_[scaleOffset], scaleParams, scalePadParams);
        }
        scaleQueue_.EnQue(scaleLocal);
        PipeBarrier<PIPE_ALL>();
    }

    // value and temp are scratch tensors. compensation persists across all L tiles.
    __aicore__ inline void CompensatedAdd(LocalTensor<float> acc, LocalTensor<float> compensation,
                                          LocalTensor<float> value, LocalTensor<float> temp, uint32_t n)
    {
        // Kahan: y = value - compensation; t = acc + y;
        // compensation = (t - acc) - y; acc = t.
        Sub(value, value, compensation, n);
        PipeBarrier<PIPE_V>();
        Add(temp, acc, value, n);
        PipeBarrier<PIPE_V>();
        Sub(compensation, temp, acc, n);
        PipeBarrier<PIPE_V>();
        Sub(compensation, compensation, value, n);
        PipeBarrier<PIPE_V>();
        Adds(acc, temp, 0.0f, n);
        PipeBarrier<PIPE_V>();
        // A NaN or ±Inf compensation must not survive into the next tile: a ±Inf
        // compensation appears when the running sum overflows in one step
        // (t = ±Inf while acc is finite, so (t-acc)-y = ±Inf); kept, it turns the
        // next y = value - compensation into ∓Inf and the running sum into
        // Inf + (-Inf) = NaN, losing the plain-sum ±Inf overflow result that
        // torch reports for same-sign saturation. Clearing the compensation
        // degrades the accumulation to plain summation once saturated, which
        // keeps ±Inf. A NaN running sum (±Inf terms of opposite sign meeting)
        // still propagates: only the compensation is cleared, never acc.
        // Applies to every fp32 accumulation path (float and upcast 2-byte dtypes):
        // value/temp hold >= ceil64(n) floats (COMPUTE_CHUNK-sized for 2-byte dtypes,
        // d_size-sized for float), and compensation is ceil256(d_size*4) >= ceil64(n).
        // Finite compensations (including ±0 and ±FLT_MAX) compare false in every
        // clear below, so normal-range accumulation is bit-identical.
        uint32_t alignedN = (n + 63u) & ~63u;
        LocalTensor<uint8_t> nanMask = value.template ReinterpretCast<uint8_t>();
        Duplicate(temp, 0.0f, alignedN);
        Compare(nanMask, compensation, compensation, CMPMODE::NE, alignedN);
        PipeBarrier<PIPE_V>();
        Select(compensation, nanMask, temp, compensation, SELMODE::VSEL_TENSOR_TENSOR_MODE, alignedN);
        PipeBarrier<PIPE_V>();
        constexpr float kFp32Max = 3.402823466e+38f; // FLT_MAX
        Compares(nanMask, compensation, kFp32Max, CMPMODE::GT, alignedN);
        PipeBarrier<PIPE_V>();
        Select(compensation, nanMask, temp, compensation, SELMODE::VSEL_TENSOR_TENSOR_MODE, alignedN);
        PipeBarrier<PIPE_V>();
        Compares(nanMask, compensation, -kFp32Max, CMPMODE::LT, alignedN);
        PipeBarrier<PIPE_V>();
        Select(compensation, nanMask, temp, compensation, SELMODE::VSEL_TENSOR_TENSOR_MODE, alignedN);
        PipeBarrier<PIPE_V>();
    }

    // Fold `rows` rows (row pitch `pitch` floats) of tile `t` into row 0 with one
    // vector Add per level. In-place adds are only safe when dst spans src1
    // element-aligned (dst==src0): an offset overlap with src2 is not guaranteed
    // to read before write, so the odd trailing row gets a separate fold add
    // after the barrier instead of extending the pair add past row `half`.
    __aicore__ inline void FlatRowTreeReduce(LocalTensor<float> t, uint32_t rows, uint32_t pitch)
    {
        while (rows > 1) {
            uint32_t half = rows / 2;
            Add(t, t, t[half * pitch], static_cast<int32_t>(half * pitch));
            PipeBarrier<PIPE_V>();
            if ((rows & 1u) != 0) {
                Add(t[(half - 1u) * pitch], t[(half - 1u) * pitch], t[(rows - 1u) * pitch],
                    static_cast<int32_t>(pitch));
                PipeBarrier<PIPE_V>();
            }
            rows = half;
        }
    }

    // dst = src0 * scaleRow, scale broadcast per padded row over the fastPatElems_
    // floats of the pattern. A pattern of one repeat is re-read by every repeat of a
    // call (src1RepStride = 0); a longer one holds fastPatRows_ repeats that are read
    // in order by each group of fastPatRows_ repeats.
    __aicore__ inline void BroadcastMulScale(LocalTensor<float> dst, LocalTensor<float> src0,
                                             LocalTensor<float> pattern, uint32_t total)
    {
        uint32_t done = 0;
        if (fastPatElems_ == FAST_REPEAT_ELEMS) {
            while (done < total) {
                const uint32_t n = (total - done < 255u * FAST_REPEAT_ELEMS) ? (total - done) :
                                                                               255u * FAST_REPEAT_ELEMS;
                BinaryRepeatParams brcParams(1, 1, 1, 8, 8, 0);
                Mul(dst[done], src0[done], pattern, static_cast<uint64_t>(FAST_REPEAT_ELEMS),
                    static_cast<uint8_t>(n / FAST_REPEAT_ELEMS), brcParams);
                if (n % FAST_REPEAT_ELEMS != 0u) {
                    Mul(dst[done + n - n % FAST_REPEAT_ELEMS], src0[done + n - n % FAST_REPEAT_ELEMS], pattern,
                        static_cast<int32_t>(n % FAST_REPEAT_ELEMS));
                }
                done += n;
            }
        } else {
            while (done < total) {
                const uint32_t n = (total - done < fastPatElems_) ? (total - done) : fastPatElems_;
                const uint32_t full = n / FAST_REPEAT_ELEMS;
                if (full > 0) {
                    BinaryRepeatParams brcParams(1, 1, 1, 8, 8, 8);
                    Mul(dst[done], src0[done], pattern, static_cast<uint64_t>(FAST_REPEAT_ELEMS),
                        static_cast<uint8_t>(full), brcParams);
                }
                if (n % FAST_REPEAT_ELEMS != 0u) {
                    Mul(dst[done + full * FAST_REPEAT_ELEMS], src0[done + full * FAST_REPEAT_ELEMS],
                        pattern[full * FAST_REPEAT_ELEMS], static_cast<int32_t>(n % FAST_REPEAT_ELEMS));
                }
                done += n;
            }
        }
    }

    __aicore__ inline void ResetGradientAccumulators()
    {
        if (tileLIndex != 0) {
            return;
        }
        LocalTensor<float> accScale = accScaleF_.Get<float>();
        LocalTensor<float> accShift = accShiftF_.Get<float>();
        LocalTensor<float> compScale = castOutScaleT_.Get<float>();
        LocalTensor<float> compShift = castOutShiftT_.Get<float>();
        for (uint32_t off = 0; off < d_size; off += COMPUTE_CHUNK) {
            uint32_t n = (d_size - off < COMPUTE_CHUNK) ? (d_size - off) : COMPUTE_CHUNK;
            Duplicate<float>(accScale[off], 0.0f, n);
            Duplicate<float>(accShift[off], 0.0f, n);
            Duplicate<float>(compScale[off], 0.0f, n);
            Duplicate<float>(compShift[off], 0.0f, n);
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void AccumulateScaleGrad(LocalTensor<float> value, LocalTensor<float> temp, uint32_t n)
    {
        CompensatedAdd(accScaleF_.Get<float>(), castOutScaleT_.Get<float>(), value, temp, n);
    }

    __aicore__ inline void AccumulateShiftGrad(LocalTensor<float> value, LocalTensor<float> temp, uint32_t n)
    {
        CompensatedAdd(accShiftF_.Get<float>(), castOutShiftT_.Get<float>(), value, temp, n);
    }

    __aicore__ inline void ReduceFlatVector(LocalTensor<float> value, uint32_t nPad)
    {
        ReduceSum(value, value, value, nPad);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CacheFlatScale(LocalTensor<T>& scale)
    {
        if (tileLIndex != 0) {
            return;
        }
        LocalTensor<float> scaleF;
        if constexpr (std::is_same<T, float>::value) {
            scaleF = scale;
        } else {
            scaleF = scaleF_.Get<float>();
            Cast(scaleF, scale[0], RoundMode::CAST_NONE, 1);
            PipeBarrier<PIPE_V>();
        }
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        flatScale0_ = scaleF.GetValue(0);
        SetFlag<HardEvent::S_V>(EVENT_ID0);
        WaitFlag<HardEvent::S_V>(EVENT_ID0);
    }

    __aicore__ inline void ComputeFlatOneDShift(LocalTensor<T>& gradOutput, LocalTensor<T>& gradInput)
    {
        const uint32_t n = currentL_;
        const uint32_t nPad = (n + 63u) & ~63u;
        const uint32_t alignElems = 32u / static_cast<uint32_t>(sizeof(T));
        const uint32_t n32 = (n + alignElems - 1u) & ~(alignElems - 1u);
        DataCopy(gradInput[0], gradOutput[0], n32);
        LocalTensor<float> gradOutF = gradOutF_.Get<float>();
        if constexpr (std::is_same<T, float>::value) {
            LocalTensor<float> prod = prodF_.Get<float>();
            DataCopy(prod, gradOutput[0], n32);
            if (nPad > n32) {
                Duplicate(prod[n32], 0.0f, nPad - n32);
            }
            PipeBarrier<PIPE_ALL>();
            ReduceFlatVector(prod, nPad);
            AccumulateShiftGrad(prod, gradOutF, 1);
        } else {
            // The source tile already has zero padding through n8. Pad the upcast tile from
            // there to keep the fp32 vector operation's offset aligned to 32 bytes.
            const uint32_t n8 = (n + 7u) & ~7u;
            Cast(gradOutF, gradOutput[0], RoundMode::CAST_NONE, static_cast<int32_t>(n8));
            if (nPad > n8) {
                Duplicate(gradOutF[n8], 0.0f, nPad - n8);
            }
            PipeBarrier<PIPE_V>();
            ReduceFlatVector(gradOutF, nPad);
            AccumulateShiftGrad(gradOutF, inputF_.Get<float>(), 1);
        }
    }

    __aicore__ inline void PadFlatInputs(LocalTensor<float>& input, LocalTensor<float>& gradOutput, uint32_t n8,
                                         uint32_t nPad)
    {
        if (nPad > n8) {
            Duplicate(gradOutput[n8], 0.0f, nPad - n8);
            Duplicate(input[n8], 0.0f, nPad - n8);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ComputeFlatOneDWithScale(LocalTensor<T>& input, LocalTensor<T>& gradOutput,
                                                    LocalTensor<T>& scale, LocalTensor<T>& gradInput)
    {
        // D==1 has currentL_ contiguous values. Pad to a full 64-float vector repeat.
        const uint32_t n = currentL_;
        const uint32_t nPad = (n + 63u) & ~63u;
        const uint32_t n8 = (n + 7u) & ~7u;
        LocalTensor<float> gradOutF = gradOutF_.Get<float>();
        LocalTensor<float> inputF = inputF_.Get<float>();
        LocalTensor<float> prod = prodF_.Get<float>();
        if constexpr (std::is_same<T, float>::value) {
            PadFlatInputs(input, gradOutput, n8, nPad);
            Mul(prod, input[0], gradOutput[0], static_cast<int32_t>(nPad));
            PipeBarrier<PIPE_V>();
            CacheFlatScale(scale);
            // grad_input needs only the 32-byte padded output extent. nPad is
            // reserved for the reduction scratch path below.
            Muls(gradInput[0], gradOutput[0], flatScale0_, static_cast<int32_t>(n8));
            PipeBarrier<PIPE_V>();
            ReduceFlatVector(prod, nPad);
            AccumulateScaleGrad(prod, gradOutF, 1);
            if (has_shift_) {
                ReduceFlatVector(gradOutput, nPad);
                AccumulateShiftGrad(gradOutput, inputF, 1);
            }
        } else {
            Cast(gradOutF, gradOutput[0], RoundMode::CAST_NONE, static_cast<int32_t>(n8));
            Cast(inputF, input[0], RoundMode::CAST_NONE, static_cast<int32_t>(n8));
            PadFlatInputs(inputF, gradOutF, n8, nPad);
            Mul(prod, inputF, gradOutF, static_cast<int32_t>(nPad));
            PipeBarrier<PIPE_V>();
            CacheFlatScale(scale);
            Muls(inputF, gradOutF, flatScale0_, static_cast<int32_t>(nPad));
            PipeBarrier<PIPE_V>();
            Cast(gradInput[0], inputF, RoundMode::CAST_RINT, static_cast<int32_t>(n));
            PipeBarrier<PIPE_V>();
            ReduceFlatVector(prod, nPad);
            AccumulateScaleGrad(prod, inputF, 1);
            if (has_shift_) {
                ReduceFlatVector(gradOutF, nPad);
                AccumulateShiftGrad(gradOutF, inputF, 1);
            }
        }
    }

    __aicore__ inline void BuildScaleBroadcastPattern(LocalTensor<T>& scale, LocalTensor<float>& scaleF)
    {
        if (tileLIndex != 0) {
            return;
        }
        // Build the broadcast pattern once per (b, d-tile): the padded scale row
        // (zero row pad from CopyIn) repeated to fastPatRows_ rows.
        if constexpr (std::is_same<T, float>::value) {
            DataCopy(scaleF, scale[0], currentD_);
        } else {
            Cast(scaleF, scale[0], RoundMode::CAST_NONE, currentD_);
        }
        PipeBarrier<PIPE_ALL>();
        for (uint32_t r = 1; r < fastPatRows_; r *= 2) {
            DataCopy(scaleF[r * currentD_], scaleF, r * currentD_);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ComputeFlatRowsShift(LocalTensor<T>& gradOutput, LocalTensor<T>& gradInput)
    {
        const uint32_t total = currentL_ * currentD_;
        DataCopy(gradInput[0], gradOutput[0], total);
        if constexpr (std::is_same<T, float>::value) {
            LocalTensor<float> prod = prodF_.Get<float>();
            DataCopy(prod, gradOutput[0], total);
            PipeBarrier<PIPE_ALL>();
            FlatRowTreeReduce(prod, currentL_, currentD_);
            AccumulateShiftGrad(prod, gradOutF_.Get<float>(), d_size);
        } else {
            LocalTensor<float> gradOutF = gradOutF_.Get<float>();
            Cast(gradOutF, gradOutput[0], RoundMode::CAST_NONE, static_cast<int32_t>(total));
            PipeBarrier<PIPE_V>();
            FlatRowTreeReduce(gradOutF, currentL_, currentD_);
            AccumulateShiftGrad(gradOutF, inputF_.Get<float>(), d_size);
        }
    }

    __aicore__ inline void ComputeFlatRowsWithScale(LocalTensor<T>& input, LocalTensor<T>& gradOutput,
                                                    LocalTensor<T>& scale, LocalTensor<T>& gradInput)
    {
        const uint32_t total = currentL_ * currentD_;
        // For fp32, the queue tiles are the compute tiles and gradOutF/inputF are Kahan scratch.
        LocalTensor<float> gradOutF = gradOutF_.Get<float>();
        LocalTensor<float> inputF = inputF_.Get<float>();
        LocalTensor<float> prod = prodF_.Get<float>();
        LocalTensor<float> scaleF = scaleF_.Get<float>();
        BuildScaleBroadcastPattern(scale, scaleF);
        if constexpr (std::is_same<T, float>::value) {
            Mul(prod, input[0], gradOutput[0], static_cast<int32_t>(total));
            PipeBarrier<PIPE_V>();
            BroadcastMulScale(gradInput[0], gradOutput[0], scaleF, total);
            PipeBarrier<PIPE_V>();
            FlatRowTreeReduce(prod, currentL_, currentD_);
            AccumulateScaleGrad(prod, gradOutF, d_size);
            if (has_shift_) {
                FlatRowTreeReduce(gradOutput, currentL_, currentD_);
                AccumulateShiftGrad(gradOutput, inputF, d_size);
            }
        } else {
            Cast(gradOutF, gradOutput[0], RoundMode::CAST_NONE, static_cast<int32_t>(total));
            Cast(inputF, input[0], RoundMode::CAST_NONE, static_cast<int32_t>(total));
            PipeBarrier<PIPE_V>();
            Mul(prod, inputF, gradOutF, static_cast<int32_t>(total));
            PipeBarrier<PIPE_V>();
            BroadcastMulScale(inputF, gradOutF, scaleF, total);
            PipeBarrier<PIPE_V>();
            Cast(gradInput[0], inputF, RoundMode::CAST_RINT, static_cast<int32_t>(total));
            PipeBarrier<PIPE_V>();
            FlatRowTreeReduce(prod, currentL_, currentD_);
            AccumulateScaleGrad(prod, inputF, d_size);
            if (has_shift_) {
                FlatRowTreeReduce(gradOutF, currentL_, currentD_);
                AccumulateShiftGrad(gradOutF, inputF, d_size);
            }
        }
    }

    // Reduce tall, narrow tiles as a whole and accumulate once per tile.
    __aicore__ inline void ComputeGradientsTileFlat(LocalTensor<T>& input, LocalTensor<T>& gradOutput,
                                                    LocalTensor<T>& scale, LocalTensor<T>& gradInput)
    {
        if (flatOneD_) {
            if (has_scale_) {
                ComputeFlatOneDWithScale(input, gradOutput, scale, gradInput);
            } else {
                ComputeFlatOneDShift(gradOutput, gradInput);
            }
        } else if (has_scale_) {
            ComputeFlatRowsWithScale(input, gradOutput, scale, gradInput);
        } else {
            ComputeFlatRowsShift(gradOutput, gradInput);
        }
    }

    __aicore__ inline void ComputeRowsShift(LocalTensor<T>& gradOutput, LocalTensor<T>& gradInput)
    {
        // The padded row layout allows grad_input to be copied as a whole tile.
        DataCopy(gradInput[0], gradOutput[0], currentL_ * currentD_);
        LocalTensor<float> accShift = accShiftF_.Get<float>();
        LocalTensor<float> compShift = castOutShiftT_.Get<float>();
        LocalTensor<float> gradOutF = gradOutF_.Get<float>();
        LocalTensor<float> temp = inputF_.Get<float>();
        for (uint32_t off = 0; off < d_size; off += COMPUTE_CHUNK) {
            uint32_t n = (d_size - off < COMPUTE_CHUNK) ? (d_size - off) : COMPUTE_CHUNK;
            for (uint32_t l = 0; l < currentL_; ++l) {
                uint32_t address = currentD_ * l + off;
                if constexpr (std::is_same<T, float>::value) {
                    Adds(gradOutF, gradOutput[address], 0.0f, n);
                } else {
                    Cast(gradOutF, gradOutput[address], RoundMode::CAST_NONE, n);
                }
                PipeBarrier<PIPE_V>();
                CompensatedAdd(accShift[off], compShift[off], gradOutF, temp, n);
            }
        }
    }

    __aicore__ inline void ComputeRowsWithScale(LocalTensor<T>& input, LocalTensor<T>& gradOutput,
                                                LocalTensor<T>& scale, LocalTensor<T>& gradInput)
    {
        LocalTensor<float> accScale = accScaleF_.Get<float>();
        LocalTensor<float> compScale = castOutScaleT_.Get<float>();
        LocalTensor<float> accShift = accShiftF_.Get<float>();
        LocalTensor<float> compShift = castOutShiftT_.Get<float>();
        LocalTensor<float> scaleF;
        if constexpr (!std::is_same<T, float>::value) {
            scaleF = scaleF_.Get<float>();
        }
        LocalTensor<float> gradOutF = gradOutF_.Get<float>();
        LocalTensor<float> inputF = inputF_.Get<float>();
        LocalTensor<float> prod = prodF_.Get<float>();
        for (uint32_t off = 0; off < d_size; off += COMPUTE_CHUNK) {
            uint32_t n = (d_size - off < COMPUTE_CHUNK) ? (d_size - off) : COMPUTE_CHUNK;
            if constexpr (!std::is_same<T, float>::value) {
                Cast(scaleF, scale[off], RoundMode::CAST_NONE, n);
                PipeBarrier<PIPE_V>();
            }
            for (uint32_t l = 0; l < currentL_; ++l) {
                uint32_t address = currentD_ * l + off;
                if constexpr (std::is_same<T, float>::value) {
                    Mul(gradInput[address], gradOutput[address], scale[off], n);
                    Mul(prod, input[address], gradOutput[address], n);
                } else {
                    Cast(gradOutF, gradOutput[address], RoundMode::CAST_NONE, n);
                    Cast(inputF, input[address], RoundMode::CAST_NONE, n);
                    PipeBarrier<PIPE_V>();
                    Mul(prod, gradOutF, scaleF, n);
                    PipeBarrier<PIPE_V>();
                    Cast(gradInput[address], prod, RoundMode::CAST_RINT, n);
                    PipeBarrier<PIPE_V>();
                    Mul(prod, inputF, gradOutF, n);
                }
                PipeBarrier<PIPE_V>();
                CompensatedAdd(accScale[off], compScale[off], prod, inputF, n);
                if (has_shift_) {
                    if constexpr (std::is_same<T, float>::value) {
                        Adds(gradOutF, gradOutput[address], 0.0f, n);
                        PipeBarrier<PIPE_V>();
                    }
                    CompensatedAdd(accShift[off], compShift[off], gradOutF, prod, n);
                }
            }
        }
    }

    __aicore__ inline void ComputeGradients(LocalTensor<T>& input, LocalTensor<T>& gradOutput, LocalTensor<T>& scale,
                                            LocalTensor<T>& gradInput)
    {
        if (!has_scale_ && !has_shift_) {
            DataCopy(gradInput[0], gradOutput[0], currentL_ * currentD_);
            return;
        }
        ResetGradientAccumulators();
        if (fastTilePath_) {
            ComputeGradientsTileFlat(input, gradOutput, scale, gradInput);
        } else if (has_scale_) {
            ComputeRowsWithScale(input, gradOutput, scale, gradInput);
        } else {
            ComputeRowsShift(gradOutput, gradInput);
        }
    }

    __aicore__ inline void ZeroFillScaleShift()
    {
        if (!has_scale_ && !has_shift_) {
            return;
        }
        uint64_t total = B_ * D_;
        uint32_t chunk = COMPUTE_CHUNK;
        LocalTensor<T> outScale = castOutScaleT_.Get<T>();
        LocalTensor<T> outShift = castOutShiftT_.Get<T>();
        for (uint64_t off = 0; off < total; off += chunk) {
            uint32_t n = (total - off < chunk) ? static_cast<uint32_t>(total - off) : chunk;
            DataCopyExtParams fillParams{1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
            if (has_scale_) {
                Duplicate<T>(outScale, static_cast<T>(0), n);
                PipeBarrier<PIPE_V>();
                DataCopyPad(gradScaleGm_[off], outScale, fillParams);
            }
            if (has_shift_) {
                Duplicate<T>(outShift, static_cast<T>(0), n);
                PipeBarrier<PIPE_V>();
                DataCopyPad(gradShiftGm_[off], outShift, fillParams);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }

    __aicore__ inline void CopyOutGradInput(uint64_t allOffset, uint32_t LenD, uint32_t lenD)
    {
        LocalTensor<T> gradInputLocalout = gradInputQueue_.DeQue<T>();

        if (flatOneD_) {
            DataCopyExtParams flatParams{1, currentL_ * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
            DataCopyPad(gradInputGm_[allOffset], gradInputLocalout[0], flatParams);
            gradInputQueue_.FreeTensor(gradInputLocalout);
            PipeBarrier<PIPE_ALL>();
            return;
        }
        DataCopyExtParams inputParams{static_cast<uint16_t>(currentL_), static_cast<uint32_t>(rowBytes), 0,
                                      static_cast<uint32_t>((LenD - lenD) * sizeof(T)), 0};
        DataCopyPad(gradInputGm_[allOffset], gradInputLocalout[0], inputParams);
        gradInputQueue_.FreeTensor(gradInputLocalout);
        PipeBarrier<PIPE_ALL>();
    }

    // Workspace layout: [core][output: scale, shift][batch][d], each (core, output)
    // block starting on a 32B boundary.
    __aicore__ inline uint64_t PartialOffset(uint32_t core, uint32_t which, uint32_t batch)
    {
        uint64_t stride = static_cast<uint64_t>(wsStrideRows_) * D_;
        stride = (stride + 7u) & ~static_cast<uint64_t>(7u);
        return (static_cast<uint64_t>(core) * 2u + which) * stride + static_cast<uint64_t>(batch) * D_ + d_start_;
    }

    __aicore__ inline void StorePartials()
    {
        const uint32_t bytes = d_size * static_cast<uint32_t>(sizeof(float));
        if (has_scale_) {
            DataCopyPad(wsGm_[PartialOffset(coreId_, 0, tileBIndex)], accScaleF_.Get<float>(),
                        DataCopyExtParams{1, bytes, 0, 0, 0});
        }
        if (has_shift_) {
            DataCopyPad(wsGm_[PartialOffset(coreId_, 1, tileBIndex)], accShiftF_.Get<float>(),
                        DataCopyExtParams{1, bytes, 0, 0, 0});
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void CombinePartials()
    {
        LocalTensor<float> value = gradOutF_.Get<float>();
        LocalTensor<float> temp = inputF_.Get<float>();
        LocalTensor<float> accScale = accScaleF_.Get<float>();
        LocalTensor<float> accShift = accShiftF_.Get<float>();
        LocalTensor<float> compScale = castOutScaleT_.Get<float>();
        LocalTensor<float> compShift = castOutShiftT_.Get<float>();
        for (uint32_t off = 0; off < d_size; off += COMPUTE_CHUNK) {
            uint32_t n = (d_size - off < COMPUTE_CHUNK) ? (d_size - off) : COMPUTE_CHUNK;
            uint8_t padElems = static_cast<uint8_t>((8u - (n % 8u)) % 8u);
            Duplicate<float>(accScale[off], 0.0f, n);
            Duplicate<float>(accShift[off], 0.0f, n);
            Duplicate<float>(compScale[off], 0.0f, n);
            Duplicate<float>(compShift[off], 0.0f, n);
            PipeBarrier<PIPE_V>();
            for (uint32_t s = 0; s < lSplit_; ++s) {
                if (has_scale_) {
                    DataCopyPad(value, wsGm_[PartialOffset(coreId_ + s, 0, tileBIndex) + off],
                                DataCopyExtParams{1, n * static_cast<uint32_t>(sizeof(float)), 0, 0, 0},
                                DataCopyPadExtParams<float>{true, 0, padElems, 0.0f});
                    PipeBarrier<PIPE_ALL>();
                    CompensatedAdd(accScale[off], compScale[off], value, temp, n);
                    // The compensated add rewrites the load buffer with its mask; the next load
                    // must wait for it or the fresh partial is overwritten.
                    PipeBarrier<PIPE_ALL>();
                }
                if (has_shift_) {
                    DataCopyPad(value, wsGm_[PartialOffset(coreId_ + s, 1, tileBIndex) + off],
                                DataCopyExtParams{1, n * static_cast<uint32_t>(sizeof(float)), 0, 0, 0},
                                DataCopyPadExtParams<float>{true, 0, padElems, 0.0f});
                    PipeBarrier<PIPE_ALL>();
                    CompensatedAdd(accShift[off], compShift[off], value, temp, n);
                    PipeBarrier<PIPE_ALL>();
                }
            }
        }
        PipeBarrier<PIPE_ALL>();
        CopyOutScaleShift((b_index_ + tileBIndex) * D_ + d_start_);
    }

    // ---- Multi-batch tile path ---------------------------------------------------------------
    // Tile layout: [batch][row][Dp floats], every batch contributing its L real rows, so
    // rows are one uniform run and an operation that walks rows with a fixed stride stays
    // aligned on every batch. Each batch is reduced and written out inside the tile.
    __aicore__ inline void InitBatchTileBuffers()
    {
        const uint32_t rowBytes = btPitchF_ * static_cast<uint32_t>(sizeof(float));
        const uint32_t tileElems = btFlat_ ? btNb_ * btSlot_ * btPitchF_ :
                                             btNb_ * static_cast<uint32_t>(L_) * btPitchF_;
        const uint32_t tileBytes = tileElems * static_cast<uint32_t>(sizeof(float));
        const uint32_t scaleBytes = btNb_ * rowBytes + 32u;
        pipe.InitBuffer(goT_, tileBytes);
        pipe.InitBuffer(inT_, tileBytes);
        pipe.InitBuffer(giT_, tileBytes);
        pipe.InitBuffer(scaleT_, scaleBytes);
        pipe.InitBuffer(sumsF_, 2 * scaleBytes);
        if (!std::is_same<T, float>::value) {
            pipe.InitBuffer(gradOutF_, tileBytes);
            pipe.InitBuffer(inputF_, tileBytes);
            pipe.InitBuffer(sumsT_, 2 * scaleBytes);
        }
        pipe.InitBuffer(prodF_, tileBytes);
        pipe.InitBuffer(scaleF_, scaleBytes);
        if (btFlat_) {
            // One reduce result per batch (one fp32 row each) plus the reduce scratch.
            pipe.InitBuffer(reduceF_, 2 * btNb_ * btPitchF_ * static_cast<uint32_t>(sizeof(float)) + 256u + 1024u);
        }
    }

    // Raw (GM dtype) rows and fp32 rows of a batch tile share the same byte pitch, so one
    // count-mode cast over the whole tile maps every raw row onto its fp32 row.
    __aicore__ inline uint32_t btPitchRaw() const
    {
        return btPitchF_ * static_cast<uint32_t>(sizeof(float)) / sizeof(T);
    }

    // Row-wise casts between the raw tile and its fp32 image (same byte pitch). Only the
    // first `n` columns of a row are converted; the caller zero-fills the rest beforehand.
    __aicore__ inline void CastRowsUp(LocalTensor<float> dst, LocalTensor<T> src, uint32_t rows, uint32_t n,
                                      uint32_t rawPitch)
    {
        if constexpr (std::is_same<T, float>::value) {
            (void)dst;
            (void)src;
            (void)rows;
            (void)n;
            (void)rawPitch;
        } else {
            const uint32_t pitch = btPitchF_;
            const uint32_t rawStride = static_cast<uint8_t>(rawPitch * sizeof(T) / 32u);
            for (uint32_t col = 0; col < n; col += 64u) {
                const uint32_t width = (n - col < 64u) ? (n - col) : 64u;
                uint32_t done = 0;
                while (done < rows) {
                    const uint32_t rep = (rows - done < 255u) ? (rows - done) : 255u;
                    UnaryRepeatParams params(1, 1, static_cast<uint8_t>(pitch / 8u), rawStride);
                    Cast(dst[done * pitch + col], src[done * rawPitch + col], RoundMode::CAST_NONE,
                         static_cast<uint64_t>(width), static_cast<uint8_t>(rep), params);
                    done += rep;
                }
            }
            PipeBarrier<PIPE_V>();
        }
    }

    __aicore__ inline void CastRowsDown(LocalTensor<T> dst, LocalTensor<float> src, uint32_t rows, uint32_t n,
                                        uint32_t rawPitch)
    {
        if constexpr (std::is_same<T, float>::value) {
            (void)dst;
            (void)src;
            (void)rows;
            (void)n;
            (void)rawPitch;
        } else {
            const uint32_t pitch = btPitchF_;
            const uint32_t rawStride = static_cast<uint8_t>(rawPitch * sizeof(T) / 32u);
            for (uint32_t col = 0; col < n; col += 64u) {
                const uint32_t width = (n - col < 64u) ? (n - col) : 64u;
                uint32_t done = 0;
                while (done < rows) {
                    const uint32_t rep = (rows - done < 255u) ? (rows - done) : 255u;
                    UnaryRepeatParams params(1, 1, rawStride, static_cast<uint8_t>(pitch / 8u));
                    Cast(dst[done * rawPitch + col], src[done * pitch + col], RoundMode::CAST_RINT,
                         static_cast<uint64_t>(width), static_cast<uint8_t>(rep), params);
                    done += rep;
                }
            }
            PipeBarrier<PIPE_V>();
        }
    }

    // One fold level of the per-batch L reduction: X[l] += X[l + step] for the rows of every
    // batch where l is a multiple of 2*step and l + step is still inside the batch.
    __aicore__ inline void TreeLevelAdd(LocalTensor<float> X, uint32_t nb, uint32_t step, uint32_t rows, uint32_t pitch)
    {
        const uint32_t slot = rows * pitch;
        const uint32_t stepElems = step * pitch;
        // Rows that receive a fold in each batch start at l = 0, 2*step, 4*step, ... while
        // l + step < L.
        const uint32_t folds = (rows - step + 2u * step - 1) / (2u * step);
        // Repeat strides are 8-bit fields (255 blocks of 32B). A wider spacing is handled
        // by one count-mode instruction per receiving row instead.
        if (2u * step * pitch / 8u > 255u || slot / 8u > 255u) {
            for (uint32_t b = 0; b < nb; ++b) {
                for (uint32_t l = 0; l + step < rows; l += 2u * step) {
                    const uint32_t base = (b * rows + l) * pitch;
                    Add(X[base], X[base], X[base + stepElems], static_cast<int32_t>(pitch));
                    PipeBarrier<PIPE_V>();
                }
            }
            return;
        }
        for (uint32_t col = 0; col < pitch; col += 64u) {
            const uint32_t n = (pitch - col < 64u) ? (pitch - col) : 64u;
            if (rows % (2u * step) == 0) {
                // The batch length keeps every batch aligned to the same repeat stride.
                const uint32_t pairs = nb * (rows / (2u * step));
                const uint32_t repStride = static_cast<uint16_t>(2u * step * pitch / 8u);
                uint32_t done = 0;
                while (done < pairs) {
                    const uint32_t rep = (pairs - done < 255u) ? (pairs - done) : 255u;
                    const uint32_t base = done * 2u * step * pitch + col;
                    BinaryRepeatParams params(1, 1, 1, static_cast<uint16_t>(repStride),
                                              static_cast<uint16_t>(repStride), static_cast<uint16_t>(repStride));
                    Add(X[base], X[base], X[base + stepElems], static_cast<uint64_t>(n), static_cast<uint8_t>(rep),
                        params);
                    done += rep;
                }
            } else {
                // Otherwise one instruction per receiving row index, each repeating over batches.
                const uint32_t repStride = static_cast<uint16_t>(slot / 8u);
                for (uint32_t f = 0; f < folds; ++f) {
                    uint32_t done = 0;
                    while (done < nb) {
                        const uint32_t rep = (nb - done < 255u) ? (nb - done) : 255u;
                        const uint32_t base = (done * rows + 2u * step * f) * pitch + col;
                        BinaryRepeatParams params(1, 1, 1, static_cast<uint16_t>(repStride),
                                                  static_cast<uint16_t>(repStride), static_cast<uint16_t>(repStride));
                        Add(X[base], X[base], X[base + stepElems], static_cast<uint64_t>(n), static_cast<uint8_t>(rep),
                            params);
                        done += rep;
                    }
                }
            }
        }
        PipeBarrier<PIPE_V>();
    }

    // dst[row of batch b] = src0[same row] * scaleRow[b] over the rows of every batch.
    __aicore__ inline void MulByBatchScale(LocalTensor<float> dst, LocalTensor<float> src0, LocalTensor<float> scaleF,
                                           uint32_t nb, uint32_t rows, uint32_t pitch)
    {
        const uint32_t slot = rows * pitch;
        for (uint32_t col = 0; col < pitch; col += 64u) {
            const uint32_t n = (pitch - col < 64u) ? (pitch - col) : 64u;
            uint32_t done = 0;
            // Repeat strides are 8-bit fields (255 blocks of 32B).
            if (pitch / 8u > 255u) {
                // Rows wider than the stride range: one count-mode multiply per row.
                for (uint32_t b = 0; b < nb; ++b) {
                    for (uint32_t l = 0; l < rows; ++l) {
                        const uint32_t base = (b * rows + l) * pitch;
                        Mul(dst[base], src0[base], scaleF[b * pitch], static_cast<int32_t>(pitch));
                    }
                }
                PipeBarrier<PIPE_V>();
                return;
            }
            if (rows <= nb && slot / 8u <= 255u) {
                // One instruction per row index; each repeats over the batches.
                for (uint32_t l = 0; l < rows; ++l) {
                    done = 0;
                    while (done < nb) {
                        const uint32_t rep = (nb - done < 255u) ? (nb - done) : 255u;
                        const uint32_t base = (done * rows + l) * pitch + col;
                        BinaryRepeatParams params(1, 1, 1, static_cast<uint16_t>(slot / 8u),
                                                  static_cast<uint16_t>(slot / 8u), static_cast<uint16_t>(pitch / 8u));
                        Mul(dst[base], src0[base], scaleF[done * pitch + col], static_cast<uint64_t>(n),
                            static_cast<uint8_t>(rep), params);
                        done += rep;
                    }
                }
            } else {
                // One instruction per batch; each repeats over the rows of that batch.
                for (uint32_t b = 0; b < nb; ++b) {
                    done = 0;
                    while (done < rows) {
                        const uint32_t rep = (rows - done < 255u) ? (rows - done) : 255u;
                        const uint32_t base = (b * rows + done) * pitch + col;
                        BinaryRepeatParams params(1, 1, 1, static_cast<uint16_t>(pitch / 8u),
                                                  static_cast<uint16_t>(pitch / 8u), 0);
                        Mul(dst[base], src0[base], scaleF[b * pitch + col], static_cast<uint64_t>(n),
                            static_cast<uint8_t>(rep), params);
                        done += rep;
                    }
                }
            }
        }
        PipeBarrier<PIPE_V>();
    }

    // dst[b] = src[row 0 of batch b]
    __aicore__ inline void GatherBatchRows(LocalTensor<float> dst, LocalTensor<float> src, uint32_t nb, uint32_t rows,
                                           uint32_t pitch)
    {
        const uint32_t slot = rows * pitch;
        // Repeat strides are 8-bit fields (255 blocks of 32B); wide batches copy per row.
        if (slot / 8u > 255u || pitch / 8u > 255u) {
            for (uint32_t b = 0; b < nb; ++b) {
                Adds(dst[b * pitch], src[b * slot], 0.0f, static_cast<int32_t>(pitch));
            }
            PipeBarrier<PIPE_V>();
            return;
        }
        for (uint32_t col = 0; col < pitch; col += 64u) {
            const uint32_t n = (pitch - col < 64u) ? (pitch - col) : 64u;
            uint32_t done = 0;
            while (done < nb) {
                const uint32_t rep = (nb - done < 255u) ? (nb - done) : 255u;
                UnaryRepeatParams params(1, 1, static_cast<uint16_t>(pitch / 8u), static_cast<uint16_t>(slot / 8u));
                Adds(dst[done * pitch + col], src[done * slot + col], 0.0f, static_cast<uint64_t>(n),
                     static_cast<uint8_t>(rep), params);
                done += rep;
            }
        }
        PipeBarrier<PIPE_V>();
    }

    // D==1 batch tile: [batch][btSlot_ rows][btPitchF_ floats]. A row is btPitchF_
    // consecutive elements of the batch, so the per-batch reduction reuses the row machinery
    // of the general batch tile and one whole-row reduce turns the surviving row of each
    // batch into its sum.
    __aicore__ inline void ProcessFlatBatchTiles()
    {
        const uint32_t pitch = btPitchF_;
        const uint32_t rowsPerBatch = btSlot_;
        // A flat batch is copied contiguously, so every raw row holds `pitch` real elements.
        const uint32_t perRow = pitch;
        const uint32_t real = static_cast<uint32_t>(L_);
        const uint32_t rawPerBlock = 32u / sizeof(T);
        const uint32_t realBytes = real * static_cast<uint32_t>(sizeof(T));
        const uint32_t realAlign = (realBytes + 31u) & ~31u;
        const uint32_t realPad = static_cast<uint8_t>((rawPerBlock - real % rawPerBlock) % rawPerBlock);
        // DataCopyPad strides are counted in 32-byte blocks; blockLen is in bytes.
        const uint32_t slotBytes = rowsPerBatch * pitch * static_cast<uint32_t>(sizeof(T));
        const uint32_t slotGapBlocks = (slotBytes - realAlign) / 32u;
        uint64_t b = b_index_;
        const uint64_t bEnd = b_index_ + tileNumB_;
        while (b < bEnd) {
            const uint32_t nb = (bEnd - b < btNb_) ? static_cast<uint32_t>(bEnd - b) : btNb_;
            const uint32_t rows = nb * rowsPerBatch;
            const uint32_t tileElems = rows * pitch;
            const uint32_t tileRaw = tileElems * static_cast<uint32_t>(sizeof(float)) / sizeof(T);
            const uint64_t base = b * L_;
            LocalTensor<T> goT = goT_.Get<T>();
            LocalTensor<T> inT = inT_.Get<T>();
            LocalTensor<T> giT = giT_.Get<T>();
            LocalTensor<T> scaleT = scaleT_.Get<T>();
            LocalTensor<float> prod = prodF_.Get<float>();
            LocalTensor<float> sums = sumsF_.Get<float>();
            LocalTensor<float> reduced = reduceF_.Get<float>();
            LocalTensor<float> goF;
            LocalTensor<float> inF;
            LocalTensor<float> giF;
            LocalTensor<float> scaleF;

            // The untouched tail of every batch slot must read as zero after the cast.
            if constexpr (!std::is_same<T, float>::value) {
                Duplicate<T>(goT, static_cast<T>(0), static_cast<int32_t>(tileRaw));
                Duplicate<T>(inT, static_cast<T>(0), static_cast<int32_t>(tileRaw));
                PipeBarrier<PIPE_ALL>();
            }
            DataCopyExtParams inParams{static_cast<uint16_t>(nb), realBytes, 0, slotGapBlocks, 0};
            DataCopyPadExtParams<T> inPad{true, 0, static_cast<uint8_t>(realPad), static_cast<T>(0)};
            DataCopyPad(goT, gradOutputGm_.template ReinterpretCast<T>()[base], inParams, inPad);
            DataCopyPad(inT, inputGm_.template ReinterpretCast<T>()[base], inParams, inPad);
            if (has_scale_) {
                // One scale value per batch on its own 32B raw row, as in the general tile.
                DataCopyExtParams scParams{static_cast<uint16_t>(nb), static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
                DataCopyPadExtParams<T> scPad{true, 0, static_cast<uint8_t>(rawPerBlock - 1), static_cast<T>(0)};
                DataCopyPad(scaleT, scaleGm_.template ReinterpretCast<T>()[b], scParams, scPad);
            }
            PipeBarrier<PIPE_ALL>();

            if constexpr (std::is_same<T, float>::value) {
                goF = goT.template ReinterpretCast<float>();
                inF = inT.template ReinterpretCast<float>();
                giF = giT.template ReinterpretCast<float>();
                scaleF = scaleT.template ReinterpretCast<float>();
            } else {
                goF = gradOutF_.Get<float>();
                inF = inputF_.Get<float>();
                giF = inF;
                scaleF = scaleF_.Get<float>();
                // Every raw column of a flat row is real; the zero-filled raw tail of a batch
                // slot casts to zero as well.
                CastRowsUp(goF, goT, rows, perRow, pitch);
                CastRowsUp(inF, inT, rows, perRow, pitch);
                if (has_scale_) {
                    CastRowsUp(scaleF, scaleT, nb, rawPerBlock, rawPerBlock);
                }
            }

            if (has_scale_) {
                // D==1 gives one scale value per batch, so grad_input of a batch is a scalar
                // multiply of its whole tile slot.
                Mul(prod, inF, goF, static_cast<int32_t>(tileElems));
                PipeBarrier<PIPE_V>();
                for (uint32_t bb = 0; bb < nb; ++bb) {
                    Muls(giF[bb * rowsPerBatch * pitch], goF[bb * rowsPerBatch * pitch], scaleF.GetValue(bb * pitch),
                         static_cast<int32_t>(rowsPerBatch * pitch));
                }
                PipeBarrier<PIPE_V>();
            } else {
                // Without a scale, grad_input is grad_output itself.
                DataCopy(giF, goF, static_cast<int32_t>(tileElems));
                PipeBarrier<PIPE_ALL>();
            }
            if constexpr (!std::is_same<T, float>::value) {
                CastRowsDown(giT, giF, rows, perRow, pitch);
            }

            // Column-wise sums of every batch. The padded tail of the last row is zero, so
            // every column of the surviving row is real data for the final sum.
            if (has_scale_) {
                for (uint32_t step = 1; step < rowsPerBatch; step <<= 1) {
                    TreeLevelAdd(prod, nb, step, rowsPerBatch, pitch);
                }
                GatherBatchRows(sums, prod, nb, rowsPerBatch, pitch);
            }
            if (has_shift_) {
                for (uint32_t step = 1; step < rowsPerBatch; step <<= 1) {
                    TreeLevelAdd(goF, nb, step, rowsPerBatch, pitch);
                }
                GatherBatchRows(sums[nb * pitch], goF, nb, rowsPerBatch, pitch);
            }
            // The reduce wants its input zero-filled to a full 64-element chunk, so each
            // batch goes through a scratch chunk first: the whole surviving row, then zeros.
            LocalTensor<float> chunk = reduced[2 * nb * pitch];
            LocalTensor<float> work = chunk[64u];
            for (uint32_t out = 0; out < 2u; ++out) {
                if ((out == 0 && has_scale_) || (out == 1 && has_shift_)) {
                    for (uint32_t bb = 0; bb < nb; ++bb) {
                        LocalTensor<float> dst = reduced[(out * nb + bb) * pitch];
                        LocalTensor<float> src = sums[out * nb * pitch + bb * pitch];
                        if (real % pitch == 0u) {
                            // Every column of the row is real data.
                            ReduceSum(dst, src, work, static_cast<int32_t>(pitch));
                        } else {
                            Duplicate<float>(chunk, 0.0f, 64);
                            PipeBarrier<PIPE_V>();
                            Adds(chunk, src, 0.0f, static_cast<int32_t>(pitch));
                            PipeBarrier<PIPE_V>();
                            ReduceSum(dst, chunk, work, 64);
                        }
                    }
                }
            }
            if constexpr (!std::is_same<T, float>::value) {
                // One value per row of the reduce results; the raw rows are one 32B block apart.
                CastRowsDown(sumsT_.Get<T>(), reduced, 2 * nb, 32u / sizeof(T), pitch);
                PipeBarrier<PIPE_ALL>();
            }

            DataCopyExtParams outParams{static_cast<uint16_t>(nb), realBytes, slotGapBlocks, 0, 0};
            DataCopyPad(gradInputGm_.template ReinterpretCast<T>()[base], giT, outParams);
            if constexpr (std::is_same<T, float>::value) {
                // One 4-byte result per row: a sub-block still occupies a whole block slot on
                // the UB side, so the stride is one block less than the row pitch.
                DataCopyExtParams sumParams{static_cast<uint16_t>(nb), static_cast<uint32_t>(sizeof(float)),
                                            static_cast<uint32_t>(pitch / 8u - 1u), 0, 0};
                if (has_scale_) {
                    DataCopyPad(gradScaleGm_[b], reduced, sumParams);
                }
                if (has_shift_) {
                    DataCopyPad(gradShiftGm_[b], reduced[nb * pitch], sumParams);
                }
            } else {
                // One value per 32B raw row: each short block occupies a whole block slot.
                DataCopyExtParams sumParams{static_cast<uint16_t>(nb), static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
                if (has_scale_) {
                    DataCopyPad(gradScaleGm_.template ReinterpretCast<T>()[b], sumsT_.Get<T>(), sumParams);
                }
                if (has_shift_) {
                    DataCopyPad(gradShiftGm_.template ReinterpretCast<T>()[b], sumsT_.Get<T>()[nb * pitch], sumParams);
                }
            }
            PipeBarrier<PIPE_ALL>();
            b += nb;
        }
    }

    // ---- Contiguous batch tiles (fp32, 2 <= D <= 8) -------------------------------------------
    // Tile layout per tensor: [batch][btSlot_ 32B words], a batch being its L*D
    // contiguous floats. The element at lane j of word w is column (8*w + j) % D, so a
    // 64-bit lane mask selects one column of one 8-word register: the same mask drives
    // the scale multiply of grad_input and the per-batch column sums.
    __aicore__ inline void InitContigBuffers()
    {
        const uint32_t nb = btNb_;
        const uint32_t tileBytes = nb * btSlot_ * 32u + 512u;
        // Interleave pairs whole 32-lane registers and its second destination must stay
        // 32B aligned, so the element count of a stream is rounded up to a multiple of 32.
        const uint32_t n2 = (nb + 31u) & ~31u;
        ctN2_ = n2;
        ctRes_ = n2 + 64u;
        ctLev2_ = 2u * n2 + 64u;
        ctLev4_ = 4u * n2 + 64u;
        pipe.InitBuffer(goT_, tileBytes);
        pipe.InitBuffer(inT_, tileBytes);
        pipe.InitBuffer(giT_, tileBytes);
        pipe.InitBuffer(prodF_, tileBytes);
        pipe.InitBuffer(scaleF_, nb * 32u + 512u);
        // Per scale stream: 2 floats per batch before the broadcast, 2 words per batch after.
        pipe.InitBuffer(colT_, ctKs_ * n2 * 8u + 256u);
        pipe.InitBuffer(scT_, ctKs_ * n2 * 64u + 256u);
        // One packed result stream per column, then a zero stream for the odd columns.
        pipe.InitBuffer(resT_, (static_cast<uint32_t>(D_) + 1u) * ctRes_ * 4u);
        pipe.InitBuffer(levT_, (4u * ctLev2_ + 2u * ctLev4_) * 4u);
        pipe.InitBuffer(rowT_, 2u * 8u * n2 * 4u + 256u);
        // Four running sums and one scratch stream for the column sums.
        pipe.InitBuffer(tmpF_, 5u * ctRes_ * 4u);
    }

    // ctMask1_[c]: the lanes of every block (one batch per block) that hold column c.
    // ctMask_[c][p]: the lanes of one 8-word register whose first word starts at element
    // p (mod D) that hold column c.
    __aicore__ inline void InitContigMasks()
    {
        const uint32_t d = static_cast<uint32_t>(D_);
        for (uint32_t c = 0; c < d; ++c) {
            uint64_t m1 = 0;
            for (uint32_t w = 0; w < 8u; ++w) {
                for (uint32_t j = 0; j < 8u; ++j) {
                    if (j % d == c) {
                        m1 |= 1ULL << (8u * w + j);
                    }
                }
            }
            ctMask1_[c] = m1;
            for (uint32_t p = 0; p < d; ++p) {
                uint64_t m = 0;
                for (uint32_t w = 0; w < 8u; ++w) {
                    for (uint32_t j = 0; j < 8u; ++j) {
                        if ((p + 8u * w + j) % d == c) {
                            m |= 1ULL << (8u * w + j);
                        }
                    }
                }
                ctMask_[c][p] = m;
            }
        }
    }

    // resT_ stream c = the per-batch sums of column c of src (packed, one float per batch).
    __aicore__ inline void ContigColumnSums(const LocalTensor<float>& src, uint32_t nb)
    {
        const uint32_t d = static_cast<uint32_t>(D_);
        LocalTensor<float> res = resT_.Get<float>();
        if (btSlot_ == 1u) {
            // One batch per block: a repeat reduces eight batches at once.
            for (uint32_t c = 0; c < d; ++c) {
                uint64_t mask[2] = {ctMask1_[c], 0ULL};
                ReduceDataBlock<ReduceType::SUM>(res[c * ctRes_], src, mask, static_cast<int32_t>((nb + 7u) / 8u), 1, 1,
                                                 8);
                PipeBarrier<PIPE_V>();
            }
            return;
        }
        // One register window per batch: the registers of a slot are reduced separately
        // and their partial sums are combined pairwise (four running sums, then a tree),
        // so a long slot does not accumulate the rounding error of a sequential chain.
        LocalTensor<float> acc = tmpF_.Get<float>();
        LocalTensor<float> partial = acc[4u * ctRes_];
        const uint32_t runs = (ctRegs_ < 4u) ? ctRegs_ : 4u;
        for (uint32_t c = 0; c < d; ++c) {
            const LocalTensor<float> resC = res[c * ctRes_];
            for (uint32_t r = 0; r < ctRegs_; ++r) {
                const uint32_t valid = (btSlot_ - 8u * r < 8u) ? (btSlot_ - 8u * r) : 8u;
                const uint64_t vmask = (valid == 8u) ? ~0ULL : ((1ULL << (8u * valid)) - 1ULL);
                uint64_t mask[2] = {ctMask_[c][(64u * r) % d] & vmask, 0ULL};
                const LocalTensor<float> run = acc[(r % 4u) * ctRes_];
                LocalTensor<float> dst = (r < 4u) ? run : partial;
                ReduceRepeat<ReduceType::SUM>(dst, src[64u * r], mask, static_cast<int32_t>(nb), 1, 1,
                                              static_cast<int32_t>(btSlot_));
                PipeBarrier<PIPE_V>();
                if (r >= 4u) {
                    Add(run, run, partial, static_cast<int32_t>(nb));
                    PipeBarrier<PIPE_V>();
                }
            }
            const LocalTensor<float> acc0 = acc[0];
            const LocalTensor<float> acc2 = acc[2u * ctRes_];
            if (runs == 1u) {
                Adds(resC, acc0, 0.0f, static_cast<int32_t>(nb));
            } else {
                Add(acc0, acc0, acc[ctRes_], static_cast<int32_t>(nb));
                PipeBarrier<PIPE_V>();
                if (runs == 2u) {
                    Adds(resC, acc0, 0.0f, static_cast<int32_t>(nb));
                } else {
                    if (runs == 4u) {
                        Add(acc2, acc2, acc[3u * ctRes_], static_cast<int32_t>(nb));
                        PipeBarrier<PIPE_V>();
                    }
                    Add(resC, acc0, acc2, static_cast<int32_t>(nb));
                }
            }
            PipeBarrier<PIPE_V>();
        }
    }

    // Packed per-batch sums of column c; columns beyond D read as a zero stream.
    __aicore__ inline LocalTensor<float> ContigColumn(uint32_t c)
    {
        LocalTensor<float> res = resT_.Get<float>();
        return (c < static_cast<uint32_t>(D_)) ? res[c * ctRes_] : res[static_cast<uint32_t>(D_) * ctRes_];
    }

    // rows = one word per batch holding the sums of columns 0..D-1; D of 2, 4 or 8 packs
    // the word exactly, so the rows of a tile then stay contiguous.
    __aicore__ inline void ContigPackRows(const LocalTensor<float>& rows)
    {
        const uint32_t d = static_cast<uint32_t>(D_);
        const uint32_t n2 = ctN2_;
        LocalTensor<float> lev = levT_.Get<float>();
        // Interleave alternates single elements, so a row word is the interleave of its
        // even and odd column positions, and each of those two 4-column groups is again
        // the interleave of its own even and odd positions.
        const LocalTensor<float> xe = lev[0];
        const LocalTensor<float> xo = lev[ctLev2_];
        const LocalTensor<float> ye = lev[2u * ctLev2_];
        const LocalTensor<float> yo = lev[3u * ctLev2_];
        const LocalTensor<float> x = lev[4u * ctLev2_];
        const LocalTensor<float> y = lev[4u * ctLev2_ + ctLev4_];
        if (d == 2u) {
            Interleave(rows, rows[n2], ContigColumn(0), ContigColumn(1), static_cast<int32_t>(n2));
            PipeBarrier<PIPE_V>();
            return;
        }
        if (d == 4u) {
            Interleave(xe, xe[n2], ContigColumn(0), ContigColumn(2), static_cast<int32_t>(n2));
            Interleave(ye, ye[n2], ContigColumn(1), ContigColumn(3), static_cast<int32_t>(n2));
            PipeBarrier<PIPE_V>();
            Interleave(rows, rows[2u * n2], xe, ye, static_cast<int32_t>(2u * n2));
            PipeBarrier<PIPE_V>();
            return;
        }
        Interleave(xe, xe[n2], ContigColumn(0), ContigColumn(4), static_cast<int32_t>(n2));
        Interleave(xo, xo[n2], ContigColumn(2), ContigColumn(6), static_cast<int32_t>(n2));
        Interleave(ye, ye[n2], ContigColumn(1), ContigColumn(5), static_cast<int32_t>(n2));
        Interleave(yo, yo[n2], ContigColumn(3), ContigColumn(7), static_cast<int32_t>(n2));
        PipeBarrier<PIPE_V>();
        Interleave(x, x[2u * n2], xe, xo, static_cast<int32_t>(2u * n2));
        Interleave(y, y[2u * n2], ye, yo, static_cast<int32_t>(2u * n2));
        PipeBarrier<PIPE_V>();
        Interleave(rows, rows[4u * n2], x, y, static_cast<int32_t>(4u * n2));
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ProcessContigBatchTiles()
    {
        InitContigMasks();
        const uint32_t d = static_cast<uint32_t>(D_);
        const uint32_t slot = btSlot_;
        const uint32_t real = static_cast<uint32_t>(L_) * d;
        const uint32_t realBytes = real * 4u;
        // A batch block is zero padded to its whole btSlot_ words, so the blocks of the
        // tile are contiguous on both sides and need no stride.
        const DataCopyPadExtParams<float> inPad{true, 0, static_cast<uint8_t>((8u - real % 8u) % 8u), 0.0f};
        const DataCopyPadExtParams<float> scPad{true, 0, static_cast<uint8_t>(8u - d), 0.0f};
        // The path only runs for fp32, but every dtype instantiation must compile.
        GlobalTensor<float> goGm = gradOutputGm_.template ReinterpretCast<float>();
        GlobalTensor<float> inGm = inputGm_.template ReinterpretCast<float>();
        GlobalTensor<float> giGm = gradInputGm_.template ReinterpretCast<float>();
        GlobalTensor<float> scGm = scaleGm_.template ReinterpretCast<float>();
        GlobalTensor<float> gsGm = gradScaleGm_.template ReinterpretCast<float>();
        GlobalTensor<float> ghGm = gradShiftGm_.template ReinterpretCast<float>();
        LocalTensor<float> goF = goT_.Get<float>();
        LocalTensor<float> inF = inT_.Get<float>();
        LocalTensor<float> giF = giT_.Get<float>();
        LocalTensor<float> prod = prodF_.Get<float>();
        LocalTensor<float> scaleF = scaleF_.Get<float>();
        LocalTensor<float> col = colT_.Get<float>();
        LocalTensor<float> sc = scT_.Get<float>();
        const uint32_t colStride = 2u * ctN2_;
        const uint32_t scStride = 8u * colStride;
        LocalTensor<float> rowS = rowT_.Get<float>();
        LocalTensor<float> rowH = rowT_.Get<float>()[8u * ctN2_];
        Duplicate<float>(resT_.Get<float>()[d * ctRes_], 0.0f, static_cast<int32_t>(ctN2_));
        PipeBarrier<PIPE_V>();
        uint64_t b = b_index_;
        const uint64_t bEnd = b_index_ + tileNumB_;
        while (b < bEnd) {
            const uint32_t nb = (bEnd - b < btNb_) ? static_cast<uint32_t>(bEnd - b) : btNb_;
            const uint32_t tileElems = nb * slot * 8u;
            const uint64_t base = b * real;
            DataCopyExtParams inParams{static_cast<uint16_t>(nb), realBytes, 0, 0, 0};
            DataCopyPad(goF, goGm[base], inParams, inPad);
            DataCopyPad(inF, inGm[base], inParams, inPad);
            if (has_scale_) {
                DataCopyExtParams scParams{static_cast<uint16_t>(nb), d * 4u, 0, 0, 0};
                DataCopyPad(scaleF, scGm[b * d], scParams, scPad);
            }
            PipeBarrier<PIPE_ALL>();

            if (has_scale_) {
                Mul(prod, inF, goF, static_cast<int32_t>(tileElems));
                PipeBarrier<PIPE_V>();
                // Columns k and k+4 of every batch: both lanes are squeezed out of the
                // scale words, then each value is broadcast into its own 32B word.
                for (uint32_t k = 0; k < ctKs_; ++k) {
                    uint64_t rsvd = 0;
                    GatherMask(col[k * colStride], scaleF, static_cast<uint8_t>(3u + k), false, nb * 8u,
                               GatherMaskParams(1, static_cast<uint16_t>((nb + 7u) / 8u), 8, 0), rsvd);
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t k = 0; k < ctKs_; ++k) {
                    Brcb(sc[k * scStride], col[k * colStride], static_cast<uint8_t>(((nb + 7u) / 8u) * 2u),
                         BrcbRepeatParams(1, 8));
                }
                PipeBarrier<PIPE_V>();
                for (uint32_t c = 0; c < d; ++c) {
                    // Column k sits in the even words of stream k, column k+4 in the odd ones.
                    const LocalTensor<float> s1 = sc[(c % 4u) * scStride + (c / 4u) * 8u];
                    if (slot == 1u) {
                        // One batch per block, every block picks its own scale word.
                        uint64_t mask[2] = {ctMask1_[c], 0ULL};
                        Mul(giF, goF, s1, mask, static_cast<uint8_t>((nb + 7u) / 8u),
                            BinaryRepeatParams(1, 1, 2, 8, 8, 16));
                    } else {
                        for (uint32_t r = 0; r < ctRegs_; ++r) {
                            const uint32_t valid = (slot - 8u * r < 8u) ? (slot - 8u * r) : 8u;
                            const uint64_t vmask = (valid == 8u) ? ~0ULL : ((1ULL << (8u * valid)) - 1ULL);
                            uint64_t mask[2] = {ctMask_[c][(64u * r) % d] & vmask, 0ULL};
                            // Repeat strides are 8-bit fields: a slot of 256 words or more
                            // takes the batches one per call instead of one strided repeat.
                            const uint32_t repMax = (slot < 256u) ? 255u : 1u;
                            for (uint32_t b0 = 0; b0 < nb; b0 += repMax) {
                                const uint32_t rep = (nb - b0 < repMax) ? (nb - b0) : repMax;
                                Mul(giF[(b0 * slot + 8u * r) * 8u], goF[(b0 * slot + 8u * r) * 8u], s1[b0 * 16u], mask,
                                    static_cast<uint8_t>(rep),
                                    BinaryRepeatParams(1, 1, 0, static_cast<uint16_t>(slot),
                                                       static_cast<uint16_t>(slot), 2));
                            }
                        }
                    }
                    PipeBarrier<PIPE_V>();
                }
            } else {
                // Without a scale, grad_input is grad_output itself.
                DataCopy(giF, goF, static_cast<int32_t>(tileElems));
                PipeBarrier<PIPE_ALL>();
            }
            PipeBarrier<PIPE_ALL>();

            if (has_scale_) {
                ContigColumnSums(prod, nb);
                ContigPackRows(rowS);
            }
            if (has_shift_) {
                ContigColumnSums(goF, nb);
                ContigPackRows(rowH);
            }
            PipeBarrier<PIPE_ALL>();
            DataCopyExtParams outParams{static_cast<uint16_t>(nb), realBytes, 0, 0, 0};
            DataCopyPad(giGm[base], giF, outParams);
            // Rows that fill whole words leave as one block, the others one block per batch.
            const bool packedRows = (d == 2u || d == 4u || d == 8u);
            DataCopyExtParams sumParams{static_cast<uint16_t>(packedRows ? 1u : nb), (packedRows ? nb : 1u) * d * 4u, 0,
                                        0, 0};
            if (has_scale_) {
                DataCopyPad(gsGm[b * d], rowS, sumParams);
            }
            if (has_shift_) {
                DataCopyPad(ghGm[b * d], rowH, sumParams);
            }
            PipeBarrier<PIPE_ALL>();
            b += nb;
        }
    }

    // General batch tile: [batch][row][btPitchF_ floats]. Rows of one batch are contiguous
    // and batches follow each other, so an operation that walks rows with a fixed stride
    // stays aligned on every batch. Each batch is reduced and written out inside the tile.
    __aicore__ inline void ProcessBatchTiles()
    {
        if (btContig_) {
            ProcessContigBatchTiles();
            return;
        }
        if (btFlat_) {
            ProcessFlatBatchTiles();
            return;
        }
        const uint32_t pitch = btPitchF_;
        const uint32_t rowsPerBatch = static_cast<uint32_t>(L_);
        const uint32_t rawPerBlock = 32u / sizeof(T);
        const uint32_t rowBytesT = static_cast<uint32_t>(D_) * sizeof(T);
        const uint32_t rowAlign = (rowBytesT + 31u) & ~31u;
        const uint32_t rowPad = static_cast<uint8_t>((rowAlign - rowBytesT) / sizeof(T));
        // DataCopyPad strides are counted in 32-byte blocks; blockLen is in bytes.
        const uint32_t rowGapBlocks = (pitch * static_cast<uint32_t>(sizeof(float)) - rowAlign) / 32u;
        uint64_t b = b_index_;
        const uint64_t bEnd = b_index_ + tileNumB_;
        while (b < bEnd) {
            const uint32_t nb = (bEnd - b < btNb_) ? static_cast<uint32_t>(bEnd - b) : btNb_;
            const uint32_t rows = nb * rowsPerBatch;
            const uint32_t tileElems = rows * pitch;
            const uint64_t base = b * L_ * D_;
            LocalTensor<T> goT = goT_.Get<T>();
            LocalTensor<T> inT = inT_.Get<T>();
            LocalTensor<T> giT = giT_.Get<T>();
            LocalTensor<T> scaleT = scaleT_.Get<T>();
            LocalTensor<float> prod = prodF_.Get<float>();
            LocalTensor<float> sums = sumsF_.Get<float>();
            LocalTensor<float> goF;
            LocalTensor<float> inF;
            LocalTensor<float> giF;
            LocalTensor<float> scaleF;

            DataCopyExtParams inParams{static_cast<uint16_t>(rows), rowBytesT, 0, rowGapBlocks, 0};
            DataCopyPadExtParams<T> inPad{true, 0, static_cast<uint8_t>(rowPad), static_cast<T>(0)};
            DataCopyPad(goT, gradOutputGm_.template ReinterpretCast<T>()[base], inParams, inPad);
            DataCopyPad(inT, inputGm_.template ReinterpretCast<T>()[base], inParams, inPad);
            if (has_scale_) {
                DataCopyExtParams scParams{static_cast<uint16_t>(nb), rowBytesT, 0, rowGapBlocks, 0};
                DataCopyPad(scaleT, scaleGm_.template ReinterpretCast<T>()[b * D_], scParams, inPad);
            }
            PipeBarrier<PIPE_ALL>();

            if constexpr (std::is_same<T, float>::value) {
                goF = goT.template ReinterpretCast<float>();
                inF = inT.template ReinterpretCast<float>();
                giF = giT.template ReinterpretCast<float>();
                scaleF = scaleT.template ReinterpretCast<float>();
            } else {
                goF = gradOutF_.Get<float>();
                inF = inputF_.Get<float>();
                giF = inF;
                scaleF = scaleF_.Get<float>();
                // Only the D real columns of a row carry data; the rest must read as zero.
                Duplicate<float>(goF, 0.0f, static_cast<int32_t>(tileElems));
                Duplicate<float>(inF, 0.0f, static_cast<int32_t>(tileElems));
                if (has_scale_) {
                    Duplicate<float>(scaleF, 0.0f, static_cast<int32_t>(nb * pitch));
                }
                PipeBarrier<PIPE_V>();
                CastRowsUp(goF, goT, rows, static_cast<uint32_t>(D_), btPitchRaw());
                CastRowsUp(inF, inT, rows, static_cast<uint32_t>(D_), btPitchRaw());
                if (has_scale_) {
                    CastRowsUp(scaleF, scaleT, nb, static_cast<uint32_t>(D_), btPitchRaw());
                }
            }

            if (has_scale_) {
                Mul(prod, inF, goF, static_cast<int32_t>(tileElems));
                PipeBarrier<PIPE_V>();
                MulByBatchScale(giF, goF, scaleF, nb, rowsPerBatch, pitch);
            } else {
                // Without a scale, grad_input is grad_output itself.
                DataCopy(giF, goF, static_cast<int32_t>(tileElems));
                PipeBarrier<PIPE_ALL>();
            }
            if constexpr (!std::is_same<T, float>::value) {
                CastRowsDown(giT, giF, rows, static_cast<uint32_t>(D_), btPitchRaw());
            }

            if (has_scale_) {
                for (uint32_t step = 1; step < rowsPerBatch; step <<= 1) {
                    TreeLevelAdd(prod, nb, step, rowsPerBatch, pitch);
                }
                GatherBatchRows(sums, prod, nb, rowsPerBatch, pitch);
            }
            if (has_shift_) {
                for (uint32_t step = 1; step < rowsPerBatch; step <<= 1) {
                    TreeLevelAdd(goF, nb, step, rowsPerBatch, pitch);
                }
                GatherBatchRows(sums[nb * pitch], goF, nb, rowsPerBatch, pitch);
            }
            if constexpr (!std::is_same<T, float>::value) {
                CastRowsDown(sumsT_.Get<T>(), sums, 2 * nb, static_cast<uint32_t>(D_), btPitchRaw());
            }
            PipeBarrier<PIPE_ALL>();

            DataCopyExtParams outParams{static_cast<uint16_t>(rows), rowBytesT, rowGapBlocks, 0, 0};
            DataCopyPad(gradInputGm_.template ReinterpretCast<T>()[base], giT, outParams);
            DataCopyExtParams sumParams{static_cast<uint16_t>(nb), rowBytesT, rowGapBlocks, 0, 0};
            if (has_scale_) {
                if constexpr (std::is_same<T, float>::value) {
                    DataCopyPad(gradScaleGm_[b * D_], sums, sumParams);
                } else {
                    DataCopyPad(gradScaleGm_.template ReinterpretCast<T>()[b * D_], sumsT_.Get<T>(), sumParams);
                }
            }
            if (has_shift_) {
                if constexpr (std::is_same<T, float>::value) {
                    DataCopyPad(gradShiftGm_[b * D_], sums[nb * pitch], sumParams);
                } else {
                    DataCopyPad(gradShiftGm_.template ReinterpretCast<T>()[b * D_], sumsT_.Get<T>()[nb * btPitchRaw()],
                                sumParams);
                }
            }
            PipeBarrier<PIPE_ALL>();
            b += nb;
        }
    }

    __aicore__ inline void CopyOutScaleShift(uint64_t ssOffset)
    {
        if (has_scale_) {
            DataCopyExtParams scaleParams{1, static_cast<uint32_t>(rowBytes), 0, 0, 0};
            if constexpr (std::is_same<T, float>::value) {
                DataCopyPad(gradScaleGm_[ssOffset], accScaleF_.Get<float>(), scaleParams);
            } else {
                LocalTensor<T> out = castOutScaleT_.Get<T>();
                LocalTensor<float> acc = accScaleF_.Get<float>();
                for (uint32_t off = 0; off < d_size; off += COMPUTE_CHUNK) {
                    uint32_t n = (d_size - off < COMPUTE_CHUNK) ? (d_size - off) : COMPUTE_CHUNK;
                    Cast(out[off], acc[off], RoundMode::CAST_RINT, n);
                    PipeBarrier<PIPE_V>();
                }
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(gradScaleGm_[ssOffset], out, scaleParams);
            }
            PipeBarrier<PIPE_ALL>();
        }
        if (has_shift_) {
            DataCopyExtParams shiftParams{1, static_cast<uint32_t>(rowBytes), 0, 0, 0};
            if constexpr (std::is_same<T, float>::value) {
                DataCopyPad(gradShiftGm_[ssOffset], accShiftF_.Get<float>(), shiftParams);
            } else {
                LocalTensor<T> out = castOutShiftT_.Get<T>();
                LocalTensor<float> acc = accShiftF_.Get<float>();
                for (uint32_t off = 0; off < d_size; off += COMPUTE_CHUNK) {
                    uint32_t n = (d_size - off < COMPUTE_CHUNK) ? (d_size - off) : COMPUTE_CHUNK;
                    Cast(out[off], acc[off], RoundMode::CAST_RINT, n);
                    PipeBarrier<PIPE_V>();
                }
                PipeBarrier<PIPE_ALL>();
                DataCopyPad(gradShiftGm_[ssOffset], out, shiftParams);
            }
            PipeBarrier<PIPE_ALL>();
        }
    }
};
} // namespace AscendC

template <uint8_t tilingStrategy, bool isScale, bool isShift>
__global__ __aicore__ void modulate_grad(GM_ADDR grad_Output, GM_ADDR Input, GM_ADDR Scale, GM_ADDR Shift,
                                         GM_ADDR grad_input, GM_ADDR grad_scale, GM_ADDR grad_shift, GM_ADDR workspace,
                                         GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ModulateGradRegbaseTilingData);
    GET_TILING_DATA(tilingData, tiling);
    using namespace AscendC;
#if defined(DTYPE_GRAD_OUTPUT)
    AscendC::ModulateGradKernel<DTYPE_GRAD_OUTPUT, tilingStrategy, isScale, isShift> kernel;
    kernel.Init(tilingData, Input, grad_Output, grad_input, Scale, grad_scale, grad_shift, workspace);
    kernel.Process();
#endif
}
