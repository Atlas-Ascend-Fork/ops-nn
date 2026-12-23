/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or
 * modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 *
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS
 * SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT
 * NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of
 * the software repository for the full text of the License.
 */

#pragma once
#include "kernel_operator.h"
#include "lib/matmul_intf.h"
namespace ChunkLossGradArch22Opt {
using namespace AscendC;
constexpr uint16_t LOGITS_READY = 8;
constexpr uint16_t G_READY = 9;
constexpr uint16_t PARTIAL_READY = 10;
constexpr uint16_t SLOT_RELEASED = 11;
constexpr uint16_t PANEL_FLAG_STRIDE = 4;
constexpr uint32_t MAX_VOCAB_TILE = 128;
constexpr uint32_t WEIGHT_K = 1024;
constexpr uint32_t MAX_LANE_ROWS = 256;
constexpr uint32_t BATCH_ROWS = 16;
constexpr uint32_t BATCH_COUNT = MAX_LANE_ROWS / BATCH_ROWS;
constexpr uint32_t STATE_BYTES = MAX_LANE_ROWS * (sizeof(float) * 2 + sizeof(int64_t));
constexpr uint32_t SCALAR_BYTES = 64;
constexpr uint32_t BROADCAST_FLOATS = MAX_LANE_ROWS * 8;
// Each lane caches coefficients for up to MAX_LANE_ROWS at a time.
constexpr uint32_t VECTOR_ELEMENTS = BATCH_ROWS * MAX_VOCAB_TILE;
constexpr uint32_t OPT_UB_BYTES = 2 * VECTOR_ELEMENTS * (sizeof(float) + sizeof(half)) + STATE_BYTES + SCALAR_BYTES +
                                  BROADCAST_FLOATS * sizeof(float) * 2;
static_assert(OPT_UB_BYTES <= 4096 * (sizeof(float) * 2 + sizeof(half)) + 8192,
              "Vector buffers must fit the UB bound checked by host tiling");
// Enable Matmul's stride guard for rows beyond the 16-bit ND-to-NZ limit.
constexpr auto MM_CONFIG = GetMDLConfig(true, false, 0, false, false, false, false, true, true, false, false, false);
template <class InputType>
using LogitsMatmul = matmul::MatmulImpl<matmul::MatmulType<TPosition::GM, CubeFormat::ND, InputType>,
                                        matmul::MatmulType<TPosition::GM, CubeFormat::ND, InputType, true>,
                                        matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
                                        matmul::MatmulType<TPosition::GM, CubeFormat::ND, InputType>, MM_CONFIG>;
template <class InputType>
using WeightMatmul = matmul::MatmulImpl<matmul::MatmulType<TPosition::GM, CubeFormat::ND, InputType, true>,
                                        matmul::MatmulType<TPosition::GM, CubeFormat::ND, InputType>,
                                        matmul::MatmulType<TPosition::GM, CubeFormat::ND, float>,
                                        matmul::MatmulType<TPosition::GM, CubeFormat::ND, InputType>, MM_CONFIG>;

template <class InputType, class Tiling>
class Kernel {
public:
    __aicore__ inline void Init(GM_ADDR hidden, GM_ADDR weight, GM_ADDR labels, GM_ADDR maximum, GM_ADDR sum,
                                GM_ADDR grad, GM_ADDR output, GM_ADDR workspace, const Tiling& tiling)
    {
        tilingData = tiling;
        group = GetBlockIdx();
        lane = 0;
        if ASCEND_IS_AIV {
            group = GetBlockIdx() / 2;
            lane = GetBlockIdx() % 2;
        }
        hiddenGm.SetGlobalBuffer((__gm__ InputType*)hidden);
        weightGm.SetGlobalBuffer((__gm__ InputType*)weight);
        labelsGm.SetGlobalBuffer((__gm__ int64_t*)labels);
        softmaxMaxGm.SetGlobalBuffer((__gm__ float*)maximum);
        softmaxSumGm.SetGlobalBuffer((__gm__ float*)sum);
        upstream.SetGlobalBuffer((__gm__ float*)grad);
        gradWeightGm.SetGlobalBuffer((__gm__ InputType*)output);
        auto base = GetUserWorkspace(workspace) + uint64_t(group) * tilingData.coreWorkspaceBytes;
        vocabTile = tilingData.vocabTile;
        hiddenPitch = tilingData.hiddenDim;
        logitsGradGm.SetGlobalBuffer((__gm__ InputType*)base);
        // Each logits slot is released before Cube reuses it for dW.
        panelBase = base;
        auto scratch = (__gm__ float*)(base + tilingData.logitsGradBytes);
        logits.SetGlobalBuffer(scratch);
        partial.SetGlobalBuffer(scratch);
        if ASCEND_IS_AIC {
            logitsMatmul.Init(&tilingData.logitsTiling, &pipe);
            gradWeightMatmul.Init(&tilingData.weightTiling, &pipe);
        }
        if ASCEND_IS_AIV {
            pipe.InitBuffer(inputBuf, 2 * VECTOR_ELEMENTS * sizeof(float));
            pipe.InitBuffer(outputBuf, 2 * VECTOR_ELEMENTS * sizeof(InputType));
            pipe.InitBuffer(stateBuf, STATE_BYTES + SCALAR_BYTES);
            pipe.InitBuffer(broadcastBuf, BROADCAST_FLOATS * sizeof(float) * 2);
            InitEvents();
            if (tilingData.numTokens <= 2 * MAX_LANE_ROWS) {
                const uint32_t rows = (tilingData.numTokens + 127) / 128 * 64;
                const uint32_t begin = lane * rows;
                const uint32_t remaining = tilingData.numTokens > begin ? tilingData.numTokens - begin : 0;
                CacheVectorState(begin, rows, remaining < rows ? remaining : rows);
            }
        }
    }

    __aicore__ inline void Process(bool pipeline, bool segmented)
    {
        if (segmented) {
            ProcessSegments();
        } else if (pipeline) {
            ProcessVocabPipeline();
        } else {
            ProcessTokenSlices();
        }
        if ASCEND_IS_AIV {
            DrainEvents();
        }
        if ASCEND_IS_AIC {
            logitsMatmul.End();
            gradWeightMatmul.End();
        }
    }

private:
    // Z(i+1) overlaps G(i). Publish G(i) only after the previous dW
    // has been consumed by both lanes, so a single FP32 output suffices.
    __aicore__ inline void ProcessVocabPipeline()
    {
        const uint64_t stride = uint64_t(tilingData.coreNum) * vocabTile;
        const uint64_t first = uint64_t(group) * vocabTile;
        const uint64_t pairBytes = tilingData.logitsBytes + tilingData.logitsGradBytes;
        partial.SetGlobalBuffer((__gm__ float*)(panelBase + 2 * pairBytes));
        uint32_t slot = 0;
        uint32_t previous = 0;
        for (uint64_t offset = first; offset < tilingData.vocabSize + stride; offset += stride) {
            const uint64_t left = offset < tilingData.vocabSize ? tilingData.vocabSize - offset : 0;
            const uint32_t count = left < vocabTile ? left : vocabTile;
            const auto flag = slot * PANEL_FLAG_STRIDE;
            if (count) {
                auto base = panelBase + slot * pairBytes;
                logits.SetGlobalBuffer((__gm__ float*)(base + tilingData.logitsGradBytes));
                if ASCEND_IS_AIC {
                    ComputeLogits(offset, count, 0, tilingData.numTokens, 0);
                    CrossCoreSetFlag<2, PIPE_FIX>(LOGITS_READY + flag);
                }
                if ASCEND_IS_AIV {
                    logitsGradGm.SetGlobalBuffer((__gm__ InputType*)base);
                    CrossCoreWaitFlag(LOGITS_READY + flag);
                    MakeGBatched(offset, count, 0, tilingData.numTokens, 0);
                }
            }
            slot ^= 1;
            if (previous) {
                if ASCEND_IS_AIC {
                    logitsGradGm.SetGlobalBuffer((__gm__ InputType*)(panelBase + slot * pairBytes));
                    CrossCoreWaitFlag(G_READY + slot * PANEL_FLAG_STRIDE);
                    ComputeWeight(previous, 0, hiddenPitch);
                    CrossCoreSetFlag<2, PIPE_FIX>(PARTIAL_READY + slot * PANEL_FLAG_STRIDE);
                }
                if ASCEND_IS_AIV {
                    CrossCoreWaitFlag(PARTIAL_READY + slot * PANEL_FLAG_STRIDE);
                    WriteWeight(offset - stride, previous, 0, hiddenPitch);
                }
            }
            if ASCEND_IS_AIV {
                if (count) {
                    CrossCoreSetFlag<2, PIPE_MTE3>(G_READY + flag);
                }
            }
            previous = count;
        }
    }

    // Key 5 keeps the same two projection slots. G is local to one N
    // window and the stack holds one FP32 partial per live tree level.
    __aicore__ inline void ProcessSegments()
    {
        constexpr uint32_t window = Tiling::REDUCTION_TOKENS;
        const uint32_t tokens = tilingData.numTokens;
        const uint64_t stride = uint64_t(tilingData.coreNum) * vocabTile;
        const uint32_t passWidth = tilingData.vectorChunk;
        for (uint64_t v = uint64_t(group) * vocabTile; v < tilingData.vocabSize; v += stride) {
            const uint32_t count = tilingData.vocabSize - v < vocabTile ? tilingData.vocabSize - v : vocabTile;
            for (uint32_t pass = 0; pass < hiddenPitch; pass += passWidth) {
                const uint32_t width = hiddenPitch - pass < passWidth ? hiddenPitch - pass : passWidth;
                for (uint32_t first = 0; first < tokens; first += window) {
                    const uint32_t rows = tokens - first < window ? tokens - first : window;
                    BuildGradient(v, count, first, rows);
                    for (uint32_t col = 0; col < width; col += VECTOR_ELEMENTS) {
                        const uint32_t cols = width - col < VECTOR_ELEMENTS ? width - col : VECTOR_ELEMENTS;
                        if ASCEND_IS_AIC {
                            ComputeWeight(count, pass + col, cols, first, rows);
                            CrossCoreSetFlag<2, PIPE_FIX>(PARTIAL_READY);
                            CrossCoreWaitFlag(SLOT_RELEASED);
                        }
                        if ASCEND_IS_AIV {
                            CrossCoreWaitFlag(PARTIAL_READY);
                            ReduceSegment(v, count, pass, col, cols, first / window, first + rows == tokens);
                            CrossCoreSetFlag<2, PIPE_MTE3>(SLOT_RELEASED);
                        }
                    }
                }
            }
        }
    }

    __aicore__ inline void SavePartial(GlobalTensor<float> dst, LocalTensor<float>& value, uint32_t count)
    {
        SetFlag<HardEvent::V_MTE3>(outputReady[0]);
        WaitFlag<HardEvent::V_MTE3>(outputReady[0]);
        DataCopyExtParams copy{1, uint32_t(count * sizeof(float)), 0, 0, 0};
        DataCopyPad(dst, value, copy);
        auto done = pipe.FetchEventID<HardEvent::MTE3_V>();
        SetFlag<HardEvent::MTE3_V>(done);
        WaitFlag<HardEvent::MTE3_V>(done);
        SetFlag<HardEvent::V_MTE2>(inputFree[0]);
    }

    __aicore__ inline void ReduceSegment(uint64_t v, uint32_t count, uint32_t pass, uint32_t col, uint32_t cols,
                                         uint32_t index, bool final)
    {
        const uint32_t split = ((count + 1) / 2 + 15) / 16 * 16;
        const uint32_t begin = lane * split;
        const uint32_t end = count < begin + split ? count : begin + split;
        const uint32_t pitch = vocabTile * tilingData.vectorChunk;
        GlobalTensor<float> stack;
        stack.SetGlobalBuffer((__gm__ float*)(panelBase + tilingData.logitsGradBytes + 2 * tilingData.logitsBytes));
        // Each column tile occupies [Vt, cols] packed rows at every level.
        const uint32_t step = final && cols != hiddenPitch ? cols : VECTOR_ELEMENTS;
        for (uint32_t pos = begin * cols; pos < end * cols; pos += step) {
            const uint32_t size = end * cols - pos < step ? end * cols - pos : step;
            Prefetch(0, partial[pos], size);
            WaitFlag<HardEvent::MTE2_V>(inputReady[0]);
            auto sum = Input(0);
            uint32_t addr = col * vocabTile + pos;
            // Carry through consecutive occupied levels. On the last
            // window, fold every remaining level from smallest to largest.
            for (uint32_t bits = index; bits && (final || (bits & 1)); bits >>= 1, addr += pitch) {
                if (bits & 1) {
                    Prefetch(1, stack[addr], size);
                    WaitFlag<HardEvent::MTE2_V>(inputReady[1]);
                    Add(sum, sum, Input(1), size);
                    PipeBarrier<PIPE_V>();
                    SetFlag<HardEvent::V_MTE2>(inputFree[1]);
                }
            }
            if (final) {
                ScaleWeight(sum, size);
                const uint64_t dst = v * hiddenPitch + pass + col +
                                     (cols == hiddenPitch ? pos : uint64_t(pos / cols) * hiddenPitch);
                Store(0, sum, gradWeightGm[dst], size);
            } else {
                SavePartial(stack[addr], sum, size);
            }
        }
    }

    __aicore__ inline void ProcessTokenSlices()
    {
        const uint64_t stride = uint64_t(tilingData.coreNum) * vocabTile;
        const bool overlap = tilingData.numTokens > WEIGHT_K && tilingData.tokenTile == WEIGHT_K;
        for (uint64_t offset = uint64_t(group) * vocabTile; offset < tilingData.vocabSize; offset += stride) {
            const uint64_t remaining = tilingData.vocabSize - offset;
            const uint32_t count = remaining < vocabTile ? remaining : vocabTile;
            BuildGradient(offset, count, 0, tilingData.numTokens, overlap);
            // Once the penultimate projection is consumed, slot 0 can
            // already hold dW. Alternate slots so stores overlap the next
            // output tile. Keep at most one unacknowledged result.
            // With one projection the scratch still holds min(H, 2 * step)
            // columns. The second slot is used only for the remaining width.
            const uint32_t step = tilingData.tokenTile;
            for (uint32_t col = 0, slot = 0; col < hiddenPitch; col += step, slot ^= 1) {
                auto scratch = panelBase + tilingData.logitsGradBytes + slot * tilingData.logitsBytes;
                partial.SetGlobalBuffer((__gm__ float*)scratch);
                const uint32_t cols = hiddenPitch - col < step ? hiddenPitch - col : step;
                if ASCEND_IS_AIC {
                    ComputeWeight(count, col, cols, 0, tilingData.numTokens, overlap && col == 0);
                    if (col) {
                        CrossCoreWaitFlag(SLOT_RELEASED);
                    }
                    CrossCoreSetFlag<2, PIPE_FIX>(PARTIAL_READY);
                    if (col + step >= hiddenPitch) {
                        CrossCoreWaitFlag(SLOT_RELEASED);
                    }
                }
                if ASCEND_IS_AIV {
                    CrossCoreWaitFlag(PARTIAL_READY);
                    WriteWeight(offset, count, col, cols);
                    CrossCoreSetFlag<2, PIPE_MTE3>(SLOT_RELEASED);
                }
            }
        }
    }

    // With overlap, always leave the last projection in slot 1. Slot 0
    // and the first G slice are ready here. ComputeWeight drains slot 1
    // before it reads the last G slice or reuses that slot for output.
    __aicore__ inline void BuildGradient(uint64_t vocabOffset, uint32_t vocabCount, uint32_t tokenBase, uint32_t tokens,
                                         bool overlap = false)
    {
        const uint32_t step = tilingData.tokenTile;
        const uint32_t slices = (tokens + step - 1) / step;
        for (uint32_t i = 0; i < slices; ++i) {
            const uint32_t first = i * step;
            const uint32_t rows = tokens - first < step ? tokens - first : step;
            const uint32_t slot = overlap ? ((slices - i) & 1) : (i & 1);
            const uint16_t flag = slot * PANEL_FLAG_STRIDE;
            const uint32_t start = slot * step * vocabTile;
            if ASCEND_IS_AIC {
                if (i >= 2) {
                    CrossCoreWaitFlag(G_READY + flag);
                }
                ComputeLogits(vocabOffset, vocabCount, tokenBase + first, rows, start);
                CrossCoreSetFlag<2, PIPE_FIX>(LOGITS_READY + flag);
            }
            if ASCEND_IS_AIV {
                CrossCoreWaitFlag(LOGITS_READY + flag);
                MakeGBatched(vocabOffset, vocabCount, first, rows, start, tokenBase);
                CrossCoreSetFlag<2, PIPE_MTE3>(G_READY + flag);
            }
        }
        if ASCEND_IS_AIC {
            CrossCoreWaitFlag(G_READY);
            if (slices > 1 && !overlap) {
                CrossCoreWaitFlag(G_READY + PANEL_FLAG_STRIDE);
            }
        }
    }

    __aicore__ inline void InitEvents()
    {
        for (uint32_t slot = 0; slot < 2; ++slot) {
            inputReady[slot] = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_V>());
            inputFree[slot] = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_MTE2>());
            outputReady[slot] = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_MTE3>());
            outputFree[slot] = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE3_V>());
            SetFlag<HardEvent::V_MTE2>(inputFree[slot]);
            SetFlag<HardEvent::MTE3_V>(outputFree[slot]);
        }
    }

    __aicore__ inline void DrainEvents()
    {
        for (uint32_t slot = 0; slot < 2; ++slot) {
            WaitFlag<HardEvent::V_MTE2>(inputFree[slot]);
            WaitFlag<HardEvent::MTE3_V>(outputFree[slot]);
            pipe.ReleaseEventID<HardEvent::MTE2_V>(inputReady[slot]);
            pipe.ReleaseEventID<HardEvent::V_MTE2>(inputFree[slot]);
            pipe.ReleaseEventID<HardEvent::V_MTE3>(outputReady[slot]);
            pipe.ReleaseEventID<HardEvent::MTE3_V>(outputFree[slot]);
        }
    }

    __aicore__ inline LocalTensor<float> Input(uint32_t slot)
    {
        return inputBuf.GetWithOffset<float>(VECTOR_ELEMENTS, slot * VECTOR_ELEMENTS * sizeof(float));
    }

    __aicore__ inline void Prefetch(uint32_t slot, GlobalTensor<float> source, uint32_t count)
    {
        WaitFlag<HardEvent::V_MTE2>(inputFree[slot]);
        auto value = Input(slot);
        if (count < VECTOR_ELEMENTS) {
            Duplicate(value, 0.0f, VECTOR_ELEMENTS);
            SetFlag<HardEvent::V_MTE2>(inputFree[slot]);
            WaitFlag<HardEvent::V_MTE2>(inputFree[slot]);
        }
        if (count != 0) {
            DataCopyExtParams copy{1, uint32_t(count * sizeof(float)), 0, 0, 0};
            DataCopyPad(value, source, copy, DataCopyPadExtParams<float>{false, 0, 0, 0});
        }
        SetFlag<HardEvent::MTE2_V>(inputReady[slot]);
    }

    __aicore__ inline void Store(uint32_t slot, LocalTensor<float>& value, GlobalTensor<InputType> destination,
                                 uint32_t count)
    {
        WaitFlag<HardEvent::MTE3_V>(outputFree[slot]);
        auto low = outputBuf.GetWithOffset<InputType>(VECTOR_ELEMENTS, slot * VECTOR_ELEMENTS * sizeof(InputType));
        Cast(low, value, RoundMode::CAST_RINT, count);
        SetFlag<HardEvent::V_MTE2>(inputFree[slot]);
        SetFlag<HardEvent::V_MTE3>(outputReady[slot]);
        WaitFlag<HardEvent::V_MTE3>(outputReady[slot]);
        DataCopyExtParams copy{1, uint32_t(count * sizeof(InputType)), 0, 0, 0};
        DataCopyPad(destination, low, copy);
        SetFlag<HardEvent::MTE3_V>(outputFree[slot]);
    }

    __aicore__ inline void ComputeLogits(uint64_t vocabOffset, uint32_t vocabCount, uint32_t first, uint32_t rows,
                                         uint32_t start)
    {
        logitsMatmul.SetOrgShape(rows, vocabTile, hiddenPitch);
        logitsMatmul.SetSingleShape(rows, vocabCount, hiddenPitch);
        logitsMatmul.SetTensorA(hiddenGm[uint64_t(first) * hiddenPitch], false);
        logitsMatmul.SetTensorB(weightGm[vocabOffset * hiddenPitch], true);
        logitsMatmul.IterateAll(logits[start]);
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void ComputeWeight(uint32_t vocabCount, uint32_t col, uint32_t cols, uint32_t first = 0,
                                         uint32_t rows = 0, bool overlap = false)
    {
        const uint32_t tokens = rows ? rows : tilingData.numTokens;
        // Cap each Cube accumulation independently of the G window. For a
        // small FP32 output (at most one 128x256 tile), shorter reductions
        // are inexpensive. Keep the full K step for bandwidth-bound panels.
        constexpr uint32_t align = MAX_VOCAB_TILE;
        const uint32_t rowsV = tilingData.vocabSize < vocabTile ? tilingData.vocabSize : vocabTile;
        const bool compact = uint64_t(rowsV) * hiddenPitch <= MAX_VOCAB_TILE * 256;
        const uint32_t quarter = (tokens + 4 * align - 1) / (4 * align) * align;
        const uint32_t step = compact && quarter < WEIGHT_K ? quarter : WEIGHT_K;
        const uint32_t blocks = (tokens + step - 1) / step;
        for (uint32_t i = 0; i < blocks; ++i) {
            // Pair opposite ends so their large terms can cancel before
            // adding inner blocks. X keeps its original row stride.
            const uint32_t block = (i & 1) ? blocks - 1 - i / 2 : i / 2;
            const uint32_t k = block * step;
            const uint32_t rowsK = tokens - k < step ? tokens - k : step;
            if (overlap && i == 1) {
                CrossCoreWaitFlag(G_READY + PANEL_FLAG_STRIDE);
            }
            gradWeightMatmul.SetOrgShape(vocabTile, hiddenPitch, rowsK, rowsK, cols);
            gradWeightMatmul.SetSingleShape(vocabCount, cols, rowsK);
            gradWeightMatmul.SetTensorA(logitsGradGm[uint64_t(k) * vocabTile], true);
            gradWeightMatmul.SetTensorB(hiddenGm[uint64_t(first + k) * hiddenPitch + col], false);
            // One Cube owns this FP32 tile. Overwrite stale scratch on
            // the first block, then accumulate on the same Fixpipe.
            gradWeightMatmul.IterateAll(partial, i != 0);
        }
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void CacheVectorState(uint32_t rowBegin, uint32_t rows, uint32_t valid)
    {
        auto maximum = stateBuf.GetWithOffset<float>(MAX_LANE_ROWS, 0);
        auto inverseSum = stateBuf.GetWithOffset<float>(MAX_LANE_ROWS, MAX_LANE_ROWS * sizeof(float));
        auto labels = stateBuf.GetWithOffset<int64_t>(MAX_LANE_ROWS, MAX_LANE_ROWS * sizeof(float) * 2);
        auto grad = stateBuf.GetWithOffset<float>(8, STATE_BYTES + 32);
        if (valid != 0) {
            DataCopyExtParams floats{1, uint32_t(valid * sizeof(float)), 0, 0, 0};
            DataCopyExtParams integers{1, uint32_t(valid * sizeof(int64_t)), 0, 0, 0};
            DataCopyPad(maximum, softmaxMaxGm[rowBegin], floats, DataCopyPadExtParams<float>{false, 0, 0, 0});
            DataCopyPad(inverseSum, softmaxSumGm[rowBegin], floats, DataCopyPadExtParams<float>{false, 0, 0, 0});
            DataCopyPad(labels, labelsGm[rowBegin], integers, DataCopyPadExtParams<int64_t>{false, 0, 0, 0});
        }
        DataCopyExtParams scalar{1, sizeof(float), 0, 0, 0};
        DataCopyPad(grad, upstream, scalar, DataCopyPadExtParams<float>{false, 0, 0, 0});
        auto ms = pipe.FetchEventID<HardEvent::MTE2_S>();
        SetFlag<HardEvent::MTE2_S>(ms);
        WaitFlag<HardEvent::MTE2_S>(ms);
        outputScale = grad.GetValue(0);
        for (uint32_t batch = 0; batch < BATCH_COUNT; ++batch) {
            targetHeads[batch] = -1;
            ignoredRows[batch] = 0;
        }
        uint32_t targets = 0;
        for (uint32_t row = 0; row < rows; ++row) {
            if (row >= valid) {
                maximum.SetValue(row, 0.0f);
                inverseSum.SetValue(row, 1.0f);
                ignoredRows[row / BATCH_ROWS] |= 1U << (row % BATCH_ROWS);
                continue;
            }
            // Setup only: preserve the original scalar FP32 reciprocal.
            inverseSum.SetValue(row, 1.0f / inverseSum.GetValue(row));
            const int64_t label = labels.GetValue(row);
            if (label == tilingData.ignoreIndex) {
                ignoredRows[row / BATCH_ROWS] |= 1U << (row % BATCH_ROWS);
            } else if (label >= 0 && label < static_cast<int64_t>(tilingData.vocabSize)) {
                const uint32_t tile = static_cast<uint32_t>(label) / vocabTile;
                if (tile % tilingData.coreNum == group) {
                    const uint32_t batch = row / BATCH_ROWS;
                    targetTiles[targets] = tile;
                    targetOffsets[targets] = (row % BATCH_ROWS) * vocabTile + static_cast<uint32_t>(label) % vocabTile;
                    targetNext[targets] = targetHeads[batch];
                    targetHeads[batch] = static_cast<int32_t>(targets++);
                }
            }
        }
        auto sv = pipe.FetchEventID<HardEvent::S_V>();
        SetFlag<HardEvent::S_V>(sv);
        WaitFlag<HardEvent::S_V>(sv);
        auto brcbMax = broadcastBuf.GetWithOffset<float>(BROADCAST_FLOATS, 0);
        auto brcbInverse = broadcastBuf.GetWithOffset<float>(BROADCAST_FLOATS, BROADCAST_FLOATS * sizeof(float));
        Brcb(brcbMax, maximum, uint8_t(rows / 8), {1, 8});
        Brcb(brcbInverse, inverseSum, uint8_t(rows / 8), {1, 8});
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void CorrectTargets(LocalTensor<float>& values, uint32_t batch, uint32_t tile)
    {
        int32_t target = targetHeads[batch];
        while (target >= 0 && targetTiles[target] != tile) {
            target = targetNext[target];
        }
        if (target < 0) {
            return;
        }
        auto vs = pipe.FetchEventID<HardEvent::V_S>();
        SetFlag<HardEvent::V_S>(vs);
        WaitFlag<HardEvent::V_S>(vs);
        while (target >= 0) {
            if (targetTiles[target] == tile) {
                const uint32_t offset = targetOffsets[target];
                values.SetValue(offset, values.GetValue(offset) - 1.0f);
            }
            target = targetNext[target];
        }
        auto sv = pipe.FetchEventID<HardEvent::S_V>();
        SetFlag<HardEvent::S_V>(sv);
        WaitFlag<HardEvent::S_V>(sv);
    }

    __aicore__ inline void ClearVocabPadding(LocalTensor<float>& values, uint32_t vocabCount)
    {
        // Bit masks keep every Vector destination aligned to a complete repeat.
        for (uint32_t block = vocabCount / 64; block < vocabTile / 64; ++block) {
            const uint32_t valid = vocabCount > block * 64 ? vocabCount - block * 64 : 0;
            uint64_t mask[2] = {~uint64_t(0) << valid, 0};
            Duplicate(values[block * 64], 0.0f, mask, uint8_t(BATCH_ROWS), 1, vocabTile / 8);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void MakeGBatched(uint64_t vocabOffset, uint32_t vocabCount, uint32_t first, uint32_t sliceRows,
                                        uint32_t start, uint32_t tokenBase = 0)
    {
        const uint32_t laneRows = (sliceRows + 127) / 128 * 64;
        const uint32_t begin = lane * laneRows;
        for (uint32_t offset = 0; offset < laneRows; offset += MAX_LANE_ROWS) {
            const uint32_t rows = laneRows - offset < MAX_LANE_ROWS ? laneRows - offset : MAX_LANE_ROWS;
            const uint32_t local = begin + offset;
            const uint32_t remaining = sliceRows > local ? sliceRows - local : 0;
            const uint32_t valid = remaining < rows ? remaining : rows;
            if (tilingData.numTokens > 2 * MAX_LANE_ROWS) {
                CacheVectorState(tokenBase + first + local, rows, valid);
            }
            MakeGWindow(vocabOffset, vocabCount, first + local, start + local * vocabTile, rows, valid);
        }
    }

    __aicore__ inline void MakeGWindow(uint64_t vocabOffset, uint32_t vocabCount, uint32_t rowBegin, uint32_t zOffset,
                                       uint32_t rows, uint32_t valid)
    {
        auto brcbMax = broadcastBuf.GetWithOffset<float>(BROADCAST_FLOATS, 0);
        auto brcbInverse = broadcastBuf.GetWithOffset<float>(BROADCAST_FLOATS, BROADCAST_FLOATS * sizeof(float));
        // FP32 block=8 elements; each repeat advances one vocabulary row,
        // and src1 advances one block containing eight copies of its scalar.
        const uint8_t stride = vocabTile / 8;
        const BinaryRepeatParams broadcast{1, 1, 0, stride, stride, 1};
        const uint32_t firstRows = valid < BATCH_ROWS ? valid : BATCH_ROWS;
        Prefetch(0, logits[zOffset], firstRows * vocabTile);
        for (uint32_t first = 0; first < rows; first += BATCH_ROWS) {
            const uint32_t slot = (first / BATCH_ROWS) & 1;
            const uint32_t count = BATCH_ROWS * vocabTile;
            WaitFlag<HardEvent::MTE2_V>(inputReady[slot]);
            if (first + BATCH_ROWS < rows) {
                const uint32_t remaining = valid > first + BATCH_ROWS ? valid - first - BATCH_ROWS : 0;
                const uint32_t nextRows = remaining < BATCH_ROWS ? remaining : BATCH_ROWS;
                Prefetch(slot ^ 1, logits[zOffset + (first + BATCH_ROWS) * vocabTile], nextRows * vocabTile);
            }
            auto values = Input(slot);
            Sub(values, values, brcbMax[first * 8], uint64_t(64), uint8_t(BATCH_ROWS), broadcast);
            if (vocabTile == MAX_VOCAB_TILE) {
                Sub(values[64], values[64], brcbMax[first * 8], uint64_t(64), uint8_t(BATCH_ROWS), broadcast);
            }
            PipeBarrier<PIPE_V>();
            if (vocabCount != vocabTile) {
                // Avoid exponentiating padding against an unrelated real-row max.
                ClearVocabPadding(values, vocabCount);
            }
            Exp(values, values, count);
            PipeBarrier<PIPE_V>();
            Mul(values, values, brcbInverse[first * 8], uint64_t(64), uint8_t(BATCH_ROWS), broadcast);
            if (vocabTile == MAX_VOCAB_TILE) {
                Mul(values[64], values[64], brcbInverse[first * 8], uint64_t(64), uint8_t(BATCH_ROWS), broadcast);
            }
            CorrectTargets(values, first / BATCH_ROWS, static_cast<uint32_t>(vocabOffset / vocabTile));
            PipeBarrier<PIPE_V>();
            if (vocabCount != vocabTile) {
                ClearVocabPadding(values, vocabCount);
            }
            const uint32_t ignored = ignoredRows[first / BATCH_ROWS];
            if (ignored != 0) {
                for (uint32_t row = 0; row < BATCH_ROWS; ++row) {
                    if (ignored & (1U << row)) {
                        Duplicate(values[row * vocabTile], 0.0f, vocabTile);
                    }
                }
                PipeBarrier<PIPE_V>();
            }
            Store(slot, values, logitsGradGm[uint64_t(rowBegin + first) * vocabTile], count);
        }
    }

    __aicore__ inline void ScaleWeight(LocalTensor<float>& value, uint32_t count)
    {
        Muls(value, value, outputScale, count);
        PipeBarrier<PIPE_V>();
        Muls(value, value, tilingData.alpha, count);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void WriteWeight(uint64_t vocabOffset, uint32_t vocabCount, uint32_t col, uint32_t cols)
    {
        // A 16-row split keeps the two output lanes in disjoint 32-byte blocks even for odd H.
        const uint32_t rowsPerLane = ((vocabCount + 1) / 2 + 15) / 16 * 16;
        const uint32_t firstRow = lane * rowsPerLane;
        const uint32_t endRow = vocabCount < firstRow + rowsPerLane ? vocabCount : firstRow + rowsPerLane;
        if (firstRow >= endRow) {
            return;
        }
        const uint32_t rows = endRow - firstRow;
        const uint32_t chunk = cols == hiddenPitch ? VECTOR_ELEMENTS : cols;
        const uint32_t elements = rows * cols;
        const uint32_t begin = firstRow * cols;
        const uint64_t dst = (vocabOffset + firstRow) * hiddenPitch + col;
        const uint32_t stride = cols == hiddenPitch ? chunk : hiddenPitch;
        Prefetch(0, partial[begin], elements < chunk ? elements : chunk);
        for (uint32_t offset = 0, i = 0; offset < elements; offset += chunk, ++i) {
            const uint32_t slot = i & 1;
            const uint32_t count = elements - offset < chunk ? elements - offset : chunk;
            WaitFlag<HardEvent::MTE2_V>(inputReady[slot]);
            if (offset + chunk < elements) {
                const uint32_t next = offset + chunk;
                Prefetch(slot ^ 1, partial[begin + next], elements - next < chunk ? elements - next : chunk);
            }
            auto value = Input(slot);
            ScaleWeight(value, count);
            Store(slot, value, gradWeightGm[dst + uint64_t(i) * stride], count);
        }
    }

    GM_ADDR panelBase;
    Tiling tilingData;
    uint32_t group, lane;
    uint32_t hiddenPitch, vocabTile;
    float outputScale;
    int32_t targetHeads[BATCH_COUNT];
    uint32_t ignoredRows[BATCH_COUNT];
    int32_t targetNext[MAX_LANE_ROWS];
    uint32_t targetTiles[MAX_LANE_ROWS], targetOffsets[MAX_LANE_ROWS];
    TPipe pipe;
    LogitsMatmul<InputType> logitsMatmul;
    WeightMatmul<InputType> gradWeightMatmul;
    GlobalTensor<InputType> hiddenGm, weightGm, logitsGradGm, gradWeightGm;
    GlobalTensor<int64_t> labelsGm;
    GlobalTensor<float> softmaxMaxGm, softmaxSumGm, upstream, logits, partial;
    event_t inputReady[2], inputFree[2], outputReady[2], outputFree[2];
    TBuf<TPosition::VECCALC> inputBuf, outputBuf;
    TBuf<TPosition::VECCALC> stateBuf, broadcastBuf;
};
} // namespace ChunkLossGradArch22Opt
