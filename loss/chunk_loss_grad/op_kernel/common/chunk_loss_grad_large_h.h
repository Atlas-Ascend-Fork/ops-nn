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
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#include "../arch35/chunk_loss_grad_vector.h"
#endif
namespace ChunkLossGradLargeH {
using namespace AscendC;
// Mode-2 flags reuse the IDs of the existing routes (8-10). 11-14 are reserved
// by the hardware SyncAll barrier used below.
constexpr uint16_t VECTOR_READY = 8; // AIV -> AIC: panels, then the softmax gradient
constexpr uint16_t CUBE_READY = 9;   // AIC -> AIV: logits partials, then the weight gradient
constexpr uint32_t VECTOR_CHUNK = 4096;
constexpr uint32_t STAGE_ROWS = 4;
constexpr uint32_t STAGE_COLUMNS = 4096;
constexpr uint32_t MIN_LOGITS_BUFFER_ELEMENTS = 512;
// Pure-AIC MDL backend. Staged panels keep every ND row pitch inside the uint16
// range of the A2 ND2NZ copy, so the intrinsic guard never falls back to rows.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
constexpr uint32_t LOGITS_PARTIAL_BATCH = 8;
constexpr uint32_t LOGITS_TOKEN_BATCH = 4;
constexpr uint32_t OUTPUT_ROWS = 4;
constexpr uint32_t MIN_BATCHED_OUTPUT_VOCAB = 128;
constexpr auto MM_CONFIG = GetMDLConfig(false, false, 0, false, false, false, false, true, true, false, false, false);
#else
constexpr auto MM_CONFIG = GetMDLConfig(true, false, 0, false, false, false, false, true, true, false, false, false);
#endif

__aicore__ inline void WaitGroup(uint16_t flag)
{
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    CrossCoreWaitFlag<2, PIPE_S>(flag);
#else
    CrossCoreWaitFlag(flag);
#endif
}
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

// Large-H small-V route. Every core group owns one column panel of hidden and
// weight. Cube cores split the logits GEMM along H; the FP32 partials are summed
// in panel order, cast to the input type after the softmax gradient, and used by
// a second GEMM whose output columns are the same panel. The complete FP32 weight
// gradient is scaled by gradOutput and alpha before the single output cast.
template <class InputType, class Tiling>
class Kernel {
public:
    __aicore__ inline void Init(GM_ADDR hidden, GM_ADDR weight, GM_ADDR labels, GM_ADDR maximum, GM_ADDR sum,
                                GM_ADDR grad, GM_ADDR output, GM_ADDR workspace, const Tiling& tiling)
    {
        tilingData = tiling;
        group = GetBlockIdx();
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
        const uint64_t panels = tilingData.coreNum;
        const uint64_t hiddenBytes = panels * tilingData.largePanelHiddenBytes;
        const uint64_t weightBytes = panels * tilingData.largePanelWeightBytes;
        const uint64_t logitsBytes = panels * tilingData.largePanelLogitsBytes;
        const uint64_t gradientOffset = hiddenBytes + weightBytes + logitsBytes;
        auto base = GetUserWorkspace(workspace);
        hiddenPanel.SetGlobalBuffer((__gm__ InputType*)(base + group * tilingData.largePanelHiddenBytes));
        weightPanel.SetGlobalBuffer((__gm__ InputType*)(base + hiddenBytes + group * tilingData.largePanelWeightBytes));
        logitsPartials.SetGlobalBuffer((__gm__ float*)(base + hiddenBytes + weightBytes));
        gradientGm.SetGlobalBuffer((__gm__ InputType*)(base + gradientOffset));
        partial.SetGlobalBuffer((__gm__ float*)(base + gradientOffset + tilingData.largeGBytes +
                                                group * tilingData.largePanelPartialBytes));
        columnOffset = uint64_t(group) * tilingData.largePanelWidth;
        panelColumns = tilingData.hiddenDim - columnOffset < tilingData.largePanelWidth ?
                           tilingData.hiddenDim - columnOffset :
                           tilingData.largePanelWidth;
        if ASCEND_IS_AIC {
            logitsMatmul.Init(&tilingData.largeLogitsTiling, &pipe);
            weightMatmul.Init(&tilingData.largeWeightTiling, &pipe);
        }
        if ASCEND_IS_AIV {
            if (UsesStagedInput()) {
                for (uint32_t slot = 0; slot < 2; ++slot) {
                    pipe.InitBuffer(stageBuf[slot], STAGE_ROWS * STAGE_COLUMNS * sizeof(InputType));
                    stageReady[slot] = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE2_MTE3>());
                    stageFree[slot] = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE3_MTE2>());
                    SetFlag<HardEvent::MTE3_MTE2>(stageFree[slot]);
                }
                pipe.InitBuffer(zeroBuf, STAGE_ROWS * VECTOR_CHUNK * sizeof(InputType));
            }
            const uint32_t vocabPitch = tilingData.largeVocabPitch;
            const uint32_t tokenRows = LogitsTokenRows();
            const uint32_t tileElements = vocabPitch * tokenRows;
            uint32_t logitsElements = tileElements > MIN_LOGITS_BUFFER_ELEMENTS ? tileElements :
                                                                                  MIN_LOGITS_BUFFER_ELEMENTS;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
            if (!UsesStagedInput()) {
                constexpr uint32_t lanes = ChunkLossGradArch35::FLOAT_LANES;
                const uint32_t lastRowEnd = (tokenRows - 1) * tilingData.vocabSize +
                                            (vocabPitch + lanes - 1) / lanes * lanes;
                logitsElements = logitsElements > lastRowEnd ? logitsElements : lastRowEnd;
                logitsElements = (logitsElements + lanes - 1) / lanes * lanes;
            }
#endif
            pipe.InitBuffer(accumulateQ, 1, logitsElements * sizeof(float));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
            pipe.InitBuffer(sliceQ, 1, LOGITS_PARTIAL_BATCH * logitsElements * sizeof(float));
#else
            pipe.InitBuffer(sliceQ, 1, logitsElements * sizeof(float));
#endif
            pipe.InitBuffer(gradientQ, 1, vocabPitch * sizeof(InputType));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
            const uint32_t outputRows = UsesBatchedOutput() ? OUTPUT_ROWS : 1;
            pipe.InitBuffer(partialQ, 1, outputRows * VECTOR_CHUNK * sizeof(float));
            pipe.InitBuffer(outputQ, 1, outputRows * VECTOR_CHUNK * sizeof(InputType));
#else
            pipe.InitBuffer(partialQ, 1, VECTOR_CHUNK * sizeof(float));
            pipe.InitBuffer(outputQ, 1, VECTOR_CHUNK * sizeof(InputType));
#endif
        }
    }
    __aicore__ inline void Process()
    {
        const bool stageInputs = UsesStagedInput();
        if ASCEND_IS_AIC {
            if (stageInputs) {
                WaitGroup(VECTOR_READY);
            }
            ComputeLogits();
            CrossCoreSetFlag<2, PIPE_FIX>(CUBE_READY);
            WaitGroup(VECTOR_READY);
            ComputeWeight();
            CrossCoreSetFlag<2, PIPE_FIX>(CUBE_READY);
            // End releases queue events; both objects stay live across all phases.
            logitsMatmul.End();
            weightMatmul.End();
        }
        if ASCEND_IS_AIV {
            if (stageInputs) {
                StagePanels();
                CrossCoreSetFlag<2, PIPE_MTE3>(VECTOR_READY);
            }
            WaitGroup(CUBE_READY);
            // Every lane has observed its own Cube core; the barrier publishes all
            // partials to all Vector cores.
            SyncAll();
            MakeGradient();
            SyncAll();
            CrossCoreSetFlag<2, PIPE_MTE3>(VECTOR_READY);
            WaitGroup(CUBE_READY);
            ScalePartial();
            if (stageInputs) {
                for (uint32_t slot = 0; slot < 2; ++slot) {
                    WaitFlag<HardEvent::MTE3_MTE2>(stageFree[slot]);
                    pipe.ReleaseEventID<HardEvent::MTE2_MTE3>(stageReady[slot]);
                    pipe.ReleaseEventID<HardEvent::MTE3_MTE2>(stageFree[slot]);
                }
            }
        }
    }

private:
    __aicore__ inline bool UsesStagedInput() const { return tilingData.largePanelHiddenBytes != 0; }

    __aicore__ inline uint32_t LogitsTokenRows() const
    {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
        const uint32_t vocab = tilingData.vocabSize;
        if (!UsesStagedInput() && tilingData.numTokens > 2048 && vocab <= 64 && vocab % (32 / sizeof(float)) == 0) {
            return 4 * LOGITS_TOKEN_BATCH;
        }
        if (!UsesStagedInput() && vocab % ChunkLossGradArch35::FLOAT_LANES == 0 && vocab <= 256) {
            return vocab <= 64 ? 2 * LOGITS_TOKEN_BATCH : LOGITS_TOKEN_BATCH;
        }
        if (!UsesStagedInput() && vocab <= 1024 && vocab % ChunkLossGradArch35::FLOAT_LANES == 0) {
            return 2;
        }
        // Softmax operations require each token's UB row to be 32-byte aligned.
        return tilingData.numTokens >= 512 && vocab <= 64 && vocab % (32 / sizeof(float)) == 0 ? LOGITS_TOKEN_BATCH : 1;
#else
        return 1;
#endif
    }

    __aicore__ inline void ComputeLogits()
    {
        const bool stageInputs = UsesStagedInput();
        const uint32_t inputPitch = stageInputs ? tilingData.largePanelWidth : tilingData.hiddenDim;
        logitsMatmul.SetOrgShape(tilingData.numTokens, tilingData.vocabSize, inputPitch);
        logitsMatmul.SetSingleShape(tilingData.numTokens, tilingData.vocabSize, panelColumns);
        logitsMatmul.SetTensorA(stageInputs ? hiddenPanel : hiddenGm[columnOffset], false);
        logitsMatmul.SetTensorB(stageInputs ? weightPanel : weightGm[columnOffset], true);
        logitsMatmul.IterateAll(logitsPartials[uint64_t(group) * (tilingData.largePanelLogitsBytes / sizeof(float))]);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void ComputeWeight()
    {
        const bool stageInputs = UsesStagedInput();
        if (stageInputs) {
            // Staged panels are zero padded, so the full pitch is always reduced.
            weightMatmul.SetOrgShape(tilingData.largeVocabPitch, tilingData.largePanelWidth, tilingData.numTokens);
            weightMatmul.SetSingleShape(tilingData.largeVocabPitch, tilingData.largePanelWidth, tilingData.numTokens);
        } else {
            // Read the input at its original stride and keep the FP32 output in a compact panel.
            weightMatmul.SetOrgShape(tilingData.largeVocabPitch, tilingData.hiddenDim, tilingData.numTokens,
                                     tilingData.numTokens, tilingData.largePanelWidth);
            weightMatmul.SetSingleShape(tilingData.largeVocabPitch, panelColumns, tilingData.numTokens);
        }
        weightMatmul.SetTensorA(gradientGm, true);
        weightMatmul.SetTensorB(stageInputs ? hiddenPanel : hiddenGm[columnOffset], false);
        weightMatmul.IterateAll(partial);
        PipeBarrier<PIPE_ALL>();
    }
    __aicore__ inline void ReadStage(uint32_t slot, const GlobalTensor<InputType>& source, uint64_t offset,
                                     uint32_t rows, uint32_t length, uint64_t sourcePitch)
    {
        WaitFlag<HardEvent::MTE3_MTE2>(stageFree[slot]);
        auto buffer = stageBuf[slot].Get<InputType>();
        const uint32_t bytes = length * sizeof(InputType);
        // Pad the row tail explicitly so that the 32B alignment gap is written
        // with zeros instead of keeping stale buffer content.
        const uint8_t rightPadding = static_cast<uint8_t>(((bytes + 31) / 32 * 32 - bytes) / sizeof(InputType));
        DataCopyExtParams read{uint16_t(rows), uint32_t(length * sizeof(InputType)),
                               uint32_t((sourcePitch - length) * sizeof(InputType)), 0, 0};
        DataCopyPad(buffer, source[offset], read, DataCopyPadExtParams<InputType>{true, 0, rightPadding, InputType(0)});
        SetFlag<HardEvent::MTE2_MTE3>(stageReady[slot]);
    }
    __aicore__ inline void WriteStage(uint32_t slot, const GlobalTensor<InputType>& destination, uint64_t offset,
                                      uint32_t rows, uint32_t bytes, uint32_t gap)
    {
        WaitFlag<HardEvent::MTE2_MTE3>(stageReady[slot]);
        auto buffer = stageBuf[slot].Get<InputType>();
        DataCopyExtParams write{uint16_t(rows), bytes, 0, gap, 0};
        DataCopyPad(destination[offset], buffer, write);
        SetFlag<HardEvent::MTE3_MTE2>(stageFree[slot]);
    }
    // Copies the rows owned by this lane into a contiguous [rows, pitch] panel.
    // Columns past the valid width are zero filled so that both GEMMs can use
    // the complete staged pitch.
    __aicore__ inline void StagePanel(const GlobalTensor<InputType>& source, uint32_t rows, uint64_t sourcePitch,
                                      const GlobalTensor<InputType>& destination)
    {
        const uint32_t pitch = tilingData.largePanelWidth;
        const uint32_t valid = panelColumns;
        const uint32_t half = (rows + 1) / 2;
        const uint32_t begin = lane * half;
        const uint32_t end = rows < begin + half ? rows : begin + half;
        if (begin >= end) {
            return;
        }
        // ReadStage pads the final 32-byte block and WriteStage copies it
        // in full. Zero only the blocks beyond it to avoid overlapping stores.
        const uint32_t aligned = (valid + 15) / 16 * 16;
        if (aligned < pitch) {
            // A 2D copy advances through the source for every block, so the zero
            // buffer holds STAGE_ROWS complete rows and is written in row groups.
            const auto ready = static_cast<event_t>(pipe.AllocEventID<HardEvent::V_MTE3>());
            const auto free = static_cast<event_t>(pipe.AllocEventID<HardEvent::MTE3_V>());
            auto zeros = zeroBuf.Get<InputType>();
            Duplicate(zeros, InputType(0), STAGE_ROWS * VECTOR_CHUNK);
            SetFlag<HardEvent::V_MTE3>(ready);
            WaitFlag<HardEvent::V_MTE3>(ready);
            for (uint32_t row = begin; row < end; row += STAGE_ROWS) {
                const uint32_t count = end - row < STAGE_ROWS ? end - row : STAGE_ROWS;
                for (uint32_t column = aligned; column < pitch; column += VECTOR_CHUNK) {
                    const uint32_t length = pitch - column < VECTOR_CHUNK ? pitch - column : VECTOR_CHUNK;
                    DataCopyExtParams write{uint16_t(count), uint32_t(length * sizeof(InputType)), 0,
                                            uint32_t((pitch - length) * sizeof(InputType)), 0};
                    DataCopyPad(destination[uint64_t(row) * pitch + column], zeros, write);
                }
            }
            SetFlag<HardEvent::MTE3_V>(free);
            WaitFlag<HardEvent::MTE3_V>(free);
            pipe.ReleaseEventID<HardEvent::V_MTE3>(ready);
            pipe.ReleaseEventID<HardEvent::MTE3_V>(free);
        }
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
        constexpr uint32_t copyRows = STAGE_ROWS;
#else
        // Fill the existing staging buffers with more rows when the panel is narrow.
        const uint32_t copyWidth = valid < STAGE_COLUMNS ? (valid + 15) / 16 * 16 : STAGE_COLUMNS;
        const uint32_t copyRows = STAGE_ROWS * STAGE_COLUMNS / copyWidth;
#endif
        const uint32_t chunks = ((end - begin + copyRows - 1) / copyRows) *
                                ((valid + STAGE_COLUMNS - 1) / STAGE_COLUMNS);
        uint32_t index = 0;
        // Fill slot 0 before the loop; every later chunk is prefetched into the
        // slot that the previous write has just released.
        ReadStage(0, source, uint64_t(begin) * sourcePitch + columnOffset,
                  end - begin < copyRows ? end - begin : copyRows, valid < STAGE_COLUMNS ? valid : STAGE_COLUMNS,
                  sourcePitch);
        for (uint32_t row = begin; row < end; row += copyRows) {
            const uint32_t count = end - row < copyRows ? end - row : copyRows;
            for (uint32_t column = 0; column < valid; column += STAGE_COLUMNS) {
                const uint32_t length = valid - column < STAGE_COLUMNS ? valid - column : STAGE_COLUMNS;
                const uint32_t slot = index & 1;
                ++index;
                if (index < chunks) {
                    // Prefetch the next chunk into the other slot.
                    uint32_t nextRow = row;
                    uint32_t nextColumn = column + STAGE_COLUMNS;
                    if (nextColumn >= valid) {
                        nextRow += copyRows;
                        nextColumn = 0;
                    }
                    const uint32_t nextLength = valid - nextColumn < STAGE_COLUMNS ? valid - nextColumn : STAGE_COLUMNS;
                    const uint32_t nextRows = end - nextRow < copyRows ? end - nextRow : copyRows;
                    ReadStage(slot ^ 1, source, uint64_t(nextRow) * sourcePitch + columnOffset + nextColumn, nextRows,
                              nextLength, sourcePitch);
                }
                const uint32_t bytes = (length * sizeof(InputType) + 31) / 32 * 32;
                WriteStage(slot, destination, uint64_t(row) * pitch + column, count, bytes,
                           uint32_t(pitch * sizeof(InputType) - bytes));
            }
        }
    }
    __aicore__ inline void StagePanels()
    {
        StagePanel(hiddenGm, tilingData.numTokens, tilingData.hiddenDim, hiddenPanel);
        StagePanel(weightGm, tilingData.vocabSize, tilingData.hiddenDim, weightPanel);
    }
    __aicore__ inline void MakeGradient()
    {
        const uint32_t tokens = static_cast<uint32_t>(tilingData.numTokens);
        const uint32_t vocab = static_cast<uint32_t>(tilingData.vocabSize);
        const uint32_t lanes = tilingData.coreNum * 2;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
        constexpr uint32_t FLOAT_BLOCK = 32 / sizeof(float);
        const bool stageInputs = UsesStagedInput();
        const uint32_t tileRows = LogitsTokenRows();
        for (uint32_t firstRow = GetBlockIdx() * tileRows; firstRow < tokens; firstRow += lanes * tileRows) {
            const uint32_t rows = tokens - firstRow < tileRows ? tokens - firstRow : tileRows;
            const uint32_t elements = rows * vocab;
            auto tokenLogits = accumulateQ.template AllocTensor<float>();
            const DataCopyExtParams read{1, uint32_t(elements * sizeof(float)), 0, 0, 0};
            DataCopyPad(tokenLogits, logitsPartials[firstRow * vocab], read,
                        DataCopyPadExtParams<float>{false, 0, 0, 0});
            accumulateQ.EnQue(tokenLogits);
            tokenLogits = accumulateQ.template DeQue<float>();
            // Gather multiple panels in one copy while preserving FP32 summation order.
            const uint32_t copyPitch = (elements + FLOAT_BLOCK - 1) / FLOAT_BLOCK * FLOAT_BLOCK;
            constexpr uint32_t vectorLanes = ChunkLossGradArch35::FLOAT_LANES;
            // Each panel needs space for the masked register load of its last vector.
            const uint32_t localPitch = stageInputs ? copyPitch :
                                                      (copyPitch + vectorLanes - 1) / vectorLanes * vectorLanes;
            const uint32_t localGap = (localPitch - copyPitch) / FLOAT_BLOCK;
            const uint64_t partialBytes = tilingData.largePanelLogitsBytes;
            const uint32_t panelGap = partialBytes - read.blockLen;
            for (uint64_t panel = 1; panel < tilingData.coreNum; panel += LOGITS_PARTIAL_BATCH) {
                const uint32_t remaining = tilingData.coreNum - panel;
                const uint16_t count = remaining < LOGITS_PARTIAL_BATCH ? remaining : LOGITS_PARTIAL_BATCH;
                auto slice = sliceQ.template AllocTensor<float>();
                const DataCopyExtParams gather{count, read.blockLen, panelGap, localGap, 0};
                DataCopyPad(slice, logitsPartials[panel * (partialBytes / sizeof(float)) + uint64_t(firstRow) * vocab],
                            gather, DataCopyPadExtParams<float>{false, 0, 0, 0});
                sliceQ.EnQue(slice);
                slice = sliceQ.template DeQue<float>();
                if (!stageInputs) {
                    ChunkLossGradArch35::AccumulateLogitsPanels((__ubuf__ float*)tokenLogits.GetPhyAddr(),
                                                                (__ubuf__ float*)slice.GetPhyAddr(), elements,
                                                                localPitch, count);
                    PipeBarrier<PIPE_V>();
                } else {
                    for (uint32_t i = 0; i < count; ++i) {
                        Add(tokenLogits, tokenLogits, slice[i * localPitch], elements);
                        PipeBarrier<PIPE_V>();
                    }
                }
                sliceQ.FreeTensor(slice);
            }
            for (uint32_t index = 0; index < rows; ++index) {
                const uint32_t row = firstRow + index;
                auto values = tokenLogits[index * vocab];
                WriteGradientRow(values, row, vocab);
            }
            accumulateQ.FreeTensor(tokenLogits);
        }
#else
        for (uint32_t row = GetBlockIdx(); row < tokens; row += lanes) {
            auto values = accumulateQ.template AllocTensor<float>();
            DataCopyExtParams read{1, uint32_t(vocab * sizeof(float)), 0, 0, 0};
            DataCopyPad(values, logitsPartials[row * vocab], read, DataCopyPadExtParams<float>{false, 0, 0, 0});
            accumulateQ.EnQue(values);
            values = accumulateQ.template DeQue<float>();
            // Read and add partials in panel order before evaluating Softmax.
            for (uint64_t panel = 1; panel < tilingData.coreNum; ++panel) {
                auto slice = sliceQ.template AllocTensor<float>();
                DataCopyPad(
                    slice,
                    logitsPartials[panel * (tilingData.largePanelLogitsBytes / sizeof(float)) + uint64_t(row) * vocab],
                    read, DataCopyPadExtParams<float>{false, 0, 0, 0});
                sliceQ.EnQue(slice);
                slice = sliceQ.template DeQue<float>();
                Add(values, values, slice, vocab);
                PipeBarrier<PIPE_V>();
                sliceQ.FreeTensor(slice);
            }
            const float maximum = softmaxMaxGm.GetValue(row);
            const float inverseSum = 1.0f / softmaxSumGm.GetValue(row);
            const int64_t label = labelsGm.GetValue(row);
            const bool ignored = label == tilingData.ignoreIndex;
            const int64_t target = ignored ? -1 : label;
            Adds(values, values, -maximum, vocab);
            PipeBarrier<PIPE_V>();
            Exp(values, values, vocab);
            PipeBarrier<PIPE_V>();
            Muls(values, values, inverseSum, vocab);
            PipeBarrier<PIPE_V>();
            if (target >= 0 && target < vocab) {
                auto vs = pipe.FetchEventID<HardEvent::V_S>();
                SetFlag<HardEvent::V_S>(vs);
                WaitFlag<HardEvent::V_S>(vs);
                values.SetValue(static_cast<uint32_t>(target), values.GetValue(static_cast<uint32_t>(target)) - 1.0f);
                auto sv = pipe.FetchEventID<HardEvent::S_V>();
                SetFlag<HardEvent::S_V>(sv);
                WaitFlag<HardEvent::S_V>(sv);
            }
            if (ignored) {
                PipeBarrier<PIPE_V>();
                Duplicate(values, 0.0f, vocab);
                PipeBarrier<PIPE_V>();
            }
            auto low = gradientQ.template AllocTensor<InputType>();
            Duplicate(low, InputType(0), tilingData.largeVocabPitch);
            PipeBarrier<PIPE_V>();
            Cast(low, values, RoundMode::CAST_RINT, vocab);
            gradientQ.EnQue(low);
            low = gradientQ.template DeQue<InputType>();
            DataCopy(gradientGm[uint64_t(row) * tilingData.largeVocabPitch], low, tilingData.largeVocabPitch);
            gradientQ.FreeTensor(low);
            accumulateQ.FreeTensor(values);
        }
#endif
    }

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    __aicore__ inline bool UsesBatchedOutput() const
    {
        return tilingData.vocabSize >= MIN_BATCHED_OUTPUT_VOCAB ||
               (!UsesStagedInput() && tilingData.numTokens > 2048 && tilingData.vocabSize >= 16);
    }

    __aicore__ inline void WriteGradientRow(LocalTensor<float>& values, uint32_t row, uint32_t vocab)
    {
        const float maximum = softmaxMaxGm.GetValue(row);
        const float sum = softmaxSumGm.GetValue(row);
        const int64_t label = labelsGm.GetValue(row);
        const bool ignored = label == tilingData.ignoreIndex;
        const int64_t target = ignored ? -1 : label;
        if (!UsesStagedInput()) {
            auto low = gradientQ.template AllocTensor<InputType>();
            const uint32_t pitch = tilingData.largeVocabPitch;
            ChunkLossGradArch35::MakeGradientVF<InputType, false>((__ubuf__ InputType*)low.GetPhyAddr(),
                                                                  (__ubuf__ float*)values.GetPhyAddr(), vocab, pitch,
                                                                  maximum, sum, static_cast<int32_t>(target), ignored);
            gradientQ.EnQue(low);
            low = gradientQ.template DeQue<InputType>();
            DataCopy(gradientGm[uint64_t(row) * pitch], low, pitch);
            gradientQ.FreeTensor(low);
            return;
        }
        const float inverseSum = 1.0f / sum;
        Adds(values, values, -maximum, vocab);
        PipeBarrier<PIPE_V>();
        Exp(values, values, vocab);
        PipeBarrier<PIPE_V>();
        Muls(values, values, inverseSum, vocab);
        PipeBarrier<PIPE_V>();
        if (target >= 0 && target < vocab) {
            auto vs = pipe.FetchEventID<HardEvent::V_S>();
            SetFlag<HardEvent::V_S>(vs);
            WaitFlag<HardEvent::V_S>(vs);
            values.SetValue(static_cast<uint32_t>(target), values.GetValue(static_cast<uint32_t>(target)) - 1.0f);
            auto sv = pipe.FetchEventID<HardEvent::S_V>();
            SetFlag<HardEvent::S_V>(sv);
            WaitFlag<HardEvent::S_V>(sv);
        }
        if (ignored) {
            PipeBarrier<PIPE_V>();
            Duplicate(values, 0.0f, vocab);
            PipeBarrier<PIPE_V>();
        }
        auto low = gradientQ.template AllocTensor<InputType>();
        Duplicate(low, InputType(0), tilingData.largeVocabPitch);
        PipeBarrier<PIPE_V>();
        Cast(low, values, RoundMode::CAST_RINT, vocab);
        gradientQ.EnQue(low);
        low = gradientQ.template DeQue<InputType>();
        DataCopy(gradientGm[uint64_t(row) * tilingData.largeVocabPitch], low, tilingData.largeVocabPitch);
        gradientQ.FreeTensor(low);
    }

    __aicore__ inline void ScaleAndCast(LocalTensor<float>& value, LocalTensor<InputType>& low, uint32_t count,
                                        float scale, float alpha)
    {
        if (!UsesStagedInput() && count % ChunkLossGradArch35::FLOAT_LANES == 0) {
            ChunkLossGradOpt::AccumulateBlock<InputType, false, true>(
                (__ubuf__ float*)value.GetPhyAddr(), (__ubuf__ float*)value.GetPhyAddr(),
                (__ubuf__ InputType*)low.GetPhyAddr(), count, scale, alpha);
            return;
        }
        Muls(value, value, scale, count);
        PipeBarrier<PIPE_V>();
        Muls(value, value, alpha, count);
        PipeBarrier<PIPE_V>();
        Cast(low, value, RoundMode::CAST_RINT, count);
    }

    __aicore__ inline void ScalePartialRows(uint32_t vocab, uint32_t pitch, uint32_t columns, float scale, float alpha)
    {
        constexpr uint32_t PAD = 32 / sizeof(InputType);
        const uint64_t outputPitch = tilingData.hiddenDim;
        for (uint32_t row = lane; row < vocab; row += 2 * OUTPUT_ROWS) {
            const uint32_t remaining = (vocab - row + 1) / 2;
            const uint16_t rows = remaining < OUTPUT_ROWS ? remaining : OUTPUT_ROWS;
            for (uint32_t column = 0; column < columns; column += VECTOR_CHUNK) {
                const uint32_t count = columns - column < VECTOR_CHUNK ? columns - column : VECTOR_CHUNK;
                // Staged inputs let Matmul write the padded tail together with the valid columns.
                const uint32_t localPitch = (count + PAD - 1) / PAD * PAD;
                const uint32_t elements = rows * localPitch;
                auto value = partialQ.template AllocTensor<float>();
                const DataCopyExtParams read{rows, uint32_t(localPitch * sizeof(float)),
                                             uint32_t((2 * pitch - localPitch) * sizeof(float)), 0, 0};
                DataCopyPad(value, partial[uint64_t(row) * pitch + column], read,
                            DataCopyPadExtParams<float>{false, 0, 0, 0});
                partialQ.EnQue(value);
                value = partialQ.template DeQue<float>();
                auto low = outputQ.template AllocTensor<InputType>();
                ScaleAndCast(value, low, elements, scale, alpha);
                outputQ.EnQue(low);
                low = outputQ.template DeQue<InputType>();
                const DataCopyExtParams write{rows, uint32_t(count * sizeof(InputType)), 0,
                                              uint32_t((2 * outputPitch - count) * sizeof(InputType)), 0};
                DataCopyPad(gradWeightGm[uint64_t(row) * outputPitch + columnOffset + column], low, write);
                outputQ.FreeTensor(low);
                partialQ.FreeTensor(value);
            }
        }
    }
#endif
    __aicore__ inline void ScalePartial()
    {
        const uint32_t vocab = static_cast<uint32_t>(tilingData.vocabSize);
        const uint32_t pitch = tilingData.largePanelWidth;
        const float scale = upstream.GetValue(0);
        const float alpha = tilingData.alpha;
        uint32_t firstColumn = 0;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
        if (UsesBatchedOutput()) {
            constexpr uint32_t OUTPUT_ALIGNMENT = 32 / sizeof(InputType);
            firstColumn = UsesStagedInput() ? panelColumns : panelColumns / OUTPUT_ALIGNMENT * OUTPUT_ALIGNMENT;
            ScalePartialRows(vocab, pitch, firstColumn, scale, alpha);
            if (firstColumn == panelColumns) {
                return;
            }
        }
#endif
        for (uint32_t row = lane; row < vocab; row += 2) {
            for (uint32_t column = firstColumn; column < panelColumns; column += VECTOR_CHUNK) {
                const uint32_t count = panelColumns - column < VECTOR_CHUNK ? panelColumns - column : VECTOR_CHUNK;
                auto value = partialQ.template AllocTensor<float>();
                DataCopyExtParams read{1, uint32_t(count * sizeof(float)), 0, 0, 0};
                DataCopyPad(value, partial[uint64_t(row) * pitch + column], read,
                            DataCopyPadExtParams<float>{false, 0, 0, 0});
                partialQ.EnQue(value);
                value = partialQ.template DeQue<float>();
                // Scale the complete FP32 weight gradient before the single cast.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
                auto low = outputQ.template AllocTensor<InputType>();
                ScaleAndCast(value, low, count, scale, alpha);
#else
                Muls(value, value, scale, count);
                PipeBarrier<PIPE_V>();
                Muls(value, value, alpha, count);
                PipeBarrier<PIPE_V>();
                auto low = outputQ.template AllocTensor<InputType>();
                Cast(low, value, RoundMode::CAST_RINT, count);
#endif
                outputQ.EnQue(low);
                low = outputQ.template DeQue<InputType>();
                DataCopyExtParams write{1, uint32_t(count * sizeof(InputType)), 0, 0, 0};
                DataCopyPad(gradWeightGm[uint64_t(row) * tilingData.hiddenDim + columnOffset + column], low, write);
                outputQ.FreeTensor(low);
                partialQ.FreeTensor(value);
            }
        }
    }

    Tiling tilingData;
    uint32_t group, lane = 0;
    uint32_t panelColumns;
    uint64_t columnOffset;
    TPipe pipe;
    LogitsMatmul<InputType> logitsMatmul;
    WeightMatmul<InputType> weightMatmul;
    GlobalTensor<InputType> hiddenGm, weightGm, hiddenPanel, weightPanel, gradientGm, gradWeightGm;
    GlobalTensor<int64_t> labelsGm;
    GlobalTensor<float> softmaxMaxGm, softmaxSumGm, upstream, logitsPartials, partial;
    TBuf<TPosition::VECCALC> stageBuf[2], zeroBuf;
    event_t stageReady[2], stageFree[2];
    TQue<QuePosition::VECIN, 1> accumulateQ, sliceQ, partialQ;
    TQue<QuePosition::VECOUT, 1> gradientQ, outputQ;
};
} // namespace ChunkLossGradLargeH
