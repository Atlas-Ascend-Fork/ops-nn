/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 * Copyright (c) 2026 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 * Authors (accounts):
 * - Shi Xiangyang <@shi-xiangyang225>
 * - Su Tonghua <@sutonghua>
 */

#ifndef RELU_GRAD_V3_BROADCAST_H
#define RELU_GRAD_V3_BROADCAST_H

#include <type_traits>
#include "kernel_operator.h"
#include "relu_grad_v3_tiling_data.h"
#include "relu_grad_v3_normal.h"

namespace NsReluGradV3 {

constexpr uint32_t RELU_GRAD_V3_MAX_DIMS = 8U;
constexpr uint32_t RELU_GRAD_V3_BLOCK_BYTES = 32U;
constexpr uint32_t RELU_GRAD_V3_VECTOR_BYTES = 256U;
constexpr uint64_t RELU_GRAD_V3_MAX_UB_ELEMS = 0x100000ULL;
constexpr uint16_t RELU_GRAD_V3_FP16_POS_INF_BITS = 0x7C00U;
constexpr uint16_t RELU_GRAD_V3_BF16_POS_INF_BITS = 0x7F80U;
constexpr uint32_t RELU_GRAD_V3_BYTE_SHIFT = 8U;
constexpr uint32_t RELU_GRAD_V3_HALF_SHIFT = 16U;
constexpr int16_t RELU_GRAD_V3_SIGN_BIT_SHIFT = 15;

enum class BroadcastInputPattern : uint8_t {
    GENERAL = 0,
    CONTIGUOUS_FULL = 1,
    SCALAR = 2,
    CONTIGUOUS_INNER = 3,
    INNER_BROADCAST = 4,
};

enum class BroadcastExecMode : uint8_t {
    SCALAR_FALLBACK = 0,
    VEC_FULL_TILE = 1,
    VEC_SEGMENT_TILE = 2,
};

struct BroadcastInputInfo {
    BroadcastInputPattern pattern = BroadcastInputPattern::GENERAL;
    uint64_t segmentLen = 1U;
    bool pureOuter = false;
    uint64_t strides[RELU_GRAD_V3_MAX_DIMS] = {0};
};

template <typename T>
__aicore__ inline constexpr uint32_t GetBroadcastBlockElems()
{
    return RELU_GRAD_V3_BLOCK_BYTES / static_cast<uint32_t>(sizeof(T));
}

template <typename T>
__aicore__ inline constexpr uint32_t GetBroadcastComputeAlignElems()
{
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, int32_t>) {
        return RELU_GRAD_V3_VECTOR_BYTES / static_cast<uint32_t>(sizeof(float));
    } else {
        return RELU_GRAD_V3_VECTOR_BYTES / static_cast<uint32_t>(sizeof(half));
    }
}

template <typename T>
class ReluGradV3Broadcast {
public:
    __aicore__ inline ReluGradV3Broadcast() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR z, const ReluGradV3TilingData* tilingData, TPipe& pipeIn)
    {
        pipe_ = &pipeIn;
        validInput_ = false;
        execMode_ = BroadcastExecMode::SCALAR_FALLBACK;
        xNeedsDma_ = false;
        yNeedsDma_ = false;
        xScalarPositive_ = false;
        yScalarBits_ = 0U;
        yScalarFloat_ = 0.0f;
        yScalarInt32_ = 0;
        squeezedDimNum_ = 0U;

        if (!InitCoreRange(tilingData)) {
            return;
        }
        if (!SqueezeOutputShape()) {
            return;
        }
        if (!ValidateInputBounds(squeezedXStrides_, xElementNum_) ||
            !ValidateInputBounds(squeezedYStrides_, yElementNum_)) {
            return;
        }

        xGm_.SetGlobalBuffer((__gm__ T*)x, xElementNum_);
        yGm_.SetGlobalBuffer((__gm__ T*)y, yElementNum_);
        zGm_.SetGlobalBuffer((__gm__ T*)z, totalLength_);
        if constexpr (std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>) {
            xGmU16_.SetGlobalBuffer((__gm__ uint16_t*)x, xElementNum_);
            yGmU16_.SetGlobalBuffer((__gm__ uint16_t*)y, yElementNum_);
            zGmU16_.SetGlobalBuffer((__gm__ uint16_t*)z, totalLength_);
        }

        AnalyzeInput(squeezedXStrides_, xInfo_);
        AnalyzeInput(squeezedYStrides_, yInfo_);
        SelectExecMode();
        if (execMode_ != BroadcastExecMode::SCALAR_FALLBACK) {
            if (!InitVectorBuffers()) {
                validInput_ = false;
                return;
            }
        }
        validInput_ = true;
    }

    __aicore__ inline void Process()
    {
        if (!validInput_) {
            return;
        }
        if (execMode_ == BroadcastExecMode::SCALAR_FALLBACK) {
            ProcessScalarFallback();
            return;
        }

        if (xInfo_.pattern == BroadcastInputPattern::SCALAR) {
            ProcessScalarXPath();
            return;
        }

        if (yInfo_.pattern == BroadcastInputPattern::SCALAR) {
            LocalTensor<T> yFillLocal = yFillBuf_.Get<T>();
            DuplicateCachedScalarY(yFillLocal, static_cast<uint32_t>(ubPartDataNum_));
            PipeBarrier<PIPE_V>();
        }

        uint64_t outPos = globalOffset_;
        uint64_t remain = coreDataNum_;
        while (remain > 0U) {
            const uint32_t curLen = ComputeTileStep(outPos, remain);
            CopyIn(outPos, curLen);
            Compute(outPos, curLen);
            CopyOut(outPos, curLen);
            outPos += curLen;
            remain -= curLen;
        }
    }

private:
    __aicore__ inline bool InitCoreRange(const ReluGradV3TilingData* tilingData)
    {
        if (tilingData == nullptr) {
            return false;
        }
        ASSERT(AscendC::GetBlockNum() != 0 && "block dim can not be zero!");
        int64_t rawBlockNum = static_cast<int64_t>(AscendC::GetBlockNum());
        int64_t rawCoreIdx = static_cast<int64_t>(AscendC::GetBlockIdx());
        if (rawBlockNum <= 0 || rawCoreIdx < 0 || rawCoreIdx >= rawBlockNum) {
            return false;
        }
        const uint64_t blockNum = static_cast<uint64_t>(rawBlockNum);
        const uint64_t coreIdx = static_cast<uint64_t>(rawCoreIdx);
        totalLength_ = tilingData->totalLength;
        ubPartDataNum_ = tilingData->ubPartDataNum;
        dimNum_ = tilingData->dimNum;
        xElementNum_ = tilingData->xElementNum;
        yElementNum_ = tilingData->yElementNum;
        for (uint32_t i = 0U; i < RELU_GRAD_V3_MAX_DIMS; ++i) {
            outShape_[i] = tilingData->outShape[i];
            xStrides_[i] = tilingData->xStrides[i];
            yStrides_[i] = tilingData->yStrides[i];
        }

        if (totalLength_ == 0U || dimNum_ == 0U || dimNum_ > RELU_GRAD_V3_MAX_DIMS || xElementNum_ == 0U ||
            yElementNum_ == 0U || tilingData->tailBlockNum > blockNum) {
            return false;
        }

        if (tilingData->tailBlockNum > 0U) {
            if (tilingData->bigCoreDataNum == 0U ||
                tilingData->tailBlockNum > (totalLength_ / tilingData->bigCoreDataNum)) {
                return false;
            }
            if (coreIdx < tilingData->tailBlockNum) {
                coreDataNum_ = tilingData->bigCoreDataNum;
                globalOffset_ = coreIdx * tilingData->bigCoreDataNum;
            } else {
                if (tilingData->smallCoreDataNum == 0U) {
                    return false;
                }
                const uint64_t tailBase = tilingData->tailBlockNum * tilingData->bigCoreDataNum;
                const uint64_t smallCoreIdx = coreIdx - tilingData->tailBlockNum;
                if (smallCoreIdx > ((totalLength_ - tailBase) / tilingData->smallCoreDataNum)) {
                    return false;
                }
                coreDataNum_ = tilingData->smallCoreDataNum;
                globalOffset_ = tailBase + smallCoreIdx * tilingData->smallCoreDataNum;
            }
        } else {
            if (tilingData->smallCoreDataNum == 0U || coreIdx > (totalLength_ / tilingData->smallCoreDataNum)) {
                return false;
            }
            coreDataNum_ = tilingData->smallCoreDataNum;
            globalOffset_ = coreIdx * tilingData->smallCoreDataNum;
        }

        if (coreDataNum_ == 0U || globalOffset_ >= totalLength_ || coreDataNum_ > (totalLength_ - globalOffset_)) {
            return false;
        }
        return true;
    }

    __aicore__ inline bool SqueezeOutputShape()
    {
        uint64_t squeezedProd = 1U;
        for (uint32_t i = 0U; i < dimNum_; ++i) {
            if (outShape_[i] == 0U) {
                return false;
            }
            if (outShape_[i] > 1U) {
                if (squeezedProd > (totalLength_ / outShape_[i])) {
                    return false;
                }
                squeezedOutShape_[squeezedDimNum_] = outShape_[i];
                squeezedXStrides_[squeezedDimNum_] = xStrides_[i];
                squeezedYStrides_[squeezedDimNum_] = yStrides_[i];
                squeezedProd *= outShape_[i];
                ++squeezedDimNum_;
            }
        }
        return squeezedProd == totalLength_;
    }

    __aicore__ inline bool ValidateInputBounds(const uint64_t* squeezedStrides, uint64_t elementNum) const
    {
        uint64_t maxIdx = 0U;
        for (uint32_t m = 0U; m < squeezedDimNum_; ++m) {
            if (squeezedStrides[m] != 0U) {
                const uint64_t dimMinusOne = squeezedOutShape_[m] - 1U;
                if (dimMinusOne > ((elementNum - 1U - maxIdx) / squeezedStrides[m])) {
                    return false;
                }
                maxIdx += dimMinusOne * squeezedStrides[m];
            }
        }
        return true;
    }

    __aicore__ inline void AnalyzeInput(const uint64_t* squeezedStrides, BroadcastInputInfo& info) const
    {
        info.pattern = BroadcastInputPattern::GENERAL;
        info.segmentLen = 1U;
        info.pureOuter = false;
        for (uint32_t i = 0U; i < RELU_GRAD_V3_MAX_DIMS; ++i) {
            info.strides[i] = (i < squeezedDimNum_) ? squeezedStrides[i] : 0U;
        }

        if (squeezedDimNum_ == 0U) {
            info.pattern = BroadcastInputPattern::SCALAR;
            info.segmentLen = totalLength_;
            return;
        }

        bool allZero = true;
        for (uint32_t m = 0U; m < squeezedDimNum_; ++m) {
            if (squeezedStrides[m] != 0U) {
                allZero = false;
                break;
            }
        }

        if (allZero) {
            info.pattern = BroadcastInputPattern::SCALAR;
            info.segmentLen = totalLength_;
            return;
        }

        const uint64_t innerStride = squeezedStrides[squeezedDimNum_ - 1U];
        if (innerStride == 1U) {
            uint64_t expectedStride = 1U;
            int32_t d = static_cast<int32_t>(squeezedDimNum_) - 1;
            while (d >= 0 && squeezedStrides[d] == expectedStride) {
                expectedStride *= squeezedOutShape_[d];
                --d;
            }
            if (d < 0) {
                info.pattern = BroadcastInputPattern::CONTIGUOUS_FULL;
                info.segmentLen = totalLength_;
                return;
            }
            bool allOuterZero = true;
            for (int32_t m = 0; m <= d; ++m) {
                if (squeezedStrides[m] != 0U) {
                    allOuterZero = false;
                    break;
                }
            }
            info.pattern = BroadcastInputPattern::CONTIGUOUS_INNER;
            info.segmentLen = expectedStride;
            info.pureOuter = allOuterZero;
            return;
        }

        if (innerStride == 0U) {
            uint64_t repeatLen = 1U;
            int32_t d = static_cast<int32_t>(squeezedDimNum_) - 1;
            while (d >= 0 && squeezedStrides[d] == 0U) {
                repeatLen *= squeezedOutShape_[d];
                --d;
            }
            info.pattern = BroadcastInputPattern::INNER_BROADCAST;
            info.segmentLen = repeatLen;
        }
    }

    __aicore__ inline bool InputSupportsFullTile(const BroadcastInputInfo& info) const
    {
        constexpr uint64_t blockElems = static_cast<uint64_t>(GetBroadcastBlockElems<T>());
        if (info.pattern == BroadcastInputPattern::CONTIGUOUS_FULL || info.pattern == BroadcastInputPattern::SCALAR) {
            return true;
        }
        if (info.pattern == BroadcastInputPattern::CONTIGUOUS_INNER ||
            info.pattern == BroadcastInputPattern::INNER_BROADCAST) {
            return ((info.segmentLen % blockElems) == 0U) && ((globalOffset_ % blockElems) == 0U);
        }
        return false;
    }

    __aicore__ inline void SelectExecMode()
    {
        constexpr uint64_t blockElems = static_cast<uint64_t>(GetBroadcastBlockElems<T>());
        constexpr uint64_t computeAlignElems = static_cast<uint64_t>(GetBroadcastComputeAlignElems<T>());
        const bool ubValid = (ubPartDataNum_ >= computeAlignElems) && ((ubPartDataNum_ % computeAlignElems) == 0U) &&
                             (ubPartDataNum_ <= RELU_GRAD_V3_MAX_UB_ELEMS);
        if (!ubValid) {
            execMode_ = BroadcastExecMode::SCALAR_FALLBACK;
            return;
        }

        if (xInfo_.pattern == BroadcastInputPattern::SCALAR) {
            xScalarPositive_ = ReadScalarXPositive();
            if (!xScalarPositive_) {
                execMode_ = BroadcastExecMode::VEC_FULL_TILE;
                return;
            }
        }

        if (yInfo_.pattern == BroadcastInputPattern::SCALAR) {
            CacheScalarY();
        }

        if (xInfo_.pattern == BroadcastInputPattern::GENERAL || yInfo_.pattern == BroadcastInputPattern::GENERAL) {
            execMode_ = BroadcastExecMode::SCALAR_FALLBACK;
            return;
        }

        if (InputSupportsFullTile(xInfo_) && InputSupportsFullTile(yInfo_)) {
            execMode_ = BroadcastExecMode::VEC_FULL_TILE;
            return;
        }

        uint64_t minSegmentLen = totalLength_;
        if (xInfo_.pattern == BroadcastInputPattern::CONTIGUOUS_INNER ||
            xInfo_.pattern == BroadcastInputPattern::INNER_BROADCAST) {
            if (xInfo_.segmentLen < minSegmentLen) {
                minSegmentLen = xInfo_.segmentLen;
            }
        }
        if (yInfo_.pattern == BroadcastInputPattern::CONTIGUOUS_INNER ||
            yInfo_.pattern == BroadcastInputPattern::INNER_BROADCAST) {
            if (yInfo_.segmentLen < minSegmentLen) {
                minSegmentLen = yInfo_.segmentLen;
            }
        }

        if (minSegmentLen >= blockElems) {
            execMode_ = BroadcastExecMode::VEC_SEGMENT_TILE;
        } else {
            execMode_ = BroadcastExecMode::SCALAR_FALLBACK;
        }
    }

    __aicore__ inline bool InitVectorBuffers()
    {
        const uint32_t ubElems = static_cast<uint32_t>(ubPartDataNum_);
        const uint32_t ioBytes = ubElems * static_cast<uint32_t>(sizeof(T));
        if (!pipe_->InitBuffer(zQueue_, RELU_GRAD_V3_BUFFER_NUM, ioBytes)) {
            return false;
        }

        if (xInfo_.pattern == BroadcastInputPattern::SCALAR) {
            xNeedsDma_ = false;
            yNeedsDma_ = xScalarPositive_ && (yInfo_.pattern == BroadcastInputPattern::CONTIGUOUS_FULL ||
                                              yInfo_.pattern == BroadcastInputPattern::CONTIGUOUS_INNER);
            if (yNeedsDma_) {
                if (!pipe_->InitBuffer(yQueue_, RELU_GRAD_V3_BUFFER_NUM, ioBytes)) {
                    return false;
                }
            }
            return true;
        }

        xNeedsDma_ = (xInfo_.pattern == BroadcastInputPattern::CONTIGUOUS_FULL ||
                      xInfo_.pattern == BroadcastInputPattern::CONTIGUOUS_INNER);
        yNeedsDma_ = (yInfo_.pattern == BroadcastInputPattern::CONTIGUOUS_FULL ||
                      yInfo_.pattern == BroadcastInputPattern::CONTIGUOUS_INNER);

        if (xNeedsDma_) {
            if (!pipe_->InitBuffer(xQueue_, RELU_GRAD_V3_BUFFER_NUM, ioBytes)) {
                return false;
            }
        } else {
            if (!pipe_->InitBuffer(xFillBuf_, ioBytes)) {
                return false;
            }
        }

        if (yNeedsDma_) {
            if (!pipe_->InitBuffer(yQueue_, RELU_GRAD_V3_BUFFER_NUM, ioBytes)) {
                return false;
            }
        } else {
            if (!pipe_->InitBuffer(yFillBuf_, ioBytes)) {
                return false;
            }
        }

        if constexpr (std::is_same_v<T, float> || std::is_same_v<T, half>) {
            if (!pipe_->InitBuffer(tmpBuf0_, ubElems * static_cast<uint32_t>(sizeof(uint8_t)))) {
                return false;
            }
        } else if constexpr (std::is_same_v<T, bfloat16_t>) {
            if (!pipe_->InitBuffer(tmpBuf0_, ubElems * static_cast<uint32_t>(sizeof(uint8_t))) ||
                !pipe_->InitBuffer(bufFloat_, ubElems * static_cast<uint32_t>(sizeof(float)))) {
                return false;
            }
        } else if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>) {
            if (!pipe_->InitBuffer(bufHalf_, ubElems * static_cast<uint32_t>(sizeof(half)))) {
                return false;
            }
        }
        return true;
    }

    __aicore__ inline bool ReadScalarXPositive() const
    {
        if constexpr (std::is_same_v<T, half>) {
            const uint16_t bits = xGmU16_.GetValue(0U);
            return (bits > 0U) && (bits <= RELU_GRAD_V3_FP16_POS_INF_BITS);
        } else if constexpr (std::is_same_v<T, bfloat16_t>) {
            const uint16_t bits = xGmU16_.GetValue(0U);
            return (bits > 0U) && (bits <= RELU_GRAD_V3_BF16_POS_INF_BITS);
        } else if constexpr (std::is_same_v<T, float>) {
            return xGm_.GetValue(0U) > 0.0f;
        } else {
            return xGm_.GetValue(0U) > static_cast<T>(0);
        }
    }

    __aicore__ inline void CacheScalarY()
    {
        if constexpr (std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>) {
            yScalarBits_ = yGmU16_.GetValue(0U);
        } else if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>) {
            const uint8_t byteVal = static_cast<uint8_t>(yGm_.GetValue(0U));
            yScalarBits_ = static_cast<uint16_t>(byteVal) |
                           static_cast<uint16_t>(static_cast<uint16_t>(byteVal) << RELU_GRAD_V3_BYTE_SHIFT);
        } else if constexpr (std::is_same_v<T, float>) {
            yScalarFloat_ = yGm_.GetValue(0U);
        } else {
            yScalarInt32_ = yGm_.GetValue(0U);
        }
    }

    __aicore__ inline static int32_t PackU16PairToI32(uint16_t bits)
    {
        const uint32_t packed = static_cast<uint32_t>(bits) | (static_cast<uint32_t>(bits) << RELU_GRAD_V3_HALF_SHIFT);
        return static_cast<int32_t>(packed);
    }

    __aicore__ inline void DuplicateCachedScalarY(LocalTensor<T>& dstLocal, uint32_t elemCount) const
    {
        if constexpr (std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t> || std::is_same_v<T, int8_t> ||
                      std::is_same_v<T, uint8_t>) {
            const uint32_t i32Count = (elemCount * static_cast<uint32_t>(sizeof(T))) /
                                      static_cast<uint32_t>(sizeof(int32_t));
            LocalTensor<int32_t> dstI32 = dstLocal.template ReinterpretCast<int32_t>();
            Duplicate(dstI32, PackU16PairToI32(yScalarBits_), i32Count);
        } else if constexpr (std::is_same_v<T, float>) {
            Duplicate(dstLocal, yScalarFloat_, elemCount);
        } else {
            Duplicate(dstLocal, yScalarInt32_, elemCount);
        }
    }

    __aicore__ inline void DuplicateZero(LocalTensor<T>& dstLocal, uint32_t alignLen) const
    {
        const uint32_t f32Count = (alignLen * static_cast<uint32_t>(sizeof(T))) / static_cast<uint32_t>(sizeof(float));
        LocalTensor<float> dstF = dstLocal.template ReinterpretCast<float>();
        Duplicate(dstF, 0.0f, f32Count);
    }

    __aicore__ inline void DuplicateFromGm(LocalTensor<T>& dstLocal, uint32_t dstOff, uint64_t srcIdx,
                                           uint32_t segmentLen, const GlobalTensor<T>& srcGm,
                                           const GlobalTensor<uint16_t>& srcGmU16) const
    {
        if constexpr (std::is_same_v<T, half> || std::is_same_v<T, bfloat16_t>) {
            const uint16_t bits = srcGmU16.GetValue(srcIdx);
            const uint32_t i32Len = (segmentLen * static_cast<uint32_t>(sizeof(T))) /
                                    static_cast<uint32_t>(sizeof(int32_t));
            ASSERT((((dstOff * static_cast<uint32_t>(sizeof(T))) % RELU_GRAD_V3_BLOCK_BYTES) == 0U) &&
                   ((static_cast<uint64_t>(dstOff) + static_cast<uint64_t>(segmentLen)) <= ubPartDataNum_));
            LocalTensor<int32_t> dstI32 = dstLocal[dstOff].template ReinterpretCast<int32_t>();
            Duplicate(dstI32, PackU16PairToI32(bits), i32Len);
        } else if constexpr (std::is_same_v<T, int8_t> || std::is_same_v<T, uint8_t>) {
            const uint8_t byteVal = static_cast<uint8_t>(srcGm.GetValue(srcIdx));
            const uint16_t pairBits = static_cast<uint16_t>(byteVal) |
                                      static_cast<uint16_t>(static_cast<uint16_t>(byteVal) << RELU_GRAD_V3_BYTE_SHIFT);
            const uint32_t i32Len = segmentLen / static_cast<uint32_t>(sizeof(int32_t));
            ASSERT(((dstOff % RELU_GRAD_V3_BLOCK_BYTES) == 0U) && ((segmentLen % sizeof(int32_t)) == 0U) &&
                   ((static_cast<uint64_t>(dstOff) + static_cast<uint64_t>(segmentLen)) <= ubPartDataNum_));
            LocalTensor<int32_t> dstI32 = dstLocal[dstOff].template ReinterpretCast<int32_t>();
            Duplicate(dstI32, PackU16PairToI32(pairBits), i32Len);
        } else {
            const T val = srcGm.GetValue(srcIdx);
            Duplicate(dstLocal[dstOff], val, segmentLen);
        }
    }

    __aicore__ inline uint64_t GetInputIndexSqueezed(uint64_t outIndex, const uint64_t* strides) const
    {
        uint64_t inputIndex = 0U;
        for (int32_t i = static_cast<int32_t>(squeezedDimNum_) - 1; i >= 0; --i) {
            uint64_t coord = outIndex % squeezedOutShape_[i];
            outIndex /= squeezedOutShape_[i];
            inputIndex += coord * strides[i];
        }
        return inputIndex;
    }

    __aicore__ inline uint32_t ComputeTileStep(uint64_t outPos, uint64_t remain) const
    {
        uint64_t step = (remain < ubPartDataNum_) ? remain : ubPartDataNum_;
        if (execMode_ == BroadcastExecMode::VEC_SEGMENT_TILE) {
            if (xInfo_.pattern == BroadcastInputPattern::CONTIGUOUS_INNER ||
                xInfo_.pattern == BroadcastInputPattern::INNER_BROADCAST) {
                const uint64_t xAvail = xInfo_.segmentLen - (outPos % xInfo_.segmentLen);
                if (xAvail < step) {
                    step = xAvail;
                }
            }
            if (yInfo_.pattern == BroadcastInputPattern::CONTIGUOUS_INNER ||
                yInfo_.pattern == BroadcastInputPattern::INNER_BROADCAST) {
                const uint64_t yAvail = yInfo_.segmentLen - (outPos % yInfo_.segmentLen);
                if (yAvail < step) {
                    step = yAvail;
                }
            }
        }
        return static_cast<uint32_t>(step);
    }

    __aicore__ inline bool ZeroTailPadding(LocalTensor<T>& dstLocal, uint32_t curLen, uint32_t alignLen) const
    {
        constexpr uint32_t blockElems = GetBroadcastBlockElems<T>();
        const uint32_t aligned32 = ((curLen + blockElems - 1U) / blockElems) * blockElems;
        if (aligned32 >= alignLen) {
            return false;
        }
        const uint32_t f32Count = ((alignLen - aligned32) * static_cast<uint32_t>(sizeof(T))) /
                                  static_cast<uint32_t>(sizeof(float));
        LocalTensor<float> dstTailF = dstLocal[aligned32].template ReinterpretCast<float>();
        Duplicate(dstTailF, 0.0f, f32Count);
        return true;
    }

    __aicore__ inline void LoadInputDma(LocalTensor<T>& dstLocal, const GlobalTensor<T>& srcGm,
                                        const BroadcastInputInfo& info, uint64_t outOffset, uint32_t curLen) const
    {
        constexpr uint64_t blockElems = static_cast<uint64_t>(GetBroadcastBlockElems<T>());
        if (info.pattern == BroadcastInputPattern::CONTIGUOUS_FULL) {
            const uint32_t rightPad = static_cast<uint32_t>(
                (blockElems - (static_cast<uint64_t>(curLen) % blockElems)) % blockElems);
            DataCopyExtParams copyParams{1U, curLen * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U};
            DataCopyPadExtParams<T> padParams{rightPad > 0U, 0U, static_cast<uint8_t>(rightPad), 0};
            DataCopyPad(dstLocal, srcGm[outOffset], copyParams, padParams);
            return;
        }

        uint32_t dstOff = 0U;
        uint64_t outPos = outOffset;
        uint32_t remain = curLen;
        while (remain > 0U) {
            const uint64_t posInSegment = outPos % info.segmentLen;
            const uint64_t segmentAvail = info.segmentLen - posInSegment;
            const uint32_t segmentLen = (static_cast<uint64_t>(remain) < segmentAvail) ?
                                            remain :
                                            static_cast<uint32_t>(segmentAvail);
            const uint64_t srcIdx = info.pureOuter ? posInSegment : GetInputIndexSqueezed(outPos, info.strides);
            const uint32_t rightPad = static_cast<uint32_t>(
                (blockElems - (static_cast<uint64_t>(segmentLen) % blockElems)) % blockElems);
            DataCopyExtParams copyParams{1U, segmentLen * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U};
            DataCopyPadExtParams<T> padParams{rightPad > 0U, 0U, static_cast<uint8_t>(rightPad), 0};
            DataCopyPad(dstLocal[dstOff], srcGm[srcIdx], copyParams, padParams);
            dstOff += segmentLen;
            outPos += segmentLen;
            remain -= segmentLen;
        }
    }

    __aicore__ inline void FillInputBroadcast(LocalTensor<T>& dstLocal, const GlobalTensor<T>& srcGm,
                                              const GlobalTensor<uint16_t>& srcGmU16, const BroadcastInputInfo& info,
                                              uint64_t outOffset, uint32_t curLen, uint32_t alignLen) const
    {
        uint32_t dstOff = 0U;
        uint64_t outPos = outOffset;
        uint32_t remain = curLen;
        while (remain > 0U) {
            const uint64_t posInSegment = outPos % info.segmentLen;
            const uint64_t segmentAvail = info.segmentLen - posInSegment;
            const uint32_t segmentLen = (static_cast<uint64_t>(remain) < segmentAvail) ?
                                            remain :
                                            static_cast<uint32_t>(segmentAvail);
            const uint64_t srcIdx = GetInputIndexSqueezed(outPos, info.strides);
            const uint32_t fillLen = (remain == segmentLen) ? (alignLen - dstOff) : segmentLen;
            DuplicateFromGm(dstLocal, dstOff, srcIdx, fillLen, srcGm, srcGmU16);
            dstOff += segmentLen;
            outPos += segmentLen;
            remain -= segmentLen;
        }
    }

    __aicore__ inline void ProcessScalarXPath()
    {
        constexpr uint32_t blockElems = GetBroadcastBlockElems<T>();
        constexpr uint32_t computeAlignElems = GetBroadcastComputeAlignElems<T>();
        uint64_t outPos = globalOffset_;
        uint64_t remain = coreDataNum_;
        while (remain > 0U) {
            const uint32_t curLen = ComputeTileStep(outPos, remain);
            const uint32_t alignLen = ((curLen + computeAlignElems - 1U) / computeAlignElems) * computeAlignElems;
            if (!xScalarPositive_) {
                LocalTensor<T> zLocal = zQueue_.AllocTensor<T>();
                DuplicateZero(zLocal, alignLen);
                PipeBarrier<PIPE_V>();
                zQueue_.EnQue<T>(zLocal);
                CopyOut(outPos, curLen);
            } else if (yNeedsDma_) {
                LocalTensor<T> yLocalIn = yQueue_.AllocTensor<T>();
                LoadInputDma(yLocalIn, yGm_, yInfo_, outPos, curLen);
                yQueue_.EnQue(yLocalIn);

                LocalTensor<T> yLocal = yQueue_.DeQue<T>();
                LocalTensor<T> zLocal = zQueue_.AllocTensor<T>();
                const uint32_t aligned32 = ((curLen + blockElems - 1U) / blockElems) * blockElems;
                const uint32_t f32Count = (aligned32 * static_cast<uint32_t>(sizeof(T))) /
                                          static_cast<uint32_t>(sizeof(float));
                LocalTensor<float> zLocalF = zLocal.template ReinterpretCast<float>();
                LocalTensor<float> yLocalF = yLocal.template ReinterpretCast<float>();
                DataCopy(zLocalF, yLocalF, f32Count);
                PipeBarrier<PIPE_V>();
                zQueue_.EnQue<T>(zLocal);
                yQueue_.FreeTensor(yLocal);

                CopyOut(outPos, curLen);
            } else {
                LocalTensor<T> zLocal = zQueue_.AllocTensor<T>();
                if (yInfo_.pattern == BroadcastInputPattern::SCALAR) {
                    DuplicateCachedScalarY(zLocal, alignLen);
                } else {
                    FillInputBroadcast(zLocal, yGm_, yGmU16_, yInfo_, outPos, curLen, alignLen);
                }
                PipeBarrier<PIPE_V>();
                zQueue_.EnQue<T>(zLocal);
                CopyOut(outPos, curLen);
            }
            outPos += curLen;
            remain -= curLen;
        }
    }

    __aicore__ inline void CopyIn(uint64_t outOffset, uint32_t curLen)
    {
        if (xNeedsDma_) {
            LocalTensor<T> xLocal = xQueue_.AllocTensor<T>();
            LoadInputDma(xLocal, xGm_, xInfo_, outOffset, curLen);
            xQueue_.EnQue(xLocal);
        }
        if (yNeedsDma_) {
            LocalTensor<T> yLocal = yQueue_.AllocTensor<T>();
            LoadInputDma(yLocal, yGm_, yInfo_, outOffset, curLen);
            yQueue_.EnQue(yLocal);
        }
    }

    __aicore__ inline void ComputeCore(LocalTensor<T>& xLocal, const LocalTensor<T>& yLocal, LocalTensor<T>& zLocal,
                                       uint32_t alignLen)
    {
        if constexpr (std::is_same_v<T, float>) {
            LocalTensor<uint8_t> sel = tmpBuf0_.Get<uint8_t>();
            Compares(sel, xLocal, 0.0f, CMPMODE::GT, alignLen);
            PipeBarrier<PIPE_V>();
            Select(zLocal, sel, yLocal, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, alignLen);
        } else if constexpr (std::is_same_v<T, half>) {
            LocalTensor<uint8_t> sel = tmpBuf0_.Get<uint8_t>();
            const half zero = static_cast<half>(0);
            Compares(sel, xLocal, zero, CMPMODE::GT, alignLen);
            PipeBarrier<PIPE_V>();
            DuplicateZero(xLocal, alignLen);
            PipeBarrier<PIPE_V>();
            Select(zLocal, sel, yLocal, xLocal, SELMODE::VSEL_TENSOR_TENSOR_MODE, alignLen);
        } else if constexpr (std::is_same_v<T, bfloat16_t>) {
            // Preserve exact raw 16-bit BF16 bits (including any NaN payloads)
            // by generating a 0xFFFF / 0x0000 mask from the FP32 comparison and
            // masking yLocal directly with bitwise And.
            LocalTensor<uint8_t> sel = tmpBuf0_.Get<uint8_t>();
            LocalTensor<float> tmpF = bufFloat_.Get<float>();
            Cast(tmpF, xLocal, RoundMode::CAST_NONE, alignLen);
            PipeBarrier<PIPE_V>();
            Compares(sel, tmpF, 0.0f, CMPMODE::GT, alignLen);
            PipeBarrier<PIPE_V>();
            Duplicate(tmpF, -1.0f, alignLen);
            PipeBarrier<PIPE_V>();
            Select(tmpF, sel, tmpF, 0.0f, SELMODE::VSEL_TENSOR_SCALAR_MODE, alignLen);
            PipeBarrier<PIPE_V>();
            Cast(zLocal, tmpF, RoundMode::CAST_RINT, alignLen);
            PipeBarrier<PIPE_V>();
            LocalTensor<int16_t> zI16 = zLocal.template ReinterpretCast<int16_t>();
            LocalTensor<int16_t> maskI16 = tmpF.template ReinterpretCast<int16_t>();
            LocalTensor<int16_t> yI16 = yLocal.template ReinterpretCast<int16_t>();
            ShiftRight(maskI16, zI16, RELU_GRAD_V3_SIGN_BIT_SHIFT, alignLen);
            PipeBarrier<PIPE_V>();
            And(zI16, yI16, maskI16, alignLen);
        } else if constexpr (std::is_same_v<T, int32_t>) {
            Duplicate(zLocal, static_cast<int32_t>(1), alignLen);
            PipeBarrier<PIPE_V>();
            Min(zLocal, xLocal, zLocal, alignLen);
            PipeBarrier<PIPE_V>();
            Duplicate(xLocal, static_cast<int32_t>(0), alignLen);
            PipeBarrier<PIPE_V>();
            Max(zLocal, zLocal, xLocal, alignLen);
            PipeBarrier<PIPE_V>();
            Mul(zLocal, yLocal, zLocal, alignLen);
        } else {
            LocalTensor<half> tmpH = bufHalf_.Get<half>();
            Cast(tmpH, xLocal, RoundMode::CAST_NONE, alignLen);
            PipeBarrier<PIPE_V>();
            Mins(tmpH, tmpH, static_cast<half>(1.0f), alignLen);
            PipeBarrier<PIPE_V>();
            Maxs(tmpH, tmpH, static_cast<half>(0.0f), alignLen);
            PipeBarrier<PIPE_V>();
            const half maskScale = std::is_same_v<T, int8_t> ? static_cast<half>(-1.0f) : static_cast<half>(255.0f);
            Muls(tmpH, tmpH, maskScale, alignLen);
            PipeBarrier<PIPE_V>();
            Cast(xLocal, tmpH, RoundMode::CAST_RINT, alignLen);
            PipeBarrier<PIPE_V>();
            const uint32_t u16Count = alignLen >> 1U;
            LocalTensor<uint16_t> zU16 = zLocal.template ReinterpretCast<uint16_t>();
            LocalTensor<uint16_t> yU16 = yLocal.template ReinterpretCast<uint16_t>();
            LocalTensor<uint16_t> xU16 = xLocal.template ReinterpretCast<uint16_t>();
            And(zU16, yU16, xU16, u16Count);
        }
    }

    __aicore__ inline void Compute(uint64_t outOffset, uint32_t curLen)
    {
        constexpr uint32_t computeAlignElems = GetBroadcastComputeAlignElems<T>();
        const uint32_t alignLen = ((curLen + computeAlignElems - 1U) / computeAlignElems) * computeAlignElems;

        LocalTensor<T> xLocal;
        bool needFillBarrier = false;
        if (xNeedsDma_) {
            xLocal = xQueue_.DeQue<T>();
            if (ZeroTailPadding(xLocal, curLen, alignLen)) {
                needFillBarrier = true;
            }
        } else {
            xLocal = xFillBuf_.Get<T>();
            FillInputBroadcast(xLocal, xGm_, xGmU16_, xInfo_, outOffset, curLen, alignLen);
            needFillBarrier = true;
        }

        LocalTensor<T> yLocal;
        if (yNeedsDma_) {
            yLocal = yQueue_.DeQue<T>();
            if (ZeroTailPadding(yLocal, curLen, alignLen)) {
                needFillBarrier = true;
            }
        } else if (yInfo_.pattern == BroadcastInputPattern::SCALAR) {
            yLocal = yFillBuf_.Get<T>();
        } else {
            yLocal = yFillBuf_.Get<T>();
            FillInputBroadcast(yLocal, yGm_, yGmU16_, yInfo_, outOffset, curLen, alignLen);
            needFillBarrier = true;
        }

        if (needFillBarrier) {
            PipeBarrier<PIPE_V>();
        }

        LocalTensor<T> zLocal = zQueue_.AllocTensor<T>();
        ComputeCore(xLocal, yLocal, zLocal, alignLen);
        PipeBarrier<PIPE_V>();

        zQueue_.EnQue<T>(zLocal);
        if (xNeedsDma_) {
            xQueue_.FreeTensor(xLocal);
        }
        if (yNeedsDma_) {
            yQueue_.FreeTensor(yLocal);
        }
    }

    __aicore__ inline void CopyOut(uint64_t outOffset, uint32_t curLen)
    {
        LocalTensor<T> zLocal = zQueue_.DeQue<T>();
        DataCopyExtParams copyParams{1U, curLen * static_cast<uint32_t>(sizeof(T)), 0U, 0U, 0U};
        DataCopyPad(zGm_[outOffset], zLocal, copyParams);
        zQueue_.FreeTensor(zLocal);
    }

    __aicore__ inline void ProcessScalarFallback()
    {
        for (uint64_t i = 0U; i < coreDataNum_; ++i) {
            const uint64_t outIndex = globalOffset_ + i;
            const uint64_t xIndex = GetInputIndexSqueezed(outIndex, squeezedXStrides_);
            const uint64_t yIndex = GetInputIndexSqueezed(outIndex, squeezedYStrides_);
            if (xIndex >= xElementNum_ || yIndex >= yElementNum_) {
                return;
            }
            if constexpr (std::is_same_v<T, half>) {
                const uint16_t xBits = xGmU16_.GetValue(xIndex);
                const uint16_t yBits = yGmU16_.GetValue(yIndex);
                const uint16_t zBits = ((xBits > 0U) && (xBits <= RELU_GRAD_V3_FP16_POS_INF_BITS)) ? yBits : 0U;
                zGmU16_.SetValue(outIndex, zBits);
            } else if constexpr (std::is_same_v<T, bfloat16_t>) {
                const uint16_t xBits = xGmU16_.GetValue(xIndex);
                const uint16_t yBits = yGmU16_.GetValue(yIndex);
                const uint16_t zBits = ((xBits > 0U) && (xBits <= RELU_GRAD_V3_BF16_POS_INF_BITS)) ? yBits : 0U;
                zGmU16_.SetValue(outIndex, zBits);
            } else if constexpr (std::is_same_v<T, float>) {
                const float xValue = xGm_.GetValue(xIndex);
                const float yValue = yGm_.GetValue(yIndex);
                zGm_.SetValue(outIndex, (xValue > 0.0f) ? yValue : 0.0f);
            } else {
                const T zero = static_cast<T>(0);
                const T xValue = xGm_.GetValue(xIndex);
                const T yValue = yGm_.GetValue(yIndex);
                zGm_.SetValue(outIndex, (xValue > zero) ? yValue : zero);
            }
        }
    }

    TPipe* pipe_ = nullptr;
    TQue<QuePosition::VECIN, RELU_GRAD_V3_BUFFER_NUM> xQueue_;
    TQue<QuePosition::VECIN, RELU_GRAD_V3_BUFFER_NUM> yQueue_;
    TQue<QuePosition::VECOUT, RELU_GRAD_V3_BUFFER_NUM> zQueue_;
    TBuf<QuePosition::VECCALC> xFillBuf_;
    TBuf<QuePosition::VECCALC> yFillBuf_;
    TBuf<QuePosition::VECCALC> tmpBuf0_;
    TBuf<QuePosition::VECCALC> bufFloat_;
    TBuf<QuePosition::VECCALC> bufHalf_;

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<T> zGm_;
    GlobalTensor<uint16_t> xGmU16_;
    GlobalTensor<uint16_t> yGmU16_;
    GlobalTensor<uint16_t> zGmU16_;

    uint64_t totalLength_ = 0U;
    uint64_t globalOffset_ = 0U;
    uint64_t coreDataNum_ = 0U;
    uint64_t ubPartDataNum_ = 0U;
    uint64_t dimNum_ = 0U;
    uint64_t xElementNum_ = 0U;
    uint64_t yElementNum_ = 0U;
    uint64_t outShape_[RELU_GRAD_V3_MAX_DIMS] = {0};
    uint64_t xStrides_[RELU_GRAD_V3_MAX_DIMS] = {0};
    uint64_t yStrides_[RELU_GRAD_V3_MAX_DIMS] = {0};

    uint32_t squeezedDimNum_ = 0U;
    uint64_t squeezedOutShape_[RELU_GRAD_V3_MAX_DIMS] = {0};
    uint64_t squeezedXStrides_[RELU_GRAD_V3_MAX_DIMS] = {0};
    uint64_t squeezedYStrides_[RELU_GRAD_V3_MAX_DIMS] = {0};

    BroadcastInputInfo xInfo_;
    BroadcastInputInfo yInfo_;
    BroadcastExecMode execMode_ = BroadcastExecMode::SCALAR_FALLBACK;
    bool validInput_ = false;
    bool xNeedsDma_ = false;
    bool yNeedsDma_ = false;
    bool xScalarPositive_ = false;
    uint16_t yScalarBits_ = 0U;
    float yScalarFloat_ = 0.0f;
    int32_t yScalarInt32_ = 0;
};

} // namespace NsReluGradV3

#endif // RELU_GRAD_V3_BROADCAST_H
