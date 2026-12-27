/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file trans_quant_param_v2.h
 * \brief
 */
#ifndef TRANS_QUANT_PARAM_V2_H
#define TRANS_QUANT_PARAM_V2_H

#include "kernel_operator.h"
#include "kernel_operator_intf.h"

namespace AscendC {

constexpr uint64_t DEQ_SCALE_MUL = 0xFFFFE000;
constexpr uint64_t QUANT_SCALE = 0x1ULL << 46;
constexpr uint64_t QUANT_MASK_0 = 0x1FFULL;
constexpr int32_t UB_ALIGN_SIZE = 32;
constexpr uint32_t VEC_REPEAT_BYTES = 256U;
constexpr int32_t OFFSET_DEVIATION = 37;
constexpr uint32_t BLOCK_ALIGN_ELEMS = 8U;
constexpr uint32_t CHUNK_ELEMS = 4096U;
constexpr uint32_t RES_BUFFER_NUM = 2U;
constexpr int32_t MAX_INT9 = 255;
constexpr int32_t MIN_INT9 = -256;
constexpr int32_t FP19_SIGN_SHIFT = 18;
constexpr int32_t FP19_TAIL_SHIFT = 13;
constexpr int32_t FP19_EXP_SHIFT = 10;
constexpr int32_t FP32_SIGN_SHIFT = 31;
constexpr int32_t FP32_EXP_SHIFT = 23;
constexpr int32_t FP32_MANTISSA_LEN = 0x7FFFFF;
constexpr int32_t FP19_TAIL_LEN = 0xFFF;

__aicore__ inline constexpr bool IsDataCopyPadSupport()
{
#if __CCE_AICORE__ == 220 || (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003 || __NPU_ARCH__ == 3113))
    return true;
#else
    return false;
#endif
}

template <bool forAtomicAdd = false, typename T>
__aicore__ inline void SafeDataCopy(AscendC::GlobalTensor<T> dstGlobal, const AscendC::LocalTensor<T>& srcLocal,
                                    const int64_t& calCount, bool recoverUbTailFormat = false)
{
    constexpr int typeSize = sizeof(T);                                // 元素字节数
    constexpr int numElemsPerBlock = AscendC::ONE_BLK_SIZE / typeSize; // 32byte元素数
    if constexpr (IsDataCopyPadSupport() && sizeof(T) < 8) { // 如果支持DataCopyPad则直接DataCopyPad拷贝
        AscendC::DataCopyParams copyParams{1, static_cast<uint16_t>(calCount * typeSize), 0, 0};
        DataCopyPad(dstGlobal, srcLocal, copyParams);
    } else {
        if (likely(!(calCount % numElemsPerBlock))) { // 对齐则直接DataCopy拷贝
            struct AscendC::DataCopyParams copyParams;
            copyParams.blockLen = calCount / AscendC::AscendCUtils::GetC0Count(typeSize);
            DataCopy(dstGlobal, srcLocal, copyParams);
        } else { // 如果既不支持DataCopyPad也不对齐则地址回退拷贝
            const int numAlignedBlocks = calCount / numElemsPerBlock * numElemsPerBlock; // 对齐部分
            if (calCount * typeSize < AscendC::ONE_BLK_SIZE) {
                for (int64_t idx = 0; idx < calCount; ++idx) {
                    dstGlobal.SetValue(idx, srcLocal.GetValue(idx));
                }
                AscendC::PipeBarrier<PIPE_ALL>();
                AscendC::DataCacheCleanAndInvalid<T, AscendC::CacheLine::ENTIRE_DATA_CACHE>(dstGlobal);
                return;
            }
            DataCopy(dstGlobal, srcLocal, numAlignedBlocks);
            event_t mte3ToSId = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_S>());
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(mte3ToSId);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(mte3ToSId);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_S>(mte3ToSId);
            const int rollbackEleCount = calCount - numAlignedBlocks;          // 计算需要回退处理byte数
            const size_t rollbackDstIdx = numAlignedBlocks - numElemsPerBlock; // 操作回退的block元素索引
            const size_t rollbackSrcIdx = rollbackDstIdx + rollbackEleCount;   // 回退来源元素索引
            if constexpr (!forAtomicAdd) {
                for (int i = 0; i < numElemsPerBlock;
                     ++i) { // 将整个非对齐的尾块以一个block的size复制填充到前一个block中
                    srcLocal.SetValue((rollbackDstIdx + i), srcLocal.GetValue(rollbackSrcIdx + i)); // 重造local buf
                }
            } else {
                const size_t setZeroEleCount = numElemsPerBlock - rollbackEleCount; // 需要置0的元素量
                for (int i = 0; i < setZeroEleCount; ++i) {
                    srcLocal.SetValue((rollbackDstIdx + i), 0); // Atomic模式下，回退部分置0，使得回退部分不会重复加
                }
                for (int i = setZeroEleCount; i < numElemsPerBlock; ++i) { // 将整个非对齐的尾块复制填充到前一个block中
                    srcLocal.SetValue((rollbackDstIdx + i), srcLocal.GetValue(rollbackSrcIdx + i)); // 重造local buf
                }
            }
            event_t sToMte3Id = static_cast<event_t>(GetTPipePtr()->AllocEventID<AscendC::HardEvent::S_MTE3>());
            AscendC::SetFlag<AscendC::HardEvent::S_MTE3>(sToMte3Id);
            AscendC::WaitFlag<AscendC::HardEvent::S_MTE3>(sToMte3Id);
            GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::S_MTE3>(sToMte3Id);
            DataCopy(dstGlobal[calCount - numElemsPerBlock], srcLocal[rollbackDstIdx], numElemsPerBlock);
            if constexpr (!forAtomicAdd) {
                if (recoverUbTailFormat) { // 还原回滚现场
                    event_t mte3ToMte2Id = static_cast<event_t>(
                        GetTPipePtr()->AllocEventID<AscendC::HardEvent::MTE3_MTE2>());
                    AscendC::SetFlag<AscendC::HardEvent::MTE3_MTE2>(mte3ToMte2Id);
                    AscendC::WaitFlag<AscendC::HardEvent::MTE3_MTE2>(mte3ToMte2Id);
                    GetTPipePtr()->ReleaseEventID<AscendC::HardEvent::MTE3_MTE2>(mte3ToMte2Id);
                    DataCopy(srcLocal[rollbackDstIdx], dstGlobal[rollbackDstIdx],
                             numElemsPerBlock); // 还原用于回退的block内容
                }
            }
        }
    }
}

class TransQuantParamV2 {
public:
    __aicore__ inline TransQuantParamV2(){};
    __aicore__ inline void Init(GM_ADDR scale, GM_ADDR offset, GM_ADDR y, GM_ADDR workspace,
                                const TransQuantParamV2TilingData* tilingData, TPipe* tPipe)
    {
        if ASCEND_IS_AIC {
            return;
        }
        scaleLength_ = tilingData->scaleLength;
        offsetLength_ = tilingData->offsetLength;
        roundMode_ = tilingData->roundMode;
        // init global buffer
        scaleU32Gm_.SetGlobalBuffer((__gm__ uint32_t*)scale);
        offsetGm_.SetGlobalBuffer((__gm__ float*)offset);
        yGm_.SetGlobalBuffer((__gm__ uint32_t*)y);
        pipe_ = tPipe;
    }

    /** main logical function
     */
    __aicore__ inline void Process()
    {
        if ASCEND_IS_AIC {
            return;
        }
        uint32_t totalLength = Max<uint32_t>(scaleLength_, offsetLength_);
        if (totalLength == 0U) {
            return;
        }
        uint32_t blockIdx = static_cast<uint32_t>(GetBlockIdx());
        uint32_t blockNum = static_cast<uint32_t>(GetBlockNum());
        if (blockNum == 0U || blockIdx >= blockNum) {
            return;
        }
        uint32_t coreStart = 0U;
        uint32_t coreLength = totalLength;
        if (blockNum > 1U) {
            uint32_t totalBlocks = totalLength / BLOCK_ALIGN_ELEMS;
            if (totalBlocks < blockNum) {
                if (blockIdx > 0U) {
                    return;
                }
            } else {
                uint32_t baseBlocks = totalBlocks / blockNum;
                uint32_t remBlocks = totalBlocks % blockNum;
                coreStart = (blockIdx * baseBlocks + Min<uint32_t>(blockIdx, remBlocks)) * BLOCK_ALIGN_ELEMS;
                uint32_t coreBlocks = baseBlocks + (blockIdx < remBlocks ? 1U : 0U);
                coreLength = (blockIdx == blockNum - 1U) ? (totalLength - coreStart) : (coreBlocks * BLOCK_ALIGN_ELEMS);
            }
        }

        uint32_t eachLength = Min<uint32_t>(CHUNK_ELEMS, coreLength);
        uint32_t alignedLength = Align<uint32_t>(eachLength * sizeof(float), UB_ALIGN_SIZE) / sizeof(float);
        uint32_t offsetAlignedLength = Align<uint32_t>(eachLength * sizeof(float), VEC_REPEAT_BYTES) / sizeof(float);
        uint32_t resStrideBytes = Align<uint32_t>(eachLength * sizeof(uint64_t), UB_ALIGN_SIZE);
        uint32_t resSlotElems = resStrideBytes / sizeof(uint64_t);
        pipe_->InitBuffer(resUb_, RES_BUFFER_NUM * resStrideBytes);
        if (scaleLength_ > 1U) {
            pipe_->InitBuffer(scaleUb_, alignedLength * sizeof(uint32_t));
        }
        if (offsetLength_ > 1U) {
            pipe_->InitBuffer(offsetUb_, 2U * offsetAlignedLength * sizeof(float));
        } else if (offsetLength_ == 1U) {
            pipe_->InitBuffer(offsetUb_, 2U * BLOCK_ALIGN_ELEMS * sizeof(float));
        }

        CalOffsetValueShapeOne();
        CalScaleValueShapeOne();

        LocalTensor<uint32_t> scaleU32;
        if (scaleLength_ > 1U) {
            scaleU32 = scaleUb_.Get<uint32_t>(alignedLength);
        }
        LocalTensor<float> offsetFp32;
        LocalTensor<int32_t> offsetInt32;
        if (offsetLength_ > 1U) {
            offsetFp32 = offsetUb_.GetWithOffset<float>(offsetAlignedLength, 0U);
            offsetInt32 = offsetUb_.GetWithOffset<int32_t>(offsetAlignedLength, offsetAlignedLength * sizeof(float));
            Duplicate(offsetFp32, 0.0f, offsetAlignedLength);
            event_t evInitVToMte2 = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_MTE2>());
            SetFlag<HardEvent::V_MTE2>(evInitVToMte2);
            WaitFlag<HardEvent::V_MTE2>(evInitVToMte2);
            pipe_->ReleaseEventID<HardEvent::V_MTE2>(evInitVToMte2);
#if !(defined(__CCE_AICORE__) && (__CCE_AICORE__ > 200))
            event_t evInitVToS = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_S>());
            SetFlag<HardEvent::V_S>(evInitVToS);
            WaitFlag<HardEvent::V_S>(evInitVToS);
            pipe_->ReleaseEventID<HardEvent::V_S>(evInitVToS);
#endif
        }

        event_t evResSToMte3[RES_BUFFER_NUM] = {
            static_cast<event_t>(pipe_->AllocEventID<HardEvent::S_MTE3>()),
            static_cast<event_t>(pipe_->AllocEventID<HardEvent::S_MTE3>()),
        };
        event_t evResMte3ToS[RES_BUFFER_NUM] = {
            static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE3_S>()),
            static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE3_S>()),
        };
        event_t evScaleMte2ToS{};
        if (scaleLength_ > 1U) {
            evScaleMte2ToS = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_S>());
        }
        event_t evOffMte2ToV{};
        event_t evOffVToS{};
#if !(defined(__CCE_AICORE__) && (__CCE_AICORE__ > 200))
        event_t evOffMte2ToS{};
        event_t evOffSToV{};
#endif
        if (offsetLength_ > 1U) {
            evOffMte2ToV = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_V>());
            evOffVToS = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_S>());
#if !(defined(__CCE_AICORE__) && (__CCE_AICORE__ > 200))
            evOffMte2ToS = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_S>());
            evOffSToV = static_cast<event_t>(pipe_->AllocEventID<HardEvent::S_V>());
#endif
        }
        event_t evInSToMte2{};
        if (scaleLength_ > 1U || offsetLength_ > 1U) {
            evInSToMte2 = static_cast<event_t>(pipe_->AllocEventID<HardEvent::S_MTE2>());
        }

        bool slotUsed[RES_BUFFER_NUM] = {false, false};
        uint32_t chunkIdx = 0U;
        uint32_t processed = 0U;
        while (processed < coreLength) {
            uint32_t rem = coreLength - processed;
            uint32_t chunkLen = Min<uint32_t>(eachLength, rem);
            if (rem > eachLength && (rem - eachLength) < (UB_ALIGN_SIZE / sizeof(uint64_t))) {
                chunkLen = eachLength - BLOCK_ALIGN_ELEMS;
            }
            uint32_t gmOffset = coreStart + processed;
            uint32_t slot = chunkIdx & 1U;
            LocalTensor<uint64_t> resTensor = resUb_.GetWithOffset<uint64_t>(resSlotElems, slot * resStrideBytes);
            LocalTensor<uint32_t> resU32 = resUb_.GetWithOffset<uint32_t>(resSlotElems * 2U, slot * resStrideBytes);

            bool scaleDmaIssued = false;
            if (scaleLength_ > 1U) {
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ > 200)
                DataCopyParams scaleParams;
                SetCopyParams(scaleParams);
                scaleParams.blockLen = static_cast<uint16_t>(chunkLen * sizeof(uint32_t));
                DataCopyLocal(scaleU32, scaleU32Gm_[gmOffset], scaleParams);
                SetFlag<HardEvent::MTE2_S>(evScaleMte2ToS);
                scaleDmaIssued = true;
#else
                uint32_t alignedScale = (chunkLen / BLOCK_ALIGN_ELEMS) * BLOCK_ALIGN_ELEMS;
                if (alignedScale > 0U) {
                    DataCopyParams scaleParams;
                    SetCopyParams(scaleParams);
                    scaleParams.blockLen = static_cast<uint16_t>((alignedScale * sizeof(uint32_t)) / UB_ALIGN_SIZE);
                    DataCopy(scaleU32, scaleU32Gm_[gmOffset], scaleParams);
                    SetFlag<HardEvent::MTE2_S>(evScaleMte2ToS);
                    scaleDmaIssued = true;
                }
#endif
            }
            if (offsetLength_ > 1U) {
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ > 200)
                DataCopyParams offsetParams;
                SetCopyParams(offsetParams);
                offsetParams.blockLen = static_cast<uint16_t>(chunkLen * sizeof(float));
                DataCopyLocal(offsetFp32, offsetGm_[gmOffset], offsetParams);
                SetFlag<HardEvent::MTE2_V>(evOffMte2ToV);
                WaitFlag<HardEvent::MTE2_V>(evOffMte2ToV);
#else
                uint32_t alignedOff = (chunkLen / BLOCK_ALIGN_ELEMS) * BLOCK_ALIGN_ELEMS;
                if (alignedOff > 0U) {
                    DataCopyParams offsetParams;
                    SetCopyParams(offsetParams);
                    offsetParams.blockLen = static_cast<uint16_t>((alignedOff * sizeof(float)) / UB_ALIGN_SIZE);
                    DataCopy(offsetFp32, offsetGm_[gmOffset], offsetParams);
                    if (alignedOff < chunkLen) {
                        SetFlag<HardEvent::MTE2_S>(evOffMte2ToS);
                        WaitFlag<HardEvent::MTE2_S>(evOffMte2ToS);
                    } else {
                        SetFlag<HardEvent::MTE2_V>(evOffMte2ToV);
                        WaitFlag<HardEvent::MTE2_V>(evOffMte2ToV);
                    }
                }
                if (alignedOff < chunkLen) {
                    for (uint32_t j = alignedOff; j < chunkLen; ++j) {
                        offsetFp32.SetValue(j, offsetGm_.GetValue(gmOffset + j));
                    }
                    SetFlag<HardEvent::S_V>(evOffSToV);
                    WaitFlag<HardEvent::S_V>(evOffSToV);
                }
#endif
                uint32_t offsetVecLen = Align<uint32_t>(chunkLen * sizeof(float), VEC_REPEAT_BYTES) / sizeof(float);
                Cast(offsetInt32, offsetFp32, RoundMode::CAST_RINT, offsetVecLen);
                PipeBarrier<PIPE_V>();
                Maxs(offsetInt32, offsetInt32, MIN_INT9, offsetVecLen);
                PipeBarrier<PIPE_V>();
                Mins(offsetInt32, offsetInt32, MAX_INT9, offsetVecLen);
                SetFlag<HardEvent::V_S>(evOffVToS);
                WaitFlag<HardEvent::V_S>(evOffVToS);
            }
            if (scaleLength_ > 1U) {
                if (scaleDmaIssued) {
                    WaitFlag<HardEvent::MTE2_S>(evScaleMte2ToS);
                }
#if !(defined(__CCE_AICORE__) && (__CCE_AICORE__ > 200))
                uint32_t alignedScale = (chunkLen / BLOCK_ALIGN_ELEMS) * BLOCK_ALIGN_ELEMS;
                for (uint32_t j = alignedScale; j < chunkLen; ++j) {
                    scaleU32.SetValue(j, scaleU32Gm_.GetValue(gmOffset + j));
                }
#endif
            }
            if (slotUsed[slot]) {
                WaitFlag<HardEvent::MTE3_S>(evResMte3ToS[slot]);
                slotUsed[slot] = false;
            }

            if (scaleLength_ == 1U) {
                if (offsetLength_ > 1U) {
                    for (uint32_t idx = 0; idx < chunkLen; ++idx) {
                        int32_t offsetVal = offsetInt32.GetValue(idx);
                        uint64_t int9bits = (static_cast<uint64_t>(offsetVal) & QUANT_MASK_0) << OFFSET_DEVIATION;
                        resTensor.SetValue(idx, scalequantPre_ | int9bits);
                    }
                } else {
                    uint64_t constVal = scalequantPre_ | ((offsetLength_ == 1U) ? offetInt9Bit_ : 0ULL);
                    for (uint32_t idx = 0; idx < chunkLen; ++idx) {
                        resTensor.SetValue(idx, constVal);
                    }
                }
            } else {
                if (offsetLength_ > 1U) {
                    for (uint32_t idx = 0; idx < chunkLen; ++idx) {
                        uint64_t quantPre = CalQuantPreScaleValue(scaleU32.GetValue(idx));
                        int32_t offsetVal = offsetInt32.GetValue(idx);
                        uint64_t int9bits = (static_cast<uint64_t>(offsetVal) & QUANT_MASK_0) << OFFSET_DEVIATION;
                        resTensor.SetValue(idx, quantPre | int9bits);
                    }
                } else {
                    uint64_t constOff = (offsetLength_ == 1U) ? offetInt9Bit_ : 0ULL;
                    for (uint32_t idx = 0; idx < chunkLen; ++idx) {
                        uint64_t quantPre = CalQuantPreScaleValue(scaleU32.GetValue(idx));
                        resTensor.SetValue(idx, quantPre | constOff);
                    }
                }
            }

            if (processed + chunkLen < coreLength) {
                if (scaleLength_ > 1U || offsetLength_ > 1U) {
                    SetFlag<HardEvent::S_MTE2>(evInSToMte2);
                    WaitFlag<HardEvent::S_MTE2>(evInSToMte2);
                }
            }

            const bool alignedOut = ((chunkLen * sizeof(uint64_t)) % UB_ALIGN_SIZE) == 0U;
            if (!alignedOut) {
                uint32_t prevSlot = slot ^ 1U;
                if (slotUsed[prevSlot]) {
                    WaitFlag<HardEvent::MTE3_S>(evResMte3ToS[prevSlot]);
                    slotUsed[prevSlot] = false;
                }
            }

            SetFlag<HardEvent::S_MTE3>(evResSToMte3[slot]);
            WaitFlag<HardEvent::S_MTE3>(evResSToMte3[slot]);
            DataCopyParams ub2GmParams;
            SetCopyParams(ub2GmParams);
            uint64_t yU32Offset = static_cast<uint64_t>(gmOffset) * 2ULL;
            if (alignedOut) {
                ub2GmParams.blockLen = static_cast<uint16_t>((chunkLen * sizeof(uint64_t)) / UB_ALIGN_SIZE);
                DataCopy(yGm_[yU32Offset], resU32, ub2GmParams);
            } else {
                ub2GmParams.blockLen = static_cast<uint16_t>(chunkLen * sizeof(uint64_t));
                DataCopyGlobal(yGm_[yU32Offset], resU32, ub2GmParams);
            }
            SetFlag<HardEvent::MTE3_S>(evResMte3ToS[slot]);
            slotUsed[slot] = true;

            processed += chunkLen;
            ++chunkIdx;
        }
        for (uint32_t s = 0U; s < RES_BUFFER_NUM; ++s) {
            if (slotUsed[s]) {
                WaitFlag<HardEvent::MTE3_S>(evResMte3ToS[s]);
            }
        }
        if (scaleLength_ > 1U || offsetLength_ > 1U) {
            pipe_->ReleaseEventID<HardEvent::S_MTE2>(evInSToMte2);
        }
        if (offsetLength_ > 1U) {
            pipe_->ReleaseEventID<HardEvent::MTE2_V>(evOffMte2ToV);
            pipe_->ReleaseEventID<HardEvent::V_S>(evOffVToS);
#if !(defined(__CCE_AICORE__) && (__CCE_AICORE__ > 200))
            pipe_->ReleaseEventID<HardEvent::MTE2_S>(evOffMte2ToS);
            pipe_->ReleaseEventID<HardEvent::S_V>(evOffSToV);
#endif
        }
        if (scaleLength_ > 1U) {
            pipe_->ReleaseEventID<HardEvent::MTE2_S>(evScaleMte2ToS);
        }
        for (uint32_t s = 0U; s < RES_BUFFER_NUM; ++s) {
            pipe_->ReleaseEventID<HardEvent::S_MTE3>(evResSToMte3[s]);
            pipe_->ReleaseEventID<HardEvent::MTE3_S>(evResMte3ToS[s]);
        }
    }

protected:
    TPipe* pipe_;
    GlobalTensor<uint32_t> scaleU32Gm_;
    GlobalTensor<float> offsetGm_;
    GlobalTensor<uint32_t> yGm_;

    TBuf<> resUb_;
    TBuf<> scaleUb_;
    TBuf<> offsetUb_;

    uint32_t scaleLength_;
    uint32_t offsetLength_;
    uint32_t roundMode_;

    uint64_t offetInt9Bit_ = 0;
    uint64_t scalequantPre_ = 0;

    template <typename T>
    __aicore__ inline void DataCopyLocal(const LocalTensor<T>& dst, const GlobalTensor<T>& src, DataCopyParams& params)
    {
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ > 200)
        DataCopyPadParams padParams;
        DataCopyPad(dst, src, params, padParams);
#else
        params.blockLen = Align<uint32_t>(params.blockLen, UB_ALIGN_SIZE) / UB_ALIGN_SIZE;
        DataCopy(dst, src, params);
#endif
    }

    template <typename T>
    __aicore__ inline void DataCopyGlobal(GlobalTensor<T> dst, const LocalTensor<T>& src, DataCopyParams& params)
    {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
        DataCopyPad(dst, src, params);
#elif defined(__CCE_AICORE__) && (__CCE_AICORE__ > 200)
        DataCopyPad(dst, src, {params.blockCount, params.blockLen, 0, 0, 0});
#else
        params.blockLen = params.blockLen / sizeof(T);
        SafeDataCopy(dst, src, params.blockLen);
#endif
    }

    __aicore__ inline void CalOffsetValueShapeOne()
    {
        if (offsetLength_ != 1) {
            return;
        }
        uint32_t alignedLength = Align<uint32_t>(1 * sizeof(float), UB_ALIGN_SIZE) / sizeof(float);
        LocalTensor<float> offsetFp32_ = offsetUb_.GetWithOffset<float>(alignedLength, 0U);
        LocalTensor<int32_t> offsetInt32_ = offsetUb_.GetWithOffset<int32_t>(alignedLength,
                                                                             alignedLength * sizeof(float));
#if defined(__CCE_AICORE__) && (__CCE_AICORE__ > 200)
        DataCopyParams gm2UbParams;
        gm2UbParams.blockLen = 1 * sizeof(float);
        SetCopyParams(gm2UbParams);
        DataCopyLocal(offsetFp32_, offsetGm_, gm2UbParams);
        event_t evMte2ToV = static_cast<event_t>(pipe_->AllocEventID<HardEvent::MTE2_V>());
        SetFlag<HardEvent::MTE2_V>(evMte2ToV);
        WaitFlag<HardEvent::MTE2_V>(evMte2ToV);
        pipe_->ReleaseEventID<HardEvent::MTE2_V>(evMte2ToV);
#else
        offsetFp32_.SetValue(0, offsetGm_.GetValue(0));
        event_t evSToV = static_cast<event_t>(pipe_->AllocEventID<HardEvent::S_V>());
        SetFlag<HardEvent::S_V>(evSToV);
        WaitFlag<HardEvent::S_V>(evSToV);
        pipe_->ReleaseEventID<HardEvent::S_V>(evSToV);
#endif
        Cast(offsetInt32_, offsetFp32_, RoundMode::CAST_RINT, 1); // round to nearest, tie to even
        event_t evVToS = static_cast<event_t>(pipe_->AllocEventID<HardEvent::V_S>());
        SetFlag<HardEvent::V_S>(evVToS);
        WaitFlag<HardEvent::V_S>(evVToS);
        pipe_->ReleaseEventID<HardEvent::V_S>(evVToS);
        int32_t offsetVal = offsetInt32_.GetValue(0);
        if (offsetVal < MIN_INT9) {
            offsetVal = MIN_INT9;
        } else if (offsetVal > MAX_INT9) {
            offsetVal = MAX_INT9;
        }
        offetInt9Bit_ = (static_cast<uint64_t>(offsetVal) & QUANT_MASK_0) << OFFSET_DEVIATION;
    }

    __aicore__ inline void CalScaleValueShapeOne()
    {
        if (scaleLength_ != 1) {
            return;
        }
        uint32_t uint32Scale = scaleU32Gm_.GetValue(0);
        scalequantPre_ = CalQuantPreScaleValue(uint32Scale);
    }

    __aicore__ inline uint64_t CalQuantPreScaleValue(uint32_t uint32Scale)
    {
        uint64_t quantPre = 0;
        if (roundMode_ == 0) {
            quantPre = (uint32Scale & DEQ_SCALE_MUL) | QUANT_SCALE; // 取高19位
        } else {
            uint32_t fp19Scale = 0;
            uint32_t sign = (uint32Scale >> FP32_SIGN_SHIFT) & 0x1;
            uint32_t exponent = (uint32Scale >> FP32_EXP_SHIFT) & MAX_INT9;
            uint32_t mantissa = uint32Scale & FP32_MANTISSA_LEN;
            uint32_t fp19Mantissa = mantissa >> FP19_TAIL_SHIFT;
            uint32_t roundBit = (mantissa >> (FP19_TAIL_SHIFT - 1)) & 0x1;
            uint32_t stickyBits = mantissa & FP19_TAIL_LEN;
            if (exponent == 0) {
                fp19Scale = sign << FP19_SIGN_SHIFT;
            } else if (exponent == MAX_INT9) {
                fp19Scale = (sign << FP19_SIGN_SHIFT) | (exponent << FP19_EXP_SHIFT) | fp19Mantissa;
            } else {
                if ((roundBit != 0) && ((stickyBits != 0) || ((fp19Mantissa & 0x1) != 0))) {
                    fp19Mantissa += 1;
                    if (fp19Mantissa >= (1 << FP19_EXP_SHIFT)) {
                        fp19Mantissa = 0;
                        exponent += 1;
                    }
                }
                if (exponent > MAX_INT9) {
                    fp19Scale = (sign << FP19_SIGN_SHIFT) | (MAX_INT9 << FP19_EXP_SHIFT);
                } else {
                    fp19Scale = (sign << FP19_SIGN_SHIFT) | (exponent << FP19_EXP_SHIFT) | fp19Mantissa;
                }
            }
            quantPre = (fp19Scale << FP19_TAIL_SHIFT) | QUANT_SCALE;
        }
        return quantPre;
    }

    __aicore__ inline void SetCopyParams(DataCopyParams& params)
    {
        params.blockCount = 1;
        params.srcStride = 0;
        params.dstStride = 0;
    }

    template <typename T>
    __aicore__ inline T Max(T a, T b)
    {
        return a > b ? a : b;
    }

    template <typename T>
    __aicore__ inline T Min(T a, T b)
    {
        return a > b ? b : a;
    }

    template <typename T>
    __aicore__ inline T Align(T a, T b = 16)
    {
        return (a + b - 1) / b * b;
    }

    __aicore__ inline int Float32ToInt9(float value)
    {
        int intValue = static_cast<int>(value);
        int int9Value = Max<int>(-256, Min<int>(255, intValue));
        return int9Value;
    }
};
} // namespace AscendC

#endif // TRANS_QUANT_PARAM_V2_H
