/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file situ_glu_group_quant_hif4.h
 * \brief hifloat4 quantization kernel (quant_mode = 1, ascend960dt / ascend960pr, axis = -1) of SituGluGroupQuant.
 *
 * The quantization pipeline (per-4 / per-8 maximum, temporary scale, scale packing, fp4 output), the UB
 * buffers, the copy-in / copy-out and the row / column loop structure are ported from
 * SwigluHiF4QuantNeg1Neg1 of swiglu_hi_f4_quant. The only replacement is the activation: ComputeSwiglu is
 * swapped for the SiTU activation VF of the e4m3fn path of this op (SituActivationVF /
 * SituActivationWeightRowVF in arch35/situ_glu_group_quant_base.h), invoked with a bfloat16 output so the
 * activation result feeds the quantization as bfloat16 for both input types, as in the reference kernel.
 * The one other difference is the valid row count of the group_index mode, which is clamped to the row
 * count of x as in the e4m3fn path of this op.
 */

#ifndef SITU_GLU_GROUP_QUANT_HIF4_H
#define SITU_GLU_GROUP_QUANT_HIF4_H

#include "kernel_operator.h"
#include "op_kernel/math_util.h"
#include "op_kernel/platform_util.h"
#include "../arch35/situ_glu_group_quant_tiling_data.h"
#include "../arch35/situ_glu_group_quant_base.h"

namespace SituGluGroupQuant {
using namespace AscendC;
using AscendC::MicroAPI::LoadDist;
using AscendC::MicroAPI::MaskDist;
using AscendC::MicroAPI::MaskMergeMode;
using AscendC::MicroAPI::MaskPattern;
using AscendC::MicroAPI::PostLiteral;
using AscendC::MicroAPI::RegLayout;
using AscendC::MicroAPI::SatMode;
using AscendC::MicroAPI::StoreDist;

// Quantization geometry, same as swiglu_hi_f4_quant.
constexpr int64_t DQ_HIFP4_GROUP_ELE_NUM = 64;
constexpr int64_t DQ_HIFP4_GROUP_BYTE_NUM = 32;
constexpr int64_t DQ_HIFP4_SCALE_ALIGN = 256;
constexpr int64_t DQ_HIFP4_MAXPER4_ALIGN = 128;
constexpr int64_t DQ_HIFP4_MAXPER8_ALIGN = 128;
constexpr int64_t DQ_HIFP4_SCALETMP_ALIGN = 256;
constexpr int64_t DQ_HIFP4_CAST_COPYOUT_PACK4_NUM = 4;
constexpr int64_t DQ_HIFP4_BLOCK_BYTE = 32;
constexpr int64_t DB_BUFFER = 2;
constexpr int64_t DIGIT_TWO = 2;
constexpr int64_t DIGIT_FOUR = 4;
constexpr int64_t DIGIT_EIGHT = 8;
constexpr int64_t QUANT_ONCE_NUM = 512;
constexpr int64_t SCALE_ONCE_NUM = 8; // scales of 512 elements: 512 / 64
constexpr int64_t HIFP4_OUTPUT_REG_ONELOOP_GROUP_NUM = 8;
constexpr int64_t HIFP4_MAXPER8_REG_ONELOOP = 16;
constexpr int64_t HIFP4_OUTPUT_SCALE_REG_ONELOOP_GROUP_NUM = 256; // groups of scale per register loop
constexpr int64_t HIFP4_OUTPUT_REG_ONELOOP = 2;

// In-kernel sum of group_index (the valid row count), same as swiglu_hi_f4_quant. This op only has an
// int64 group_index.
__aicore__ inline void ReduceAllVf(LocalTensor<int64_t>& reduceSumUb, LocalTensor<int64_t>& groupIndexUb,
                                   int64_t groupIndexNum_)
{
    uint32_t vfTidx = Ops::Base::GetVRegSize() / sizeof(int64_t);
    uint16_t times = groupIndexNum_ / vfTidx;
    uint32_t tailNum = groupIndexNum_ % vfTidx;
    uint16_t tailTimes = tailNum != 0 ? 1 : 0;
    auto dstAddr = (__ubuf__ int64_t*)reduceSumUb.GetPhyAddr();
    auto srcAddr = (__ubuf__ int64_t*)groupIndexUb.GetPhyAddr();
    auto srcAddr1 = (__ubuf__ int64_t*)groupIndexUb[times * vfTidx].GetPhyAddr();
    __VEC_SCOPE__
    {
        AscendC::MicroAPI::RegTensor<int64_t> addReg;
        AscendC::MicroAPI::RegTensor<int64_t> reduceSumReg;
        AscendC::MicroAPI::RegTensor<int64_t> reduceSumTReg;
        AscendC::MicroAPI::RegTensor<int64_t> srcReg;
        AscendC::MicroAPI::Duplicate(addReg, 0);
        AscendC::MicroAPI::MaskReg mask = AscendC::MicroAPI::CreateMask<int64_t, MicroAPI::MaskPattern::ALL>();
        for (uint16_t i = 0; i < times; i++) {
            AscendC::MicroAPI::AddrReg srcIdxOffset = AscendC::MicroAPI::CreateAddrReg<int64_t>(i, vfTidx);
            AscendC::MicroAPI::DataCopy(srcReg, srcAddr, srcIdxOffset);
            AscendC::MicroAPI::Add(addReg, addReg, srcReg, mask);
        }
        AscendC::MicroAPI::ReduceSum(reduceSumReg, addReg, mask);
        for (uint16_t j = 0; j < tailTimes; j++) {
            AscendC::MicroAPI::MaskReg maskT = AscendC::MicroAPI::UpdateMask<int64_t>(tailNum);
            AscendC::MicroAPI::DataCopy(srcReg, srcAddr1);
            AscendC::MicroAPI::ReduceSum(reduceSumTReg, srcReg, maskT);
            AscendC::MicroAPI::Add(reduceSumReg, reduceSumTReg, reduceSumReg, maskT);
        }
        AscendC::MicroAPI::MaskReg maskOne = AscendC::MicroAPI::CreateMask<int64_t, MicroAPI::MaskPattern::VL1>();
        AscendC::MicroAPI::DataCopy(dstAddr, reduceSumReg, maskOne);
    }
}

// hifloat4 quantization kernel of SituGluGroupQuant, ported from SwigluHiF4QuantNeg1Neg1.
// Template dimensions are the TPL dimensions of the op: optional-input presence (group_index,
// weight), activate_left and the linear_beta disable switch. The scale algorithm is fixed to the
// default one of swiglu_hi_f4_quant (SCALE_ALG = 0).
template <typename ST, bool hasGroupIndex, bool hasWeight, bool kActivateLeft, bool kLinearDisabled>
class SituGluGroupQuantHiF4Kernel {
public:
    __aicore__ inline SituGluGroupQuantHiF4Kernel(TPipe* pipe) : pipe_(pipe) {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR scale,
                                const SituGluGroupQuantTilingData* __restrict tilingData);
    __aicore__ inline void Process();

protected:
    __aicore__ inline void InitGroupIndex();
    __aicore__ inline void CopyIn(int64_t dim0LoopIdx, int64_t dim1LoopIdx, int64_t dim0OnceSize, int64_t dim1OnceSize);
    __aicore__ inline void ComputeAll(int64_t currentBlockNum, int64_t dim1OnceSize);
    __aicore__ inline void ComputeMaxPer4(uint16_t regLoopForMaxPer4, __ubuf__ float* situAddr2,
                                          __ubuf__ uint16_t* maxPer4BufAddr);
    __aicore__ inline void ComputeMaxPer8(uint16_t regLoopForMaxPer8, __ubuf__ uint16_t* maxPer4BufReadAddr,
                                          __ubuf__ uint16_t* e8BufAddr, __ubuf__ uint16_t* maxPer8BufAddr);
    __aicore__ inline void ComputeTmpScale(uint16_t regLoopForMaxPer4, __ubuf__ uint16_t* maxPer4BufRead2Addr,
                                           __ubuf__ uint16_t* maxPer8BufReadAddr, __ubuf__ uint16_t* e8BufRead1Addr,
                                           __ubuf__ uint32_t* e1p8BufAddr, __ubuf__ uint8_t* e1p16BufAddr,
                                           __ubuf__ uint16_t* tmpScaleAddr);
    __aicore__ inline void ComputeScale(uint16_t regLoopForScale, __ubuf__ uint8_t* e8BufRead2Addr,
                                        __ubuf__ uint8_t* e1p8BufReadAddr, __ubuf__ uint8_t* e1p16BufReadAddr,
                                        __ubuf__ uint16_t* scaleAddr);
    __aicore__ inline void ComputeOut(uint16_t regLoopForOut, __ubuf__ bfloat16_t* situAddr,
                                      __ubuf__ uint16_t* tmpScaleReadAddr, __ubuf__ int32_t* yAddr);
    __aicore__ inline void CopyOut(int64_t dim0LoopIdx, int64_t dim1LoopIdx, int64_t dim0OnceSize,
                                   int64_t dim1OnceSize);

private:
    const SituGluGroupQuantTilingData* __restrict tilingData_{nullptr};
    TPipe* pipe_{nullptr};
    int64_t blockIdx_{0};

    TQue<QuePosition::VECIN, DB_BUFFER> inQueueX_;
    TQue<QuePosition::VECIN, DB_BUFFER> weightQueue_; // hasWeight only: one fp32 weight per row of a batch
    TQue<QuePosition::VECOUT, DB_BUFFER> outQueue_;
    TQue<QuePosition::VECOUT, DB_BUFFER> outScaleQueue_;

    TBuf<TPosition::VECCALC> reduceSumBuffer_;
    TBuf<TPosition::VECCALC> bufE8_;
    TBuf<TPosition::VECCALC> buf1E8_;
    TBuf<TPosition::VECCALC> buf1E16_;
    TBuf<TPosition::VECCALC> bufTmpScale_;
    TBuf<TPosition::VECCALC> bufMaxPer4_;
    TBuf<TPosition::VECCALC> bufMaxPer8_;
    TBuf<TPosition::VECCALC> bufSitu_; // SiTU activation result: 64 bfloat16 values per group

    GlobalTensor<ST> xGm_;
    GlobalTensor<int64_t> groupIndexGm_;
    GlobalTensor<float> weightGm_;
    GlobalTensor<uint8_t> yGm_;
    GlobalTensor<float> scaleGm_;

    int64_t sysRegLen_ = 256;
    int64_t gmCopyInRegF32_ = 0;
    int64_t gmCopyInRegStep_ = 0;
    int64_t gmCopyOutRegStep_ = 0;
    int64_t gmCopyOutScaleRegStep_ = 0;
    int64_t gmCopyInRegStep2_ = 0;
    int64_t gmCopyTmpE1_ = 0;
    int64_t gmCopyTmpE8_ = 0;
    int64_t gmCopyTmpE16_ = 0;
    int64_t gmCopyTmpBufE8Step_ = 0;
    int64_t gmCopyTmpBufOtherStep_ = 0;

    int64_t bufE8Buffer_ = 0;
    int64_t buf1E8Buffer_ = 0;
    int64_t buf1E16Buffer_ = 0;
    int64_t maxPer4Buffer_ = 0;
    int64_t maxPer8Buffer_ = 0;
    int64_t tmpScaleBuffer_ = 0;

    int64_t realCoreNum_ = 0;    // number of cores that run
    int64_t dim0Size_ = 0;       // row count after the leading dims are merged (M)
    int64_t dim1Size_ = 0;       // last dim of x after the merge (2N)
    int64_t factorDim0Size_ = 0; // row basic block size
    int64_t factorDim1Size_ = 0; // column basic block count (in units of N, not 2N)
    int64_t blockFactor_ = 0;    // rows per core
    int64_t tailBlock_ = 0;      // remainder of the row split
    int64_t loopTimesBDim0_ = 0; // dim0 loop count of the front cores
    int64_t tailBDim0_ = 0;      // rows handled by the last dim0 loop of the front cores
    int64_t loopTimesTDim0_ = 0; // dim0 loop count of the tail cores
    int64_t tailTDim0_ = 0;      // rows handled by the last dim0 loop of the tail cores
    int64_t loopTimesDim1_ = 0;  // dim1 loop count per row
    int64_t tailDim1_ = 0;       // elements of the last dim1 loop (counted on the activated half)
    int64_t groupIndexNum_ = 0;  // length of group_index
    int64_t halfInput_ = 0;
    int64_t quantBlockNumPerUB_ = 0; // maximum number of quant groups held by one UB load

    int64_t blockOffset_ = 0; // row offset of this core
    int64_t blockFactorNum_ = 0;
    int64_t loopTimesDim0_ = 0;
    int64_t tailDim0_ = 0;
    int64_t outputScaleRowBytes_ = 0;
    int64_t blockSize_ = 64;

    uint32_t oneBlockUb_ = Ops::Base::GetUbBlockSize();
    constexpr static MicroAPI::CastTrait castTrait_ = {RegLayout::ZERO, SatMode::UNKNOWN, MaskMergeMode::ZEROING,
                                                       RoundMode::CAST_RINT};
};

template <typename ST, bool hasGroupIndex, bool hasWeight, bool kActivateLeft, bool kLinearDisabled>
__aicore__ inline void SituGluGroupQuantHiF4Kernel<ST, hasGroupIndex, hasWeight, kActivateLeft, kLinearDisabled>::Init(
    GM_ADDR x, GM_ADDR weight, GM_ADDR groupIndex, GM_ADDR y, GM_ADDR scale,
    const SituGluGroupQuantTilingData* __restrict tilingData)
{
    tilingData_ = tilingData;
    blockIdx_ = GetBlockIdx();
    xGm_.SetGlobalBuffer((__gm__ ST*)x);
    yGm_.SetGlobalBuffer((__gm__ uint8_t*)y);
    scaleGm_.SetGlobalBuffer((__gm__ float*)scale);
    if constexpr (hasGroupIndex) {
        groupIndexGm_.SetGlobalBuffer((__gm__ int64_t*)groupIndex);
    }
    if constexpr (hasWeight) {
        weightGm_.SetGlobalBuffer((__gm__ float*)weight);
    }
    dim0Size_ = tilingData_->inputDimNeg2;
    dim1Size_ = tilingData_->inputDimNeg1;
    halfInput_ = tilingData_->outputYDimNeg1;
    realCoreNum_ = tilingData_->usedCoreNum;
    factorDim0Size_ = tilingData_->maxBasicNumUbDimNeg2;
    factorDim1Size_ = tilingData_->maxBasicNumUbDimNeg1;
    int64_t factorSize = factorDim0Size_ * factorDim1Size_;
    quantBlockNumPerUB_ = factorSize * 8;

    outputScaleRowBytes_ = halfInput_ / DQ_HIFP4_GROUP_ELE_NUM * 4;

    pipe_->InitBuffer(inQueueX_, DB_BUFFER, quantBlockNumPerUB_ * DQ_HIFP4_GROUP_ELE_NUM * 2 * sizeof(ST));
    pipe_->InitBuffer(outQueue_, DB_BUFFER, quantBlockNumPerUB_ * DQ_HIFP4_GROUP_BYTE_NUM);
    int64_t alignTo256Ub = Ops::Base::CeilAlign(static_cast<int64_t>(quantBlockNumPerUB_),
                                                static_cast<int64_t>(DQ_HIFP4_SCALE_ALIGN));
    pipe_->InitBuffer(outScaleQueue_, DB_BUFFER, alignTo256Ub * sizeof(float));

    bufE8Buffer_ = Ops::Base::CeilAlign(static_cast<int64_t>(quantBlockNumPerUB_),
                                        static_cast<int64_t>(DQ_HIFP4_BLOCK_BYTE));
    buf1E8Buffer_ = Ops::Base::CeilAlign(static_cast<int64_t>(quantBlockNumPerUB_),
                                         static_cast<int64_t>(DQ_HIFP4_BLOCK_BYTE));
    buf1E16Buffer_ = Ops::Base::CeilAlign(static_cast<int64_t>(quantBlockNumPerUB_),
                                          static_cast<int64_t>(DQ_HIFP4_BLOCK_BYTE));
    maxPer4Buffer_ = Ops::Base::CeilAlign(static_cast<int64_t>(quantBlockNumPerUB_),
                                          static_cast<int64_t>(DQ_HIFP4_MAXPER4_ALIGN));
    maxPer8Buffer_ = Ops::Base::CeilAlign(static_cast<int64_t>(quantBlockNumPerUB_),
                                          static_cast<int64_t>(DQ_HIFP4_MAXPER8_ALIGN));
    tmpScaleBuffer_ = Ops::Base::CeilAlign(static_cast<int64_t>(quantBlockNumPerUB_),
                                           static_cast<int64_t>(DQ_HIFP4_SCALETMP_ALIGN));

    pipe_->InitBuffer(bufE8_, bufE8Buffer_ * sizeof(int16_t));
    pipe_->InitBuffer(buf1E8_, buf1E8Buffer_ * sizeof(int32_t));
    pipe_->InitBuffer(buf1E16_, buf1E16Buffer_ * sizeof(int16_t));
    pipe_->InitBuffer(bufMaxPer4_, maxPer4Buffer_ * 16 * sizeof(int16_t));
    pipe_->InitBuffer(bufMaxPer8_, maxPer8Buffer_ * 8 * sizeof(int16_t));
    pipe_->InitBuffer(bufTmpScale_, tmpScaleBuffer_ * 32 * sizeof(int16_t));
    // SiTU activation result: quantBlockNumPerUB_ groups of 64 bfloat16 values
    pipe_->InitBuffer(bufSitu_, quantBlockNumPerUB_ * DQ_HIFP4_GROUP_ELE_NUM * sizeof(bfloat16_t));
    if constexpr (hasWeight) {
        // one fp32 weight per row of a row batch, 32B aligned
        pipe_->InitBuffer(weightQueue_, DB_BUFFER, static_cast<uint32_t>((factorDim0Size_ * 4 + 31) / 32 * 32));
    }

    gmCopyInRegF32_ = sysRegLen_ / sizeof(float);
    gmCopyInRegStep_ = sysRegLen_ / sizeof(float) * 2;
    gmCopyOutRegStep_ = sysRegLen_ / sizeof(int32_t) / DQ_HIFP4_CAST_COPYOUT_PACK4_NUM;
    gmCopyOutScaleRegStep_ = sysRegLen_ / sizeof(float);
    gmCopyInRegStep2_ = sysRegLen_ / sizeof(ST);
    gmCopyTmpE1_ = sysRegLen_ * DIGIT_FOUR / blockSize_ / DIGIT_TWO;
    gmCopyTmpE8_ = sysRegLen_ * DIGIT_FOUR / DIGIT_EIGHT;
    gmCopyTmpE16_ = sysRegLen_ * DIGIT_FOUR / DIGIT_FOUR;
    gmCopyTmpBufE8Step_ = sysRegLen_ * DIGIT_TWO;
    gmCopyTmpBufOtherStep_ = sysRegLen_;
}

template <typename ST, bool hasGroupIndex, bool hasWeight, bool kActivateLeft, bool kLinearDisabled>
__aicore__ inline void
SituGluGroupQuantHiF4Kernel<ST, hasGroupIndex, hasWeight, kActivateLeft, kLinearDisabled>::InitGroupIndex()
{
    groupIndexNum_ = tilingData_->groupIndexCount;
    // group_index present: the valid row count is summed on the core, then the rows are split
    // over the cores (same as swiglu_hi_f4_quant, which stages group_index through inQueueX_).
    LocalTensor<int64_t> reduceSumUb = reduceSumBuffer_.Get<int64_t>();
    LocalTensor<int64_t> groupIndexUb = inQueueX_.AllocTensor<int64_t>();
    DataCopyExtParams copyInParam = {1, 0, 0, 0, 0};
    DataCopyPadExtParams<int64_t> copyPadParams = {false, 0, 0, 0};
    copyInParam.blockLen = groupIndexNum_ * sizeof(int64_t);
    DataCopyPad(groupIndexUb, groupIndexGm_[0], copyInParam, copyPadParams);
    inQueueX_.EnQue(groupIndexUb);
    groupIndexUb = inQueueX_.DeQue<int64_t>();
    ReduceAllVf(reduceSumUb, groupIndexUb, groupIndexNum_);
    inQueueX_.FreeTensor(groupIndexUb);
    event_t eventVS = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_S));
    SetFlag<HardEvent::V_S>(eventVS);
    WaitFlag<HardEvent::V_S>(eventVS);
    int64_t allNum = static_cast<int64_t>(reduceSumUb.GetValue(0));
    // Valid rows are clamped to [0, totalRows] like the e4m3fn path of this op (the reference kernel
    // has no clamp): a group_index sum beyond the row count of x must not read or write past x / y / y_scale.
    if (allNum > dim0Size_) {
        allNum = dim0Size_;
    }
    if (allNum < 0) {
        allNum = 0;
    }
    // row split over the cores
    blockFactor_ = allNum / realCoreNum_;
    tailBlock_ = allNum % realCoreNum_;
    int64_t bBlockNum = blockFactor_ + 1;
    int64_t tBlockNum = blockFactor_;
    if (allNum < realCoreNum_) {
        realCoreNum_ = allNum;
        blockFactor_ = 1;
        tailBlock_ = 0;
    }
    if (tailBlock_ == 0) {
        bBlockNum = blockFactor_;
        tBlockNum = blockFactor_;
    }
    loopTimesBDim0_ = (bBlockNum + factorDim0Size_ - 1) / factorDim0Size_;
    tailBDim0_ = bBlockNum - (loopTimesBDim0_ - 1) * factorDim0Size_;
    loopTimesTDim0_ = (tBlockNum + factorDim0Size_ - 1) / factorDim0Size_;
    tailTDim0_ = tBlockNum - (loopTimesTDim0_ - 1) * factorDim0Size_;
}

template <typename ST, bool hasGroupIndex, bool hasWeight, bool kActivateLeft, bool kLinearDisabled>
__aicore__ inline void SituGluGroupQuantHiF4Kernel<ST, hasGroupIndex, hasWeight, kActivateLeft,
                                                   kLinearDisabled>::CopyIn(int64_t dim0LoopIdx, int64_t dim1LoopIdx,
                                                                            int64_t dim0OnceSize, int64_t dim1OnceSize)
{
    LocalTensor<ST> xLocal = inQueueX_.AllocTensor<ST>();
    DataCopyExtParams copyInParam = {0, 0, 0, 0, 0};
    DataCopyPadExtParams<ST> copyPadParams = {false, 0, 0, 0};
    copyInParam.blockCount = dim0OnceSize;
    copyInParam.blockLen = dim1OnceSize * sizeof(ST);
    int64_t offset = (blockOffset_ + dim0LoopIdx * factorDim0Size_) * dim1Size_ +
                     dim1LoopIdx * factorDim1Size_ * QUANT_ONCE_NUM;
    copyInParam.srcStride = (dim1Size_ - dim1OnceSize) * sizeof(ST);
    DataCopyPad(xLocal, xGm_[offset], copyInParam, copyPadParams);
    DataCopyPad(xLocal[factorDim0Size_ * factorDim1Size_ * QUANT_ONCE_NUM], xGm_[offset + halfInput_], copyInParam,
                copyPadParams);
    inQueueX_.EnQue(xLocal);
    if constexpr (hasWeight) {
        // the rows of a batch are GM-contiguous: one fp32 weight per row
        int64_t rowOffset = blockOffset_ + dim0LoopIdx * factorDim0Size_;
        LocalTensor<float> wUb = weightQueue_.AllocTensor<float>();
        DataCopyExtParams wParams = {1U, static_cast<uint32_t>(dim0OnceSize * sizeof(float)), 0U, 0U, 0U};
        DataCopyPadExtParams<float> wPad = {false, 0, 0, 0};
        DataCopyPad(wUb, weightGm_[rowOffset], wParams, wPad);
        weightQueue_.EnQue(wUb);
    }
}

template <typename ST, bool hasGroupIndex, bool hasWeight, bool kActivateLeft, bool kLinearDisabled>
__aicore__ inline void SituGluGroupQuantHiF4Kernel<ST, hasGroupIndex, hasWeight, kActivateLeft,
                                                   kLinearDisabled>::ComputeAll(int64_t currentBlockNum,
                                                                                int64_t dim1OnceSize)
{
    LocalTensor<ST> x = inQueueX_.template DeQue<ST>();
    LocalTensor<uint8_t> y = outQueue_.template AllocTensor<uint8_t>();
    LocalTensor<float> scale = outScaleQueue_.template AllocTensor<float>();

    LocalTensor<uint16_t> e8buf = bufE8_.Get<uint16_t>();
    LocalTensor<uint8_t> e1p8buf = buf1E8_.Get<uint8_t>();
    LocalTensor<uint8_t> e1p16buf = buf1E16_.Get<uint8_t>();
    LocalTensor<uint16_t> tmpscale = bufTmpScale_.Get<uint16_t>();
    LocalTensor<uint16_t> maxper4 = bufMaxPer4_.Get<uint16_t>();
    LocalTensor<uint16_t> maxper8 = bufMaxPer8_.Get<uint16_t>();
    LocalTensor<bfloat16_t> situbuf = bufSitu_.Get<bfloat16_t>();

    // deinterleaved layout [first halves | second halves]; activate_left selects the gate half
    // (TPL dimension, compile-time selected)
    __ubuf__ ST* firstAddr = (__ubuf__ ST*)x.GetPhyAddr();
    __ubuf__ ST* secondAddr = (__ubuf__ ST*)x[quantBlockNumPerUB_ * DQ_HIFP4_GROUP_ELE_NUM].GetPhyAddr();
    __ubuf__ ST* gateAddr = kActivateLeft ? firstAddr : secondAddr;
    __ubuf__ ST* upAddr = kActivateLeft ? secondAddr : firstAddr;

    auto yAddr = (__ubuf__ int32_t*)y.GetPhyAddr();
    auto scaleAddr = (__ubuf__ uint16_t*)scale.GetPhyAddr();

    auto e8BufAddr = (__ubuf__ uint16_t*)e8buf.GetPhyAddr();
    auto e8BufAddr2 = (__ubuf__ uint8_t*)e8buf.GetPhyAddr();
    auto e1p8BufAddr = (__ubuf__ uint32_t*)e1p8buf.GetPhyAddr();
    auto e1p16BufAddr = (__ubuf__ uint8_t*)e1p16buf.GetPhyAddr();
    auto tmpScaleAddr = (__ubuf__ uint16_t*)tmpscale.GetPhyAddr();
    auto maxPer4BufAddr = (__ubuf__ uint16_t*)maxper4.GetPhyAddr();
    auto maxPer8BufAddr = (__ubuf__ uint16_t*)maxper8.GetPhyAddr();

    auto e8BufRead1Addr = e8BufAddr;
    auto e8BufRead2Addr = e8BufAddr2;
    auto e1p8BufReadAddr = (__ubuf__ uint8_t*)e1p8buf.GetPhyAddr();
    auto e1p16BufReadAddr = e1p16BufAddr;
    auto tmpScaleReadAddr = tmpScaleAddr;
    auto maxPer4BufReadAddr = maxPer4BufAddr;
    auto maxPer4BufRead2Addr = maxPer4BufAddr;
    auto maxPer8BufReadAddr = maxPer8BufAddr;

    auto situAddr = (__ubuf__ bfloat16_t*)situbuf.GetPhyAddr();
    auto situAddr2 = (__ubuf__ float*)situbuf.GetPhyAddr();

    int64_t regLoopForMaxPer4 = Ops::Base::CeilDiv(currentBlockNum, HIFP4_OUTPUT_REG_ONELOOP_GROUP_NUM);
    int64_t regLoopForMaxPer8 = Ops::Base::CeilDiv(currentBlockNum, HIFP4_MAXPER8_REG_ONELOOP);
    int64_t regLoopForScale = Ops::Base::CeilDiv(currentBlockNum, HIFP4_OUTPUT_SCALE_REG_ONELOOP_GROUP_NUM);
    int64_t regLoopForOut = Ops::Base::CeilDiv(currentBlockNum, HIFP4_OUTPUT_REG_ONELOOP);

    // --- SiTU activation -> bfloat16 ---
    // The activation VF of the e4m3fn path is reused as is, with its output type set to bfloat16.
    // The element count is a multiple of 64 (EPR is a multiple of 64), so every 64-element tile
    // of the VF is full and the VF never reads past the input halves.
    const uint32_t count = static_cast<uint32_t>(currentBlockNum * DQ_HIFP4_GROUP_ELE_NUM);
    // Plain reciprocal, same as the e4m3fn path: the exit CAST turns a NaN into +0.
    const float invBeta = 1.0f / tilingData_->beta;
    const float invLinearBeta = kLinearDisabled ? 0.0f : 1.0f / tilingData_->linearBeta;
    const float linearBetaArg = kLinearDisabled ? 0.0f : tilingData_->linearBeta;
    if constexpr (hasWeight) {
        // per-row scalars staged in UB by CopyIn; one VF call covers the whole batch
        LocalTensor<float> wUb = weightQueue_.DeQue<float>();
        __ubuf__ const float* wUbAddr = (__ubuf__ const float*)wUb.GetPhyAddr();
        asc_vf_call<SituActivationWeightRowVF<ST, kLinearDisabled, bfloat16_t>>(
            gateAddr, upAddr, situAddr, count, static_cast<uint32_t>(dim1OnceSize), wUbAddr, invBeta, tilingData_->beta,
            invLinearBeta, linearBetaArg);
        weightQueue_.FreeTensor(wUb);
    } else {
        asc_vf_call<SituActivationVF<ST, kLinearDisabled, bfloat16_t>>(gateAddr, upAddr, situAddr, count, invBeta,
                                                                       tilingData_->beta, invLinearBeta, linearBetaArg);
    }

    // --- hifloat4 quantization (ported from swiglu_hi_f4_quant, SCALE_ALG = 0) ---
    ComputeMaxPer4(static_cast<uint16_t>(regLoopForMaxPer4), situAddr2, maxPer4BufAddr);
    ComputeMaxPer8(static_cast<uint16_t>(regLoopForMaxPer8), maxPer4BufReadAddr, e8BufAddr, maxPer8BufAddr);
    ComputeTmpScale(static_cast<uint16_t>(regLoopForMaxPer4), maxPer4BufRead2Addr, maxPer8BufReadAddr, e8BufRead1Addr,
                    e1p8BufAddr, e1p16BufAddr, tmpScaleAddr);
    ComputeScale(static_cast<uint16_t>(regLoopForScale), e8BufRead2Addr, e1p8BufReadAddr, e1p16BufReadAddr, scaleAddr);
    ComputeOut(static_cast<uint16_t>(regLoopForOut), situAddr, tmpScaleReadAddr, yAddr);

    outQueue_.EnQue(y);
    outScaleQueue_.EnQue(scale);
    inQueueX_.FreeTensor(x);
}

template <typename ST, bool hasGroupIndex, bool hasWeight, bool kActivateLeft, bool kLinearDisabled>
__aicore__ inline void SituGluGroupQuantHiF4Kernel<ST, hasGroupIndex, hasWeight, kActivateLeft,
                                                   kLinearDisabled>::ComputeMaxPer4(uint16_t regLoopForMaxPer4,
                                                                                    __ubuf__ float* situAddr2,
                                                                                    __ubuf__ uint16_t* maxPer4BufAddr)
{
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<bfloat16_t> vregIn1;
        MicroAPI::RegTensor<bfloat16_t> vregIn2;
        MicroAPI::RegTensor<bfloat16_t> vregIn3;
        MicroAPI::RegTensor<bfloat16_t> vregIn4;
        MicroAPI::RegTensor<bfloat16_t> vregMax1;
        MicroAPI::RegTensor<bfloat16_t> vregMax2;
        MicroAPI::RegTensor<bfloat16_t> vregOut;
        MicroAPI::RegTensor<bfloat16_t> vregOutbf16;
        AscendC::MicroAPI::RegTensor<uint16_t> expMaskBF16;
        AscendC::MicroAPI::Duplicate(expMaskBF16, 0x7fff);
        MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<uint8_t>();
        static constexpr AscendC::MicroAPI::CastTrait castTraitHalf2Bf16 = {
            AscendC::MicroAPI::RegLayout::UNKNOWN, AscendC::MicroAPI::SatMode::UNKNOWN,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        for (uint16_t loopIdx = 0; loopIdx < regLoopForMaxPer4; loopIdx++) {
            MicroAPI::DataCopy<float, MicroAPI::PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DINTLV_B32>(
                (MicroAPI::RegTensor<float>&)vregIn1, (MicroAPI::RegTensor<float>&)vregIn2, situAddr2,
                gmCopyInRegStep_);
            AscendC::MicroAPI::And((AscendC::MicroAPI::RegTensor<uint16_t>&)vregIn1,
                                   (AscendC::MicroAPI::RegTensor<uint16_t>&)vregIn1, expMaskBF16, maskAll);
            AscendC::MicroAPI::And((AscendC::MicroAPI::RegTensor<uint16_t>&)vregIn2,
                                   (AscendC::MicroAPI::RegTensor<uint16_t>&)vregIn2, expMaskBF16, maskAll);
            MicroAPI::DataCopy<float, MicroAPI::PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DINTLV_B32>(
                (MicroAPI::RegTensor<float>&)vregIn3, (MicroAPI::RegTensor<float>&)vregIn4, situAddr2,
                gmCopyInRegStep_);
            AscendC::MicroAPI::And((AscendC::MicroAPI::RegTensor<uint16_t>&)vregIn3,
                                   (AscendC::MicroAPI::RegTensor<uint16_t>&)vregIn3, expMaskBF16, maskAll);
            AscendC::MicroAPI::And((AscendC::MicroAPI::RegTensor<uint16_t>&)vregIn4,
                                   (AscendC::MicroAPI::RegTensor<uint16_t>&)vregIn4, expMaskBF16, maskAll);
            MicroAPI::Max(vregMax1, vregIn1, vregIn2, maskAll);
            MicroAPI::Max(vregMax2, vregIn3, vregIn4, maskAll);
            MicroAPI::DeInterleave(vregMax1, vregMax2, vregMax1, vregMax2);
            MicroAPI::Max(vregOut, vregMax1, vregMax2, maskAll);
            AscendC::MicroAPI::DataCopy<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                maxPer4BufAddr, (MicroAPI::RegTensor<uint16_t>&)vregOut, gmCopyInRegStep2_, maskAll);
        }
    }
    return;
}

template <typename ST, bool hasGroupIndex, bool hasWeight, bool kActivateLeft, bool kLinearDisabled>
__aicore__ inline void
SituGluGroupQuantHiF4Kernel<ST, hasGroupIndex, hasWeight, kActivateLeft, kLinearDisabled>::ComputeMaxPer8(
    uint16_t regLoopForMaxPer8, __ubuf__ uint16_t* maxPer4BufReadAddr, __ubuf__ uint16_t* e8BufAddr,
    __ubuf__ uint16_t* maxPer8BufAddr)
{
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<bfloat16_t> vreg0Maxper4;
        MicroAPI::RegTensor<bfloat16_t> vreg1Maxper4;
        MicroAPI::RegTensor<bfloat16_t> vreg0Maxper8;
        MicroAPI::RegTensor<bfloat16_t> vreg0Maxper64;
        MicroAPI::RegTensor<bfloat16_t> vreg1Maxper64;
        MicroAPI::RegTensor<uint16_t> vreg0E6m2;
        MicroAPI::RegTensor<uint16_t> vreg1E6m2;
        MicroAPI::RegTensor<uint16_t> vregNumscale;
        MicroAPI::Duplicate(vregNumscale, 0x3e12);
        MicroAPI::UnalignReg ureg1;
        MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<uint8_t>();
        static constexpr AscendC::MicroAPI::CastTrait castTraitE6M2 = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
        for (uint16_t loopIdx = 0; loopIdx < regLoopForMaxPer8; loopIdx++) {
            MicroAPI::DataCopy<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DINTLV_B16>(
                (MicroAPI::RegTensor<uint16_t>&)vreg0Maxper4, (MicroAPI::RegTensor<uint16_t>&)vreg1Maxper4,
                maxPer4BufReadAddr, gmCopyInRegStep2_ * DIGIT_TWO);
            MicroAPI::Max(vreg0Maxper8, vreg0Maxper4, vreg1Maxper4, maskAll);
            MicroAPI::Interleave(vreg0Maxper4, vreg1Maxper4, vreg0Maxper4, vreg1Maxper4);
            MicroAPI::ReduceMaxWithDataBlock<uint16_t>((MicroAPI::RegTensor<uint16_t>&)vreg0Maxper64,
                                                       (MicroAPI::RegTensor<uint16_t>&)vreg0Maxper4, maskAll);
            MicroAPI::ReduceMaxWithDataBlock<uint16_t>((MicroAPI::RegTensor<uint16_t>&)vreg1Maxper64,
                                                       (MicroAPI::RegTensor<uint16_t>&)vreg1Maxper4, maskAll);
            MicroAPI::Mul(vreg0Maxper64, vreg0Maxper64, (MicroAPI::RegTensor<bfloat16_t>&)vregNumscale, maskAll);
            MicroAPI::Mul(vreg1Maxper64, vreg1Maxper64, (MicroAPI::RegTensor<bfloat16_t>&)vregNumscale, maskAll);
            MicroAPI::Cast<fp8_e6m2_t, bfloat16_t, castTraitE6M2>((MicroAPI::RegTensor<fp8_e6m2_t>&)vreg0E6m2,
                                                                  vreg0Maxper64, maskAll);
            MicroAPI::Cast<fp8_e6m2_t, bfloat16_t, castTraitE6M2>((MicroAPI::RegTensor<fp8_e6m2_t>&)vreg1E6m2,
                                                                  vreg1Maxper64, maskAll);
            AscendC::MicroAPI::DataCopy<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                maxPer8BufAddr, (MicroAPI::RegTensor<uint16_t>&)vreg0Maxper8, gmCopyInRegStep2_, maskAll);
            AscendC::MicroAPI::DataCopyUnAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                e8BufAddr, vreg0E6m2, ureg1, 8);
            AscendC::MicroAPI::DataCopyUnAlign<uint16_t, AscendC::MicroAPI::PostLiteral::POST_MODE_UPDATE>(
                e8BufAddr, vreg1E6m2, ureg1, 8);
        }
        AscendC::MicroAPI::DataCopyUnAlignPost(e8BufAddr, ureg1, 0);
    }
    return;
}

template <typename ST, bool hasGroupIndex, bool hasWeight, bool kActivateLeft, bool kLinearDisabled>
__aicore__ inline void
SituGluGroupQuantHiF4Kernel<ST, hasGroupIndex, hasWeight, kActivateLeft, kLinearDisabled>::ComputeTmpScale(
    uint16_t regLoopForMaxPer4, __ubuf__ uint16_t* maxPer4BufRead2Addr, __ubuf__ uint16_t* maxPer8BufReadAddr,
    __ubuf__ uint16_t* e8BufRead1Addr, __ubuf__ uint32_t* e1p8BufAddr, __ubuf__ uint8_t* e1p16BufAddr,
    __ubuf__ uint16_t* tmpScaleAddr)
{
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<bfloat16_t> vreg0Maxper4;
        MicroAPI::RegTensor<bfloat16_t> vreg0Maxper8;
        MicroAPI::RegTensor<bfloat16_t> vreg0Maxper64;
        MicroAPI::RegTensor<bfloat16_t> vb16_Ea_rec_bf16;
        MicroAPI::RegTensor<bfloat16_t> vreg0E6m2;
        MicroAPI::RegTensor<bfloat16_t> vregTmpScale;
        float number1 = 1.0;
        MicroAPI::RegTensor<bfloat16_t> vregNum1;
        MicroAPI::Duplicate(vregNum1, number1);
        float numberhalf = 0.5;
        MicroAPI::RegTensor<bfloat16_t> vregNumhalf;
        MicroAPI::Duplicate(vregNumhalf, static_cast<bfloat16_t>(numberhalf));
        MicroAPI::MaskReg vb1E8Comp;
        MicroAPI::MaskReg vb1E8CompTmp;
        MicroAPI::MaskReg vb1E16Comp;
        MicroAPI::MaskReg vb1E16CompTmp;
        MicroAPI::UnalignReg ureg1;
        MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<uint8_t>();
        static constexpr AscendC::MicroAPI::CastTrait castTraitReciprocalCast = {
            AscendC::MicroAPI::RegLayout::ZERO, AscendC::MicroAPI::SatMode::SAT,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
        for (uint16_t loopIdx = 0; loopIdx < regLoopForMaxPer4; loopIdx++) {
            MicroAPI::DataCopy<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_E2B_B16>(
                (MicroAPI::RegTensor<uint16_t>&)vreg0Maxper64, e8BufRead1Addr, 8);
            MicroAPI::DataCopy<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_US_B16>(
                (MicroAPI::RegTensor<uint16_t>&)vreg0Maxper8, maxPer8BufReadAddr, 64);
            MicroAPI::DataCopy<uint16_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_NORM>(
                (MicroAPI::RegTensor<uint16_t>&)vreg0Maxper4, maxPer4BufRead2Addr, 128);
            MicroAPI::ReciprocalCast<bfloat16_t, fp8_e6m2_t, castTraitReciprocalCast>(
                (MicroAPI::RegTensor<bfloat16_t>&)vb16_Ea_rec_bf16, (MicroAPI::RegTensor<fp8_e6m2_t>&)vreg0Maxper64,
                maskAll);
            MicroAPI::Mul(vreg0Maxper8, vreg0Maxper8, vb16_Ea_rec_bf16, maskAll);
            // mse_first: threshold 4, [3.5, 4) truncates to 3.5
            MicroAPI::CompareScalar<bfloat16_t, CMPMODE::GE>(vb1E8Comp, vreg0Maxper8, 4, maskAll);
            MicroAPI::Select(vreg0Maxper8, vregNumhalf, vregNum1, vb1E8Comp);
            MicroAPI::Mul(vreg0Maxper4, vreg0Maxper4, vb16_Ea_rec_bf16, maskAll);
            MicroAPI::Mul(vreg0Maxper4, vreg0Maxper4, vreg0Maxper8, maskAll);
            // mse_first: threshold 2, [1.75, 2) truncates to 1.75
            MicroAPI::CompareScalar<bfloat16_t, CMPMODE::GE>(vb1E16Comp, vreg0Maxper4, 2, maskAll);
            MicroAPI::Select(vreg0Maxper4, vregNumhalf, vregNum1, vb1E16Comp);
            MicroAPI::Mul(vreg0Maxper4, vreg0Maxper4, vreg0Maxper8, maskAll);
            MicroAPI::Mul(vregTmpScale, vreg0Maxper4, vb16_Ea_rec_bf16, maskAll);
            MicroAPI::DataCopy<uint16_t, MicroAPI::StoreDist::DIST_INTLV_B16>(
                tmpScaleAddr + loopIdx * gmCopyTmpBufOtherStep_, (MicroAPI::RegTensor<uint16_t>&)vregTmpScale,
                (MicroAPI::RegTensor<uint16_t>&)vregTmpScale, maskAll);
            MicroAPI::DataCopyUnAlign<uint32_t>(e1p8BufAddr, vb1E8Comp, ureg1);
            MicroAPI::DataCopy<uint8_t, PostLiteral::POST_MODE_UPDATE, MaskDist::DIST_PACK>(e1p16BufAddr, vb1E16Comp,
                                                                                            16);
        }
        MicroAPI::DataCopyUnAlignPost<uint32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE>(e1p8BufAddr, ureg1, 0);
    }
    return;
}

template <typename ST, bool hasGroupIndex, bool hasWeight, bool kActivateLeft, bool kLinearDisabled>
__aicore__ inline void
SituGluGroupQuantHiF4Kernel<ST, hasGroupIndex, hasWeight, kActivateLeft, kLinearDisabled>::ComputeScale(
    uint16_t regLoopForScale, __ubuf__ uint8_t* e8BufRead2Addr, __ubuf__ uint8_t* e1p8BufReadAddr,
    __ubuf__ uint8_t* e1p16BufReadAddr, __ubuf__ uint16_t* scaleAddr)
{
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<uint8_t> vregE8;
        MicroAPI::RegTensor<uint8_t> vreg1E8;
        MicroAPI::RegTensor<uint8_t> vreg1E16First;
        MicroAPI::RegTensor<uint8_t> vreg1E16Second;
        MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<uint8_t>();
        for (uint16_t loopIdx = 0; loopIdx < regLoopForScale; loopIdx++) {
            MicroAPI::DataCopy<uint8_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_DS_B8>(vregE8, e8BufRead2Addr,
                                                                                             gmCopyTmpBufE8Step_);
            MicroAPI::DataCopy<uint8_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_NORM>(vreg1E8, e1p8BufReadAddr,
                                                                                            gmCopyTmpBufOtherStep_);
            MicroAPI::DataCopy<uint8_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_NORM>(
                vreg1E16First, e1p16BufReadAddr, gmCopyTmpBufOtherStep_);
            MicroAPI::DataCopy<uint8_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_NORM>(
                vreg1E16Second, e1p16BufReadAddr, gmCopyTmpBufOtherStep_);
            MicroAPI::Interleave<uint8_t>(vregE8, vreg1E8, vregE8, vreg1E8);
            MicroAPI::DataCopy<uint16_t, MicroAPI::StoreDist::DIST_INTLV_B16>(
                scaleAddr + loopIdx * gmCopyTmpBufE8Step_, (MicroAPI::RegTensor<uint16_t>&)vregE8,
                (MicroAPI::RegTensor<uint16_t>&)vreg1E16First, maskAll);
            MicroAPI::DataCopy<uint16_t, MicroAPI::StoreDist::DIST_INTLV_B16>(
                scaleAddr + loopIdx * gmCopyTmpBufE8Step_ + gmCopyTmpBufOtherStep_,
                (MicroAPI::RegTensor<uint16_t>&)vreg1E8, (MicroAPI::RegTensor<uint16_t>&)vreg1E16Second, maskAll);
        }
    }
    return;
}

template <typename ST, bool hasGroupIndex, bool hasWeight, bool kActivateLeft, bool kLinearDisabled>
__aicore__ inline void
SituGluGroupQuantHiF4Kernel<ST, hasGroupIndex, hasWeight, kActivateLeft, kLinearDisabled>::ComputeOut(
    uint16_t regLoopForOut, __ubuf__ bfloat16_t* situAddr, __ubuf__ uint16_t* tmpScaleReadAddr, __ubuf__ int32_t* yAddr)
{
    __VEC_SCOPE__
    {
        MicroAPI::RegTensor<bfloat16_t> vregOut;
        MicroAPI::RegTensor<uint16_t> vregScaleTmp;
        MicroAPI::RegTensor<fp4x2_e1m2_t> vbOut;
        MicroAPI::RegTensor<bfloat16_t> vregOutbf16;
        MicroAPI::MaskReg maskAll = MicroAPI::CreateMask<uint8_t>();
        static constexpr AscendC::MicroAPI::CastTrait castTraitHalf2Bf16 = {
            AscendC::MicroAPI::RegLayout::UNKNOWN, AscendC::MicroAPI::SatMode::UNKNOWN,
            AscendC::MicroAPI::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
        for (uint16_t loopIdx = 0; loopIdx < regLoopForOut; loopIdx++) {
            MicroAPI::DataCopy<bfloat16_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_NORM>(vregOutbf16, situAddr,
                                                                                               gmCopyInRegStep2_);

            MicroAPI::DataCopy<uint16_t, PostLiteral::POST_MODE_UPDATE, LoadDist::DIST_US_B16>(
                vregScaleTmp, tmpScaleReadAddr, gmCopyOutScaleRegStep_);
            MicroAPI::Mul((MicroAPI::RegTensor<bfloat16_t>&)vregOutbf16, (MicroAPI::RegTensor<bfloat16_t>&)vregOutbf16,
                          (MicroAPI::RegTensor<bfloat16_t>&)vregScaleTmp, maskAll);
            MicroAPI::Cast<fp4x2_e1m2_t, bfloat16_t, castTrait_>(vbOut, vregOutbf16, maskAll);
            MicroAPI::DataCopy<int32_t, MicroAPI::PostLiteral::POST_MODE_UPDATE, StoreDist::DIST_PACK4_B32>(
                yAddr, (MicroAPI::RegTensor<int32_t>&)vbOut, gmCopyOutRegStep_, maskAll);
        }
    }
    return;
}

template <typename ST, bool hasGroupIndex, bool hasWeight, bool kActivateLeft, bool kLinearDisabled>
__aicore__ inline void SituGluGroupQuantHiF4Kernel<ST, hasGroupIndex, hasWeight, kActivateLeft,
                                                   kLinearDisabled>::CopyOut(int64_t dim0LoopIdx, int64_t dim1LoopIdx,
                                                                             int64_t dim0OnceSize, int64_t dim1OnceSize)
{
    LocalTensor<float> scaleLocal = outScaleQueue_.DeQue<float>();
    LocalTensor<uint8_t> yLocal = outQueue_.DeQue<uint8_t>();
    DataCopyExtParams copyOutParamData = {0, 0, 0, 0, 0};
    copyOutParamData.blockCount = dim0OnceSize;
    copyOutParamData.blockLen = dim1OnceSize / DIGIT_TWO;
    copyOutParamData.srcStride = 0; // UB needs block alignment, the stride unit is a block
    copyOutParamData.dstStride = dim1Size_ / DIGIT_FOUR - copyOutParamData.blockLen;
    int64_t offset = (blockOffset_ + dim0LoopIdx * factorDim0Size_) * dim1Size_ / DIGIT_FOUR +
                     dim1LoopIdx * factorDim1Size_ * QUANT_ONCE_NUM / DIGIT_TWO;

    DataCopyPad(yGm_[offset], yLocal, copyOutParamData);

    DataCopyExtParams copyOutParamScale = {0, 0, 0, 0, 0};
    uint32_t realScaleNum = dim1OnceSize / DQ_HIFP4_GROUP_ELE_NUM; // scales of the dim1OnceSize y elements
    copyOutParamScale.blockCount = dim0OnceSize;
    copyOutParamScale.blockLen = realScaleNum * 4;
    copyOutParamScale.srcStride = 0;
    copyOutParamScale.dstStride = outputScaleRowBytes_ - copyOutParamScale.blockLen;
    int64_t offsetScale = (blockOffset_ + dim0LoopIdx * factorDim0Size_) * outputScaleRowBytes_ / 4 +
                          dim1LoopIdx * factorDim1Size_ * SCALE_ONCE_NUM;
    DataCopyPad<float, PaddingMode::Compact>(scaleGm_[offsetScale], scaleLocal, copyOutParamScale);
    outQueue_.FreeTensor(yLocal);
    outScaleQueue_.FreeTensor(scaleLocal);
}

template <typename ST, bool hasGroupIndex, bool hasWeight, bool kActivateLeft, bool kLinearDisabled>
__aicore__ inline void
SituGluGroupQuantHiF4Kernel<ST, hasGroupIndex, hasWeight, kActivateLeft, kLinearDisabled>::Process()
{
    if constexpr (hasGroupIndex) {
        pipe_->InitBuffer(reduceSumBuffer_, oneBlockUb_);
        InitGroupIndex();
    } else {
        blockFactor_ = tilingData_->tailCoreBasicNumDimNeg2;
        tailBlock_ = tilingData_->frontCoreNum;
        loopTimesBDim0_ = tilingData_->frontCoreLoopTimes;
        tailBDim0_ = tilingData_->frontCoreLastLoopBasicNum;
        loopTimesTDim0_ = tilingData_->tailCoreLoopTimes;
        tailTDim0_ = tilingData_->tailCoreLastLoopBasicNum;
    }
    loopTimesDim1_ = tilingData_->ubLoopPerRow;
    tailDim1_ = tilingData_->ubTailPerRow; // counted on the activated half
    if (blockIdx_ < tailBlock_) {
        blockFactorNum_ = blockFactor_ + 1;
        blockOffset_ = blockIdx_ * blockFactorNum_;
        loopTimesDim0_ = loopTimesBDim0_;
        tailDim0_ = tailBDim0_;
    } else {
        blockFactorNum_ = blockFactor_;
        blockOffset_ = tailBlock_ * (blockFactor_ + 1) + (blockIdx_ - tailBlock_) * blockFactorNum_;
        loopTimesDim0_ = loopTimesTDim0_;
        tailDim0_ = tailTDim0_;
    }
    if (blockIdx_ >= realCoreNum_) {
        return;
    }
    int64_t dim1Size = factorDim1Size_ * QUANT_ONCE_NUM;
    for (int64_t dim0LoopIdx = 0; dim0LoopIdx < loopTimesDim0_; dim0LoopIdx++) {
        int64_t dim0Size = dim0LoopIdx == loopTimesDim0_ - 1 ? tailDim0_ : factorDim0Size_;
        for (int64_t dim1LoopIdx = 0; dim1LoopIdx < loopTimesDim1_; dim1LoopIdx++) {
            int64_t dim1SizeNow = dim1LoopIdx == loopTimesDim1_ - 1 ? tailDim1_ : dim1Size;
            int64_t currentBlockNum = dim0Size * dim1SizeNow / 64;
            CopyIn(dim0LoopIdx, dim1LoopIdx, dim0Size, dim1SizeNow);
            ComputeAll(currentBlockNum, dim1SizeNow);
            CopyOut(dim0LoopIdx, dim1LoopIdx, dim0Size, dim1SizeNow);
        }
    }
}

} // namespace SituGluGroupQuant
#endif // SITU_GLU_GROUP_QUANT_HIF4_H
