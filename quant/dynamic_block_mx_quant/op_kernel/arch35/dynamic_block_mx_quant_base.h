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
 * \file dynamic_block_mx_quant_base.h
 * \brief
 */

#ifndef DYNAMIC_BLOCK_MX_QUANT_BASE_H
#define DYNAMIC_BLOCK_MX_QUANT_BASE_H
#include "kernel_operator.h"
#include "../inc/platform.h"
#include "dynamic_block_mx_quant_tilingdata.h"

namespace DynamicBlockMxQuant {
#define FLOAT_OVERFLOW_MODE_CTRL 60
using namespace AscendC;

constexpr int64_t DB_BUFFER = 2;
constexpr int64_t DIGIT_TWO = 2;
constexpr int64_t OUT_ELE_NUM_ONE_BLK = 64;
constexpr uint16_t NAN_FOR_FP8_E8M0 = 0x00ff;      // 0000 0000 1111 1111
constexpr uint16_t BF16_EXP_BIAS = 0x7f00;         // 0111 1111 0000 0000
constexpr uint16_t NAN_CUSTOMIZATION = 0x7f81;     // 0111 1111 1000 0001
constexpr uint16_t SPECIAL_EXP_THRESHOLD = 0x0040; // 0000 0000 0100 0000
constexpr int16_t SHR_NUM_FOR_BF16 = 7;
constexpr uint16_t FP8_E4M3_MAX_EXP = 0x0400; // elem_emax右移7位(BF16E8M7) 0 00001000 0000000
constexpr uint16_t FP8_E5M2_MAX_EXP = 0x0780; // 0 00001111 0000000
constexpr uint16_t FP4_E2M1_BF16_MAX_EXP = 0x0100;
constexpr uint16_t EXP_MASK_BF16 = 0x7f80; // 0111 1111 1000 0000
constexpr uint16_t EXP_MASK_FP16 = 0x7c00; // 0111 1100 0000 0000
constexpr uint16_t ABS_FOR_UINT16 = 0x7fff;

constexpr uint16_t ONE_BIT_FOR_MANTISSA = 0x00c1; // 0000 0000 0011 1111
constexpr uint16_t TWO_BIT_FOR_MANTISSA = 0x00e1; // 0000 0000 0001 1111

// ---- FP32 / scale_alg=1 增量常量 ----
constexpr uint32_t DBMQ_FP32_ABS_MASK = 0x7fffffffu; // 绝对值掩码
constexpr uint32_t DBMQ_FP32_MAN_MASK = 0x007fffffu; // 尾数掩码
constexpr uint32_t DBMQ_FP32_MAN_HALF = 0x00400000u; // 非正规数尾数 0.5
constexpr uint16_t DBMQ_RECIP_BIAS = 254;            // 倒数指数域: field = 254 - d
constexpr float DBMQ_E4M3_INV_MAX = 1.0f / 448.0f;   // alg=1: 1/Amax(E4M3FN)
constexpr float DBMQ_E5M2_INV_MAX = 1.0f / 57344.0f; // alg=1: 1/Amax(E5M2)
constexpr float DBMQ_E2M1_INV_MAX = 1.0f / 6.0f;     // alg=2: dst_type_max 默认 6
constexpr float DBMQ_E2M1_INV_SEVEN = 1.0f / 7.0f;   // alg=2: dst_type_max = 7

constexpr float FLOAT_ZERO = 0.0;
constexpr float FLOAT_SIX = 6.0;
constexpr float FLOAT_SEVEN = 7.0;
constexpr int16_t SHR_NUM_FOR_FP32 = 23;
constexpr int32_t ScaleGatherIndex = 8;

// fp32 路径用到的固定 CastTrait
// bf16 -> fp32：无饱和、无舍入（位宽扩展精确）
constexpr Reg::CastTrait DBMQ_CAST_BF16_TO_FP32 = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                   Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
// fp32 -> bf16：作为 fp4 输出的中间量，固定 rint
constexpr Reg::CastTrait DBMQ_CAST_FP32_TO_BF16_ZERO = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                                        Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
constexpr Reg::CastTrait DBMQ_CAST_FP32_TO_BF16_ONE = {Reg::RegLayout::ONE, Reg::SatMode::NO_SAT,
                                                       Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

template <typename T, typename U, AscendC::RoundMode roundMode, uint64_t scaleAlg>
class DynamicBlockMxQuantBase {
public:
    __aicore__ inline DynamicBlockMxQuantBase(const DynamicBlockMxQuantTilingData* tilingData, TPipe* pipe)
        : tilingData_(tilingData), pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, GM_ADDR mxScale1, GM_ADDR mxScale2);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InitParams();
    __aicore__ inline void CopyIn(int32_t blockRow, int32_t blockCol, int32_t blockRowNum, int32_t blockColNum,
                                  int64_t baseXGmOffset, int64_t nowRowBlock);
    __aicore__ inline void CopyOut(int32_t blockRow, int32_t blockCol, int32_t blockRowNum, int32_t blockColNum,
                                   int64_t baseXGmOffset, int64_t baseScale1Offset, int64_t baseScale2Offset,
                                   int64_t nowRowBlock);
    __aicore__ inline void Compute(int32_t blockRow, int32_t blockCol, int32_t blockRowNum, int32_t blockColNum,
                                   int64_t nowRowBlock);
    __aicore__ inline void ComputeOcp(uint16_t rowNum, int64_t colNum, __ubuf__ T* xAddr,
                                      __ubuf__ uint8_t* scaleOutAddr, __ubuf__ uint8_t* scale2OutAddr,
                                      __ubuf__ uint16_t* mxScaleReciprocalAddr, __ubuf__ uint8_t* yOutAddr,
                                      __ubuf__ uint8_t* gatherIndexAddr);
    __aicore__ inline void ComputeDdr(uint16_t rowNum, int64_t colNum, __ubuf__ T* xAddr,
                                      __ubuf__ uint8_t* scaleOutAddr, __ubuf__ uint8_t* scale2OutAddr,
                                      __ubuf__ uint16_t* mxScaleReciprocalAddr, __ubuf__ uint8_t* yOutAddr,
                                      __ubuf__ uint8_t* gatherIndexAddr);
    __aicore__ inline void ComputeScaleFp32(uint16_t rowNum, int64_t colNum, __ubuf__ T* xAddr,
                                            __ubuf__ uint8_t* scaleOutAddr, __ubuf__ uint8_t* scale2OutAddr,
                                            __ubuf__ uint16_t* mxScaleReciprocalAddr,
                                            __ubuf__ uint8_t* gatherIndexAddr);
    __aicore__ inline void ComputeYVf(uint16_t dataLen, uint16_t blockCount, __ubuf__ T* xAddr,
                                      __ubuf__ uint16_t* mxScaleReciprocalAddr, __ubuf__ uint8_t* yAddr);
    __aicore__ inline void ComputeY1ToFP4(uint16_t dataLen, uint16_t blockCount, __ubuf__ T* xAddr,
                                          __ubuf__ uint16_t* mxScale1ReciprocalAddr, __ubuf__ uint8_t* y1Addr);
    __aicore__ inline void ComputeY1ToFP8(uint16_t dataLen, uint16_t blockCount, __ubuf__ T* xAddr,
                                          __ubuf__ uint16_t* mxScale1ReciprocalAddr, __ubuf__ uint8_t* y1Addr);
    __aicore__ inline void ComputeBF16Odd4(Reg::RegTensor<bfloat16_t>& d0, Reg::RegTensor<bfloat16_t>& d1,
                                           Reg::RegTensor<bfloat16_t>& d2, Reg::RegTensor<bfloat16_t>& d3,
                                           Reg::RegTensor<float>& s0, Reg::RegTensor<float>& s1,
                                           Reg::RegTensor<float>& s2, Reg::RegTensor<float>& s3);
    __aicore__ inline void ComputeBF16Odd4Zero(Reg::RegTensor<bfloat16_t>& d0, Reg::RegTensor<bfloat16_t>& d1,
                                               Reg::RegTensor<bfloat16_t>& d2, Reg::RegTensor<bfloat16_t>& d3,
                                               Reg::RegTensor<float>& s0, Reg::RegTensor<float>& s1,
                                               Reg::RegTensor<float>& s2, Reg::RegTensor<float>& s3);
    template <bool isOne>
    __aicore__ inline void ComputeBF16Odd(Reg::RegTensor<bfloat16_t>& dst, Reg::RegTensor<float>& src,
                                          Reg::RegTensor<uint32_t>& hiMask, Reg::RegTensor<uint32_t>& loMask,
                                          Reg::RegTensor<uint32_t>& lsbMask, Reg::RegTensor<uint32_t>& zero,
                                          Reg::MaskReg& all32);

protected:
    static constexpr Reg::CastTrait castTraitHalf2BF16 = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
                                                          Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_TRUNC};
    static constexpr Reg::CastTrait castTraitHalf2BF16Ddr = {
        Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait castTraitXdtypetoFp32Zero = {
        Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait castTraitXdtypetoFp32One = {
        Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};

    static constexpr Reg::CastTrait castTraitFp32toYdtype = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                             Reg::MaskMergeMode::ZEROING, roundMode};

    static constexpr Reg::CastTrait castTraitBF16toFp4 = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                          Reg::MaskMergeMode::ZEROING, roundMode};

private:
    // tiling data
    const DynamicBlockMxQuantTilingData* tilingData_;
    TPipe* pipe_ = nullptr;
    TQue<QuePosition::VECIN, DB_BUFFER> inQueue_;
    GlobalTensor<T> xGm_;
    TQue<QuePosition::VECOUT, DB_BUFFER> outQueue_;
    GlobalTensor<uint8_t> yGm_;
    TBuf<TPosition::VECCALC> mxScaleReciprocalBuf_;
    TBuf<TPosition::VECCALC> tempIndexBuf_;

    TQue<QuePosition::VECOUT, DB_BUFFER> scale1Queue_;
    TBuf<TPosition::VECCALC> scale2RawBuf_;
    TQue<QuePosition::VECOUT, DB_BUFFER> scale2InterleaveQueue_;
    GlobalTensor<uint8_t> mxScale1Gm_;
    GlobalTensor<uint8_t> mxScale2Gm_;

    int64_t blockIdx_ = 0;
    int64_t ubBlockSize_ = platform::GetUbBlockSize();
    // dType
    float invDtypeMaxFloat_ = DBMQ_E2M1_INV_MAX;   // 1/Amax(DType)，alg=1 生效
    float invDstTypeMaxFloat_ = DBMQ_E2M1_INV_MAX; // 1/dst_type_max，alg=2 生效
    float maxLowBound_ = 0.0f;                     // alg=1: 块内最大绝对值的下界钳位
    uint16_t dtypeYMaxExp_ = 0;

    uint16_t bitForMantissa_ = 0;
    bool useDdrFastPath_ = false; // dstTypeMax 为 0/6/7 时走 bf16 位域快路，其余走 fp32 通用路径

    int64_t blockSizeRow_ = 0;
    int64_t blockSizeCol_ = 0;
    int64_t rowNum_ = 0;
    int64_t colNum_ = 0;
    int64_t singleBatchRowBlockLoopNum_ = 0;
    int64_t colScaleNum_ = 0;
    int64_t rowUbBlockLoopNum_ = 0;
    int64_t colUbBlockLoopNum_ = 0;
    int64_t rowUbFactor_ = 0;
    int64_t colUbFactor_ = 0;
    int64_t usedCoreNum_ = 0;
    int64_t colTileNum_ = 0;
    int64_t normalCoreRowTileNum_ = 0;
    int64_t normalCoreColTileNum_ = 0;
    int64_t tailCoreRowTileNum_ = 0;
    int64_t tailCoreColTileNum_ = 0;
    int64_t rowNormalCoreNum_ = 0;
    int64_t colNormalCoreNum_ = 0;
    float dstTypeMax_ = 0.0;

    int64_t blockW_ = 256;
    int64_t blockH_ = 64;

    int32_t rowCoreIdx_ = 0;
    int32_t colCoreIdx_ = 0;

    bool isRowTailCore_ = false;
    bool isColTailCore_ = false;

    int32_t rowCoreTileNum_ = 0;
    int32_t colCoreTileNum_ = 0;
    int32_t rowUbLoop_ = 0;
    int32_t colUbLoop_ = 0;
    int32_t coreColNum_ = 0;

    // 所在block
    int64_t preRowBlockNum_ = 0;
    // 所在batch
    int64_t preBatch_ = 0;
    int64_t preSingleBatchBlock_ = 0;
    // 行尾块行数
    int64_t tailBlockSizeRow_ = 0;
    int64_t vlForHalfNumber_ = platform::GetVRegSize() / sizeof(uint16_t);
    int64_t vlForFp32Number_ = platform::GetVRegSize() / sizeof(float);
    int64_t vlForFp8 = platform::GetVRegSize() / sizeof(uint8_t);
    // 倒数 scale 固定以 uint16(bf16 指数域) 存放，一个块占一个 32 element slot，
    // 与 T 的字节数无关（fp32 输入时沿用同样的 slot 布局）。
    int64_t oneBlockCountB16_ = ubBlockSize_ / sizeof(uint16_t);
    int64_t oneBlockCountB8_ = ubBlockSize_ / sizeof(uint8_t);
};

template <typename T, typename U, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void DynamicBlockMxQuantBase<T, U, roundMode, scaleAlg>::Init(GM_ADDR x, GM_ADDR y, GM_ADDR mxScale1,
                                                                                GM_ADDR mxScale2)
{
#if (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
#endif
    InitParams();

    if (blockIdx_ >= usedCoreNum_) {
        return;
    }

    pipe_->InitBuffer(inQueue_, DB_BUFFER, rowUbFactor_ * colUbFactor_ * sizeof(T));
    pipe_->InitBuffer(outQueue_, DB_BUFFER, rowUbFactor_ * colUbFactor_);
    pipe_->InitBuffer(scale1Queue_, DB_BUFFER, rowUbFactor_ * colUbBlockLoopNum_ * ubBlockSize_);
    const int64_t scale2BufferSize = rowUbBlockLoopNum_ * DIGIT_TWO * colUbBlockLoopNum_ * blockW_;
    pipe_->InitBuffer(scale2RawBuf_, scale2BufferSize);
    pipe_->InitBuffer(scale2InterleaveQueue_, DB_BUFFER, scale2BufferSize);
    pipe_->InitBuffer(mxScaleReciprocalBuf_,
                      rowUbBlockLoopNum_ * DIGIT_TWO * colUbBlockLoopNum_ * ubBlockSize_ * sizeof(uint16_t));
    pipe_->InitBuffer(tempIndexBuf_, vlForFp8);

    // 计算核在行列的位置，是否是尾核
    rowCoreIdx_ = blockIdx_ / colTileNum_;
    colCoreIdx_ = blockIdx_ % colTileNum_;
    isRowTailCore_ = (rowCoreIdx_ >= rowNormalCoreNum_);
    isColTailCore_ = (colCoreIdx_ >= colNormalCoreNum_);

    int64_t xRowGmOffset = 0;
    int64_t xColGmOffset = 0;
    int64_t xGmOffset = 0;
    int64_t scale1GmRowOffset = 0;
    int64_t scale1GmColOffset = 0;
    int64_t scale1GmOffset = 0;
    int64_t scale2GmRowOffset = 0;
    int64_t scale2GmColOffset = 0;
    int64_t scale2GmOffset = 0;

    tailBlockSizeRow_ = rowNum_ % blockH_;
    if (tailBlockSizeRow_ == 0) {
        tailBlockSizeRow_ = blockH_;
    }

    if (isRowTailCore_) {
        rowCoreTileNum_ = tailCoreRowTileNum_;
        rowUbBlockLoopNum_ = rowUbBlockLoopNum_ > rowCoreTileNum_ ? rowCoreTileNum_ : rowUbBlockLoopNum_;
        rowUbLoop_ = Ceil(tailCoreRowTileNum_, rowUbBlockLoopNum_);
        // 算前面有多少block行，来计算patch
        preRowBlockNum_ = rowNormalCoreNum_ * normalCoreRowTileNum_ +
                          (rowCoreIdx_ - rowNormalCoreNum_) * tailCoreRowTileNum_;
    } else {
        rowCoreTileNum_ = normalCoreRowTileNum_;
        rowUbLoop_ = Ceil(rowCoreTileNum_, rowUbBlockLoopNum_);
        preRowBlockNum_ = rowCoreIdx_ * normalCoreRowTileNum_;
    }

    // 计算当前核前面有多少个batch，当前核的自己batch数，多出来的block数
    preBatch_ = preRowBlockNum_ / singleBatchRowBlockLoopNum_;
    preSingleBatchBlock_ = preRowBlockNum_ % singleBatchRowBlockLoopNum_;
    xRowGmOffset = preBatch_ * rowNum_ * colNum_ + preSingleBatchBlock_ * blockH_ * colNum_;

    scale1GmRowOffset = preBatch_ * rowNum_ * colScaleNum_ + preSingleBatchBlock_ * blockH_ * colScaleNum_;
    scale2GmRowOffset = preRowBlockNum_ * DIGIT_TWO * colNum_;

    if (isColTailCore_) {
        colCoreTileNum_ = tailCoreColTileNum_;
        colUbBlockLoopNum_ = colUbBlockLoopNum_ > colCoreTileNum_ ? colCoreTileNum_ : colUbBlockLoopNum_;
        colUbLoop_ = Ceil(colCoreTileNum_, colUbBlockLoopNum_);
        xColGmOffset = colNormalCoreNum_ * normalCoreColTileNum_ * blockW_ +
                       (colCoreIdx_ - colNormalCoreNum_) * tailCoreColTileNum_ * blockW_;
        scale1GmColOffset = (colNormalCoreNum_ * normalCoreColTileNum_ +
                             (colCoreIdx_ - colNormalCoreNum_) * tailCoreColTileNum_) *
                            blockW_ / blockSizeCol_;
        scale2GmColOffset = colNormalCoreNum_ * normalCoreColTileNum_ * blockW_ * DIGIT_TWO +
                            (colCoreIdx_ - colNormalCoreNum_) * tailCoreColTileNum_ * blockW_ * DIGIT_TWO;

        coreColNum_ = colCoreIdx_ + 1 == colTileNum_ ?
                          colNum_ - (colNormalCoreNum_ * normalCoreColTileNum_ +
                                     (colCoreIdx_ - colNormalCoreNum_) * tailCoreColTileNum_) *
                                        blockW_ :
                          tailCoreColTileNum_ * blockW_;
    } else {
        colCoreTileNum_ = normalCoreColTileNum_;
        colUbLoop_ = Ceil(colCoreTileNum_, colUbBlockLoopNum_);
        xColGmOffset = colCoreIdx_ * normalCoreColTileNum_ * blockW_;

        scale1GmColOffset = colCoreIdx_ * normalCoreColTileNum_ * blockW_ / blockSizeCol_;
        scale2GmColOffset = colCoreIdx_ * normalCoreColTileNum_ * blockW_ * DIGIT_TWO;

        coreColNum_ = colCoreIdx_ + 1 == colTileNum_ ? colNum_ - colCoreIdx_ * normalCoreColTileNum_ * blockW_ :
                                                       normalCoreColTileNum_ * blockW_;
    }
    xGmOffset = xRowGmOffset + xColGmOffset;
    scale1GmOffset = scale1GmRowOffset + scale1GmColOffset;
    scale2GmOffset = scale2GmRowOffset + scale2GmColOffset;

    xGm_.SetGlobalBuffer((__gm__ T*)x + xGmOffset);
    if constexpr (IsSameType<U, fp4x2_e2m1_t>::value || IsSameType<U, fp4x2_e1m2_t>::value) {
        yGm_.SetGlobalBuffer((__gm__ uint8_t*)y + xGmOffset / 2);
    } else {
        yGm_.SetGlobalBuffer((__gm__ uint8_t*)y + xGmOffset);
    }
    mxScale1Gm_.SetGlobalBuffer((__gm__ uint8_t*)mxScale1 + scale1GmOffset);
    mxScale2Gm_.SetGlobalBuffer((__gm__ uint8_t*)mxScale2 + scale2GmOffset);
}

template <typename T, typename U, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void DynamicBlockMxQuantBase<T, U, roundMode, scaleAlg>::InitParams()
{
    blockIdx_ = GetBlockIdx();
    blockSizeRow_ = tilingData_->blockSizeRow;
    blockSizeCol_ = tilingData_->blockSizeCol;
    rowNum_ = tilingData_->rowNum;
    colNum_ = tilingData_->colNum;
    singleBatchRowBlockLoopNum_ = tilingData_->singleBatchRowBlockLoopNum;
    colScaleNum_ = tilingData_->colScaleNum;
    rowUbBlockLoopNum_ = tilingData_->rowUbBlockLoopNum;
    colUbBlockLoopNum_ = tilingData_->colUbBlockLoopNum;
    rowUbFactor_ = tilingData_->rowUbFactor;
    colUbFactor_ = tilingData_->colUbFactor;
    usedCoreNum_ = tilingData_->usedCoreNum;
    colTileNum_ = tilingData_->colTileNum;
    normalCoreRowTileNum_ = tilingData_->normalCoreRowTileNum;
    normalCoreColTileNum_ = tilingData_->normalCoreColTileNum;
    tailCoreRowTileNum_ = tilingData_->tailCoreRowTileNum;
    tailCoreColTileNum_ = tilingData_->tailCoreColTileNum;
    rowNormalCoreNum_ = tilingData_->rowNormalCoreNum;
    colNormalCoreNum_ = tilingData_->colNormalCoreNum;
    dstTypeMax_ = tilingData_->dstTypeMax;
    maxLowBound_ = tilingData_->maxLowBound;

    if constexpr (IsSameType<U, fp8_e4m3fn_t>::value) {
        dtypeYMaxExp_ = FP8_E4M3_MAX_EXP;
        invDtypeMaxFloat_ = DBMQ_E4M3_INV_MAX;
    } else if constexpr (IsSameType<U, fp8_e5m2_t>::value) {
        dtypeYMaxExp_ = FP8_E5M2_MAX_EXP;
        invDtypeMaxFloat_ = DBMQ_E5M2_INV_MAX;
    } else if constexpr (IsSameType<U, fp4x2_e2m1_t>::value) {
        dtypeYMaxExp_ = FP4_E2M1_BF16_MAX_EXP;
    } else {
        dtypeYMaxExp_ = 0;
    }

    useDdrFastPath_ = (dstTypeMax_ == FLOAT_ZERO || dstTypeMax_ == FLOAT_SIX || dstTypeMax_ == FLOAT_SEVEN);
    if (dstTypeMax_ == FLOAT_ZERO || dstTypeMax_ == FLOAT_SIX) {
        bitForMantissa_ = ONE_BIT_FOR_MANTISSA;
        invDstTypeMaxFloat_ = DBMQ_E2M1_INV_MAX;
    } else if (dstTypeMax_ == FLOAT_SEVEN) {
        bitForMantissa_ = TWO_BIT_FOR_MANTISSA;
        invDstTypeMaxFloat_ = DBMQ_E2M1_INV_SEVEN;
    } else {
        // 6.0~12.0 的其它值：走 fp32 通用路径（对齐 DynamicMxQuant）
        bitForMantissa_ = TWO_BIT_FOR_MANTISSA;
        invDstTypeMaxFloat_ = 1.0f / dstTypeMax_;
    }
}

template <typename T, typename U, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void DynamicBlockMxQuantBase<T, U, roundMode, scaleAlg>::Process()
{
    if (blockIdx_ >= usedCoreNum_) {
        return;
    }
    LocalTensor<uint8_t> tempIndexLocal = tempIndexBuf_.Get<uint8_t>();

    for (int32_t idx = 0; idx < ScaleGatherIndex; idx++) {
        int32_t offset = idx * blockSizeCol_;
        Duplicate<uint8_t>(tempIndexLocal[offset], static_cast<uint8_t>(idx), static_cast<uint8_t>(blockSizeCol_));
    }

    for (int32_t rowUbLoopIdx = 0; rowUbLoopIdx < rowUbLoop_; rowUbLoopIdx++) {
        // 行block数
        int32_t blockRow = rowUbLoopIdx == rowUbLoop_ - 1 ? rowCoreTileNum_ - rowUbLoopIdx * rowUbBlockLoopNum_ :
                                                            rowUbBlockLoopNum_;
        int64_t nowRowBlockNum = preRowBlockNum_ + rowUbLoopIdx * rowUbBlockLoopNum_;
        int64_t nowBatch = nowRowBlockNum / singleBatchRowBlockLoopNum_;
        int64_t nowSingleBatchBlock = nowRowBlockNum % singleBatchRowBlockLoopNum_;

        int64_t endRowBlockNum = nowRowBlockNum + blockRow;
        int64_t endBatch = endRowBlockNum / singleBatchRowBlockLoopNum_;
        int64_t endSingleBatchBlock = endRowBlockNum % singleBatchRowBlockLoopNum_;

        int32_t blockRowNum = (endBatch - nowBatch) * rowNum_ + (endSingleBatchBlock - nowSingleBatchBlock) * blockH_;
        for (int32_t colUbLoopIdx = 0; colUbLoopIdx < colUbLoop_; colUbLoopIdx++) {
            int32_t blockCol = colUbLoopIdx == colUbLoop_ - 1 ? colCoreTileNum_ - colUbLoopIdx * colUbBlockLoopNum_ :
                                                                colUbBlockLoopNum_;
            int64_t baseXGmOffset = ((nowBatch - preBatch_) * rowNum_ +
                                     (nowSingleBatchBlock - preSingleBatchBlock_) * blockH_) *
                                        colNum_ +
                                    colUbLoopIdx * colUbBlockLoopNum_ * blockW_;
            int32_t blockColNum = colUbLoopIdx == colUbLoop_ - 1 ?
                                      coreColNum_ - colUbLoopIdx * colUbBlockLoopNum_ * blockW_ :
                                      colUbBlockLoopNum_ * blockW_;

            int64_t baseScale1Offset = ((nowBatch - preBatch_) * rowNum_ +
                                        (nowSingleBatchBlock - preSingleBatchBlock_) * blockH_) *
                                           colScaleNum_ +
                                       colUbLoopIdx * colUbBlockLoopNum_ * blockW_ / blockSizeCol_;

            int64_t baseScale2Offset = rowUbLoopIdx * rowUbBlockLoopNum_ * DIGIT_TWO * colNum_ +
                                       colUbLoopIdx * colUbBlockLoopNum_ * blockW_ * DIGIT_TWO;

            CopyIn(blockRow, blockCol, blockRowNum, blockColNum, baseXGmOffset, nowSingleBatchBlock);
            Compute(blockRow, blockCol, blockRowNum, blockColNum, nowSingleBatchBlock);
            CopyOut(blockRow, blockCol, blockRowNum, blockColNum, baseXGmOffset, baseScale1Offset, baseScale2Offset,
                    nowSingleBatchBlock);
        }
    }
}

template <typename T, typename U, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void DynamicBlockMxQuantBase<T, U, roundMode, scaleAlg>::CopyIn(int32_t blockRow, int32_t blockCol,
                                                                                  int32_t blockRowNum,
                                                                                  int32_t blockColNum,
                                                                                  int64_t baseXGmOffset,
                                                                                  int64_t nowRowBlock)
{
    LocalTensor<T> inLocal = inQueue_.AllocTensor<T>();

    int64_t gmOffset = 0;
    int64_t gmRowOffset = 0;
    int64_t ubOffset = 0;
    int32_t rowBlockSize = 0;
    int64_t inputColAlign = ubBlockSize_ / sizeof(T);

    if (blockColNum % blockW_ != 0) {
        Duplicate<T>(inLocal, static_cast<T>(0), rowUbFactor_ * colUbFactor_);
        event_t eventIDVToMTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(eventIDVToMTE2);
        WaitFlag<HardEvent::V_MTE2>(eventIDVToMTE2);
    }

    for (int32_t rowIdx = 0; rowIdx < blockRow; rowIdx++) {
        int64_t tmpBlock = nowRowBlock + rowIdx;
        if (tmpBlock % singleBatchRowBlockLoopNum_ == singleBatchRowBlockLoopNum_ - 1) {
            rowBlockSize = tailBlockSizeRow_;
        } else {
            rowBlockSize = blockH_;
        }
        for (int32_t colIdx = 0; colIdx < blockCol; colIdx++) {
            gmOffset = baseXGmOffset + gmRowOffset + colIdx * blockW_;
            int32_t colBlockSize = colIdx == blockCol - 1 ? blockColNum - colIdx * blockW_ : blockW_;
            int64_t rightPadding = ops::CeilAlign(static_cast<int64_t>(colBlockSize * sizeof(T)), ubBlockSize_) /
                                       sizeof(T) -
                                   colBlockSize;
            DataCopyExtParams copyParams = {
                static_cast<uint16_t>(rowBlockSize), static_cast<uint32_t>(colBlockSize * sizeof(T)),
                static_cast<int64_t>((colNum_ - colBlockSize) * sizeof(T)),
                static_cast<int64_t>((blockW_ - colBlockSize) * sizeof(T) / ubBlockSize_), 0};
            DataCopyPadExtParams<T> padParams{true, 0, static_cast<uint8_t>(rightPadding), 0};
            DataCopyPad(inLocal[ubOffset], xGm_[gmOffset], copyParams, padParams);
            int64_t blockTotalNum = rowBlockSize * blockW_;
            ubOffset = ubOffset + (blockTotalNum + inputColAlign - 1) / inputColAlign * inputColAlign;
        }
        gmRowOffset = gmRowOffset + rowBlockSize * colNum_;
    }
    inQueue_.EnQue(inLocal);
}

template <typename T, typename U, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void DynamicBlockMxQuantBase<T, U, roundMode, scaleAlg>::ComputeOcp(
    uint16_t rowNum, int64_t colNum, __ubuf__ T* xAddr, __ubuf__ uint8_t* mxScale1Addr, __ubuf__ uint8_t* mxScale2Addr,
    __ubuf__ uint16_t* mxScaleReciprocalAddr, __ubuf__ uint8_t* yOutAddr, __ubuf__ uint8_t* gatherIndexAddr)
{
    __VEC_SCOPE__
    {
        Reg::RegTensor<T> x0;
        Reg::RegTensor<T> x1;
        Reg::RegTensor<uint16_t> x0ExpFP16;
        Reg::RegTensor<uint16_t> x1ExpFP16;
        Reg::RegTensor<bfloat16_t> x0BF16;
        Reg::RegTensor<bfloat16_t> x1BF16;
        Reg::RegTensor<uint16_t> x0ExpBF16;
        Reg::RegTensor<uint16_t> x1ExpBF16;
        Reg::RegTensor<uint16_t> expMaskBF16;
        Reg::RegTensor<uint16_t> expMaskFP16;
        Reg::RegTensor<uint16_t> expMaxDim;
        Reg::RegTensor<uint16_t> expMax1Dim2;
        Reg::RegTensor<uint16_t> expMax2Dim2;
        Reg::RegTensor<uint16_t> yMaxExp;
        Reg::RegTensor<uint16_t> nanE8M0;
        Reg::RegTensor<uint16_t> biasE8M0;
        Reg::RegTensor<uint16_t> zero;
        Reg::RegTensor<uint16_t> nanBF16;
        Reg::RegTensor<uint16_t> specialExp;
        Reg::RegTensor<uint16_t> mxScaleB16;
        Reg::RegTensor<uint8_t> mxScale1B8;
        Reg::RegTensor<uint16_t> reversedShareExp;
        Reg::RegTensor<uint16_t> absMask;
        Reg::RegTensor<uint16_t> x0AbsBits;
        Reg::RegTensor<uint16_t> x1AbsBits;
        Reg::RegTensor<uint16_t> absMax1Dim2;
        Reg::RegTensor<uint16_t> absMax2Dim2;
        Reg::RegTensor<uint16_t> absMaxDim;

        Reg::RegTensor<uint8_t> mxScale2B8;
        Reg::RegTensor<uint8_t> gatherIndex;

        Reg::MaskReg infMask;
        Reg::MaskReg zeroMask;
        Reg::MaskReg invalidDataMask;
        Reg::MaskReg infNanDataMask0;
        Reg::MaskReg infNanDataMask1;
        Reg::MaskReg maskAll = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
        Reg::MaskReg maskB8 = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
        Reg::MaskReg maskReduceB8 = Reg::CreateMask<uint8_t, Reg::MaskPattern::VL8>();
        Reg::MaskReg maskReduceB16 = Reg::CreateMask<uint8_t, Reg::MaskPattern::VL16>();

        Reg::Duplicate(expMaskBF16, EXP_MASK_BF16);
        Reg::Duplicate(expMaskFP16, EXP_MASK_FP16);
        Reg::Duplicate(expMax1Dim2, 0);
        Reg::Duplicate(expMax2Dim2, 0);
        Reg::Duplicate(yMaxExp, dtypeYMaxExp_);
        Reg::Duplicate(nanE8M0, NAN_FOR_FP8_E8M0);
        Reg::Duplicate(biasE8M0, BF16_EXP_BIAS);
        Reg::Duplicate(zero, 0);
        Reg::Duplicate(nanBF16, NAN_CUSTOMIZATION);
        Reg::Duplicate(specialExp, SPECIAL_EXP_THRESHOLD);
        Reg::Duplicate(absMask, ABS_FOR_UINT16);
        Reg::Duplicate(absMax1Dim2, 0);
        Reg::Duplicate(absMax2Dim2, 0);

        // comput Max(x)
        for (uint16_t i = 0; i < rowNum; i++) {
            // 交织搬运，一次搬256个B16
            Reg::LoadAlign<T, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B16>(
                x0, x1, xAddr, vlForHalfNumber_ * DIGIT_TWO);

            // Check the original magnitude bits: nonzero subnormals also have a zero exponent.
            Reg::And(x0AbsBits, (Reg::RegTensor<uint16_t>&)x0, absMask, maskAll);
            Reg::And(x1AbsBits, (Reg::RegTensor<uint16_t>&)x1, absMask, maskAll);
            Reg::Max(absMax1Dim2, absMax1Dim2, x0AbsBits, maskAll);
            Reg::Max(absMax2Dim2, absMax2Dim2, x1AbsBits, maskAll);

            if constexpr (IsSameType<T, half>::value) {
                // 提取指数位
                Reg::And(x0ExpFP16, (Reg::RegTensor<uint16_t>&)x0, expMaskFP16, maskAll);
                Reg::And(x1ExpFP16, (Reg::RegTensor<uint16_t>&)x1, expMaskFP16, maskAll);
                // 比较INF/NAN数据
                Reg::Compare<uint16_t, CMPMODE::NE>(infNanDataMask0, x0ExpFP16, expMaskFP16, maskAll);
                Reg::Compare<uint16_t, CMPMODE::NE>(infNanDataMask1, x1ExpFP16, expMaskFP16, maskAll);
                // 原始数据转成bf16
                Reg::Cast<bfloat16_t, T, castTraitHalf2BF16>(x0BF16, x0, maskAll);
                Reg::Cast<bfloat16_t, T, castTraitHalf2BF16>(x1BF16, x1, maskAll);
                // 提取指数位
                Reg::And(x0ExpBF16, (Reg::RegTensor<uint16_t>&)x0BF16, expMaskBF16, maskAll);
                Reg::And(x1ExpBF16, (Reg::RegTensor<uint16_t>&)x1BF16, expMaskBF16, maskAll);
                // 选择数据，INF/NAN数据时设成BF的INF/NAN
                Reg::Select<uint16_t>(x0ExpBF16, x0ExpBF16, expMaskBF16, infNanDataMask0);
                Reg::Select<uint16_t>(x1ExpBF16, x1ExpBF16, expMaskBF16, infNanDataMask1);
            } else {
                // 提取指数位
                Reg::And(x0ExpBF16, (Reg::RegTensor<uint16_t>&)x0, expMaskBF16, maskAll);
                Reg::And(x1ExpBF16, (Reg::RegTensor<uint16_t>&)x1, expMaskBF16, maskAll);
            }
            Reg::Max(expMax1Dim2, expMax1Dim2, x0ExpBF16, maskAll);
            Reg::Max(expMax2Dim2, expMax2Dim2, x1ExpBF16, maskAll);
        }

        // 计算x0和x1的最大值，相当于计算原始相邻两个数据的最大值
        Reg::Max(expMaxDim, expMax1Dim2, expMax2Dim2, maskAll);
        // ReduceMax一个block，即16个数，配合上一步，可以计算出每32*32个数的最大值，一共256/32个
        Reg::ReduceDataBlock<Reg::ReduceType::MAX>(expMaxDim, expMaxDim, maskAll);

        // inf/nan值单独处理，结果为E8M0的nan
        Reg::Compare<uint16_t, CMPMODE::NE>(infMask, expMaxDim, expMaskBF16, maskAll);
        // Only a block containing exclusively +0/-0 may use a zero reciprocal.
        Reg::Max(absMaxDim, absMax1Dim2, absMax2Dim2, maskAll);
        Reg::ReduceDataBlock<Reg::ReduceType::MAX>(absMaxDim, absMaxDim, maskAll);
        Reg::Compare<uint16_t, CMPMODE::NE>(zeroMask, absMaxDim, zero, maskAll);
        // 指数位不足被量化类型的ele_max时，为subnormal场景，结果为0
        Reg::Compare<uint16_t, CMPMODE::LE>(invalidDataMask, expMaxDim, yMaxExp, maskAll);
        Reg::Select<uint16_t>(expMaxDim, yMaxExp, expMaxDim, invalidDataMask);
        // 指数位减去expMax，按照BF16的格式处理，例：E5M2的expMax为15，即需要减去0 00001111 0000000
        Reg::Sub(expMaxDim, expMaxDim, yMaxExp, maskAll);
        // 右移7位，BF16的指数位移到了末8位
        Reg::ShiftRights(mxScaleB16, expMaxDim, SHR_NUM_FOR_BF16, maskAll);
        Reg::Select<uint16_t>(mxScaleB16, mxScaleB16, nanE8M0, infMask);
        Reg::Select<uint16_t>(mxScaleB16, mxScaleB16, zero, zeroMask);

        Reg::Pack<uint8_t, uint16_t, Reg::HighLowPart::LOWEST>(mxScale1B8, mxScaleB16);

        // -1轴scale循环搬出
        for (uint16_t i = 0; i < rowNum; i++) {
            Reg::StoreAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE>(mxScale1Addr, mxScale1B8,
                                                                         ubBlockSize_ / sizeof(uint8_t), maskReduceB8);
        }

        // -2轴scale扩展搬出
        Reg::LoadAlign(gatherIndex, gatherIndexAddr);
        Reg::Gather(mxScale2B8, mxScale1B8, gatherIndex);

        Reg::StoreAlign(mxScale2Addr, mxScale2B8, maskB8);

        // compute  1/scale
        // 只有在E1M2时，yMaxExp=0，xTmp0ExpBF16可能会等于biasE8M0
        Reg::Compare<uint16_t, CMPMODE::EQ>(invalidDataMask, expMaxDim, biasE8M0, maskAll);
        Reg::Sub(reversedShareExp, biasE8M0, expMaxDim, maskAll);
        Reg::Select<uint16_t>(reversedShareExp, reversedShareExp, nanBF16, infMask);
        Reg::Select<uint16_t>(reversedShareExp, reversedShareExp, zero, zeroMask);
        Reg::Select<uint16_t>(reversedShareExp, specialExp, reversedShareExp, invalidDataMask);

        Reg::StoreAlign(mxScaleReciprocalAddr, reversedShareExp, maskReduceB16);
    }
}

template <typename T, typename U, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void DynamicBlockMxQuantBase<T, U, roundMode, scaleAlg>::ComputeDdr(
    uint16_t rowNum, int64_t colNum, __ubuf__ T* xAddr, __ubuf__ uint8_t* mxScale1Addr, __ubuf__ uint8_t* mxScale2Addr,
    __ubuf__ uint16_t* mxScaleReciprocalAddr, __ubuf__ uint8_t* yOutAddr, __ubuf__ uint8_t* gatherIndexAddr)
{
    __VEC_SCOPE__
    {
        Reg::RegTensor<T> x0;
        Reg::RegTensor<T> x1;
        Reg::RegTensor<bfloat16_t> x0BF16;
        Reg::RegTensor<bfloat16_t> x1BF16;
        Reg::RegTensor<uint16_t> x0ExpFP16;
        Reg::RegTensor<uint16_t> x1ExpFP16;
        Reg::RegTensor<uint16_t> x0ExpBF16;
        Reg::RegTensor<uint16_t> x1ExpBF16;
        Reg::RegTensor<uint16_t> expMaxDim;
        Reg::RegTensor<uint16_t> expTmpMaxDim;
        Reg::RegTensor<uint16_t> expMax1Dim2;
        Reg::RegTensor<uint16_t> expMax2Dim2;
        Reg::RegTensor<uint16_t> expMaskBF16;
        Reg::RegTensor<uint16_t> expMaskFP16;

        Reg::RegTensor<uint16_t> nanE8M0;
        Reg::RegTensor<uint16_t> biasE8M0;
        Reg::RegTensor<uint16_t> zero;
        Reg::RegTensor<uint16_t> specialExp;
        Reg::RegTensor<uint16_t> nanBF16;
        Reg::RegTensor<uint16_t> mxScaleB16;
        Reg::RegTensor<uint8_t> mxScale1B8;
        Reg::RegTensor<uint8_t> mxScale2B8;
        Reg::RegTensor<uint16_t> yMaxExp;
        Reg::RegTensor<uint16_t> reversedExp;
        Reg::RegTensor<uint16_t> absForX;
        Reg::RegTensor<uint16_t> mantissaForMax;
        Reg::RegTensor<uint8_t> gatherIndex;

        Reg::MaskReg infMask;
        Reg::MaskReg zeroMask;
        Reg::MaskReg infNanDataMask0;
        Reg::MaskReg infNanDataMask1;
        Reg::MaskReg invalidDataMask;

        Reg::MaskReg maskB8 = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
        Reg::MaskReg maskReduceB8 = Reg::CreateMask<uint8_t, Reg::MaskPattern::VL8>();
        Reg::MaskReg maskReduceB16 = Reg::CreateMask<uint8_t, Reg::MaskPattern::VL16>();
        Reg::MaskReg maskAll = Reg::CreateMask<T, Reg::MaskPattern::ALL>();

        Reg::Duplicate(zero, 0);
        Reg::Duplicate(expMax1Dim2, 0);
        Reg::Duplicate(expMax2Dim2, 0);
        Reg::Duplicate(expMaskBF16, EXP_MASK_BF16);
        Reg::Duplicate(expMaskFP16, EXP_MASK_FP16);
        Reg::Duplicate(nanE8M0, NAN_FOR_FP8_E8M0);
        Reg::Duplicate(nanBF16, NAN_CUSTOMIZATION);
        Reg::Duplicate(biasE8M0, BF16_EXP_BIAS);
        Reg::Duplicate(absForX, ABS_FOR_UINT16);
        Reg::Duplicate(yMaxExp, dtypeYMaxExp_);
        Reg::Duplicate(specialExp, SPECIAL_EXP_THRESHOLD);
        Reg::Duplicate(mantissaForMax, bitForMantissa_);

        // comput Max(x)
        for (uint16_t i = 0; i < rowNum; i++) {
            // 交织搬运，一次搬256个B16
            Reg::LoadAlign<T, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B16>(
                x0, x1, xAddr, vlForHalfNumber_ * DIGIT_TWO);

            if constexpr (IsSameType<T, half>::value) {
                // 求绝对值
                Reg::And(x0ExpFP16, (Reg::RegTensor<uint16_t>&)x0, absForX, maskAll);
                Reg::And(x1ExpFP16, (Reg::RegTensor<uint16_t>&)x1, absForX, maskAll);
                // 比较INF/NAN数据
                Reg::Compare<uint16_t, CMPMODE::LT>(infNanDataMask0, x0ExpFP16, expMaskFP16, maskAll);
                Reg::Compare<uint16_t, CMPMODE::LT>(infNanDataMask1, x1ExpFP16, expMaskFP16, maskAll);
                // 原始数据转成bf16
                Reg::Cast<bfloat16_t, T, castTraitHalf2BF16Ddr>(x0BF16, x0, maskAll);
                Reg::Cast<bfloat16_t, T, castTraitHalf2BF16Ddr>(x1BF16, x1, maskAll);
                // 提取指数位
                Reg::And(x0ExpBF16, (Reg::RegTensor<uint16_t>&)x0BF16, absForX, maskAll);
                Reg::And(x1ExpBF16, (Reg::RegTensor<uint16_t>&)x1BF16, absForX, maskAll);
                // 选择数据，INF/NAN数据时设成BF的INF/NAN
                Reg::Select<uint16_t>(x0ExpBF16, x0ExpBF16, expMaskBF16, infNanDataMask0);
                Reg::Select<uint16_t>(x1ExpBF16, x1ExpBF16, expMaskBF16, infNanDataMask1);
            } else {
                // 求绝对值
                Reg::And(x0ExpBF16, (AscendC::Reg::RegTensor<uint16_t>&)x0, absForX, maskAll);
                Reg::And(x1ExpBF16, (AscendC::Reg::RegTensor<uint16_t>&)x1, absForX, maskAll);
            }
            Reg::Max(expMax1Dim2, expMax1Dim2, x0ExpBF16, maskAll);
            Reg::Max(expMax2Dim2, expMax2Dim2, x1ExpBF16, maskAll);
        }

        // 计算x0和x1的最大值，相当于计算原始相邻两个数据的最大值
        Reg::Max(expMaxDim, expMax1Dim2, expMax2Dim2, maskAll);
        // ReduceMax一个block，即16个数，配合上一步，可以计算出每32*32个数的最大值，一共256/32个
        Reg::ReduceDataBlock<Reg::ReduceType::MAX>(expMaxDim, expMaxDim, maskAll);

        Reg::And(expTmpMaxDim, expMaxDim, expMaskBF16, maskAll);

        // inf/nan值单独处理，结果为E8M0的nan
        Reg::Compare<uint16_t, CMPMODE::NE>(infMask, expTmpMaxDim, expMaskBF16, maskAll);
        // 0 值判据用绝对值位：bf16 次正规数的指数域也是 0，不能用 expTmpMaxDim 判零。
        // 只有真实全零块才把 scale/倒数置 0；非零次正规块按 E8M0 code 0（2^-127）处理。
        Reg::Compare<uint16_t, CMPMODE::NE>(zeroMask, expMaxDim, zero, maskAll);
        // 指数位不足被量化类型的ele_max时，为invalid场景，结果为0
        Reg::Compare<uint16_t, CMPMODE::LT>(invalidDataMask, expTmpMaxDim, yMaxExp, maskAll);
        Reg::Select<uint16_t>(expMaxDim, mantissaForMax, expMaxDim, invalidDataMask);

        // 尾数位进位
        Reg::Sub(expMaxDim, expMaxDim, mantissaForMax, maskAll);
        // 右移7位，BF16的指数位移到了末8位
        Reg::ShiftRights(mxScaleB16, expMaxDim, SHR_NUM_FOR_BF16, maskAll);
        Reg::Select<uint16_t>(mxScaleB16, mxScaleB16, nanE8M0, infMask);
        Reg::Select<uint16_t>(mxScaleB16, mxScaleB16, zero, zeroMask);

        Reg::Pack<uint8_t, uint16_t, Reg::HighLowPart::LOWEST>(mxScale1B8, mxScaleB16);
        Reg::LoadAlign(gatherIndex, gatherIndexAddr);
        Reg::Gather(mxScale2B8, mxScale1B8, gatherIndex);
        Reg::StoreAlign(mxScale2Addr, mxScale2B8, maskB8);
        Reg::And(expTmpMaxDim, expMaxDim, expMaskBF16, maskAll);
        // compute  1/scale
        // 只有在E1M2时，yMaxExp=0，xTmp0ExpBF16可能会等于biasE8M0
        Reg::Compare<uint16_t, CMPMODE::EQ>(invalidDataMask, expTmpMaxDim, biasE8M0, maskAll);
        Reg::Sub(reversedExp, biasE8M0, expTmpMaxDim, maskAll);
        Reg::Select<uint16_t>(reversedExp, reversedExp, nanBF16, infMask);
        Reg::Select<uint16_t>(reversedExp, reversedExp, zero, zeroMask);
        Reg::Select<uint16_t>(reversedExp, specialExp, reversedExp, invalidDataMask);
        // -1轴scale循环搬出
        for (uint16_t i = 0; i < rowNum; i++) {
            Reg::StoreAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE>(mxScale1Addr, mxScale1B8,
                                                                         ubBlockSize_ / sizeof(uint8_t), maskReduceB8);
        }
        Reg::StoreAlign(mxScaleReciprocalAddr, reversedExp, maskReduceB16);
    }
}

// ============================== fp32 精度 scale 计算（alg=0/1/2） ==============================
// 适用范围：
//   scaleAlg == 0 且 T == float
//   scaleAlg == 1 且 T ∈ {half, float, bfloat16}
//   scaleAlg == 2 且 U == e2m1 且 T ∈ {half, float}
// 一个 32×32 block 只产生 1 个 scale：跨 32 行求 max，再按 "每 32 元素一个块" 归约成 8 个结果，
// 与 16bit 路径一致：scale1 每行写 8 字节（步长 32B），scale2 gather 交织，reciprocal 存 8 个 uint16。
template <typename T, typename U, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void DynamicBlockMxQuantBase<T, U, roundMode, scaleAlg>::ComputeScaleFp32(
    uint16_t rowNum, int64_t colNum, __ubuf__ T* xAddr, __ubuf__ uint8_t* mxScale1Addr, __ubuf__ uint8_t* mxScale2Addr,
    __ubuf__ uint16_t* mxScaleReciprocalAddr, __ubuf__ uint8_t* gatherIndexAddr)
{
    __VEC_SCOPE__
    {
        Reg::RegTensor<float> r0;
        Reg::RegTensor<float> r1;
        Reg::RegTensor<float> r2;
        Reg::RegTensor<float> r3;
        Reg::RegTensor<float> acc0;
        Reg::RegTensor<float> acc1;
        Reg::RegTensor<float> acc2;
        Reg::RegTensor<float> acc3;
        Reg::RegTensor<float> sReg;
        Reg::RegTensor<float> invMaxF;
        Reg::RegTensor<uint32_t> halfMan32;
        Reg::RegTensor<T> h0;
        Reg::RegTensor<T> h1;

        Reg::RegTensor<uint32_t> maskedBits;
        Reg::RegTensor<uint32_t> expReg;
        Reg::RegTensor<uint32_t> manReg;
        Reg::RegTensor<uint32_t> tmpU32;

        Reg::RegTensor<uint32_t> maskAbs32;
        Reg::RegTensor<uint32_t> maskMan32;
        Reg::RegTensor<uint32_t> zeroU32;
        Reg::RegTensor<uint32_t> emaxU32;
        Reg::RegTensor<uint32_t> expMaxU32;

        Reg::RegTensor<uint16_t> d16;
        Reg::RegTensor<uint16_t> recip16;
        Reg::RegTensor<uint32_t> recip32;
        Reg::RegTensor<uint32_t> biasRecip32;
        Reg::RegTensor<uint32_t> specialRecip32;
        Reg::RegTensor<uint32_t> nanRecip32;
        Reg::RegTensor<uint8_t> d8;
        Reg::RegTensor<uint8_t> mxScale2B8;
        Reg::RegTensor<uint8_t> gatherIndex;

        Reg::MaskReg maskF32All = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
        Reg::MaskReg maskU32All = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
        Reg::MaskReg maskU16All = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
        Reg::MaskReg maskInputAll = Reg::CreateMask<T, Reg::MaskPattern::ALL>();
        Reg::MaskReg maskReduceB8 = Reg::CreateMask<uint8_t, Reg::MaskPattern::VL8>();
        Reg::MaskReg maskReduceB16 = Reg::CreateMask<uint8_t, Reg::MaskPattern::VL16>();
        Reg::MaskReg maskB8All = Reg::CreateMask<uint8_t, Reg::MaskPattern::ALL>();
        Reg::MaskReg p0;
        Reg::MaskReg p1;
        Reg::MaskReg p2;
        Reg::MaskReg condMask;
        Reg::MaskReg notInfMask;
        Reg::MaskReg notZeroMask;
        Reg::MaskReg invalidMask;
        Reg::MaskReg specialMask;

        Reg::Duplicate(maskAbs32, DBMQ_FP32_ABS_MASK);
        Reg::Duplicate(maskMan32, DBMQ_FP32_MAN_MASK);
        Reg::Duplicate(halfMan32, DBMQ_FP32_MAN_HALF);
        Reg::Duplicate(zeroU32, 0u);
        // dtypeYMaxExp_ 为 bf16 指数域（emax<<7），这里换算成 fp32 指数域的 emax 数值
        Reg::Duplicate(emaxU32, static_cast<uint32_t>(dtypeYMaxExp_ >> SHR_NUM_FOR_BF16));
        Reg::Duplicate(expMaxU32, 255u);
        Reg::Duplicate(biasRecip32, static_cast<uint32_t>(DBMQ_RECIP_BIAS));
        Reg::Duplicate(specialRecip32, static_cast<uint32_t>(SPECIAL_EXP_THRESHOLD));
        Reg::Duplicate(nanRecip32, static_cast<uint32_t>(NAN_CUSTOMIZATION));

        float invMaxValue = (scaleAlg == 1) ? invDtypeMaxFloat_ : invDstTypeMaxFloat_;
        Reg::Duplicate(invMaxF, invMaxValue);

        Reg::Duplicate(acc0, 0.0f);
        Reg::Duplicate(acc1, 0.0f);
        Reg::Duplicate(acc2, 0.0f);
        Reg::Duplicate(acc3, 0.0f);

        for (uint16_t i = 0; i < rowNum; i++) {
            if constexpr (IsSameType<T, float>::value) {
                Reg::LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B32>(
                    r0, r1, xAddr, vlForFp32Number_ * DIGIT_TWO);
                Reg::LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B32>(
                    r2, r3, xAddr, vlForFp32Number_ * DIGIT_TWO);
                Reg::DeInterleave(r0, r2, r0, r2);
                Reg::DeInterleave(r1, r3, r1, r3);
            } else {
                Reg::LoadAlign<T, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B16>(
                    h0, h1, xAddr, vlForHalfNumber_ * DIGIT_TWO);
                Reg::Cast<float, T, castTraitXdtypetoFp32Zero>(r0, h0, maskInputAll);
                Reg::Cast<float, T, castTraitXdtypetoFp32One>(r2, h0, maskInputAll);
                Reg::Cast<float, T, castTraitXdtypetoFp32Zero>(r1, h1, maskInputAll);
                Reg::Cast<float, T, castTraitXdtypetoFp32One>(r3, h1, maskInputAll);
            }
            // 统一只清符号位、保留幅值：指数域（alg0）与数值最大值（alg1/alg2）都能由此得到；
            // 保留尾数是为了区分「非零次正规」与「真零」——两者指数域都是 0。
            Reg::And((Reg::RegTensor<uint32_t>&)r0, (Reg::RegTensor<uint32_t>&)r0, maskAbs32, maskU32All);
            Reg::And((Reg::RegTensor<uint32_t>&)r1, (Reg::RegTensor<uint32_t>&)r1, maskAbs32, maskU32All);
            Reg::And((Reg::RegTensor<uint32_t>&)r2, (Reg::RegTensor<uint32_t>&)r2, maskAbs32, maskU32All);
            Reg::And((Reg::RegTensor<uint32_t>&)r3, (Reg::RegTensor<uint32_t>&)r3, maskAbs32, maskU32All);
            Reg::Max(acc0, acc0, r0, maskF32All);
            Reg::Max(acc1, acc1, r1, maskF32All);
            Reg::Max(acc2, acc2, r2, maskF32All);
            Reg::Max(acc3, acc3, r3, maskF32All);
        }
        // 8 个 32 元素块：lane 0..7 为块结果
        Reg::Max(acc0, acc0, acc1, maskF32All);
        Reg::Max(acc2, acc2, acc3, maskF32All);
        Reg::Max(acc0, acc0, acc2, maskF32All);
        Reg::ReduceDataBlock<Reg::ReduceType::MAX>(acc0, acc0, maskF32All);

        // 零块判据统一改用 abs-max：次正规数的指数域也是 0，不能用 expReg 判零。
        // 只有真实全零块才将 scale/倒数置 0；非零次正规块按 E8M0 code 0（2^-127）处理。
        Reg::Compare<uint32_t, CMPMODE::NE>(notZeroMask, (Reg::RegTensor<uint32_t>&)acc0, zeroU32, maskU32All);
        if constexpr (scaleAlg == 0) {
            Reg::ShiftRights(expReg, (Reg::RegTensor<uint32_t>&)acc0, SHR_NUM_FOR_FP32, maskU32All);
            Reg::Compare<uint32_t, CMPMODE::NE>(notInfMask, expReg, expMaxU32, maskU32All);
            // 指数不足以表示时为 subnormal 场景，scale 取下界（d = 0）
            Reg::Compare<uint32_t, CMPMODE::LE>(invalidMask, expReg, emaxU32, maskU32All);
            Reg::Select<uint32_t>(maskedBits, emaxU32, expReg, invalidMask);
            Reg::Sub(maskedBits, maskedBits, emaxU32, maskU32All);
        } else {
            // 与 DynamicMxQuant 的 ComputeScaleCeilAlg 一致：
            //   notZeroMask 已在 Maxs(max_low_bound) 之前基于原始 amax 计算，
            //   保证全零块不会被 max_low_bound 抬成非零 scale。
            if constexpr (scaleAlg == 1) {
                // Amax = max(Amax, max_low_bound)
                Reg::Maxs(acc0, acc0, maxLowBound_, maskF32All);
            }
            Reg::Mul(sReg, acc0, invMaxF, maskF32All);
            Reg::ShiftRights(expReg, (Reg::RegTensor<uint32_t>&)sReg, SHR_NUM_FOR_FP32, maskU32All);
            Reg::And(manReg, (Reg::RegTensor<uint32_t>&)sReg, maskMan32, maskU32All);
            // 正规数：exp>0 && exp<254 && man>0 时进位
            Reg::Compare<uint32_t, CMPMODE::GT>(p0, expReg, zeroU32, maskU32All);
            Reg::Compare<uint32_t, CMPMODE::LT>(p1, expReg, expMaxU32, maskU32All);
            Reg::Compare<uint32_t, CMPMODE::GT>(p2, manReg, zeroU32, maskU32All);
            Reg::And(p0, p0, p1, maskU32All);
            Reg::And(p0, p0, p2, maskU32All);
            // 非正规数：exp==0 && man>0.5(*2^23) 时进位
            Reg::Compare<uint32_t, CMPMODE::EQ>(p1, expReg, zeroU32, maskU32All);
            Reg::Compare<uint32_t, CMPMODE::GT>(p2, manReg, halfMan32, maskU32All);
            Reg::And(p1, p1, p2, maskU32All);
            Reg::Or(condMask, p0, p1, maskU32All);
            Reg::Adds(tmpU32, expReg, 1, maskU32All);
            Reg::Select(maskedBits, tmpU32, expReg, condMask);
            // inf/nan → 0xff；零块（由上面的 notZeroMask 判定）→ 0
            Reg::Compare<uint32_t, CMPMODE::NE>(notInfMask, expReg, expMaxU32, maskU32All);
        }
        // inf/nan -> E8M0 的 NaN；amax == 0 -> 0
        Reg::Select<uint32_t>(maskedBits, maskedBits, expMaxU32, notInfMask);
        Reg::Select<uint32_t>(maskedBits, maskedBits, zeroU32, notZeroMask);

        // u32 -> u16 -> u8（与 16bit 路径一致），前 8 lane 为 8 个块的字节值
        Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(d16, maskedBits);
        Reg::Pack<uint8_t, uint16_t, Reg::HighLowPart::LOWEST>(d8, d16);
        // -1 轴 scale：同一个块 scale 在 32 行上重复
        for (uint16_t i = 0; i < rowNum; i++) {
            Reg::StoreAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE>(mxScale1Addr, d8,
                                                                         ubBlockSize_ / sizeof(uint8_t), maskReduceB8);
        }

        // -2 轴 scale 交织
        Reg::LoadAlign(gatherIndex, gatherIndexAddr);
        Reg::Gather(mxScale2B8, d8, gatherIndex);
        Reg::StoreAlign(mxScale2Addr, mxScale2B8, maskB8All);

        // 1/scale = 2^-E，写作 bf16 指数域：field = 254 - d。
        // 与 DynamicMxQuant 的 ComputeScaleCeilAlg 一致：零块判据是 S == 0（不是 d == 0）。
        // d == 0 但 S != 0 时（amax 低于 E8M0 下限，scale 被钳到 2^-127），倒数仍为 2^127。
        Reg::Sub(recip32, biasRecip32, maskedBits, maskU32All);
        Reg::ShiftLefts(recip32, recip32, SHR_NUM_FOR_BF16, maskU32All);
        Reg::Compares<uint32_t, CMPMODE::EQ>(specialMask, maskedBits, static_cast<uint32_t>(DBMQ_RECIP_BIAS),
                                             maskU32All);
        Reg::Select(recip32, specialRecip32, recip32, specialMask);
        // Select(dst, a, b, mask) = mask ? a : b：finite 保留倒数，否则写 NaN
        Reg::Select(recip32, recip32, nanRecip32, notInfMask);
        Reg::Select(recip32, recip32, zeroU32, notZeroMask);
        Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(recip16, recip32);
        Reg::StoreAlign<uint16_t>(mxScaleReciprocalAddr, recip16, maskReduceB16);
    }
}

template <typename T, typename U, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void DynamicBlockMxQuantBase<T, U, roundMode, scaleAlg>::ComputeYVf(
    uint16_t dataLen, uint16_t blockCount, __ubuf__ T* xAddr, __ubuf__ uint16_t* mxScaleReciprocalAddr,
    __ubuf__ uint8_t* yAddr)
{
    if constexpr (IsSameType<U, fp4x2_e2m1_t>::value || IsSameType<U, fp4x2_e1m2_t>::value) {
        // 算Y1是交织处理
        ComputeY1ToFP4(dataLen, blockCount, xAddr, mxScaleReciprocalAddr, yAddr);
    } else {
        ComputeY1ToFP8(dataLen, blockCount, xAddr, mxScaleReciprocalAddr, yAddr);
    }
}

template <typename T, typename U, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void DynamicBlockMxQuantBase<T, U, roundMode, scaleAlg>::ComputeY1ToFP4(
    uint16_t dataLen, uint16_t blockCount, __ubuf__ T* xAddr, __ubuf__ uint16_t* mxScale1ReciprocalAddr,
    __ubuf__ uint8_t* y1Addr)
{
    __VEC_SCOPE__
    {
        Reg::MaskReg dataMaskB8 = Reg::CreateMask<uint8_t>();
        Reg::MaskReg dataMaskB16 = Reg::CreateMask<half>();
        Reg::MaskReg dataMaskB32 = Reg::CreateMask<float>();
        Reg::RegTensor<uint16_t> scaleForMulFP16;
        Reg::RegTensor<T> x0;
        Reg::RegTensor<T> x1;

        Reg::RegTensor<float> x0ZeroFP32;
        Reg::RegTensor<float> x0OneFP32;
        Reg::RegTensor<float> x1ZeroFP32;
        Reg::RegTensor<float> x1OneFP32;
        Reg::RegTensor<float> scaleForMulZeroFP32, scaleForMulOneFP32;

        Reg::RegTensor<bfloat16_t> x0ZeroBF16;
        Reg::RegTensor<bfloat16_t> x0OneBF16;
        Reg::RegTensor<bfloat16_t> x1ZeroBF16;
        Reg::RegTensor<bfloat16_t> x1OneBF16;

        Reg::RegTensor<U> x0FP4;
        Reg::RegTensor<U> x1FP4;

        Reg::LoadAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_E2B_B16>(
            scaleForMulFP16, mxScale1ReciprocalAddr, ubBlockSize_ / sizeof(uint16_t));
        if constexpr (IsSameType<T, float>::value) {
            Reg::Cast<float, bfloat16_t, DBMQ_CAST_BF16_TO_FP32>(
                scaleForMulZeroFP32, (Reg::RegTensor<bfloat16_t>&)scaleForMulFP16, dataMaskB16);
            Reg::Interleave(scaleForMulZeroFP32, scaleForMulOneFP32, scaleForMulZeroFP32, scaleForMulZeroFP32);
        }
        for (uint16_t i = 0; i < blockCount; i++) {
            if constexpr (IsSameType<T, float>::value) {
                // fp32 原生路：128 元素/次
                Reg::LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B32>(
                    x0ZeroFP32, x1ZeroFP32, xAddr, vlForFp32Number_ * DIGIT_TWO);
                Reg::LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B32>(
                    x0OneFP32, x1OneFP32, xAddr, vlForFp32Number_ * DIGIT_TWO);
                Reg::Mul(x0ZeroFP32, scaleForMulZeroFP32, x0ZeroFP32, dataMaskB32);
                Reg::Mul(x1ZeroFP32, scaleForMulZeroFP32, x1ZeroFP32, dataMaskB32);
                Reg::Mul(x0OneFP32, scaleForMulOneFP32, x0OneFP32, dataMaskB32);
                Reg::Mul(x1OneFP32, scaleForMulOneFP32, x1OneFP32, dataMaskB32);
                ComputeBF16Odd4(x0ZeroBF16, x1ZeroBF16, x0OneBF16, x1OneBF16, x0ZeroFP32, x1ZeroFP32, x0OneFP32,
                                x1OneFP32);
                Reg::Or((Reg::RegTensor<uint32_t>&)x0ZeroBF16, (Reg::RegTensor<uint32_t>&)x0ZeroBF16,
                        (Reg::RegTensor<uint32_t>&)x1ZeroBF16, dataMaskB32);
                Reg::Or((Reg::RegTensor<uint32_t>&)x0OneBF16, (Reg::RegTensor<uint32_t>&)x0OneBF16,
                        (Reg::RegTensor<uint32_t>&)x1OneBF16, dataMaskB32);
                Reg::Cast<U, bfloat16_t, castTraitBF16toFp4>(x0FP4, x0ZeroBF16, dataMaskB16);
                Reg::Cast<U, bfloat16_t, castTraitBF16toFp4>(x1FP4, x0OneBF16, dataMaskB16);
            } else if constexpr (IsSameType<T, half>::value) {
                Reg::LoadAlign<T, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B16>(
                    x0, x1, xAddr, vlForHalfNumber_ * DIGIT_TWO);
                Reg::Cast<float, bfloat16_t, DBMQ_CAST_BF16_TO_FP32>(
                    scaleForMulZeroFP32, (Reg::RegTensor<bfloat16_t>&)scaleForMulFP16, dataMaskB16);

                Reg::Cast<float, T, castTraitXdtypetoFp32Zero>(x0ZeroFP32, x0, dataMaskB16);
                Reg::Cast<float, T, castTraitXdtypetoFp32One>(x0OneFP32, x0, dataMaskB16);
                Reg::Mul(x0ZeroFP32, scaleForMulZeroFP32, x0ZeroFP32, dataMaskB32);
                Reg::Mul(x0OneFP32, scaleForMulZeroFP32, x0OneFP32, dataMaskB32);

                Reg::Cast<float, T, castTraitXdtypetoFp32Zero>(x1ZeroFP32, x1, dataMaskB16);
                Reg::Cast<float, T, castTraitXdtypetoFp32One>(x1OneFP32, x1, dataMaskB16);
                Reg::Mul(x1ZeroFP32, scaleForMulZeroFP32, x1ZeroFP32, dataMaskB32);
                Reg::Mul(x1OneFP32, scaleForMulZeroFP32, x1OneFP32, dataMaskB32);

                ComputeBF16Odd4Zero(x0ZeroBF16, x0OneBF16, x1ZeroBF16, x1OneBF16, x0ZeroFP32, x0OneFP32, x1ZeroFP32,
                                    x1OneFP32);

                Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>((Reg::RegTensor<uint16_t>&)x0ZeroBF16,
                                                                        (Reg::RegTensor<uint32_t>&)x0ZeroBF16);
                Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>((Reg::RegTensor<uint16_t>&)x0OneBF16,
                                                                        (Reg::RegTensor<uint32_t>&)x0OneBF16);
                Reg::Interleave(x0ZeroBF16, x0OneBF16, x0ZeroBF16, x0OneBF16);

                Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>((Reg::RegTensor<uint16_t>&)x1ZeroBF16,
                                                                        (Reg::RegTensor<uint32_t>&)x1ZeroBF16);
                Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>((Reg::RegTensor<uint16_t>&)x1OneBF16,
                                                                        (Reg::RegTensor<uint32_t>&)x1OneBF16);
                Reg::Interleave(x1ZeroBF16, x1OneBF16, x1ZeroBF16, x1OneBF16);

                Reg::Interleave(x0ZeroBF16, x1ZeroBF16, x0ZeroBF16, x1ZeroBF16);
                Reg::Cast<U, bfloat16_t, castTraitBF16toFp4>(x0FP4, x0ZeroBF16, dataMaskB16);
                Reg::Cast<U, bfloat16_t, castTraitBF16toFp4>(x1FP4, x1ZeroBF16, dataMaskB16);
            } else {
                Reg::LoadAlign<T, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B16>(
                    x0, x1, xAddr, vlForHalfNumber_ * DIGIT_TWO);
                Reg::Mul(x0, x0, (Reg::RegTensor<T>&)scaleForMulFP16, dataMaskB16);
                Reg::Mul(x1, x1, (Reg::RegTensor<T>&)scaleForMulFP16, dataMaskB16);
                Reg::Interleave(x0, x1, x0, x1);
                Reg::Cast<U, T, castTraitBF16toFp4>(x0FP4, x0, dataMaskB16);
                Reg::Cast<U, T, castTraitBF16toFp4>(x1FP4, x1, dataMaskB16);
            }

            // copy to ub
            Reg::StoreAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::StoreDist::DIST_PACK4_B32>(
                y1Addr, (Reg::RegTensor<uint8_t>&)x0FP4, OUT_ELE_NUM_ONE_BLK, dataMaskB8);
            Reg::StoreAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::StoreDist::DIST_PACK4_B32>(
                y1Addr, (Reg::RegTensor<uint8_t>&)x1FP4, OUT_ELE_NUM_ONE_BLK, dataMaskB8);
        }
    }
    return;
}

template <typename T, typename U, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void DynamicBlockMxQuantBase<T, U, roundMode, scaleAlg>::ComputeY1ToFP8(
    uint16_t dataLen, uint16_t blockCount, __ubuf__ T* xAddr, __ubuf__ uint16_t* mxScale1ReciprocalAddr,
    __ubuf__ uint8_t* y1Addr)
{
#ifndef ASCENDC_CPU_DEBUG
    __VEC_SCOPE__
    {
        Reg::MaskReg maskAll = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
        Reg::RegTensor<uint16_t> scaleForMulFP16;
        Reg::RegTensor<float> scaleForMulFP32;
        Reg::RegTensor<T> x0;
        Reg::RegTensor<T> x1;
        Reg::RegTensor<float> x0ZeroFP32;
        Reg::RegTensor<float> x0OneFP32;
        Reg::RegTensor<float> x1ZeroFP32;
        Reg::RegTensor<float> x1OneFP32;
        Reg::RegTensor<U> x0ZeroFP8;
        Reg::RegTensor<U> x0OneFP8;
        Reg::RegTensor<U> x1ZeroFP8;
        Reg::RegTensor<U> x1OneFP8;

        Reg::LoadAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_E2B_B16>(
            scaleForMulFP16, mxScale1ReciprocalAddr, ubBlockSize_ / sizeof(uint16_t));
        for (uint16_t i = 0; i < blockCount; i++) {
            if constexpr (IsSameType<T, float>::value) {
                Reg::LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B32>(
                    x0ZeroFP32, x1ZeroFP32, xAddr, vlForFp32Number_ * DIGIT_TWO);
                Reg::LoadAlign<float, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B32>(
                    x0OneFP32, x1OneFP32, xAddr, vlForFp32Number_ * DIGIT_TWO);
                Reg::DeInterleave(x0ZeroFP32, x0OneFP32, x0ZeroFP32, x0OneFP32);
                Reg::DeInterleave(x1ZeroFP32, x1OneFP32, x1ZeroFP32, x1OneFP32);
                Reg::Cast<float, bfloat16_t, DBMQ_CAST_BF16_TO_FP32>(
                    scaleForMulFP32, (Reg::RegTensor<bfloat16_t>&)scaleForMulFP16, maskAll);
                Reg::Mul(x0ZeroFP32, x0ZeroFP32, scaleForMulFP32, maskAll);
                Reg::Mul(x0OneFP32, x0OneFP32, scaleForMulFP32, maskAll);
                Reg::Mul(x1ZeroFP32, x1ZeroFP32, scaleForMulFP32, maskAll);
                Reg::Mul(x1OneFP32, x1OneFP32, scaleForMulFP32, maskAll);
                Reg::Interleave(x0ZeroFP32, x0OneFP32, x0ZeroFP32, x0OneFP32);
                Reg::Interleave(x1ZeroFP32, x1OneFP32, x1ZeroFP32, x1OneFP32);
                Reg::Interleave(x0ZeroFP32, x1ZeroFP32, x0ZeroFP32, x1ZeroFP32);
                Reg::Interleave(x0OneFP32, x1OneFP32, x0OneFP32, x1OneFP32);
                Reg::Cast<U, float, castTraitFp32toYdtype>(x0ZeroFP8, x0ZeroFP32, maskAll);
                Reg::Cast<U, float, castTraitFp32toYdtype>(x0OneFP8, x1ZeroFP32, maskAll);
                Reg::Cast<U, float, castTraitFp32toYdtype>(x1ZeroFP8, x0OneFP32, maskAll);
                Reg::Cast<U, float, castTraitFp32toYdtype>(x1OneFP8, x1OneFP32, maskAll);
            } else if constexpr (IsSameType<T, half>::value) {
                Reg::LoadAlign<T, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B16>(
                    x0, x1, xAddr, vlForHalfNumber_ * DIGIT_TWO);
                Reg::Cast<float, T, castTraitXdtypetoFp32Zero>(x0ZeroFP32, x0, maskAll);
                Reg::Cast<float, T, castTraitXdtypetoFp32One>(x0OneFP32, x0, maskAll);
                Reg::Cast<float, bfloat16_t, DBMQ_CAST_BF16_TO_FP32>(
                    scaleForMulFP32, (Reg::RegTensor<bfloat16_t>&)scaleForMulFP16, maskAll);
                Reg::Mul(x0ZeroFP32, x0ZeroFP32, scaleForMulFP32, maskAll);
                Reg::Mul(x0OneFP32, x0OneFP32, scaleForMulFP32, maskAll);
                Reg::Interleave(x0ZeroFP32, x0OneFP32, x0ZeroFP32, x0OneFP32);
                Reg::Cast<float, T, castTraitXdtypetoFp32Zero>(x1ZeroFP32, x1, maskAll);
                Reg::Cast<float, T, castTraitXdtypetoFp32One>(x1OneFP32, x1, maskAll);
                Reg::Mul(x1ZeroFP32, x1ZeroFP32, scaleForMulFP32, maskAll);
                Reg::Mul(x1OneFP32, x1OneFP32, scaleForMulFP32, maskAll);
                Reg::Interleave(x1ZeroFP32, x1OneFP32, x1ZeroFP32, x1OneFP32);
                Reg::Interleave(x0ZeroFP32, x1ZeroFP32, x0ZeroFP32, x1ZeroFP32);
                Reg::Interleave(x0OneFP32, x1OneFP32, x0OneFP32, x1OneFP32);
                Reg::Cast<U, float, castTraitFp32toYdtype>(x0ZeroFP8, x0ZeroFP32, maskAll);
                Reg::Cast<U, float, castTraitFp32toYdtype>(x0OneFP8, x1ZeroFP32, maskAll);
                Reg::Cast<U, float, castTraitFp32toYdtype>(x1ZeroFP8, x0OneFP32, maskAll);
                Reg::Cast<U, float, castTraitFp32toYdtype>(x1OneFP8, x1OneFP32, maskAll);
            } else {
                Reg::LoadAlign<T, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B16>(
                    x0, x1, xAddr, vlForHalfNumber_ * DIGIT_TWO);
                Reg::Mul(x0, x0, (Reg::RegTensor<T>&)scaleForMulFP16, maskAll);
                Reg::Mul(x1, x1, (Reg::RegTensor<T>&)scaleForMulFP16, maskAll);
                Reg::Interleave(x0, x1, x0, x1);
                Reg::Cast<float, T, castTraitXdtypetoFp32Zero>(x0ZeroFP32, x0, maskAll);
                Reg::Cast<float, T, castTraitXdtypetoFp32One>(x0OneFP32, x0, maskAll);
                Reg::Interleave(x0ZeroFP32, x0OneFP32, x0ZeroFP32, x0OneFP32);
                Reg::Cast<U, float, castTraitFp32toYdtype>(x0ZeroFP8, x0ZeroFP32, maskAll);
                Reg::Cast<U, float, castTraitFp32toYdtype>(x0OneFP8, x0OneFP32, maskAll);
                Reg::Cast<float, T, castTraitXdtypetoFp32Zero>(x1ZeroFP32, x1, maskAll);
                Reg::Cast<float, T, castTraitXdtypetoFp32One>(x1OneFP32, x1, maskAll);
                Reg::Interleave(x1ZeroFP32, x1OneFP32, x1ZeroFP32, x1OneFP32);
                Reg::Cast<U, float, castTraitFp32toYdtype>(x1ZeroFP8, x1ZeroFP32, maskAll);
                Reg::Cast<U, float, castTraitFp32toYdtype>(x1OneFP8, x1OneFP32, maskAll);
            }
            Reg::StoreAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::StoreDist::DIST_PACK4_B32>(
                y1Addr, (Reg::RegTensor<uint8_t>&)x0ZeroFP8, OUT_ELE_NUM_ONE_BLK, maskAll);
            Reg::StoreAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::StoreDist::DIST_PACK4_B32>(
                y1Addr, (Reg::RegTensor<uint8_t>&)x0OneFP8, OUT_ELE_NUM_ONE_BLK, maskAll);
            Reg::StoreAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::StoreDist::DIST_PACK4_B32>(
                y1Addr, (Reg::RegTensor<uint8_t>&)x1ZeroFP8, OUT_ELE_NUM_ONE_BLK, maskAll);
            Reg::StoreAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::StoreDist::DIST_PACK4_B32>(
                y1Addr, (Reg::RegTensor<uint8_t>&)x1OneFP8, OUT_ELE_NUM_ONE_BLK, maskAll);
        }
    }
#endif // ASCENDC_CPU_DEBUG
    return;
}

template <typename T, typename U, AscendC::RoundMode roundMode, uint64_t scaleAlg>
template <bool isOne>
__aicore__ inline void DynamicBlockMxQuantBase<T, U, roundMode, scaleAlg>::ComputeBF16Odd(
    Reg::RegTensor<bfloat16_t>& dst, Reg::RegTensor<float>& src, Reg::RegTensor<uint32_t>& hiMask,
    Reg::RegTensor<uint32_t>& loMask, Reg::RegTensor<uint32_t>& lsbMask, Reg::RegTensor<uint32_t>& zero,
    Reg::MaskReg& all32)
{
    Reg::RegTensor<uint32_t> keep, discard, odd, rounded;
    Reg::MaskReg inexact;
    Reg::And(keep, (Reg::RegTensor<uint32_t>&)src, hiMask, all32);
    Reg::And(discard, (Reg::RegTensor<uint32_t>&)src, loMask, all32);
    Reg::Compare<uint32_t, CMPMODE::NE>(inexact, discard, zero, all32);
    Reg::Or(odd, keep, lsbMask, all32);
    Reg::Select<uint32_t>(rounded, odd, keep, inexact);
    if constexpr (isOne) {
        Reg::Cast<bfloat16_t, float, DBMQ_CAST_FP32_TO_BF16_ONE>(dst, (Reg::RegTensor<float>&)rounded, all32);
    } else {
        Reg::Cast<bfloat16_t, float, DBMQ_CAST_FP32_TO_BF16_ZERO>(dst, (Reg::RegTensor<float>&)rounded, all32);
    }
}

template <typename T, typename U, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void DynamicBlockMxQuantBase<T, U, roundMode, scaleAlg>::ComputeBF16Odd4(
    Reg::RegTensor<bfloat16_t>& d0, Reg::RegTensor<bfloat16_t>& d1, Reg::RegTensor<bfloat16_t>& d2,
    Reg::RegTensor<bfloat16_t>& d3, Reg::RegTensor<float>& s0, Reg::RegTensor<float>& s1, Reg::RegTensor<float>& s2,
    Reg::RegTensor<float>& s3)
{
    Reg::MaskReg all32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint32_t> hiMask, loMask, lsbMask, zero;
    Reg::Duplicate(hiMask, static_cast<uint32_t>(0xFFFF0000u));
    Reg::Duplicate(loMask, static_cast<uint32_t>(0x0000FFFFu));
    Reg::Duplicate(lsbMask, static_cast<uint32_t>(0x00010000u));
    Reg::Duplicate(zero, static_cast<uint32_t>(0));
    ComputeBF16Odd<false>(d0, s0, hiMask, loMask, lsbMask, zero, all32);
    ComputeBF16Odd<true>(d1, s1, hiMask, loMask, lsbMask, zero, all32);
    ComputeBF16Odd<false>(d2, s2, hiMask, loMask, lsbMask, zero, all32);
    ComputeBF16Odd<true>(d3, s3, hiMask, loMask, lsbMask, zero, all32);
}

template <typename T, typename U, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void DynamicBlockMxQuantBase<T, U, roundMode, scaleAlg>::ComputeBF16Odd4Zero(
    Reg::RegTensor<bfloat16_t>& d0, Reg::RegTensor<bfloat16_t>& d1, Reg::RegTensor<bfloat16_t>& d2,
    Reg::RegTensor<bfloat16_t>& d3, Reg::RegTensor<float>& s0, Reg::RegTensor<float>& s1, Reg::RegTensor<float>& s2,
    Reg::RegTensor<float>& s3)
{
    Reg::MaskReg all32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint32_t> hiMask, loMask, lsbMask, zero;
    Reg::Duplicate(hiMask, static_cast<uint32_t>(0xFFFF0000u));
    Reg::Duplicate(loMask, static_cast<uint32_t>(0x0000FFFFu));
    Reg::Duplicate(lsbMask, static_cast<uint32_t>(0x00010000u));
    Reg::Duplicate(zero, static_cast<uint32_t>(0));
    ComputeBF16Odd<false>(d0, s0, hiMask, loMask, lsbMask, zero, all32);
    ComputeBF16Odd<false>(d1, s1, hiMask, loMask, lsbMask, zero, all32);
    ComputeBF16Odd<false>(d2, s2, hiMask, loMask, lsbMask, zero, all32);
    ComputeBF16Odd<false>(d3, s3, hiMask, loMask, lsbMask, zero, all32);
}

template <typename T, typename U, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void DynamicBlockMxQuantBase<T, U, roundMode, scaleAlg>::Compute(int32_t blockRow, int32_t blockCol,
                                                                                   int32_t blockRowNum,
                                                                                   int32_t blockColNum,
                                                                                   int64_t nowRowBlock)
{
    LocalTensor<T> inLocal = inQueue_.DeQue<T>();
    __ubuf__ T* xLocalAddr = (__ubuf__ T*)inLocal.GetPhyAddr();

    LocalTensor<uint8_t> scale1Local = scale1Queue_.AllocTensor<uint8_t>();
    __ubuf__ uint8_t* scale1LocalAddr = (__ubuf__ uint8_t*)scale1Local.GetPhyAddr();

    LocalTensor<uint8_t> scale2Local = scale2RawBuf_.Get<uint8_t>();
    __ubuf__ uint8_t* scale2LocalAddr = (__ubuf__ uint8_t*)scale2Local.GetPhyAddr();
    LocalTensor<uint8_t> scale2InterleaveLocal = scale2InterleaveQueue_.AllocTensor<uint8_t>();

    LocalTensor<uint8_t> outLocal = outQueue_.AllocTensor<uint8_t>();
    __ubuf__ uint8_t* outLocalAddr = (__ubuf__ uint8_t*)outLocal.GetPhyAddr();

    LocalTensor<uint16_t> mxScaleReciprocalLocal = mxScaleReciprocalBuf_.Get<uint16_t>();
    auto mxScaleReciprocalAddr = (__ubuf__ uint16_t*)mxScaleReciprocalLocal.GetPhyAddr();

    LocalTensor<uint8_t> tempIndexLocal = tempIndexBuf_.Get<uint8_t>();
    auto tempIndexLocalAddr = (__ubuf__ uint8_t*)tempIndexLocal.GetPhyAddr();

    int64_t ubOffset = 0;
    int64_t yOffset = 0;
    int64_t inputColAlign = ubBlockSize_ / sizeof(T);
    int64_t scale1Offset = 0;
    int64_t scale2Offset = 0;
    int64_t scaleReciprocalOffset = 0;

    // yoffset偏移因子，fp4要除2
    int64_t yOffsetFactor = 1;
    if constexpr ((IsSameType<U, fp8_e4m3fn_t>::value) || (IsSameType<U, fp8_e5m2_t>::value)) {
        yOffsetFactor = 1;
    } else {
        // 两个fp4合成一个fp8输出，所以要/2
        yOffsetFactor = 2;
    }

    for (int32_t rowIdx = 0; rowIdx < blockRow; rowIdx++) {
        int64_t tmpBlock = nowRowBlock + rowIdx;
        // 当前block的行数
        int32_t rowBlockSize = 0;

        int32_t row1BlockSize = 0;
        int32_t row2BlockSize = 0;
        if (tmpBlock % singleBatchRowBlockLoopNum_ == singleBatchRowBlockLoopNum_ - 1) {
            rowBlockSize = tailBlockSizeRow_;
            row1BlockSize = tailBlockSizeRow_ < blockSizeRow_ ? tailBlockSizeRow_ : blockSizeRow_;
            row2BlockSize = tailBlockSizeRow_ < blockSizeRow_ ? 0 : tailBlockSizeRow_ - blockSizeRow_;
        } else {
            rowBlockSize = blockH_;
            row1BlockSize = blockSizeRow_;
            row2BlockSize = blockSizeRow_;
        }
        for (int32_t colIdx = 0; colIdx < blockCol; colIdx++) {
            int32_t colBlockSize = colIdx == blockCol - 1 ? blockColNum - colIdx * blockW_ : blockW_;

            if constexpr (scaleAlg == 1) {
                // alg=1（cuBLAS ceil）：所有输入类型都以 fp32 精度求 amax 与 scale
                ComputeScaleFp32(row1BlockSize, colBlockSize, xLocalAddr + ubOffset, scale1LocalAddr + scale1Offset,
                                 scale2LocalAddr + scale2Offset, mxScaleReciprocalAddr + scaleReciprocalOffset,
                                 tempIndexLocalAddr);
            } else if constexpr ((scaleAlg == 2) && (IsSameType<U, fp4x2_e2m1_t>::value)) {
                if constexpr (IsSameType<T, bfloat16_t>::value) {
                    // 0/6/7：bf16 位域快路；6.0~12.0 的其它值：回退 fp32 通用路径（对齐 DynamicMxQuant）
                    if (useDdrFastPath_) {
                        ComputeDdr(row1BlockSize, colBlockSize, xLocalAddr + ubOffset, scale1LocalAddr + scale1Offset,
                                   scale2LocalAddr + scale2Offset, mxScaleReciprocalAddr + scaleReciprocalOffset,
                                   outLocalAddr + yOffset, tempIndexLocalAddr);
                    } else {
                        ComputeScaleFp32(row1BlockSize, colBlockSize, xLocalAddr + ubOffset,
                                         scale1LocalAddr + scale1Offset, scale2LocalAddr + scale2Offset,
                                         mxScaleReciprocalAddr + scaleReciprocalOffset, tempIndexLocalAddr);
                    }
                } else {
                    // fp16 / fp32 统一按 fp32 计算（对齐 DynamicMxQuant 非尾轴模板）
                    ComputeScaleFp32(row1BlockSize, colBlockSize, xLocalAddr + ubOffset, scale1LocalAddr + scale1Offset,
                                     scale2LocalAddr + scale2Offset, mxScaleReciprocalAddr + scaleReciprocalOffset,
                                     tempIndexLocalAddr);
                }
            } else if constexpr (IsSameType<T, float>::value) {
                ComputeScaleFp32(row1BlockSize, colBlockSize, xLocalAddr + ubOffset, scale1LocalAddr + scale1Offset,
                                 scale2LocalAddr + scale2Offset, mxScaleReciprocalAddr + scaleReciprocalOffset,
                                 tempIndexLocalAddr);
            } else {
                // 计算基本块中的第一行的block32*256
                ComputeOcp(row1BlockSize, colBlockSize, xLocalAddr + ubOffset, scale1LocalAddr + scale1Offset,
                           scale2LocalAddr + scale2Offset, mxScaleReciprocalAddr + scaleReciprocalOffset,
                           outLocalAddr + yOffset, tempIndexLocalAddr);
            }

            if constexpr ((IsSameType<U, fp8_e4m3fn_t>::value) || (IsSameType<U, fp8_e5m2_t>::value)) {
                yOffsetFactor = 1;
            } else {
                // 两个fp4合成一个fp8输出，所以要/2
                yOffsetFactor = 2;
            }
            ComputeYVf(colBlockSize, row1BlockSize, xLocalAddr + ubOffset,
                       mxScaleReciprocalAddr + scaleReciprocalOffset, outLocalAddr + yOffset);
            scale1Offset = scale1Offset + row1BlockSize * oneBlockCountB8_;
            scale2Offset = scale2Offset + blockW_;
            ubOffset = ubOffset + row1BlockSize * blockW_;
            scaleReciprocalOffset = scaleReciprocalOffset + oneBlockCountB16_;
            yOffset = yOffset + row1BlockSize * blockW_ / yOffsetFactor;
            if (row2BlockSize == 0) {
                Duplicate<uint8_t>(scale2Local[scale2Offset], (uint8_t)0, blockW_);
                scale2Offset = scale2Offset + blockW_;
            } else {
                if constexpr (scaleAlg == 1) {
                    ComputeScaleFp32(row2BlockSize, colBlockSize, xLocalAddr + ubOffset, scale1LocalAddr + scale1Offset,
                                     scale2LocalAddr + scale2Offset, mxScaleReciprocalAddr + scaleReciprocalOffset,
                                     tempIndexLocalAddr);
                } else if constexpr ((scaleAlg == 2) && (IsSameType<U, fp4x2_e2m1_t>::value)) {
                    if constexpr (IsSameType<T, bfloat16_t>::value) {
                        if (useDdrFastPath_) {
                            ComputeDdr(row2BlockSize, colBlockSize, xLocalAddr + ubOffset,
                                       scale1LocalAddr + scale1Offset, scale2LocalAddr + scale2Offset,
                                       mxScaleReciprocalAddr + scaleReciprocalOffset, outLocalAddr + yOffset,
                                       tempIndexLocalAddr);
                        } else {
                            ComputeScaleFp32(row2BlockSize, colBlockSize, xLocalAddr + ubOffset,
                                             scale1LocalAddr + scale1Offset, scale2LocalAddr + scale2Offset,
                                             mxScaleReciprocalAddr + scaleReciprocalOffset, tempIndexLocalAddr);
                        }
                    } else {
                        ComputeScaleFp32(row2BlockSize, colBlockSize, xLocalAddr + ubOffset,
                                         scale1LocalAddr + scale1Offset, scale2LocalAddr + scale2Offset,
                                         mxScaleReciprocalAddr + scaleReciprocalOffset, tempIndexLocalAddr);
                    }
                } else if constexpr (IsSameType<T, float>::value) {
                    ComputeScaleFp32(row2BlockSize, colBlockSize, xLocalAddr + ubOffset, scale1LocalAddr + scale1Offset,
                                     scale2LocalAddr + scale2Offset, mxScaleReciprocalAddr + scaleReciprocalOffset,
                                     tempIndexLocalAddr);
                } else {
                    ComputeOcp(row2BlockSize, colBlockSize, xLocalAddr + ubOffset, scale1LocalAddr + scale1Offset,
                               scale2LocalAddr + scale2Offset, mxScaleReciprocalAddr + scaleReciprocalOffset,
                               outLocalAddr + yOffset, tempIndexLocalAddr);
                }

                ComputeYVf(colBlockSize, row2BlockSize, xLocalAddr + ubOffset,
                           mxScaleReciprocalAddr + scaleReciprocalOffset, outLocalAddr + yOffset);
                scale1Offset = scale1Offset + row2BlockSize * oneBlockCountB8_;
                scale2Offset = scale2Offset + blockW_;
                ubOffset = ubOffset + row2BlockSize * blockW_;
                scaleReciprocalOffset = scaleReciprocalOffset + oneBlockCountB16_;
                yOffset = yOffset + row2BlockSize * blockW_ / yOffsetFactor;
            }
            // -2轴交织：源数据与交织结果使用独立的UB buffer。
            Interleave(scale2InterleaveLocal[scale2Offset - (DIGIT_TWO * blockW_)],
                       scale2InterleaveLocal[scale2Offset - blockW_], scale2Local[scale2Offset - (DIGIT_TWO * blockW_)],
                       scale2Local[scale2Offset - blockW_], blockW_);
        }
    }

    inQueue_.FreeTensor(inLocal);
    outQueue_.EnQue(outLocal);
    scale1Queue_.EnQue(scale1Local);
    scale2InterleaveQueue_.EnQue(scale2InterleaveLocal);
}

template <typename T, typename U, AscendC::RoundMode roundMode, uint64_t scaleAlg>
__aicore__ inline void DynamicBlockMxQuantBase<T, U, roundMode, scaleAlg>::CopyOut(
    int32_t blockRow, int32_t blockCol, int32_t blockRowNum, int32_t blockColNum, int64_t baseXGmOffset,
    int64_t baseScale1Offset, int64_t baseScale2Offset, int64_t nowRowBlock)
{
    LocalTensor<uint8_t> outLocal = outQueue_.DeQue<uint8_t>();
    LocalTensor<uint8_t> scale1Local = scale1Queue_.DeQue<uint8_t>();
    LocalTensor<uint8_t> scale2InterleaveLocal = scale2InterleaveQueue_.DeQue<uint8_t>();
    // yGm偏移地址
    int64_t outGmOffset = 0;
    // yUb偏移地址
    int64_t outUbOffset = 0;
    // scaleGm偏移地址
    int64_t scale1GmOffset = 0;
    int64_t scale2GmOffset = 0;
    // scaleUb偏移地址
    int64_t scale1UbOffset = 0;
    int32_t rowBlockSize = 0;
    int64_t outGmRowOffset = 0;
    int64_t outScale1GmRowOffset = 0;
    int64_t outScale1UbRowOffset = 0;
    uint32_t outBlockLen = 0;
    int64_t srcStride = 0;
    int64_t dstStride = 0;
    int64_t yOffset = 0;
    for (int32_t rowIdx = 0; rowIdx < blockRow; rowIdx++) {
        int64_t tmpBlock = nowRowBlock + rowIdx;
        if (tmpBlock % singleBatchRowBlockLoopNum_ == singleBatchRowBlockLoopNum_ - 1) {
            rowBlockSize = tailBlockSizeRow_;
        } else {
            rowBlockSize = blockH_;
        }

        for (int32_t colIdx = 0; colIdx < blockCol; colIdx++) {
            outGmOffset = baseXGmOffset + outGmRowOffset + colIdx * blockW_;
            scale1UbOffset = (outScale1UbRowOffset * blockCol + rowBlockSize * colIdx) * ubBlockSize_;
            scale1GmOffset = baseScale1Offset + outScale1GmRowOffset + colIdx * blockW_ / blockSizeCol_;
            int32_t colBlockSize = colIdx == blockCol - 1 ? blockColNum - colIdx * blockW_ : blockW_;
            if constexpr (IsSameType<U, fp4x2_e2m1_t>::value || IsSameType<U, fp4x2_e1m2_t>::value) {
                outBlockLen = colBlockSize / DIGIT_TWO * sizeof(uint8_t);
                srcStride = ((blockW_ - colBlockSize) / DIGIT_TWO * sizeof(uint8_t) / ubBlockSize_);
                dstStride = (colNum_ - colBlockSize) / DIGIT_TWO * sizeof(uint8_t);
                yOffset = outGmOffset / DIGIT_TWO;
            } else {
                outBlockLen = colBlockSize * sizeof(uint8_t);
                srcStride = ((blockW_ - colBlockSize) * sizeof(uint8_t) / ubBlockSize_);
                dstStride = (colNum_ - colBlockSize) * sizeof(uint8_t);
                yOffset = outGmOffset;
            }

            uint32_t scale1OutLen = ops::CeilAlign(static_cast<int64_t>(colBlockSize), blockSizeCol_ * DIGIT_TWO) /
                                    blockSizeCol_;
            DataCopyExtParams scale1CopyParams = {static_cast<uint16_t>(rowBlockSize),
                                                  static_cast<uint32_t>(scale1OutLen), 0, colScaleNum_ - scale1OutLen,
                                                  0};
            DataCopyPad(mxScale1Gm_[scale1GmOffset], scale1Local[scale1UbOffset], scale1CopyParams);

            DataCopyExtParams outCopyParams = {static_cast<uint16_t>(rowBlockSize), static_cast<uint32_t>(outBlockLen),
                                               srcStride, static_cast<int64_t>(dstStride), 0};

            DataCopyPad(yGm_[yOffset], outLocal[outUbOffset], outCopyParams);
            if constexpr ((IsSameType<U, fp8_e4m3fn_t>::value) || (IsSameType<U, fp8_e5m2_t>::value)) {
                outUbOffset = outUbOffset + rowBlockSize * blockW_;
            } else {
                // 两个fp4合成一个fp8输出，所以要/2
                outUbOffset = outUbOffset + rowBlockSize * blockW_ / 2;
            }
        }

        outGmRowOffset = outGmRowOffset + rowBlockSize * colNum_;
        outScale1GmRowOffset = outScale1GmRowOffset + rowBlockSize * colScaleNum_;
        outScale1UbRowOffset = outScale1UbRowOffset + rowBlockSize;
    }

    uint32_t scale2SrcStride = DIGIT_TWO * ops::CeilDiv(static_cast<int64_t>(blockW_), ubBlockSize_) -
                               ops::CeilDiv(static_cast<int64_t>(DIGIT_TWO * blockColNum), ubBlockSize_);

    DataCopyExtParams scale2CopyParams = {static_cast<uint16_t>(blockRow),
                                          static_cast<uint32_t>(blockColNum * DIGIT_TWO), scale2SrcStride,
                                          DIGIT_TWO * (colNum_ - blockColNum), 0};
    DataCopyPad(mxScale2Gm_[baseScale2Offset], scale2InterleaveLocal, scale2CopyParams);

    outQueue_.FreeTensor(outLocal);
    scale1Queue_.FreeTensor(scale1Local);
    scale2InterleaveQueue_.FreeTensor(scale2InterleaveLocal);
}

} // namespace DynamicBlockMxQuant

#endif // DYNAMIC_BLOCK_MX_QUANT_BASE_H
