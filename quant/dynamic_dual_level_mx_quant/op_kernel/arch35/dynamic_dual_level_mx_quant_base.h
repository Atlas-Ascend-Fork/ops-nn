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
 * \file dynamic_dual_level_mx_quant_base.h
 * \brief
 */

#ifndef DYNAMIC_DUAL_LEVEL_MX_QUANT_BASE_H
#define DYNAMIC_DUAL_LEVEL_MX_QUANT_BASE_H

#define FLOAT_OVERFLOW_MODE_CTRL 60

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "../inc/platform.h"
#include "../inc/kernel_utils.h"
#include "dynamic_dual_level_mx_quant_struct.h"
#include "dynamic_dual_level_mx_quant_tiling_data.h"

namespace DynamicDualLevelMxQuant {
using namespace AscendC;

// Preserve FP32 subnormal operands while normalizing BF16 blocks before OCP quantization.
constexpr Reg::DivSpecificMode DUAL_LEVEL_DIV_NO_FTZ = {Reg::MaskMergeMode::ZEROING, false,
                                                        DivAlgo::PRECISION_0ULP_FTZ_FALSE};
constexpr int64_t DB_BUFFER = 2;
constexpr int64_t DIGIT_TWO = 2;
constexpr int64_t DIGIT_EIGHT = 8;
constexpr int64_t DIGIT_32 = 32;
constexpr int64_t DIGIT_64 = 64;
constexpr int64_t DIGIT_128 = 128;
constexpr int64_t DIGIT_256 = 256;
constexpr int64_t DIGIT_384 = 384;
constexpr uint16_t ABS_FOR_UINT16 = 0x7fff;
constexpr uint16_t NAN_CUSTOMIZATION = 0x7f81;     // 0111 1111 1000 0001
constexpr uint16_t NAN_FOR_FP8_E8M0 = 0x00ff;      // 0000 0000 1111 1111
constexpr uint16_t SPECIAL_EXP_THRESHOLD = 0x0040; // 0000 0000 0100 0000
constexpr int16_t SHR_NUM_FOR_BF16 = 7;
constexpr uint16_t FP4_E2M1_BF16_MAX_EXP = 0x0100;
constexpr uint16_t BF16_EXP_BIAS = 0x7f00;        // 0111 1111 0000 0000
constexpr uint32_t FP4_E2M1_MAX = 0x3e2aaaab;     // 1/6的float32表示 6是E2M1所能表示的最大值
constexpr uint16_t INF_FOR_BF16 = 0x7f80;         // 0111 1111 1000 0000
constexpr uint16_t INF_FOR_FP16 = 0x7c00;         // 0111 1100 0000 0000
constexpr uint32_t INVALID_FOR_FP32 = 0x00800000; // 0000 0000 1000 0000 2^(-126)
constexpr uint32_t MAX_EXP_FOR_FP32 = 0x7f800000;
constexpr int32_t FP32_BIAS = 127;
constexpr int32_t FP32_BIAS_NEG = -127;
constexpr int32_t NEG_ONE = -1;
constexpr int32_t NEG_ZERO = 0x80000000;
constexpr int16_t SHR_NUM_FOR_FP32 = 23;

// 向上取整算法相关常量 (scaleAlg=1, ceil向上取整 / scaleAlg=2, DynamicDtypeRange)
constexpr uint32_t MAN_MASK_FLOAT = 0x007fffff;       // FP32尾数掩码 (23位尾数)
constexpr uint32_t NUMBER_ZERO_U32 = 0x00000000;      // uint32零常量
constexpr uint32_t NUMBER_TWO_FIVE_FOUR = 0x000000fe; // 254, FP32指数上界
constexpr uint32_t NUMBER_HALF_U32 = 0x00400000;      // FP32尾数的一半 (2^22)
// DynamicDtypeRange默认算法相关常量 (scaleAlg=2, dstTypeMax=6/7)
constexpr uint16_t ADD_VALUE_FOR_BF16_MAN1 = 0x003f; // dstTypeMax=6时BF16尾数进位值
constexpr uint16_t ADD_VALUE_FOR_BF16_MAN2 = 0x001f; // dstTypeMax=7时BF16尾数进位值
constexpr float DST_TYPE_MAX_SIX = 6.0f;
constexpr float DST_TYPE_MAX_SEVEN = 7.0f;

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale>
class DynamicDualLevelMxQuantBase {
public:
    __aicore__ inline DynamicDualLevelMxQuantBase(const DynamicDualLevelMxQuantTilingData* tilingData, TPipe* pipe)
        : tilingData_(tilingData), pipe_(pipe){};
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR smooth_scale, GM_ADDR y, GM_ADDR level0_scale, GM_ADDR level1_scale);
    __aicore__ inline void Process();

private:
    __aicore__ inline void InitParams();
    __aicore__ inline void ProcessOneLoop(int64_t xGmAddr, int64_t smoothScaleGmAddr, int64_t level0ScaleGmOffset,
                                          int64_t level1ScaleGmOffset, int64_t inBlockLen, int64_t inBurst);
    __aicore__ inline void CopyOut(int64_t yGmAddr, int64_t level0ScaleGmAddr, int64_t level1ScaleGmAddr,
                                   int64_t outBlockLen, int64_t outBurst);
    __aicore__ inline void CopyIn(int64_t xGmAddr, int64_t inBlockLen, int64_t inBurst);
    __aicore__ inline void CopySmoothScale(int64_t smoothScaleGmAddr, int64_t inBlockLen);
    __aicore__ inline void ComputeAll(int64_t dataLen, int64_t inBurst);
    static __simd_vf__ inline void ComputeSmoothScaleLevel0Quant(int64_t LoopNum, __ubuf__ xDtype* xUbAddr,
                                                                 __ubuf__ xDtype* smoothScaleUbAddr,
                                                                 __ubuf__ xDtype* xTmpUbAddr,
                                                                 __ubuf__ float* level0ScaleUbAddr,
                                                                 int64_t blockSizeRow);
    static __simd_callee__ inline void CalcXTmp(__ubuf__ xDtype* xTmpUbAddr, Reg::RegTensor<float> level0ScaleReg,
                                                Reg::RegTensor<xDtype> xReg, Reg::RegTensor<float>& xZeroFP32,
                                                Reg::RegTensor<float>& xOneFP32);
    static __simd_vf__ inline void ComputeLevel1Scale(int64_t loopNum, __ubuf__ xDtype* xTmpUbAddr,
                                                      __ubuf__ uint8_t* level1ScaleUbAddr,
                                                      __ubuf__ uint16_t* level1ScaleReciprocalUbAddr);
    // ceil向上取整算法 (scaleAlg=1)
    static __simd_vf__ inline void ComputeLevel1ScaleCeilAlg(int64_t loopNum, __ubuf__ xDtype* xTmpUbAddr,
                                                             __ubuf__ uint8_t* level1ScaleUbAddr,
                                                             __ubuf__ uint16_t* level1ScaleReciprocalUbAddr,
                                                             float invDstTypeMax);
    // DynamicDtypeRange默认算法 (scaleAlg=2, dstTypeMax=6/7)
    static __simd_vf__ inline void ComputeLevel1ScaleDynamicDefault(int64_t loopNum, __ubuf__ xDtype* xTmpUbAddr,
                                                                    __ubuf__ uint8_t* level1ScaleUbAddr,
                                                                    __ubuf__ uint16_t* level1ScaleReciprocalUbAddr,
                                                                    uint16_t addValueBit);
    // DynamicDtypeRange自定义算法 (scaleAlg=2, 用户指定max_value)
    static __simd_vf__ inline void ComputeLevel1ScaleDynamic(int64_t loopNum, __ubuf__ xDtype* xTmpUbAddr,
                                                             __ubuf__ uint8_t* level1ScaleUbAddr,
                                                             __ubuf__ uint16_t* level1ScaleReciprocalUbAddr,
                                                             float invDstTypeMax);
    static __simd_vf__ inline void ComputeY(int64_t loopNum, __ubuf__ xDtype* xTmpUbAddr, __ubuf__ uint8_t* yAddr,
                                            __ubuf__ uint16_t* level1ScaleReciprocalUbAddr);
    static __simd_callee__ inline void ComputeFP4FromHalf(Reg::RegTensor<float>& Reg);

protected:
    static constexpr Reg::CastTrait castTraitXdtypetoFp32Zero = {
        Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait castTraitXdtypetoFp32One = {
        Reg::RegLayout::ONE, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::UNKNOWN};
    static constexpr Reg::CastTrait castTraitHalf2BF16 = {Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN,
                                                          Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_TRUNC};
    static constexpr Reg::CastTrait castTraitHalf2BF16Rint = {
        Reg::RegLayout::UNKNOWN, Reg::SatMode::UNKNOWN, Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};
    static constexpr Reg::CastTrait castTraitBF16toFp4 = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                          Reg::MaskMergeMode::ZEROING, roundMode};
    static constexpr Reg::CastTrait castTraitFp32toBF16 = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                                           Reg::MaskMergeMode::ZEROING, AscendC::RoundMode::CAST_RINT};

private:
    // tiling data
    const DynamicDualLevelMxQuantTilingData* tilingData_{};

    // pipe & queue & buf
    TPipe* pipe_;
    TQue<QuePosition::VECIN, DB_BUFFER> inQueue;
    TQue<QuePosition::VECIN, DB_BUFFER> smoothScaleQueue;
    TQue<QuePosition::VECOUT, DB_BUFFER> outQueue;
    TQue<QuePosition::VECOUT, DB_BUFFER> outScaleQueue;
    TBuf<TPosition::VECCALC> xTmpBuf;
    TBuf<TPosition::VECCALC> level1ScaleReciprocalBuf;

    // gm
    GlobalTensor<xDtype> xGm_;
    GlobalTensor<xDtype> smoothScaleGm_;
    GlobalTensor<uint8_t> yGm_;
    GlobalTensor<float> level0ScaleGm_;
    GlobalTensor<uint8_t> level1ScaleGm_;

    int64_t blockIdx_ = 0;
    int64_t ubFactor_ = 0;
    int64_t blockSizeCol_ = 0;
    int64_t blockSizeRow_ = 0;
    int64_t rowBlockNum_ = 0;
    int64_t colBlockNum_ = 0;
    int64_t rowTileNum_ = 0;
    int64_t colTileNum_ = 0;
    int64_t curRowBlockNum_ = 0;
    int64_t curColBlockNum_ = 0;
    int64_t curRowLoopNum_ = 0;
    int64_t curColLoopNum_ = 0;
    int64_t curRowTileSize_ = 0;
    int64_t level1BlockRowNum_ = 0;
    int64_t isRowTail_ = 0;
    int64_t isColTail_ = 0;
    int64_t scaleAlg_ = 0;
    float dstTypeMax_ = 0.0f;
    float invDstTypeMax_ = 0.0f;
    uint16_t addValueBit_ = 0;

    int64_t xBufferSize_ = 0;
    int64_t smoothScaleBufferSize_ = 0;
    int64_t yBufferSize_ = 0;
    int64_t level0ScaleBufferSize_ = 0;
    int64_t level1ScaleBufferSize_ = 0;
    int64_t xTmpBufferSize_ = 0;
    int64_t level1ScaleReciprocalBufferSize_ = 0;

    static constexpr int64_t vlForHalfNumber_ = platform::GetVRegSize() / sizeof(uint16_t);
    static constexpr int64_t vlForFloatNumber_ = platform::GetVRegSize() / sizeof(uint32_t);
    static constexpr int64_t UBBlockSize_ = platform::GetUbBlockSize();
};

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale>
__aicore__ inline void DynamicDualLevelMxQuantBase<xDtype, roundMode, needSmoothScale>::Init(
    GM_ADDR x, GM_ADDR smooth_scale, GM_ADDR y, GM_ADDR level0Scale, GM_ADDR level1Scale)
{
#if (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
    AscendC::SetCtrlSpr<FLOAT_OVERFLOW_MODE_CTRL, FLOAT_OVERFLOW_MODE_CTRL>(0);
#endif
    // init block params
    InitParams();

    xGm_.SetGlobalBuffer((__gm__ xDtype*)(x));
    smoothScaleGm_.SetGlobalBuffer((__gm__ xDtype*)(smooth_scale));
    yGm_.SetGlobalBuffer((__gm__ uint8_t*)(y));
    level0ScaleGm_.SetGlobalBuffer((__gm__ float*)(level0Scale));
    level1ScaleGm_.SetGlobalBuffer((__gm__ uint8_t*)(level1Scale));

    xBufferSize_ = ubFactor_ * blockSizeCol_ * blockSizeRow_ * sizeof(xDtype);
    smoothScaleBufferSize_ = ubFactor_ * blockSizeCol_ * blockSizeRow_ * sizeof(xDtype);
    // y 为fp4_e2m1, 两个元素看成一个uint8搬出
    yBufferSize_ = ubFactor_ * blockSizeCol_ * blockSizeRow_ / DIGIT_TWO;

    level0ScaleBufferSize_ = ubFactor_ * blockSizeCol_ * UBBlockSize_;
    level1ScaleBufferSize_ = ubFactor_ * blockSizeCol_ * UBBlockSize_;

    xTmpBufferSize_ = ubFactor_ * blockSizeCol_ * blockSizeRow_ * sizeof(xDtype);
    level1ScaleReciprocalBufferSize_ = ubFactor_ * blockSizeCol_ * UBBlockSize_;

    pipe_->InitBuffer(inQueue, DB_BUFFER, xBufferSize_);
    if constexpr (needSmoothScale) {
        pipe_->InitBuffer(smoothScaleQueue, DB_BUFFER, smoothScaleBufferSize_);
    }
    pipe_->InitBuffer(outQueue, DB_BUFFER, yBufferSize_);
    pipe_->InitBuffer(outScaleQueue, DB_BUFFER, level0ScaleBufferSize_ + level1ScaleBufferSize_);
    pipe_->InitBuffer(xTmpBuf, xTmpBufferSize_);
    pipe_->InitBuffer(level1ScaleReciprocalBuf, level1ScaleReciprocalBufferSize_);
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale>
__aicore__ inline void DynamicDualLevelMxQuantBase<xDtype, roundMode, needSmoothScale>::InitParams()
{
    blockIdx_ = GetBlockIdx();

    // ub 计算长度
    ubFactor_ = tilingData_->ubFactor;
    // 量化基本块大小 1*512
    blockSizeCol_ = tilingData_->blockSizeCol;
    blockSizeRow_ = tilingData_->blockSizeRow;
    // 行、列方向基本块数
    rowBlockNum_ = tilingData_->rowBlockNum;
    colBlockNum_ = tilingData_->colBlockNum;
    // 行、列方向切分块数
    rowTileNum_ = tilingData_->rowTileNum;
    colTileNum_ = tilingData_->colTileNum;
    // 单行level1ScaleBlock个数，用于偏移计算
    level1BlockRowNum_ = ops::CeilDiv(tilingData_->rowSize, DIGIT_64) * DIGIT_TWO;

    // level1_scale计算算法参数
    scaleAlg_ = tilingData_->scaleAlg;
    dstTypeMax_ = tilingData_->dstTypeMax;
    invDstTypeMax_ = tilingData_->invDstTypeMax;
    if (dstTypeMax_ == DST_TYPE_MAX_SIX) {
        addValueBit_ = ADD_VALUE_FOR_BF16_MAN1;
    } else if (dstTypeMax_ == DST_TYPE_MAX_SEVEN) {
        addValueBit_ = ADD_VALUE_FOR_BF16_MAN2;
    }

    isRowTail_ = blockIdx_ % rowTileNum_ == (rowTileNum_ - 1);
    isColTail_ = blockIdx_ / rowTileNum_ == (colTileNum_ - 1);
    // 当前核计算数据块行、列大小
    if (isRowTail_) {
        curRowBlockNum_ = tilingData_->tailTileRowBlockNum;
        curRowLoopNum_ = tilingData_->tailTileRowLoopNum;
        curRowTileSize_ = tilingData_->tailTileRowSize;
    } else {
        curRowBlockNum_ = tilingData_->normalTileRowBlockNum;
        curRowLoopNum_ = tilingData_->normalTileRowLoopNum;
        curRowTileSize_ = tilingData_->normalTileRowSize;
    }

    if (isColTail_) {
        curColBlockNum_ = tilingData_->tailTileColBlockNum;
        curColLoopNum_ = tilingData_->tailTileColLoopNum;
    } else {
        curColBlockNum_ = tilingData_->normalTileColBlockNum;
        curColLoopNum_ = tilingData_->normalTileColLoopNum;
    }
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale>
__aicore__ inline void DynamicDualLevelMxQuantBase<xDtype, roundMode, needSmoothScale>::Process()
{
    if (blockIdx_ >= tilingData_->usedCoreNum) {
        return;
    }
    // 行列索引
    int64_t colIndex = blockIdx_ / rowTileNum_;
    int64_t rowIndex = blockIdx_ % rowTileNum_;
    // 单次UB处理 数据块个数
    int64_t normalBurst = 0;
    int64_t tailBurst = 0;
    // 单次UB处理 数据块长度
    int64_t normalBlockLen = 0;
    int64_t tailBlockLen = 0;
    // 输入输出gm偏移，y偏移同x
    int64_t xGmOffset = 0;
    int64_t smoothScaleGmOffset = 0;
    int64_t level0ScaleGmOffset = 0;
    int64_t level1ScaleGmOffset = 0;
    // 本核计算起始地址
    int64_t xGmAddr = colIndex * tilingData_->normalTileColBlockNum * tilingData_->rowSize +
                      rowIndex * tilingData_->normalTileRowBlockNum * blockSizeRow_;
    int64_t smoothScaleGmAddr = rowIndex * tilingData_->normalTileRowBlockNum * blockSizeRow_;

    int64_t level0ScaleGmAddr = colIndex * tilingData_->normalTileColBlockNum * tilingData_->rowBlockNum +
                                rowIndex * tilingData_->normalTileRowBlockNum;

    int64_t level1ScaleGmAddr = colIndex * tilingData_->normalTileColBlockNum * level1BlockRowNum_ +
                                rowIndex * ops::CeilDiv(tilingData_->normalTileRowSize, tilingData_->level1BlockSize);

    if (tilingData_->copyMethod) {
        // 单行长度较大，分多次搬入ub计算
        for (int64_t i = 0; i < curColLoopNum_; i++) {
            // 均衡搬入，存在多尾块场景，计算正常块与尾块个数
            int64_t headRowLoopNum = curRowBlockNum_ % curRowLoopNum_ == 0 ? curRowLoopNum_ - 1 :
                                                                             curRowBlockNum_ % curRowLoopNum_;
            int64_t tailRowLoopNum = curRowBlockNum_ % curRowLoopNum_ == 0 ?
                                         0 :
                                         (curRowLoopNum_ - curRowBlockNum_ % curRowLoopNum_ - 1);
            normalBlockLen = ops::CeilDiv(curRowBlockNum_, curRowLoopNum_) * blockSizeRow_;
            tailBlockLen = normalBlockLen - blockSizeRow_;
            // 该场景仅搬一块
            normalBurst = 1;
            for (int64_t j = 0; j < headRowLoopNum; j++) {
                // 正常块场景
                xGmOffset = i * tilingData_->rowSize + j * normalBlockLen;
                smoothScaleGmOffset = j * normalBlockLen;
                level0ScaleGmOffset = i * tilingData_->rowBlockNum + j * (normalBlockLen / blockSizeRow_);
                level1ScaleGmOffset = i * level1BlockRowNum_ + j * (normalBlockLen / DIGIT_32);
                ProcessOneLoop(xGmAddr + xGmOffset, smoothScaleGmAddr + smoothScaleGmOffset,
                               level0ScaleGmAddr + level0ScaleGmOffset, level1ScaleGmAddr + level1ScaleGmOffset,
                               normalBlockLen, normalBurst);
            }
            for (int64_t j = 0; j < tailRowLoopNum; j++) {
                // 对齐尾块场景
                xGmOffset = i * tilingData_->rowSize + headRowLoopNum * normalBlockLen + j * tailBlockLen;
                smoothScaleGmOffset = headRowLoopNum * normalBlockLen + j * tailBlockLen;
                level0ScaleGmOffset = i * tilingData_->rowBlockNum + headRowLoopNum * (normalBlockLen / blockSizeRow_) +
                                      j * (tailBlockLen / blockSizeRow_);
                level1ScaleGmOffset = i * level1BlockRowNum_ + headRowLoopNum * (normalBlockLen / DIGIT_32) +
                                      j * (tailBlockLen / DIGIT_32);
                ProcessOneLoop(xGmAddr + xGmOffset, smoothScaleGmAddr + smoothScaleGmOffset,
                               level0ScaleGmAddr + level0ScaleGmOffset, level1ScaleGmAddr + level1ScaleGmOffset,
                               tailBlockLen, normalBurst);
            }
            // 非对齐尾块
            xGmOffset = i * tilingData_->rowSize + headRowLoopNum * normalBlockLen + tailRowLoopNum * tailBlockLen;
            smoothScaleGmOffset = headRowLoopNum * normalBlockLen + tailRowLoopNum * tailBlockLen;
            level0ScaleGmOffset = i * tilingData_->rowBlockNum + headRowLoopNum * (normalBlockLen / blockSizeRow_) +
                                  tailRowLoopNum * (tailBlockLen / blockSizeRow_);
            level1ScaleGmOffset = i * level1BlockRowNum_ + headRowLoopNum * (normalBlockLen / DIGIT_32) +
                                  tailRowLoopNum * (tailBlockLen / DIGIT_32);
            ProcessOneLoop(xGmAddr + xGmOffset, smoothScaleGmAddr + smoothScaleGmOffset,
                           level0ScaleGmAddr + level0ScaleGmOffset, level1ScaleGmAddr + level1ScaleGmOffset,
                           curRowTileSize_ - headRowLoopNum * normalBlockLen - tailRowLoopNum * tailBlockLen,
                           normalBurst);
        }
    } else {
        // 单行长度较小，单次多行搬入UB计算
        // 均衡搬入，同上
        int64_t headColLoopNum = curColBlockNum_ % curColLoopNum_ == 0 ? curColLoopNum_ :
                                                                         curColBlockNum_ % curColLoopNum_;
        normalBurst = ops::CeilDiv(curColBlockNum_, curColLoopNum_);
        tailBurst = normalBurst - 1;
        // 该场景搬入数据块长度固定
        normalBlockLen = curRowTileSize_;
        for (int64_t i = 0; i < headColLoopNum; i++) {
            // 正常块
            xGmOffset = i * normalBurst * tilingData_->rowSize;
            level0ScaleGmOffset = i * normalBurst * tilingData_->rowBlockNum;
            level1ScaleGmOffset = i * normalBurst * level1BlockRowNum_;
            ProcessOneLoop(xGmAddr + xGmOffset, smoothScaleGmAddr, level0ScaleGmAddr + level0ScaleGmOffset,
                           level1ScaleGmAddr + level1ScaleGmOffset, normalBlockLen, normalBurst);
        }
        for (int64_t i = headColLoopNum; i < curColLoopNum_; i++) {
            // 尾块
            xGmOffset = headColLoopNum * normalBurst * tilingData_->rowSize +
                        (i - headColLoopNum) * tailBurst * tilingData_->rowSize;
            level0ScaleGmOffset = headColLoopNum * normalBurst * tilingData_->rowBlockNum +
                                  (i - headColLoopNum) * tailBurst * tilingData_->rowBlockNum;
            level1ScaleGmOffset = headColLoopNum * normalBurst * level1BlockRowNum_ +
                                  (i - headColLoopNum) * tailBurst * level1BlockRowNum_;
            ProcessOneLoop(xGmAddr + xGmOffset, smoothScaleGmAddr, level0ScaleGmAddr + level0ScaleGmOffset,
                           level1ScaleGmAddr + level1ScaleGmOffset, normalBlockLen, tailBurst);
        }
    }
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale>
__aicore__ inline void DynamicDualLevelMxQuantBase<xDtype, roundMode, needSmoothScale>::ProcessOneLoop(
    int64_t xGmAddr, int64_t smoothScaleGmAddr, int64_t level0ScaleGmAddr, int64_t level1ScaleGmAddr, int64_t dataLen,
    int64_t inBurst)
{
    CopyIn(xGmAddr, dataLen, inBurst);
    if constexpr (needSmoothScale) {
        CopySmoothScale(smoothScaleGmAddr, dataLen);
    }
    ComputeAll(dataLen, inBurst);
    CopyOut(xGmAddr, level0ScaleGmAddr, level1ScaleGmAddr, dataLen, inBurst);
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale>
__aicore__ inline void DynamicDualLevelMxQuantBase<xDtype, roundMode, needSmoothScale>::CopyIn(int64_t xGmAddr,
                                                                                               int64_t dataLen,
                                                                                               int64_t inBurst)
{
    int64_t rightPadding = ops::CeilAlign(static_cast<int64_t>(dataLen * sizeof(xDtype)), UBBlockSize_) /
                               sizeof(xDtype) -
                           dataLen;
    int64_t srcStride = tilingData_->copyMethod ? 0 : (tilingData_->rowSize - curRowTileSize_);
    int64_t dstStride = (ops::CeilAlign(dataLen, blockSizeRow_) - dataLen) * sizeof(xDtype) / UBBlockSize_;

    DataCopyExtParams copyInParams = {static_cast<uint16_t>(inBurst), static_cast<uint32_t>(dataLen * sizeof(xDtype)),
                                      static_cast<uint32_t>(srcStride * sizeof(xDtype)),
                                      static_cast<uint32_t>(dstStride), static_cast<uint32_t>(0)};
    DataCopyPadExtParams<xDtype> padParams{true, 0, static_cast<uint8_t>(rightPadding), 0};

    LocalTensor<xDtype> xLocal = inQueue.AllocTensor<xDtype>();
    if (isRowTail_ && dataLen % blockSizeRow_ != 0) {
        // 非对齐尾块计算时，提前填充0
        Duplicate<xDtype>(xLocal, static_cast<xDtype>(0), xBufferSize_ / sizeof(xDtype));
        event_t eventIDVToMTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(eventIDVToMTE2);
        WaitFlag<HardEvent::V_MTE2>(eventIDVToMTE2);
    }
    DataCopyPad(xLocal, xGm_[xGmAddr], copyInParams, padParams);
    inQueue.EnQue(xLocal);
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale>
__aicore__ inline void DynamicDualLevelMxQuantBase<xDtype, roundMode, needSmoothScale>::CopySmoothScale(
    int64_t smoothScaleGmAddr, int64_t dataLen)
{
    int64_t rightPadding = ops::CeilAlign(static_cast<int64_t>(dataLen * sizeof(xDtype)), UBBlockSize_) /
                               sizeof(xDtype) -
                           dataLen;
    int64_t srcStride = tilingData_->copyMethod ? 0 : (tilingData_->rowSize - curRowTileSize_);
    int64_t dstStride = (ops::CeilAlign(dataLen, blockSizeRow_) - dataLen) * sizeof(xDtype) / UBBlockSize_;

    DataCopyExtParams copyInParams = {static_cast<uint16_t>(1), static_cast<uint32_t>(dataLen * sizeof(xDtype)),
                                      static_cast<uint32_t>(srcStride * sizeof(xDtype)),
                                      static_cast<uint32_t>(dstStride), static_cast<uint32_t>(0)};
    DataCopyPadExtParams<xDtype> padParams{true, 0, static_cast<uint8_t>(rightPadding), 0};

    LocalTensor<xDtype> smoothScaleLocal = smoothScaleQueue.AllocTensor<xDtype>();
    if (isRowTail_ && dataLen % blockSizeRow_ != 0) {
        // 非对齐尾块计算时，提前填充0
        Duplicate<xDtype>(smoothScaleLocal, static_cast<xDtype>(0), smoothScaleBufferSize_ / sizeof(xDtype));
        event_t eventIDVToMTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(eventIDVToMTE2);
        WaitFlag<HardEvent::V_MTE2>(eventIDVToMTE2);
    }
    DataCopyPad(smoothScaleLocal, smoothScaleGm_[smoothScaleGmAddr], copyInParams, padParams);
    smoothScaleQueue.EnQue(smoothScaleLocal);
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale>
__aicore__ inline void DynamicDualLevelMxQuantBase<xDtype, roundMode, needSmoothScale>::ComputeAll(int64_t dataLen,
                                                                                                   int64_t inBurst)
{
    LocalTensor<xDtype> x = inQueue.DeQue<xDtype>();
    LocalTensor<xDtype> smoothScale;
    if constexpr (needSmoothScale) {
        smoothScale = smoothScaleQueue.DeQue<xDtype>();
    }
    LocalTensor<uint8_t> outScale = outScaleQueue.AllocTensor<uint8_t>();
    LocalTensor<float> level0Scale = outScale.ReinterpretCast<float>();
    LocalTensor<uint8_t> level1Scale = outScale[level0ScaleBufferSize_];
    LocalTensor<uint8_t> y = outQueue.AllocTensor<uint8_t>();
    LocalTensor<xDtype> xTmp = xTmpBuf.Get<xDtype>();
    LocalTensor<uint16_t> level1ScaleReciprocal = level1ScaleReciprocalBuf.Get<uint16_t>();

    auto xUbAddr = (__ubuf__ xDtype*)x.GetPhyAddr();
    __ubuf__ xDtype* smoothScaleUbAddr{};
    if constexpr (needSmoothScale) {
        smoothScaleUbAddr = (__ubuf__ xDtype*)smoothScale.GetPhyAddr();
    }
    auto yUbAddr = (__ubuf__ uint8_t*)y.GetPhyAddr();
    auto level0ScaleUbAddr = (__ubuf__ float*)level0Scale.GetPhyAddr();
    auto level1ScaleUbAddr = (__ubuf__ uint8_t*)level1Scale.GetPhyAddr();
    auto xTmpUbAddr = (__ubuf__ xDtype*)xTmp.GetPhyAddr();
    auto level1ScaleReciprocalUbAddr = (__ubuf__ uint16_t*)level1ScaleReciprocal.GetPhyAddr();

    int64_t xUbOffset = 0;
    int64_t yUbOffset = 0;
    int64_t level0ScaleUbOffset = 0;
    int64_t level1ScaleUbOffset = 0;
    int64_t level1ScaleReciprocalUbOffset = 0;
    int64_t xTmpUbOffset = 0;

    int64_t rowLoopNum = ops::CeilDiv(dataLen, blockSizeRow_);

    for (int64_t i = 0; i < inBurst; i++) {
        // 以行为单位计算
        xUbOffset = i * ops::CeilAlign(dataLen, blockSizeRow_);
        yUbOffset = xUbOffset / DIGIT_TWO;
        level0ScaleUbOffset = i * ops::CeilAlign(rowLoopNum, DIGIT_EIGHT);
        level1ScaleUbOffset = i * ops::CeilAlign(ops::CeilDiv(dataLen, DIGIT_32), DIGIT_32);
        level1ScaleReciprocalUbOffset = i * rowLoopNum * UBBlockSize_ / sizeof(bfloat16_t) * DIGIT_TWO;
        xTmpUbOffset = xUbOffset;
        ComputeSmoothScaleLevel0Quant(rowLoopNum, xUbAddr + xUbOffset, smoothScaleUbAddr, xTmpUbAddr + xTmpUbOffset,
                                      level0ScaleUbAddr + level0ScaleUbOffset, blockSizeRow_);
        if (scaleAlg_ == 1) {
            ComputeLevel1ScaleCeilAlg(rowLoopNum * DIGIT_TWO, xTmpUbAddr + xTmpUbOffset,
                                      level1ScaleUbAddr + level1ScaleUbOffset,
                                      level1ScaleReciprocalUbAddr + level1ScaleReciprocalUbOffset,
                                      invDstTypeMax_); // 256
        } else if (scaleAlg_ == 2) {
            if (dstTypeMax_ == DST_TYPE_MAX_SIX || dstTypeMax_ == DST_TYPE_MAX_SEVEN) {
                ComputeLevel1ScaleDynamicDefault(rowLoopNum * DIGIT_TWO, xTmpUbAddr + xTmpUbOffset,
                                                 level1ScaleUbAddr + level1ScaleUbOffset,
                                                 level1ScaleReciprocalUbAddr + level1ScaleReciprocalUbOffset,
                                                 addValueBit_); // 256
            } else {
                ComputeLevel1ScaleDynamic(rowLoopNum * DIGIT_TWO, xTmpUbAddr + xTmpUbOffset,
                                          level1ScaleUbAddr + level1ScaleUbOffset,
                                          level1ScaleReciprocalUbAddr + level1ScaleReciprocalUbOffset,
                                          invDstTypeMax_); // 256
            }
        } else {
            ComputeLevel1Scale(rowLoopNum * DIGIT_TWO, xTmpUbAddr + xTmpUbOffset,
                               level1ScaleUbAddr + level1ScaleUbOffset,
                               level1ScaleReciprocalUbAddr + level1ScaleReciprocalUbOffset); // 256
        }
        ComputeY(rowLoopNum * DIGIT_TWO, xTmpUbAddr + xTmpUbOffset, yUbAddr + yUbOffset,
                 level1ScaleReciprocalUbAddr + level1ScaleReciprocalUbOffset); // 256
    }

    outScaleQueue.EnQue(outScale);
    outQueue.EnQue(y);
    inQueue.FreeTensor(x);
    if constexpr (needSmoothScale) {
        smoothScaleQueue.FreeTensor(smoothScale);
    }
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale>
__simd_vf__ inline void DynamicDualLevelMxQuantBase<xDtype, roundMode, needSmoothScale>::ComputeSmoothScaleLevel0Quant(
    int64_t loopNum, __ubuf__ xDtype* xUbAddr, __ubuf__ xDtype* smoothScaleUbAddr, __ubuf__ xDtype* xTmpUbAddr,
    __ubuf__ float* level0ScaleUbAddr, int64_t blockSizeRow)
{
    Reg::RegTensor<xDtype> x0, x1, x2, x3;
    Reg::RegTensor<xDtype> smoothScale0, smoothScale1, smoothScale2, smoothScale3;
    Reg::RegTensor<uint16_t> absX0, absX1, absX2, absX3;
    Reg::RegTensor<float> level0Scale;
    Reg::RegTensor<float> x0ZeroFP32, x1ZeroFP32, x2ZeroFP32, x3ZeroFP32;
    Reg::RegTensor<float> x0OneFP32, x1OneFP32, x2OneFP32, x3OneFP32;

    Reg::RegTensor<uint32_t> yMaxExp, invalidData;
    Reg::RegTensor<uint16_t> absForX, infForX, zero;
    Reg::MaskReg infMask, invalidDataMask;
    Reg::MaskReg maskAll16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskAll32 = Reg::CreateMask<float, Reg::MaskPattern::ALL>();
    Reg::UnalignRegForStore ureg;

    Reg::Duplicate(yMaxExp, FP4_E2M1_MAX);
    Reg::Duplicate(absForX, ABS_FOR_UINT16);
    Reg::Duplicate(infForX, INF_FOR_BF16);
    Reg::Duplicate(invalidData, INVALID_FOR_FP32);
    Reg::Duplicate(zero, 0);
    if constexpr (IsSameType<xDtype, half>::value) {
        Reg::Duplicate(infForX, INF_FOR_FP16);
    } else {
        Reg::Duplicate(infForX, INF_FOR_BF16);
    }

    for (uint16_t j = 0; j < static_cast<uint16_t>(loopNum); j++) {
        Reg::LoadAlign<xDtype, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_NORM>(x0, xUbAddr,
                                                                                             vlForHalfNumber_);
        Reg::LoadAlign<xDtype, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_NORM>(x1, xUbAddr,
                                                                                             vlForHalfNumber_);
        Reg::LoadAlign<xDtype, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_NORM>(x2, xUbAddr,
                                                                                             vlForHalfNumber_);
        Reg::LoadAlign<xDtype, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_NORM>(x3, xUbAddr,
                                                                                             vlForHalfNumber_);
        if constexpr (needSmoothScale) {
            Reg::LoadAlign<xDtype, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_NORM>(
                smoothScale0, smoothScaleUbAddr, vlForHalfNumber_);
            Reg::LoadAlign<xDtype, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_NORM>(
                smoothScale1, smoothScaleUbAddr, vlForHalfNumber_);
            Reg::LoadAlign<xDtype, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_NORM>(
                smoothScale2, smoothScaleUbAddr, vlForHalfNumber_);
            Reg::LoadAlign<xDtype, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_NORM>(
                smoothScale3, smoothScaleUbAddr, vlForHalfNumber_);
            Reg::Mul(x0, x0, smoothScale0, maskAll16);
            Reg::Mul(x1, x1, smoothScale1, maskAll16);
            Reg::Mul(x2, x2, smoothScale2, maskAll16);
            Reg::Mul(x3, x3, smoothScale3, maskAll16);
        }
        Reg::And(absX0, (AscendC::Reg::RegTensor<uint16_t>&)x0, absForX, maskAll16);
        Reg::And(absX1, (AscendC::Reg::RegTensor<uint16_t>&)x1, absForX, maskAll16);
        Reg::And(absX2, (AscendC::Reg::RegTensor<uint16_t>&)x2, absForX, maskAll16);
        Reg::And(absX3, (AscendC::Reg::RegTensor<uint16_t>&)x3, absForX, maskAll16);
        // inf/nan不参与计算，将对应位置填充0
        Reg::Compare<uint16_t, CMPMODE::GE>(infMask, absX0, infForX, maskAll16);
        Reg::Select<uint16_t>(absX0, zero, absX0, infMask);
        Reg::Compare<uint16_t, CMPMODE::GE>(infMask, absX1, infForX, maskAll16);
        Reg::Select<uint16_t>(absX1, zero, absX1, infMask);
        Reg::Compare<uint16_t, CMPMODE::GE>(infMask, absX2, infForX, maskAll16);
        Reg::Select<uint16_t>(absX2, zero, absX2, infMask);
        Reg::Compare<uint16_t, CMPMODE::GE>(infMask, absX3, infForX, maskAll16);
        Reg::Select<uint16_t>(absX3, zero, absX3, infMask);

        Reg::Max(absX0, absX0, absX1, maskAll16);
        Reg::Max(absX2, absX2, absX3, maskAll16);
        Reg::Max(absX0, absX0, absX2, maskAll16);
        Reg::Reduce<Reg::ReduceType::MAX>(absX0, absX0, maskAll16);

        Reg::Cast<float, xDtype, castTraitXdtypetoFp32Zero>(level0Scale, (AscendC::Reg::RegTensor<xDtype>&)absX0,
                                                            maskAll16);
        Reg::Mul(level0Scale, level0Scale, (AscendC::Reg::RegTensor<float>&)yMaxExp, maskAll32);
        // 当level0_scale是subnormal时，直接赋0
        Reg::Compare<uint32_t, CMPMODE::LT>(invalidDataMask, (AscendC::Reg::RegTensor<uint32_t>&)level0Scale,
                                            invalidData, maskAll32);
        Reg::Select<float>(level0Scale, (AscendC::Reg::RegTensor<float>&)(zero), level0Scale, invalidDataMask);

        // 输出1个值,非对齐搬出
        Reg::StoreUnAlign<float, Reg::PostLiteral::POST_MODE_UPDATE>(level0ScaleUbAddr, level0Scale, ureg,
                                                                     static_cast<uint32_t>(1));

        Reg::Duplicate(level0Scale, level0Scale, maskAll32);

        // fp32类型，一次计算128个元素，共四次
        CalcXTmp(xTmpUbAddr + j * blockSizeRow, level0Scale, x0, x0ZeroFP32, x0OneFP32);
        CalcXTmp(xTmpUbAddr + j * blockSizeRow + DIGIT_128, level0Scale, x1, x1ZeroFP32, x1OneFP32);
        CalcXTmp(xTmpUbAddr + j * blockSizeRow + DIGIT_256, level0Scale, x2, x2ZeroFP32, x2OneFP32);
        CalcXTmp(xTmpUbAddr + j * blockSizeRow + DIGIT_384, level0Scale, x3, x3ZeroFP32, x3OneFP32);
    }
    Reg::StoreUnAlignPost<float, Reg::PostLiteral::POST_MODE_UPDATE>(level0ScaleUbAddr, ureg, static_cast<int32_t>(0));
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale>
__simd_callee__ inline void DynamicDualLevelMxQuantBase<xDtype, roundMode, needSmoothScale>::CalcXTmp(
    __ubuf__ xDtype* xTmpUbAddr, Reg::RegTensor<float> level0ScaleReg, Reg::RegTensor<xDtype> xReg,
    Reg::RegTensor<float>& xZeroFP32, Reg::RegTensor<float>& xOneFP32)
{
    Reg::RegTensor<xDtype> xZero;
    Reg::RegTensor<xDtype> xOne;
    Reg::RegTensor<xDtype> zero;

    Reg::MaskReg zeroMask;
    Reg::MaskReg maskAll16 = Reg::CreateMask<xDtype, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskAll32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::Duplicate(zero, 0);
    // 输入是0，输出直接设置0，否则出现 0/0=nan
    Reg::Compare<xDtype, CMPMODE::EQ>(zeroMask, xReg, zero, maskAll16);
    // cast to float for blockQuant
    Reg::Cast<float, xDtype, castTraitXdtypetoFp32Zero>(xZeroFP32, xReg, maskAll16);
    Reg::Cast<float, xDtype, castTraitXdtypetoFp32One>(xOneFP32, xReg, maskAll16);

    Reg::Div<float, &DUAL_LEVEL_DIV_NO_FTZ>(xZeroFP32, xZeroFP32, level0ScaleReg, maskAll32);
    Reg::Div<float, &DUAL_LEVEL_DIV_NO_FTZ>(xOneFP32, xOneFP32, level0ScaleReg, maskAll32);
    // cast to xDtype for mxQuant
    Reg::Cast<xDtype, float, castTraitFp32toBF16>(xZero, xZeroFP32, maskAll32);
    Reg::Cast<xDtype, float, castTraitFp32toBF16>(xOne, xOneFP32, maskAll32);

    Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>((Reg::RegTensor<uint16_t>&)xZero,
                                                            (Reg::RegTensor<uint32_t>&)xZero);
    Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>((Reg::RegTensor<uint16_t>&)xOne,
                                                            (Reg::RegTensor<uint32_t>&)xOne);

    Reg::Interleave(xZero, xOne, xZero, xOne);
    Reg::Select<xDtype>(xZero, xReg, xZero, zeroMask);

    // 连续搬出128个float32的xTmp
    Reg::StoreAlign(xTmpUbAddr, xZero, maskAll16);
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale>
__simd_vf__ inline void DynamicDualLevelMxQuantBase<xDtype, roundMode, needSmoothScale>::ComputeLevel1Scale(
    int64_t loopNum, __ubuf__ xDtype* xTmpUbAddr, __ubuf__ uint8_t* level1ScaleUbAddr,
    __ubuf__ uint16_t* level1ScaleReciprocalUbAddr)
{
    Reg::RegTensor<xDtype> xTmp0;
    Reg::RegTensor<xDtype> xTmp1;
    Reg::RegTensor<bfloat16_t> xTmp0BF16;
    Reg::RegTensor<bfloat16_t> xTmp1BF16;
    Reg::RegTensor<uint16_t> xTmp0ExpBF16;
    Reg::RegTensor<uint16_t> xTmp1ExpBF16;
    Reg::RegTensor<uint16_t> xTmp0ExpFP16;
    Reg::RegTensor<uint16_t> xTmp1ExpFP16;
    Reg::RegTensor<uint16_t> absMask;
    Reg::RegTensor<uint16_t> xTmp0AbsBits;
    Reg::RegTensor<uint16_t> xTmp1AbsBits;
    Reg::RegTensor<uint16_t> absMax;

    Reg::RegTensor<uint16_t> expMaskBF16;
    Reg::RegTensor<uint16_t> expMaskFP16;
    Reg::RegTensor<uint16_t> yMaxExp;
    Reg::RegTensor<uint16_t> nanE8M0;
    Reg::RegTensor<uint16_t> biasE8M0;
    Reg::RegTensor<uint16_t> zero;
    Reg::RegTensor<uint16_t> nanBF16;
    Reg::RegTensor<uint16_t> specialExp;
    Reg::RegTensor<uint16_t> mxScale1B16;
    Reg::RegTensor<uint8_t> mxScale1B8;
    Reg::RegTensor<uint16_t> reversedShareExp1;

    Reg::MaskReg infMask;
    Reg::MaskReg zeroMask;
    Reg::MaskReg invalidDataMask;
    Reg::MaskReg infNanDataMask0;
    Reg::MaskReg infNanDataMask1;
    Reg::MaskReg maskAll16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskAll32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskReduceB8 = Reg::CreateMask<uint8_t, Reg::MaskPattern::VL8>();
    Reg::MaskReg maskReduceB16 = Reg::CreateMask<uint8_t, Reg::MaskPattern::VL16>();

    Reg::Duplicate(expMaskBF16, INF_FOR_BF16);
    Reg::Duplicate(expMaskFP16, INF_FOR_FP16);
    Reg::Duplicate(absMask, ABS_FOR_UINT16);
    Reg::Duplicate(yMaxExp, FP4_E2M1_BF16_MAX_EXP);
    Reg::Duplicate(nanE8M0, NAN_FOR_FP8_E8M0);
    Reg::Duplicate(biasE8M0, BF16_EXP_BIAS);
    Reg::Duplicate(zero, 0);
    Reg::Duplicate(nanBF16, NAN_CUSTOMIZATION);
    Reg::Duplicate(specialExp, SPECIAL_EXP_THRESHOLD);

    for (uint16_t i = 0; i < static_cast<uint16_t>(loopNum); i++) {
        // 交织搬运，一次搬256个B16
        Reg::LoadAlign<xDtype, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B16>(
            xTmp0, xTmp1, xTmpUbAddr, vlForHalfNumber_ * DIGIT_TWO);
        // A nonzero subnormal has zero exponent bits; use the original value bits to detect an all-zero block.
        Reg::And(xTmp0AbsBits, (Reg::RegTensor<uint16_t>&)xTmp0, absMask, maskAll16);
        Reg::And(xTmp1AbsBits, (Reg::RegTensor<uint16_t>&)xTmp1, absMask, maskAll16);
        Reg::Max(absMax, xTmp0AbsBits, xTmp1AbsBits, maskAll16);
        Reg::ReduceDataBlock<Reg::ReduceType::MAX>(absMax, absMax, maskAll16);

        if constexpr (IsSameType<xDtype, half>::value) {
            // 提取指数位
            Reg::And(xTmp0ExpFP16, (Reg::RegTensor<uint16_t>&)xTmp0, expMaskFP16, maskAll16);
            Reg::And(xTmp1ExpFP16, (Reg::RegTensor<uint16_t>&)xTmp1, expMaskFP16, maskAll16);
            // 比较INF/NAN数据
            Reg::Compare<uint16_t, CMPMODE::NE>(infNanDataMask0, xTmp0ExpFP16, expMaskFP16, maskAll16);
            Reg::Compare<uint16_t, CMPMODE::NE>(infNanDataMask1, xTmp1ExpFP16, expMaskFP16, maskAll16);
            // 原始数据转成bf16
            Reg::Cast<bfloat16_t, xDtype, castTraitHalf2BF16>(xTmp0BF16, xTmp0, maskAll16);
            Reg::Cast<bfloat16_t, xDtype, castTraitHalf2BF16>(xTmp1BF16, xTmp1, maskAll16);
            // 提取指数位
            Reg::And(xTmp0ExpBF16, (Reg::RegTensor<uint16_t>&)xTmp0BF16, expMaskBF16, maskAll16);
            Reg::And(xTmp1ExpBF16, (Reg::RegTensor<uint16_t>&)xTmp1BF16, expMaskBF16, maskAll16);
            // 选择数据，INF/NAN数据时设成BF的INF/NAN
            Reg::Select<uint16_t>(xTmp0ExpBF16, xTmp0ExpBF16, expMaskBF16, infNanDataMask0);
            Reg::Select<uint16_t>(xTmp1ExpBF16, xTmp1ExpBF16, expMaskBF16, infNanDataMask1);
        } else {
            // 提取指数位
            Reg::And(xTmp0ExpBF16, (Reg::RegTensor<uint16_t>&)xTmp0, expMaskBF16, maskAll16);
            Reg::And(xTmp1ExpBF16, (Reg::RegTensor<uint16_t>&)xTmp1, expMaskBF16, maskAll16);
        }
        // 计算奇偶位置最大值，相当于计算原始相邻两个数据的最大值
        Reg::Max(xTmp0ExpBF16, xTmp1ExpBF16, xTmp0ExpBF16, maskAll16);
        // ReduceMax一个block，即16个数，配合上一步，可以计算出每32个数的最大值，一共256/32个
        Reg::ReduceDataBlock<Reg::ReduceType::MAX>(xTmp0ExpBF16, xTmp0ExpBF16, maskAll16);

        // 计算-1轴的scale和1/scale
        // inf/nan值单独处理，结果为E8M0的nan
        Reg::Compare<uint16_t, CMPMODE::NE>(infMask, xTmp0ExpBF16, expMaskBF16, maskAll16);
        // 0值单独处理，结果为0
        Reg::Compare<uint16_t, CMPMODE::NE>(zeroMask, absMax, zero, maskAll16);
        // 指数位不足被量化类型的ele_max时，为subnormal场景，结果为0
        Reg::Compare<uint16_t, CMPMODE::LE>(invalidDataMask, xTmp0ExpBF16, yMaxExp, maskAll16);
        Reg::Select<uint16_t>(xTmp0ExpBF16, yMaxExp, xTmp0ExpBF16, invalidDataMask);
        // 指数位减去expMax，按照BF16的格式处理，例：E2M1的expMax为2，即需要减去0 000000010 0000000
        Reg::Sub(xTmp0ExpBF16, xTmp0ExpBF16, yMaxExp, maskAll16);
        // 右移7位，BF16的指数位移到了末8位
        Reg::ShiftRights(mxScale1B16, xTmp0ExpBF16, SHR_NUM_FOR_BF16, maskAll16);
        Reg::Select<uint16_t>(mxScale1B16, mxScale1B16, nanE8M0, infMask);
        Reg::Select<uint16_t>(mxScale1B16, mxScale1B16, zero, zeroMask);
        // 搬出 256/32 个scale(uint8_t)
        Reg::Pack<uint8_t, uint16_t, Reg::HighLowPart::LOWEST>(mxScale1B8, mxScale1B16);

        // 采用非对齐搬出
        Reg::UnalignRegForStore ureg;
        Reg::StoreUnAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE>(level1ScaleUbAddr, mxScale1B8, ureg,
                                                                       static_cast<uint32_t>(DIGIT_EIGHT));
        Reg::StoreUnAlignPost<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE>(level1ScaleUbAddr, ureg,
                                                                           static_cast<int32_t>(0));

        // 公式中的1/X
        // 只有在E1M2时，yMaxExp=0，xTmp0ExpBF16可能会等于biasE8M0
        Reg::Compare<uint16_t, CMPMODE::EQ>(invalidDataMask, xTmp0ExpBF16, biasE8M0, maskAll16);
        Reg::Sub(reversedShareExp1, biasE8M0, xTmp0ExpBF16, maskAll16);
        Reg::Select<uint16_t>(reversedShareExp1, reversedShareExp1, nanBF16, infMask);
        Reg::Select<uint16_t>(reversedShareExp1, reversedShareExp1, zero, zeroMask);
        Reg::Select<uint16_t>(reversedShareExp1, specialExp, reversedShareExp1, invalidDataMask);
        // 搬出8位1/scale，占一个UBBlock方便后续取值计算
        Reg::StoreAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(level1ScaleReciprocalUbAddr, reversedShareExp1,
                                                                      UBBlockSize_ / sizeof(uint16_t), maskReduceB16);
    }
}

// ceil向上取整算法 (scaleAlg=1)：S = Amax / Amax(DType)，对指数向上取整
// 参考dynamic_mx_quant_with_dual_axis的ComputeScaleCeilAlg实现
template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale>
__simd_vf__ inline void DynamicDualLevelMxQuantBase<xDtype, roundMode, needSmoothScale>::ComputeLevel1ScaleCeilAlg(
    int64_t loopNum, __ubuf__ xDtype* xTmpUbAddr, __ubuf__ uint8_t* level1ScaleUbAddr,
    __ubuf__ uint16_t* level1ScaleReciprocalUbAddr, float invDstTypeMax)
{
    Reg::RegTensor<xDtype> xTmp0;
    Reg::RegTensor<xDtype> xTmp1;
    Reg::RegTensor<uint16_t> absX0;
    Reg::RegTensor<uint16_t> absX1;
    Reg::RegTensor<uint16_t> absMaxDim1;
    Reg::RegTensor<uint16_t> zeroB16;

    Reg::RegTensor<float> maxFP32;
    Reg::RegTensor<float> invMaxFP32;
    Reg::RegTensor<uint32_t> expFP32;
    Reg::RegTensor<uint32_t> manFP32;
    Reg::RegTensor<uint32_t> expPlusOne;

    Reg::RegTensor<uint16_t> scaleB16;
    Reg::RegTensor<uint16_t> scaleBF16;
    Reg::RegTensor<uint8_t> scaleB8;
    Reg::RegTensor<uint16_t> reversedShareExp;

    Reg::RegTensor<uint16_t> absMask;
    Reg::RegTensor<uint32_t> manMaskFP32;
    Reg::RegTensor<uint16_t> biasE8M0;
    Reg::RegTensor<uint16_t> nanBF16;
    Reg::RegTensor<uint16_t> specialExp;
    Reg::RegTensor<uint16_t> maxEleBF16;

    Reg::MaskReg p0;
    Reg::MaskReg p1;
    Reg::MaskReg infMask;
    Reg::MaskReg invalidDataMask;
    Reg::MaskReg maskAll16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskAll32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskReduceB16 = Reg::CreateMask<uint8_t, Reg::MaskPattern::VL16>();

    Reg::Duplicate(absMask, ABS_FOR_UINT16);
    Reg::Duplicate(invMaxFP32, invDstTypeMax);
    Reg::Duplicate(manMaskFP32, MAN_MASK_FLOAT);
    Reg::Duplicate(biasE8M0, BF16_EXP_BIAS);
    Reg::Duplicate(nanBF16, NAN_CUSTOMIZATION);
    Reg::Duplicate(specialExp, SPECIAL_EXP_THRESHOLD);
    Reg::Duplicate(maxEleBF16, INF_FOR_BF16);
    Reg::Duplicate(zeroB16, 0);

    for (uint16_t i = 0; i < static_cast<uint16_t>(loopNum); i++) {
        Reg::LoadAlign<xDtype, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B16>(
            xTmp0, xTmp1, xTmpUbAddr, vlForHalfNumber_ * DIGIT_TWO);

        Reg::And(absX0, (Reg::RegTensor<uint16_t>&)xTmp0, absMask, maskAll16);
        Reg::And(absX1, (Reg::RegTensor<uint16_t>&)xTmp1, absMask, maskAll16);
        Reg::Max(absMaxDim1, absX0, absX1, maskAll16);
        Reg::ReduceDataBlock<Reg::ReduceType::MAX>(absMaxDim1, absMaxDim1, maskAll16);

        // 与0交织，使8个max紧凑排列，Cast Zero一次取出全部有效值
        Reg::Interleave(absMaxDim1, zeroB16, absMaxDim1, zeroB16);
        Reg::Cast<float, xDtype, castTraitXdtypetoFp32Zero>(maxFP32, (Reg::RegTensor<xDtype>&)absMaxDim1, maskAll16);
        // S = Amax / Amax(DType)
        Reg::Mul(maxFP32, maxFP32, invMaxFP32, maskAll32);
        Reg::ShiftRights(expFP32, (Reg::RegTensor<uint32_t>&)maxFP32, SHR_NUM_FOR_FP32, maskAll32);
        Reg::And(manFP32, (Reg::RegTensor<uint32_t>&)maxFP32, manMaskFP32, maskAll32);
        // 条件舍入: normal场景 (exp>0 && exp<254 && man>0) → exp+1
        Reg::Compares<uint32_t, CMPMODE::GT>(p0, expFP32, NUMBER_ZERO_U32, maskAll32);
        Reg::Compares<uint32_t, CMPMODE::LT>(p0, expFP32, NUMBER_TWO_FIVE_FOUR, p0);
        Reg::Compares<uint32_t, CMPMODE::GT>(p0, manFP32, NUMBER_ZERO_U32, p0);
        // 条件舍入: subnormal场景 (exp==0 && man>HALF) → exp+1
        Reg::Compares<uint32_t, CMPMODE::EQ>(p1, expFP32, NUMBER_ZERO_U32, maskAll32);
        Reg::Compares<uint32_t, CMPMODE::GT>(p1, manFP32, NUMBER_HALF_U32, p1);
        Reg::Or(p0, p0, p1, maskAll32);
        Reg::Adds(expPlusOne, expFP32, 1, maskAll32);
        Reg::Select(manFP32, expPlusOne, expFP32, p0);
        Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(scaleB16, manFP32);
        // 左移7位定位到BF16指数域，用于计算1/scale
        Reg::ShiftLefts(scaleBF16, scaleB16, SHR_NUM_FOR_BF16, maskAll16);
        Reg::Pack<uint8_t, uint16_t, Reg::HighLowPart::LOWEST>(scaleB8, scaleB16);

        Reg::UnalignRegForStore ureg;
        Reg::StoreUnAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE>(level1ScaleUbAddr, scaleB8, ureg,
                                                                       static_cast<uint32_t>(DIGIT_EIGHT));
        Reg::StoreUnAlignPost<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE>(level1ScaleUbAddr, ureg,
                                                                           static_cast<int32_t>(0));

        // 计算1/scale
        Reg::Compare<uint16_t, CMPMODE::NE>(infMask, scaleBF16, maxEleBF16, maskAll16);
        Reg::Compare<uint16_t, CMPMODE::EQ>(invalidDataMask, scaleBF16, biasE8M0, maskAll16);
        Reg::Sub(reversedShareExp, biasE8M0, scaleBF16, maskAll16);
        Reg::Select<uint16_t>(reversedShareExp, reversedShareExp, nanBF16, infMask);
        Reg::Select<uint16_t>(reversedShareExp, specialExp, reversedShareExp, invalidDataMask);
        Reg::StoreAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(level1ScaleReciprocalUbAddr, reversedShareExp,
                                                                      UBBlockSize_ / sizeof(uint16_t), maskReduceB16);
        // 恢复zeroB16 (Interleave会修改dst1)
        Reg::Duplicate(zeroB16, 0);
    }
}

// DynamicDtypeRange默认算法 (scaleAlg=2, dstTypeMax=6/7)：BF16绝对值 + addValueBit进位取指数
// 参考dynamic_mx_quant_with_dual_axis的ComputeScaleDynamicDefault实现
template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale>
__simd_vf__ inline void
DynamicDualLevelMxQuantBase<xDtype, roundMode, needSmoothScale>::ComputeLevel1ScaleDynamicDefault(
    int64_t loopNum, __ubuf__ xDtype* xTmpUbAddr, __ubuf__ uint8_t* level1ScaleUbAddr,
    __ubuf__ uint16_t* level1ScaleReciprocalUbAddr, uint16_t addValueBit)
{
    Reg::RegTensor<xDtype> xTmp0;
    Reg::RegTensor<xDtype> xTmp1;
    Reg::RegTensor<bfloat16_t> xTmp0BF16;
    Reg::RegTensor<bfloat16_t> xTmp1BF16;
    Reg::RegTensor<uint16_t> absVal0;
    Reg::RegTensor<uint16_t> absVal1;
    Reg::RegTensor<uint16_t> absMaxDim1;
    Reg::RegTensor<uint16_t> expOnly;
    Reg::RegTensor<uint16_t> addedVal;
    Reg::RegTensor<uint16_t> sharedExp;
    Reg::RegTensor<uint16_t> scaleValue;
    Reg::RegTensor<uint8_t> scaleB8;
    Reg::RegTensor<uint16_t> reversedShareExp;

    Reg::RegTensor<uint16_t> absMask;
    Reg::RegTensor<uint16_t> expMaskBF16;
    Reg::RegTensor<uint16_t> expMaskFP16;
    Reg::RegTensor<uint16_t> addValue;
    Reg::RegTensor<uint16_t> maxExpValue;
    Reg::RegTensor<uint16_t> nanE8M0;
    Reg::RegTensor<uint16_t> biasE8M0;
    Reg::RegTensor<uint16_t> zero;
    Reg::RegTensor<uint16_t> nanBF16;
    Reg::RegTensor<uint16_t> specialExp;

    Reg::MaskReg infMask;
    Reg::MaskReg zeroMask;
    Reg::MaskReg invalidDataMask;
    Reg::MaskReg infNanDataMask0;
    Reg::MaskReg infNanDataMask1;
    Reg::MaskReg maskAll16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskReduceB16 = Reg::CreateMask<uint8_t, Reg::MaskPattern::VL16>();

    Reg::Duplicate(absMask, ABS_FOR_UINT16);
    Reg::Duplicate(expMaskBF16, INF_FOR_BF16);
    Reg::Duplicate(expMaskFP16, INF_FOR_FP16);
    Reg::Duplicate(addValue, addValueBit);
    Reg::Duplicate(maxExpValue, FP4_E2M1_BF16_MAX_EXP);
    Reg::Duplicate(nanE8M0, NAN_FOR_FP8_E8M0);
    Reg::Duplicate(biasE8M0, BF16_EXP_BIAS);
    Reg::Duplicate(zero, 0);
    Reg::Duplicate(nanBF16, NAN_CUSTOMIZATION);
    Reg::Duplicate(specialExp, SPECIAL_EXP_THRESHOLD);

    for (uint16_t i = 0; i < static_cast<uint16_t>(loopNum); i++) {
        Reg::LoadAlign<xDtype, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B16>(
            xTmp0, xTmp1, xTmpUbAddr, vlForHalfNumber_ * DIGIT_TWO);

        if constexpr (IsSameType<xDtype, half>::value) {
            Reg::And(expOnly, (Reg::RegTensor<uint16_t>&)xTmp0, expMaskFP16, maskAll16);
            Reg::Compare<uint16_t, CMPMODE::NE>(infNanDataMask0, expOnly, expMaskFP16, maskAll16);
            Reg::And(expOnly, (Reg::RegTensor<uint16_t>&)xTmp1, expMaskFP16, maskAll16);
            Reg::Compare<uint16_t, CMPMODE::NE>(infNanDataMask1, expOnly, expMaskFP16, maskAll16);
            Reg::Cast<bfloat16_t, xDtype, castTraitHalf2BF16Rint>(xTmp0BF16, xTmp0, maskAll16);
            Reg::Cast<bfloat16_t, xDtype, castTraitHalf2BF16Rint>(xTmp1BF16, xTmp1, maskAll16);
            Reg::And(absVal0, (Reg::RegTensor<uint16_t>&)xTmp0BF16, absMask, maskAll16);
            Reg::And(absVal1, (Reg::RegTensor<uint16_t>&)xTmp1BF16, absMask, maskAll16);
            Reg::Select<uint16_t>(absVal0, absVal0, expMaskBF16, infNanDataMask0);
            Reg::Select<uint16_t>(absVal1, absVal1, expMaskBF16, infNanDataMask1);
        } else {
            Reg::And(absVal0, (Reg::RegTensor<uint16_t>&)xTmp0, absMask, maskAll16);
            Reg::And(absVal1, (Reg::RegTensor<uint16_t>&)xTmp1, absMask, maskAll16);
        }

        Reg::Max(absMaxDim1, absVal0, absVal1, maskAll16);
        Reg::ReduceDataBlock<Reg::ReduceType::MAX>(absMaxDim1, absMaxDim1, maskAll16);

        Reg::And(expOnly, absMaxDim1, expMaskBF16, maskAll16);
        Reg::Compare<uint16_t, CMPMODE::NE>(infMask, expOnly, expMaskBF16, maskAll16);
        Reg::Compare<uint16_t, CMPMODE::NE>(zeroMask, expOnly, zero, maskAll16);
        Reg::Compare<uint16_t, CMPMODE::LT>(invalidDataMask, expOnly, maxExpValue, maskAll16);

        Reg::Add(addedVal, absMaxDim1, addValue, maskAll16);
        Reg::And(addedVal, addedVal, expMaskBF16, maskAll16);
        Reg::Select<uint16_t>(addedVal, maxExpValue, addedVal, invalidDataMask);
        Reg::Sub(sharedExp, addedVal, maxExpValue, maskAll16);
        Reg::ShiftRights(scaleValue, sharedExp, SHR_NUM_FOR_BF16, maskAll16);
        Reg::Select<uint16_t>(scaleValue, scaleValue, nanE8M0, infMask);
        Reg::Select<uint16_t>(scaleValue, scaleValue, zero, zeroMask);

        Reg::Pack<uint8_t, uint16_t, Reg::HighLowPart::LOWEST>(scaleB8, scaleValue);
        Reg::UnalignRegForStore ureg;
        Reg::StoreUnAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE>(level1ScaleUbAddr, scaleB8, ureg,
                                                                       static_cast<uint32_t>(DIGIT_EIGHT));
        Reg::StoreUnAlignPost<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE>(level1ScaleUbAddr, ureg,
                                                                           static_cast<int32_t>(0));

        Reg::Compare<uint16_t, CMPMODE::EQ>(invalidDataMask, sharedExp, biasE8M0, maskAll16);
        Reg::Sub(reversedShareExp, biasE8M0, sharedExp, maskAll16);
        Reg::Select<uint16_t>(reversedShareExp, reversedShareExp, nanBF16, infMask);
        Reg::Select<uint16_t>(reversedShareExp, reversedShareExp, zero, zeroMask);
        Reg::Select<uint16_t>(reversedShareExp, specialExp, reversedShareExp, invalidDataMask);
        Reg::StoreAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(level1ScaleReciprocalUbAddr, reversedShareExp,
                                                                      UBBlockSize_ / sizeof(uint16_t), maskReduceB16);
    }
}

// DynamicDtypeRange算法 (scaleAlg=2)：S = Amax / dst_type_max，对指数向上取整
// 与CeilAlg的区别：乘法因子为用户指定的max_value，且不处理subnormal场景
template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale>
__simd_vf__ inline void DynamicDualLevelMxQuantBase<xDtype, roundMode, needSmoothScale>::ComputeLevel1ScaleDynamic(
    int64_t loopNum, __ubuf__ xDtype* xTmpUbAddr, __ubuf__ uint8_t* level1ScaleUbAddr,
    __ubuf__ uint16_t* level1ScaleReciprocalUbAddr, float invDstTypeMax)
{
    Reg::RegTensor<xDtype> xTmp0;
    Reg::RegTensor<xDtype> xTmp1;
    Reg::RegTensor<uint16_t> absX0;
    Reg::RegTensor<uint16_t> absX1;
    Reg::RegTensor<uint16_t> absMaxDim1;
    Reg::RegTensor<uint16_t> zeroB16;

    Reg::RegTensor<float> maxFP32;
    Reg::RegTensor<float> invMaxFP32;
    Reg::RegTensor<uint32_t> expFP32;
    Reg::RegTensor<uint32_t> manFP32;
    Reg::RegTensor<uint32_t> expPlusOne;

    Reg::RegTensor<uint16_t> scaleB16;
    Reg::RegTensor<uint16_t> scaleBF16;
    Reg::RegTensor<uint8_t> scaleB8;
    Reg::RegTensor<uint16_t> reversedShareExp;

    Reg::RegTensor<uint16_t> absMask;
    Reg::RegTensor<uint32_t> manMaskFP32;
    Reg::RegTensor<uint16_t> biasE8M0;
    Reg::RegTensor<uint16_t> nanBF16;
    Reg::RegTensor<uint16_t> specialExp;
    Reg::RegTensor<uint16_t> maxEleBF16;

    Reg::MaskReg p0;
    Reg::MaskReg infMask;
    Reg::MaskReg invalidDataMask;
    Reg::MaskReg maskAll16 = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskAll32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg maskReduceB16 = Reg::CreateMask<uint8_t, Reg::MaskPattern::VL16>();

    Reg::Duplicate(absMask, ABS_FOR_UINT16);
    Reg::Duplicate(invMaxFP32, invDstTypeMax);
    Reg::Duplicate(manMaskFP32, MAN_MASK_FLOAT);
    Reg::Duplicate(biasE8M0, BF16_EXP_BIAS);
    Reg::Duplicate(nanBF16, NAN_CUSTOMIZATION);
    Reg::Duplicate(specialExp, SPECIAL_EXP_THRESHOLD);
    Reg::Duplicate(maxEleBF16, INF_FOR_BF16);
    Reg::Duplicate(zeroB16, 0);

    for (uint16_t i = 0; i < static_cast<uint16_t>(loopNum); i++) {
        Reg::LoadAlign<xDtype, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B16>(
            xTmp0, xTmp1, xTmpUbAddr, vlForHalfNumber_ * DIGIT_TWO);

        Reg::And(absX0, (Reg::RegTensor<uint16_t>&)xTmp0, absMask, maskAll16);
        Reg::And(absX1, (Reg::RegTensor<uint16_t>&)xTmp1, absMask, maskAll16);
        Reg::Max(absMaxDim1, absX0, absX1, maskAll16);
        Reg::ReduceDataBlock<Reg::ReduceType::MAX>(absMaxDim1, absMaxDim1, maskAll16);

        Reg::Interleave(absMaxDim1, zeroB16, absMaxDim1, zeroB16);
        Reg::Cast<float, xDtype, castTraitXdtypetoFp32Zero>(maxFP32, (Reg::RegTensor<xDtype>&)absMaxDim1, maskAll16);
        // S = Amax / dst_type_max
        Reg::Mul(maxFP32, maxFP32, invMaxFP32, maskAll32);
        Reg::ShiftRights(expFP32, (Reg::RegTensor<uint32_t>&)maxFP32, SHR_NUM_FOR_FP32, maskAll32);
        Reg::And(manFP32, (Reg::RegTensor<uint32_t>&)maxFP32, manMaskFP32, maskAll32);
        // 条件舍入: 仅normal场景 (exp>0 && exp<254 && man>0) → exp+1
        Reg::Compares<uint32_t, CMPMODE::GT>(p0, expFP32, NUMBER_ZERO_U32, maskAll32);
        Reg::Compares<uint32_t, CMPMODE::LT>(p0, expFP32, NUMBER_TWO_FIVE_FOUR, p0);
        Reg::Compares<uint32_t, CMPMODE::GT>(p0, manFP32, NUMBER_ZERO_U32, p0);
        Reg::Adds(expPlusOne, expFP32, 1, maskAll32);
        Reg::Select(manFP32, expPlusOne, expFP32, p0);
        Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>(scaleB16, manFP32);
        Reg::ShiftLefts(scaleBF16, scaleB16, SHR_NUM_FOR_BF16, maskAll16);
        Reg::Pack<uint8_t, uint16_t, Reg::HighLowPart::LOWEST>(scaleB8, scaleB16);

        Reg::UnalignRegForStore ureg;
        Reg::StoreUnAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE>(level1ScaleUbAddr, scaleB8, ureg,
                                                                       static_cast<uint32_t>(DIGIT_EIGHT));
        Reg::StoreUnAlignPost<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE>(level1ScaleUbAddr, ureg,
                                                                           static_cast<int32_t>(0));

        Reg::Compare<uint16_t, CMPMODE::NE>(infMask, scaleBF16, maxEleBF16, maskAll16);
        Reg::Compare<uint16_t, CMPMODE::EQ>(invalidDataMask, scaleBF16, biasE8M0, maskAll16);
        Reg::Sub(reversedShareExp, biasE8M0, scaleBF16, maskAll16);
        Reg::Select<uint16_t>(reversedShareExp, reversedShareExp, nanBF16, infMask);
        Reg::Select<uint16_t>(reversedShareExp, specialExp, reversedShareExp, invalidDataMask);
        Reg::StoreAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(level1ScaleReciprocalUbAddr, reversedShareExp,
                                                                      UBBlockSize_ / sizeof(uint16_t), maskReduceB16);
        Reg::Duplicate(zeroB16, 0);
    }
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale>
__simd_vf__ inline void DynamicDualLevelMxQuantBase<xDtype, roundMode, needSmoothScale>::ComputeY(
    int64_t loopNum, __ubuf__ xDtype* xTmpUbAddr, __ubuf__ uint8_t* yAddr,
    __ubuf__ uint16_t* level1ScaleReciprocalUbAddr)
{
    Reg::RegTensor<xDtype> xTmp0;
    Reg::RegTensor<xDtype> xTmp1;
    Reg::RegTensor<uint16_t> scaleForMulFP16;
    Reg::RegTensor<float> scaleForMulZeroFP32;
    Reg::RegTensor<fp4x2_e2m1_t> y0FP4;
    Reg::RegTensor<fp4x2_e2m1_t> y1FP4;

    Reg::RegTensor<float> xTmp0ZeroFP32;
    Reg::RegTensor<float> xTmp0OneFP32;
    Reg::RegTensor<float> xTmp1ZeroFP32;
    Reg::RegTensor<float> xTmp1OneFP32;

    Reg::RegTensor<bfloat16_t> xTmp0ZeroBF16;
    Reg::RegTensor<bfloat16_t> xTmp0OneBF16;
    Reg::RegTensor<bfloat16_t> xTmp1ZeroBF16;
    Reg::RegTensor<bfloat16_t> xTmp1OneBF16;

    Reg::MaskReg dataMaskB8 = Reg::CreateMask<uint8_t>();
    Reg::MaskReg dataMaskB16 = Reg::CreateMask<uint16_t>();
    Reg::MaskReg dataMaskB32 = Reg::CreateMask<uint32_t>();

    for (uint16_t i = 0; i < static_cast<uint16_t>(loopNum); i++) {
        // 搬入8个uint16_t元素,单个元素广播到一个UBBlock中
        Reg::LoadAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_E2B_B16>(
            scaleForMulFP16, level1ScaleReciprocalUbAddr, UBBlockSize_ / sizeof(uint16_t));

        // 交织搬入256个xTmp(bfloat16_t)
        Reg::LoadAlign<xDtype, Reg::PostLiteral::POST_MODE_UPDATE, Reg::LoadDist::DIST_DINTLV_B16>(
            xTmp0, xTmp1, xTmpUbAddr, vlForHalfNumber_ * DIGIT_TWO);

        if constexpr (IsSameType<xDtype, half>::value) {
            Reg::Cast<float, bfloat16_t, castTraitXdtypetoFp32Zero>(
                scaleForMulZeroFP32, (Reg::RegTensor<bfloat16_t>&)scaleForMulFP16, dataMaskB16);

            // x0 cast to bf16
            Reg::Cast<float, xDtype, castTraitXdtypetoFp32Zero>(xTmp0ZeroFP32, xTmp0, dataMaskB16);
            Reg::Cast<float, xDtype, castTraitXdtypetoFp32One>(xTmp0OneFP32, xTmp0, dataMaskB16);

            Reg::Mul(xTmp0ZeroFP32, scaleForMulZeroFP32, xTmp0ZeroFP32, dataMaskB32);
            Reg::Mul(xTmp0OneFP32, scaleForMulZeroFP32, xTmp0OneFP32, dataMaskB32);
            ComputeFP4FromHalf(xTmp0ZeroFP32);
            ComputeFP4FromHalf(xTmp0OneFP32);
            Reg::Cast<bfloat16_t, float, castTraitFp32toBF16>(xTmp0ZeroBF16, xTmp0ZeroFP32, dataMaskB32);
            Reg::Cast<bfloat16_t, float, castTraitFp32toBF16>(xTmp0OneBF16, xTmp0OneFP32, dataMaskB32);
            Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>((Reg::RegTensor<uint16_t>&)xTmp0ZeroBF16,
                                                                    (Reg::RegTensor<uint32_t>&)xTmp0ZeroBF16);
            Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>((Reg::RegTensor<uint16_t>&)xTmp0OneBF16,
                                                                    (Reg::RegTensor<uint32_t>&)xTmp0OneBF16);
            Reg::Interleave(xTmp0ZeroBF16, xTmp0OneBF16, xTmp0ZeroBF16, xTmp0OneBF16);

            // x1 cast to bf16
            Reg::Cast<float, xDtype, castTraitXdtypetoFp32Zero>(xTmp1ZeroFP32, xTmp1, dataMaskB16);
            Reg::Cast<float, xDtype, castTraitXdtypetoFp32One>(xTmp1OneFP32, xTmp1, dataMaskB16);

            Reg::Mul(xTmp1ZeroFP32, scaleForMulZeroFP32, xTmp1ZeroFP32, dataMaskB32);
            Reg::Mul(xTmp1OneFP32, scaleForMulZeroFP32, xTmp1OneFP32, dataMaskB32);
            ComputeFP4FromHalf(xTmp1ZeroFP32);
            ComputeFP4FromHalf(xTmp1OneFP32);
            Reg::Cast<bfloat16_t, float, castTraitFp32toBF16>(xTmp1ZeroBF16, xTmp1ZeroFP32, dataMaskB32);
            Reg::Cast<bfloat16_t, float, castTraitFp32toBF16>(xTmp1OneBF16, xTmp1OneFP32, dataMaskB32);
            Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>((Reg::RegTensor<uint16_t>&)xTmp1ZeroBF16,
                                                                    (Reg::RegTensor<uint32_t>&)xTmp1ZeroBF16);
            Reg::Pack<uint16_t, uint32_t, Reg::HighLowPart::LOWEST>((Reg::RegTensor<uint16_t>&)xTmp1OneBF16,
                                                                    (Reg::RegTensor<uint32_t>&)xTmp1OneBF16);
            Reg::Interleave(xTmp1ZeroBF16, xTmp1OneBF16, xTmp1ZeroBF16, xTmp1OneBF16);

            // interleave x0 and x1
            Reg::Interleave(xTmp0ZeroBF16, xTmp1ZeroBF16, xTmp0ZeroBF16, xTmp1ZeroBF16);
            Reg::Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBF16toFp4>(y0FP4, xTmp0ZeroBF16, dataMaskB16);
            Reg::Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBF16toFp4>(y1FP4, xTmp1ZeroBF16, dataMaskB16);
        } else {
            Reg::Mul(xTmp0, (Reg::RegTensor<bfloat16_t>&)scaleForMulFP16, xTmp0, dataMaskB16);
            Reg::Mul(xTmp1, (Reg::RegTensor<bfloat16_t>&)scaleForMulFP16, xTmp1, dataMaskB16);

            Reg::Interleave(xTmp0, xTmp1, xTmp0, xTmp1);

            Reg::Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBF16toFp4>(y0FP4, xTmp0, dataMaskB16);
            Reg::Cast<fp4x2_e2m1_t, bfloat16_t, castTraitBF16toFp4>(y1FP4, xTmp1, dataMaskB16);
        }

        // 256个fp4元素作为128个uint8元素搬出
        Reg::StoreAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::StoreDist::DIST_PACK4_B32>(
            yAddr, (Reg::RegTensor<uint8_t>&)y0FP4, DIGIT_64, dataMaskB8);
        Reg::StoreAlign<uint8_t, Reg::PostLiteral::POST_MODE_UPDATE, Reg::StoreDist::DIST_PACK4_B32>(
            yAddr, (Reg::RegTensor<uint8_t>&)y1FP4, DIGIT_64, dataMaskB8);
    }
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale>
__simd_callee__ inline void DynamicDualLevelMxQuantBase<xDtype, roundMode, needSmoothScale>::ComputeFP4FromHalf(
    Reg::RegTensor<float>& Reg)
{
    Reg::MaskReg pregAll32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::MaskReg zeroMask;
    Reg::MaskReg specialMask;
    Reg::MaskReg negInfMask;

    Reg::RegTensor<int32_t> negZero;
    Reg::RegTensor<int32_t> maxExpFP32;
    Reg::RegTensor<int32_t> exp0FP32;
    Reg::RegTensor<int32_t> exp1FP32;

    Reg::Duplicate(negZero, NEG_ZERO);

    Reg::Compare<int32_t, CMPMODE::EQ>(negInfMask, (Reg::RegTensor<int32_t>&)Reg, negZero, pregAll32);

    // fp4x2_e2m1
    Reg::Duplicate(maxExpFP32, MAX_EXP_FOR_FP32);
    Reg::And(exp0FP32, (Reg::RegTensor<int32_t>&)Reg, maxExpFP32, pregAll32);
    Reg::ShiftRights(exp0FP32, exp0FP32, SHR_NUM_FOR_FP32, pregAll32);
    Reg::Adds(exp0FP32, exp0FP32, FP32_BIAS_NEG, pregAll32);
    Reg::Maxs(exp0FP32, exp0FP32, 0, pregAll32);
    Reg::Adds(exp0FP32, exp0FP32, NEG_ONE, pregAll32);
    Reg::Muls(exp1FP32, exp0FP32, NEG_ONE, pregAll32);
    Reg::Adds(exp1FP32, exp1FP32, FP32_BIAS, pregAll32);
    Reg::ShiftLefts(exp1FP32, exp1FP32, SHR_NUM_FOR_FP32, pregAll32);

    Reg::Mul(Reg, Reg, (Reg::RegTensor<float>&)exp1FP32, pregAll32);
    Reg::Adds(exp0FP32, exp0FP32, FP32_BIAS, pregAll32);
    Reg::ShiftLefts(exp0FP32, exp0FP32, SHR_NUM_FOR_FP32, pregAll32);
    Reg::Compares<float, CMPMODE::LT>(specialMask, Reg, 0, pregAll32);
    Reg::Truncate<float, roundMode>(Reg, Reg, pregAll32);
    Reg::Mul(Reg, Reg, (Reg::RegTensor<float>&)exp0FP32, pregAll32);

    Reg::Compares<float, CMPMODE::EQ>(zeroMask, Reg, 0, pregAll32);
    Reg::And(zeroMask, specialMask, zeroMask, pregAll32);
    Reg::Or(zeroMask, negInfMask, zeroMask, pregAll32);
    Reg::Select<int32_t>((Reg::RegTensor<int32_t>&)Reg, negZero, (Reg::RegTensor<int32_t>&)Reg, zeroMask);
}

template <typename xDtype, AscendC::RoundMode roundMode, bool needSmoothScale>
__aicore__ inline void DynamicDualLevelMxQuantBase<xDtype, roundMode, needSmoothScale>::CopyOut(
    int64_t yGmAddr, int64_t level0ScaleGmAddr, int64_t level1ScaleGmAddr, int64_t dataLen, int64_t outBurst)
{
    int64_t dstStrideY = 0;
    int64_t dstStrideLevel0Scale = 0;
    int64_t dstStrideLevel1Scale = 0;
    int64_t srcStrideY = (ops::CeilAlign(dataLen, blockSizeRow_) - dataLen) / DIGIT_TWO / UBBlockSize_;
    if (!tilingData_->copyMethod) {
        // 多行搬入，需跳搬，间隔不为0
        dstStrideY = (tilingData_->rowSize - dataLen) / DIGIT_TWO;
        dstStrideLevel0Scale = (tilingData_->rowBlockNum - ops::CeilDiv(dataLen, blockSizeRow_));
        dstStrideLevel1Scale = (level1BlockRowNum_ - ops::CeilDiv(dataLen, DIGIT_64) * DIGIT_TWO);
    }

    DataCopyExtParams yCopyOutParams = {static_cast<uint16_t>(outBurst), static_cast<uint32_t>(dataLen / 2),
                                        static_cast<uint32_t>(srcStrideY), static_cast<uint32_t>(dstStrideY),
                                        static_cast<uint32_t>(0)};

    DataCopyExtParams level0ScaleCopyOutParams = {
        static_cast<uint16_t>(outBurst), static_cast<uint32_t>(ops::CeilDiv(dataLen, blockSizeRow_) * sizeof(float)),
        static_cast<uint32_t>(0), static_cast<uint32_t>(dstStrideLevel0Scale * sizeof(float)),
        static_cast<uint32_t>(0)};

    DataCopyExtParams level1ScaleCopyOutParams = {
        static_cast<uint16_t>(outBurst), static_cast<uint32_t>(ops::CeilDiv(dataLen, DIGIT_64) * DIGIT_TWO),
        static_cast<uint32_t>(0), static_cast<uint32_t>(dstStrideLevel1Scale), static_cast<uint32_t>(0)};

    LocalTensor<uint8_t> yLocal = outQueue.DeQue<uint8_t>();
    DataCopyPad(yGm_[yGmAddr / 2], yLocal, yCopyOutParams);
    outQueue.FreeTensor(yLocal);

    LocalTensor<uint8_t> outScaleLocal = outScaleQueue.DeQue<uint8_t>();
    LocalTensor<float> level0ScaleLocal = outScaleLocal.ReinterpretCast<float>();
    DataCopyPad(level0ScaleGm_[level0ScaleGmAddr], level0ScaleLocal, level0ScaleCopyOutParams);

    LocalTensor<uint8_t> level1ScaleLocal = outScaleLocal[level0ScaleBufferSize_];
    DataCopyPad(level1ScaleGm_[level1ScaleGmAddr], level1ScaleLocal, level1ScaleCopyOutParams);
    outScaleQueue.FreeTensor(outScaleLocal);
}

} // namespace DynamicDualLevelMxQuant
#endif // DYNAMIC_DUAL_LEVEL_MX_QUANT_BASE_H
