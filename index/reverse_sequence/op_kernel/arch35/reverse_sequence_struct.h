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
 * \file reverse_sequence_struct.h
 * \brief tiling base data
 */

#ifndef REVERSE_SEQUENCE_STRUCT_H
#define REVERSE_SEQUENCE_STRUCT_H
namespace ReverseSequence {

class ReverseSequenceTilingData {
public:
    int64_t batchDim;
    int64_t seqDim;
    int64_t batchSize;
    int64_t reverseSize;
    int64_t perCoreHandleNums;
};

class ReverseSequenceSimtTilingData4RegBase {
public:
    int64_t batchDim;
    int64_t seqDim;
    int64_t batchSize;
    int64_t reverseSize;
    int64_t perCoreHandleNums;
    int64_t xUbFactor;
    int64_t usedCoreNums;
    int64_t xUbLoop;
    int64_t xTailUbLoopSize;
    int64_t xTailCoreLoop;
    int64_t xTailCoreTailLoopSize;
    int64_t threadNum;
    int64_t mergeFactor;
};

class ReverseSequenceBSATilingData {
public:
    int64_t bDim;
    int64_t sDim;
    int64_t aDim;
    int64_t blockFactor;
    int64_t blockTail;
    int64_t ubFactorB;
    int64_t ubFactorS;
    int64_t ubFactorA;
    int64_t bLoop;
    int64_t sLoop;
    int64_t aLoop;
    int64_t inUbSize;
    int64_t usedCoreNum;
    int64_t gatherMode;
    int64_t copyMode;
    int64_t splitMode;
    int64_t gatherUbSize;
    int64_t dtypeSize;
};

class ReverseSequenceBASTilingData {
public:
    int64_t bDim;
    int64_t aDim;
    int64_t sDim;
    int64_t blockFactor;
    int64_t blockTail;
    int64_t ubFactorB;
    int64_t ubFactorA;
    int64_t ubFactorS;
    int64_t bLoop;
    int64_t aLoop;
    int64_t sLoop;
    int64_t inUbSize;
    int64_t seqUbByte;
    int64_t threadNumX;
    int64_t usedCoreNum;
    int64_t splitMode;
    int64_t dtypeSize;
};

class ReverseSequenceBSTilingData {
public:
    int64_t bDim;
    int64_t sDim;
    int64_t aDim;
    int64_t blockFactor;
    int64_t blockTail;
    int64_t ubFactorA;
    int64_t ubFactorB;
    int64_t ubFactorS;
    int64_t aLoop;
    int64_t bLoop;
    int64_t sLoop;
    int64_t inUbSize;
    int64_t usedCoreNum;
    int64_t splitMode;
    int64_t dtypeSize;
};

class ReverseSequenceBSADmaTilingData {
public:
    int64_t bDim;
    int64_t sDim;
    int64_t aDim;
    int64_t blockFactor;
    int64_t blockTail;
    int64_t usedCoreNum;
    int64_t bLoop;
    int64_t sLoop;
    int64_t ubFactorS;
    int64_t dataUbBytes;
    int64_t offsetUbBytes;
    int64_t aLenBytes;
    int64_t srcStrideBytes;
    int64_t dtypeSize;
};

class ReverseSequenceSBADmaTilingData {
public:
    int64_t a1Dim;
    int64_t sDim;
    int64_t bDim;
    int64_t aDim;
    int64_t blockFactor;
    int64_t blockTail;
    int64_t usedCoreNum;
    int64_t a1Loop;
    int64_t sLoop;
    int64_t ubFactorS;
    int64_t dataUbBytes;
    int64_t offsetUbBytes;
    int64_t aLenBytes;
    int64_t srcStrideBytes;
    int64_t dtypeSize;
};

class ReverseSequenceA1SBATilingData {
public:
    int64_t a1Dim;
    int64_t sDim;
    int64_t bDim;
    int64_t aDim;
    int64_t blockFactor;
    int64_t blockTail;
    int64_t ubFactorA1;
    int64_t ubFactorS;
    int64_t ubFactorB;
    int64_t ubFactorA;
    int64_t a1Loop;
    int64_t bLoop;
    int64_t sLoop;
    int64_t aLoop;
    int64_t inUbSize;
    int64_t usedCoreNum;
    int64_t splitMode;
    int64_t dtypeSize;
    int64_t batchSize;
    int64_t reverseSize;
};

// 行置换模板(960 专属): POST(最内连续段)较大的形态, out 行 (s,b) = in 行 (perm_b(s), b),
// 整行连续 GM 搬入/搬出, 无 UB 计算; sDim==1 时整体恒等搬运(pureCopy)
class ReverseSequenceRowPermTilingData {
public:
    int64_t sDim;      // 序列维大小
    int64_t bDim;      // batch 维大小
    int64_t aLenElems; // 每行元素数(POST 合轴), pureCopy 时为张量总元素数
    int64_t rowBytes;  // aLenElems * dtypeSize
    int64_t totalRows; // 行数(POST 外全部合轴维乘积), pureCopy 时为 1
    int64_t sStride;   // s 在行空间(不含 POST)中的步长
    int64_t bStride;   // b 在行空间(不含 POST)中的步长
    int64_t chunksPerRow;
    int64_t chunkElems; // 单次 DataCopyPad 元素数(字节 32B 对齐)
    int64_t blockFactor;
    int64_t blockTail;
    int64_t usedCoreNum;
    int64_t pureCopy; // 1=整体恒等搬运(sDim==1, 不读 seqlen)
    int64_t dtypeSize;
};
} // namespace ReverseSequence
#endif
