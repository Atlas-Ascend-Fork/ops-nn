/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 *
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file batch_norm_grad_v3_tiling_infer_grad.h
 * \brief Inference parameter-gradient tiling templates copied from the training templates.
 */

#ifndef BATCH_NORM_GRAD_V3_TILING_INFER_GRAD_H_
#define BATCH_NORM_GRAD_V3_TILING_INFER_GRAD_H_

#include "batch_norm_grad_v3_tiling.h"

namespace optiling {
// The inference templates keep the training tiling structure, so every key is the training key plus a
// fixed offset. The RAR split-core template (training key 1000) uses 1000 * 1000 + the offset instead.
constexpr uint64_t BNG_V3_INFER_GRAD_KEY_OFFSET = 100000000ULL;
constexpr uint64_t BNG_V3_INFER_GRAD_RAR_ALL_LOAD_KEY = 10000000ULL + BNG_V3_INFER_GRAD_KEY_OFFSET;
constexpr uint64_t BNG_V3_INFER_GRAD_RAR_RECOMPUTE_SPLIT_R1_KEY = 31000000ULL + BNG_V3_INFER_GRAD_KEY_OFFSET;
constexpr uint64_t BNG_V3_INFER_GRAD_RAR_RECOMPUTE_SPLIT_R0_KEY = 32000000ULL + BNG_V3_INFER_GRAD_KEY_OFFSET;
constexpr uint64_t BNG_V3_INFER_GRAD_RAR_SPLIT_CORE_R1_KEY = 1000000ULL + BNG_V3_INFER_GRAD_KEY_OFFSET;
// The RAR split-core-R0 template has no training counterpart, so it takes the next free slot after the
// split-core-R1 key instead of a training key plus the offset.
constexpr uint64_t BNG_V3_INFER_GRAD_RAR_SPLIT_CORE_R0_KEY = 102000000ULL;
constexpr uint64_t BNG_V3_INFER_GRAD_RA_ALL_LOAD_KEY = 20000000ULL + BNG_V3_INFER_GRAD_KEY_OFFSET;
constexpr uint64_t BNG_V3_INFER_GRAD_RA_ALL_LOAD_PACKED_KEY = 21000000ULL + BNG_V3_INFER_GRAD_KEY_OFFSET;
constexpr uint64_t BNG_V3_INFER_GRAD_RA_RECOMPUTE_KEY = 40000000ULL + BNG_V3_INFER_GRAD_KEY_OFFSET;
constexpr uint64_t BNG_V3_INFER_GRAD_RA_SPLIT_R_KEY = 50000000ULL + BNG_V3_INFER_GRAD_KEY_OFFSET;
constexpr uint64_t BNG_V3_INFER_GRAD_RA_SPLIT_R_FUSED_SINGLE_KEY = 51000000ULL + BNG_V3_INFER_GRAD_KEY_OFFSET;
constexpr uint64_t BNG_V3_INFER_GRAD_RA_SPLIT_R_FUSED_PAIR_KEY = 52000000ULL + BNG_V3_INFER_GRAD_KEY_OFFSET;
constexpr uint64_t BNG_V3_INFER_GRAD_RA_SPLIT_R_PACKED_KEY = 53000000ULL + BNG_V3_INFER_GRAD_KEY_OFFSET;
// The empty-reduction kernel and its tiling data are shared with the training templates.
constexpr uint64_t BNG_V3_INFER_GRAD_EMPTY_KEY = 60000000;
// Registration order follows the training templates: the empty reduction first, then the templates in
// the same relative order as their training counterparts. All of them sit after the training reduce-empty
// (1500) and RAR split-core (2000) templates, before the inference dx-only templates (90000/91000) and
// the remaining training templates (>= 10000000).
constexpr int32_t BNG_V3_INFER_GRAD_EMPTY_PRIORITY = 80010;
constexpr int32_t BNG_V3_INFER_GRAD_RAR_SPLIT_CORE_R1_PRIORITY = 80020;
// Sits right after the split-core-R1 template: the two are complementary (R1 fills the cores, or R0 does),
// and both must run before the A-axis templates so a small-A shape is not left on one core.
constexpr int32_t BNG_V3_INFER_GRAD_RAR_SPLIT_CORE_R0_PRIORITY = 80025;
constexpr int32_t BNG_V3_INFER_GRAD_RAR_ALL_LOAD_PRIORITY = 80030;
constexpr int32_t BNG_V3_INFER_GRAD_RA_SPLIT_R_PRIORITY = 80040;
constexpr int32_t BNG_V3_INFER_GRAD_RA_ALL_LOAD_PRIORITY = 80050;
constexpr int32_t BNG_V3_INFER_GRAD_RAR_RECOMPUTE_PRIORITY = 80060;
constexpr int32_t BNG_V3_INFER_GRAD_RA_RECOMPUTE_PRIORITY = 80070;
constexpr size_t BNG_V3_INFER_GRAD_ATTR_EPSILON_INDEX = 1;
constexpr int32_t BNG_V3_INFER_GRAD_INPUT_WEIGHT_INDEX = 2;
constexpr int32_t BNG_V3_INFER_GRAD_INPUT_RUNNING_VAR_INDEX = 4;
constexpr int32_t BNG_V3_INFER_GRAD_OUTPUT_DWEIGHT_INDEX = 1;
constexpr int32_t BNG_V3_INFER_GRAD_OUTPUT_DBIAS_INDEX = 2;
constexpr float BNG_V3_INFER_GRAD_DEFAULT_EPSILON = 1e-5;

// UB budget of the RAR full-load template for one R1*R0 reduction tile. The RAR full-load admission and the
// RAR split-core admission both read it, so the two templates cannot disagree about which shapes the
// full-load template is able to take.
struct BngV3InferGradRarFullLoadUbBudget {
    int64_t rAlign{0};               // R 轴对齐到 block 的元素数
    int64_t onceProcUbNeed{0};       // A 轴上执行一次需要占用的 UB
    int64_t reservUbSizeForAlign{0}; // mean rstd gamma dbeta dgamma 的预留
    int64_t binaryAddQuotient{0};    // 二分累加商
    int64_t binaryAddUbNeed{0};      // 二分累加缓存，含双缓冲
};

inline BngV3InferGradRarFullLoadUbBudget CalcBngV3InferGradRarFullLoadUbBudget(int64_t r1Dim, int64_t r0Dim,
                                                                               int64_t dtypeSize,
                                                                               int64_t weightDtypeSize,
                                                                               uint64_t blockSize, uint64_t vlFp32)
{
    constexpr int64_t kFloatBytes = 4;
    constexpr int64_t kReserveParamNum = 5; // mean rstd gamma dbeta dgamma
    constexpr int64_t kDoubleBuffer = 2;
    constexpr int64_t kBitLen = 64;

    BngV3InferGradRarFullLoadUbBudget budget;
    const int64_t rTotal = r1Dim * r0Dim;
    const int64_t rAlignTo32B = static_cast<int64_t>(
        Ops::Base::CeilDiv(static_cast<uint64_t>(rTotal * dtypeSize), blockSize) * blockSize);
    budget.rAlign = rAlignTo32B / dtypeSize;
    const int64_t onceDyUseUbSize = budget.rAlign * dtypeSize;
    // x dbeta dgamma都按照fp32存储，否则dgamma和dx的精度会有损失
    // 同时为了能原地做fp16->fp32，fp16的数据需要存储在buffer后半段
    // 因此x的buffer需要对齐到2个block
    const int64_t onceXUseUbSize = static_cast<int64_t>(
        Ops::Base::CeilDiv(static_cast<uint64_t>(budget.rAlign * kFloatBytes), 2 * blockSize) * 2 * blockSize);
    budget.onceProcUbNeed = onceDyUseUbSize + onceXUseUbSize + kFloatBytes /* mean */ + kFloatBytes /* rstd */ +
                            weightDtypeSize /* gamma */ + kFloatBytes /* dbeta */ + kFloatBytes /* dgamma */;
    budget.reservUbSizeForAlign = kReserveParamNum * static_cast<int64_t>(blockSize);
    budget.binaryAddQuotient = rTotal > 0 ? (1L << (kBitLen - 1 - __builtin_clzl(rTotal))) : 0;
    budget.binaryAddQuotient = budget.binaryAddQuotient == rTotal ? budget.binaryAddQuotient / kDoubleBuffer :
                                                                    budget.binaryAddQuotient;
    const int64_t quotientVcaddNum = budget.binaryAddQuotient / static_cast<int64_t>(vlFp32);
    budget.binaryAddUbNeed = static_cast<int64_t>(
        Ops::Base::CeilDiv(static_cast<uint64_t>(quotientVcaddNum * kFloatBytes), blockSize) * blockSize);
    // Kernel keeps one binary-add scratch region per pipeline buffer. Store the total here so both
    // admission and formerUbDim deduct the same allocation as InitBuffer(binaryAddBuf_).
    budget.binaryAddUbNeed *= kDoubleBuffer;
    return budget;
}

// 开DB占用UB乘以 2
inline bool BngV3InferGradRarFullLoadFitsUb(const BngV3InferGradRarFullLoadUbBudget& budget, uint64_t ubSize)
{
    return (budget.onceProcUbNeed + budget.reservUbSizeForAlign) * 2 + budget.binaryAddUbNeed <=
           static_cast<int64_t>(ubSize);
}

BEGIN_TILING_DATA_DEF(BatchNormGradV3InferGradRARFullLoadTilingData)
TILING_DATA_FIELD_DEF_STRUCT(BatchNormGradV3BaseTilingData, baseTilingData);
TILING_DATA_FIELD_DEF_STRUCT(BatchNormGradV3BinaryAddTilingData, binaryAddTilingData);
TILING_DATA_FIELD_DEF(int64_t, formerUbDim);         // 一次完整的UB内，循环执行A轴的次数
TILING_DATA_FIELD_DEF(int64_t, ubLoopOfFormerBlock); // 整核进行UB循环的次数，formerBlockDim/formerUbDim 向上取整
TILING_DATA_FIELD_DEF(int64_t, ubTailOfFormerBlock); // 整核最后一轮UB循环，处理的A轴个数
TILING_DATA_FIELD_DEF(int64_t, ubLoopOfTailBlock); // 尾核进行UB循环的次数，tailBlockDim/formerUbDim 向上取整
TILING_DATA_FIELD_DEF(int64_t, ubTailOfTailBlock); // 尾核最后一轮UB循环，处理的A轴个数
TILING_DATA_FIELD_DEF(int64_t, outputMask);        // bits: dx, dweight, dbias
TILING_DATA_FIELD_DEF(float, epsilon);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(BatchNormGradV3_110000000, BatchNormGradV3InferGradRARFullLoadTilingData);

BEGIN_TILING_DATA_DEF(BatchNormGradV3InferGradRARRecomputeTilingData)
TILING_DATA_FIELD_DEF_STRUCT(BatchNormGradV3BaseTilingData, baseTilingData);
TILING_DATA_FIELD_DEF_STRUCT(BatchNormGradV3BinaryAddTilingData, generalBinAddTilingData); // 整块的二分累加参数
TILING_DATA_FIELD_DEF_STRUCT(BatchNormGradV3BinaryAddTilingData, tailBinAddTilingData); // 整块+尾块的二分累加参数
TILING_DATA_FIELD_DEF(int64_t, ubRDimFactor);              // 一次完整的UB内，循环执行R轴的个数
TILING_DATA_FIELD_DEF(int64_t, ubRDimFactorAlign);         // 一次完整的UB内，循环对齐到block的R轴大小
TILING_DATA_FIELD_DEF(int64_t, ubRDimLoopNum);             // 核内R轴UB循环的次数
TILING_DATA_FIELD_DEF(int64_t, ubRDimTail);                // R轴尾块大小，R - ubRDimFactor * ubRDimLoopNum
TILING_DATA_FIELD_DEF(int64_t, ubRDimTailFactor);          // R轴尾块一次循环处理的R轴个数
TILING_DATA_FIELD_DEF(int64_t, ubRDimTailFactorAlign);     // R轴尾块一次循环对齐到block的R轴大小
TILING_DATA_FIELD_DEF(int64_t, ubRDimTailLoopNum);         // R轴尾块循环次数
TILING_DATA_FIELD_DEF(int64_t, ubRDimTailTail);            // R轴尾块的尾块的个数
TILING_DATA_FIELD_DEF(int64_t, ubRDimTailTailFactor);      // R轴尾块的尾块一次循环处理的R轴个数
TILING_DATA_FIELD_DEF(int64_t, ubRDimTailTailFactorAlign); // R轴尾块的尾块一次循环对齐到block的R轴大小
TILING_DATA_FIELD_DEF(int64_t, ubRDimTailTailLoopNum);     // R轴尾块的尾块的循环次数
TILING_DATA_FIELD_DEF(int64_t, outputMask);                // bits: dx, dweight, dbias
TILING_DATA_FIELD_DEF(float, epsilon);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(BatchNormGradV3_131000000, BatchNormGradV3InferGradRARRecomputeTilingData);
REGISTER_TILING_DATA_CLASS(BatchNormGradV3_132000000, BatchNormGradV3InferGradRARRecomputeTilingData);

BEGIN_TILING_DATA_DEF(BatchNormGradV3InferGradRAFullLoadTilingData)
TILING_DATA_FIELD_DEF_STRUCT(BatchNormGradV3BaseTilingData, baseTilingData);
TILING_DATA_FIELD_DEF_STRUCT(BatchNormGradV3BinaryAddTilingData, binaryAddTilingData);
TILING_DATA_FIELD_DEF(int64_t, numBlocks);
TILING_DATA_FIELD_DEF(int64_t, mainBlockFactor);
TILING_DATA_FIELD_DEF(int64_t, tailBlockFactor);
TILING_DATA_FIELD_DEF(int64_t, mainBlockCount);
TILING_DATA_FIELD_DEF(int64_t, tailBlockCount);
TILING_DATA_FIELD_DEF(int64_t, mainALoopFactor);
TILING_DATA_FIELD_DEF(int64_t, mainALoopFactorAligned);
TILING_DATA_FIELD_DEF(int64_t, tailALoopFactor);
TILING_DATA_FIELD_DEF(int64_t, tailALoopFactorAligned);
TILING_DATA_FIELD_DEF(int64_t, foldLoopStep1);
TILING_DATA_FIELD_DEF(int64_t, foldLoopOffset1);
TILING_DATA_FIELD_DEF(int64_t, foldLoopStep2);
TILING_DATA_FIELD_DEF(int64_t, foldLoopOffset2);
TILING_DATA_FIELD_DEF(int64_t, foldLoopStep3);
TILING_DATA_FIELD_DEF(int64_t, foldLoopOffset3);
TILING_DATA_FIELD_DEF(int64_t, reduceRecursionLoop);
TILING_DATA_FIELD_DEF(int64_t, reduceLoopTimes);
TILING_DATA_FIELD_DEF(int64_t, outputMask); // bits: dx, dweight, dbias
TILING_DATA_FIELD_DEF(float, epsilon);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(BatchNormGradV3_120000000, BatchNormGradV3InferGradRAFullLoadTilingData);
REGISTER_TILING_DATA_CLASS(BatchNormGradV3_121000000, BatchNormGradV3InferGradRAFullLoadTilingData);

BEGIN_TILING_DATA_DEF(BatchNormGradV3InferGradRARecomputeTilingData)
TILING_DATA_FIELD_DEF_STRUCT(BatchNormGradV3BaseTilingData, baseTilingData);
TILING_DATA_FIELD_DEF_STRUCT(BatchNormGradV3BinaryAddTilingData, binaryAddTilingData);
TILING_DATA_FIELD_DEF(int64_t, numBlocks);
TILING_DATA_FIELD_DEF(int64_t, mainBlockFactor);
TILING_DATA_FIELD_DEF(int64_t, tailBlockFactor);
TILING_DATA_FIELD_DEF(int64_t, mainBlockCount);
TILING_DATA_FIELD_DEF(int64_t, tailBlockCount);
TILING_DATA_FIELD_DEF(int64_t, aLoopFactor);
TILING_DATA_FIELD_DEF(int64_t, aLoopFactorAligned);
TILING_DATA_FIELD_DEF(int64_t, rLoopFactor);
TILING_DATA_FIELD_DEF(int64_t, rLoopTimes);
TILING_DATA_FIELD_DEF(int64_t, rLoopTail);
TILING_DATA_FIELD_DEF(int64_t, binaryFoldPoint);
TILING_DATA_FIELD_DEF(int64_t, binaryBlockCount);
TILING_DATA_FIELD_DEF(int64_t, binaryTailBlock);
TILING_DATA_FIELD_DEF(int64_t, cacheBufferCount);
TILING_DATA_FIELD_DEF(float, reciprocal);
TILING_DATA_FIELD_DEF(int64_t, outputMask); // bits: dx, dweight, dbias
TILING_DATA_FIELD_DEF(float, epsilon);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(BatchNormGradV3_140000000, BatchNormGradV3InferGradRARecomputeTilingData);

BEGIN_TILING_DATA_DEF(BatchNormGradV3InferGradRASplitRTilingData)
TILING_DATA_FIELD_DEF(int64_t, rDim);
TILING_DATA_FIELD_DEF(int64_t, aDim);
TILING_DATA_FIELD_DEF(int64_t, usedCoreNum);       // 需要多少个核
TILING_DATA_FIELD_DEF(int64_t, rLoopFactor);       // 一次循环处理多少个R
TILING_DATA_FIELD_DEF(int64_t, blockFactor);       // 每个核处理多少个R
TILING_DATA_FIELD_DEF(int64_t, tailBlockFactor);   // 尾核处理多少个R
TILING_DATA_FIELD_DEF(int64_t, binaryBlockCnt);    // ub内rLoopFactor需要循环几次
TILING_DATA_FIELD_DEF(int64_t, binaryFoldPoint);   // ub内二分折叠点
TILING_DATA_FIELD_DEF(int64_t, binaryBlockTail);   // 最后一次处理多少个R
TILING_DATA_FIELD_DEF(int64_t, lastCoreBlockCnt);  // 尾核ub内rLoopFactor需要循环几次
TILING_DATA_FIELD_DEF(int64_t, lastCoreFoldPoint); // 尾核ub内二分折叠点
TILING_DATA_FIELD_DEF(int64_t, lastCoreLoopTail);  // 尾核最后一次处理多少个R
TILING_DATA_FIELD_DEF(int64_t, aFactor);           // 一次循环可以A轴处理多少
TILING_DATA_FIELD_DEF(int64_t, aFactorAlign);      // a方向对齐大小
TILING_DATA_FIELD_DEF(int64_t, aFactorTail);       // 最后一次处理多少
TILING_DATA_FIELD_DEF(int64_t, aLoopTimes);        // A轴需要处理多少次
TILING_DATA_FIELD_DEF(int64_t, dxLoopFactor);      // 计算dx时一次处理多少行
TILING_DATA_FIELD_DEF(int64_t, dxLoopTail);        // 计算dx时尾块处理多少行
TILING_DATA_FIELD_DEF(int64_t, dxLoopTimes);       // 计算dx时R轴需要循环多少次
TILING_DATA_FIELD_DEF(int64_t, dxLastCoreFactor);  // 计算dx时尾核一次处理多少行
TILING_DATA_FIELD_DEF(int64_t, dxLastCoreTail);    // 计算dx时尾核尾块处理多少行
TILING_DATA_FIELD_DEF(int64_t, dxLastCoreTimes);   // 计算dx时尾核R轴需要循环多少次
TILING_DATA_FIELD_DEF(int64_t, cacheBuffCnt);      // cacheBuffer个数
TILING_DATA_FIELD_DEF(int64_t, outputMask);        // bits: dx, dweight, dbias
TILING_DATA_FIELD_DEF(float, epsilon);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(BatchNormGradV3_150000000, BatchNormGradV3InferGradRASplitRTilingData);
REGISTER_TILING_DATA_CLASS(BatchNormGradV3_151000000, BatchNormGradV3InferGradRASplitRTilingData);
REGISTER_TILING_DATA_CLASS(BatchNormGradV3_152000000, BatchNormGradV3InferGradRASplitRTilingData);
REGISTER_TILING_DATA_CLASS(BatchNormGradV3_153000000, BatchNormGradV3InferGradRASplitRTilingData);

BEGIN_TILING_DATA_DEF(BatchNormGradV3InferGradRARSplitCoreR1TilingData)
TILING_DATA_FIELD_DEF_STRUCT(BatchNormGradV3BaseTilingData, baseTilingData);
TILING_DATA_FIELD_DEF(int64_t, r1Dim);
TILING_DATA_FIELD_DEF(int64_t, aDim);
TILING_DATA_FIELD_DEF(int64_t, aDimAligned);
TILING_DATA_FIELD_DEF(int64_t, r0Dim);
TILING_DATA_FIELD_DEF(int64_t, usedCoreNums);
TILING_DATA_FIELD_DEF(int64_t, r1Inner);
TILING_DATA_FIELD_DEF(int64_t, r1Tail);
TILING_DATA_FIELD_DEF(int64_t, r0InnerStg0);
TILING_DATA_FIELD_DEF(int64_t, r0OuterStg0);
TILING_DATA_FIELD_DEF(int64_t, r0TailStg0);
TILING_DATA_FIELD_DEF(int64_t, r0TailAlignedStg0);
TILING_DATA_FIELD_DEF(int64_t, r1InnerInnerStg0);
TILING_DATA_FIELD_DEF(int64_t, r1InnerOuterStg0);
TILING_DATA_FIELD_DEF(int64_t, r1InnerTailStg0);
TILING_DATA_FIELD_DEF(int64_t, r1TailOuterStg0);
TILING_DATA_FIELD_DEF(int64_t, r1TailTailStg0);
TILING_DATA_FIELD_DEF(int64_t, aInnerStg0);
TILING_DATA_FIELD_DEF(int64_t, aInnerAlignedStg0);
TILING_DATA_FIELD_DEF(int64_t, aOuterStg0);
TILING_DATA_FIELD_DEF(int64_t, aTailStg0);
TILING_DATA_FIELD_DEF(int64_t, aInnerStg1);
TILING_DATA_FIELD_DEF(int64_t, aOuterStg1);
TILING_DATA_FIELD_DEF(int64_t, aTailStg1);
TILING_DATA_FIELD_DEF(int64_t, r0InnerStg2);
TILING_DATA_FIELD_DEF(int64_t, r0OuterStg2);
TILING_DATA_FIELD_DEF(int64_t, r0TailStg2);
TILING_DATA_FIELD_DEF(int64_t, r0TailAlignedStg2);
TILING_DATA_FIELD_DEF(int64_t, r1InnerInnerStg2);
TILING_DATA_FIELD_DEF(int64_t, r1InnerOuterStg2);
TILING_DATA_FIELD_DEF(int64_t, r1InnerTailStg2);
TILING_DATA_FIELD_DEF(int64_t, r1TailOuterStg2);
TILING_DATA_FIELD_DEF(int64_t, r1TailTailStg2);
TILING_DATA_FIELD_DEF(int64_t, aInnerStg2);
TILING_DATA_FIELD_DEF(int64_t, aInnerAlignedStg2);
TILING_DATA_FIELD_DEF(int64_t, aOuterStg2);
TILING_DATA_FIELD_DEF(int64_t, aTailStg2);
TILING_DATA_FIELD_DEF(int64_t, binAddBasicBlockLoop);
TILING_DATA_FIELD_DEF(int64_t, binAddMainFoldCount);
TILING_DATA_FIELD_DEF(int64_t, binAddCacheBufferCount);
TILING_DATA_FIELD_DEF(int64_t, binAddResultCacheID);
TILING_DATA_FIELD_DEF(int64_t, lastCoreBinAddBasicBlockLoop);
TILING_DATA_FIELD_DEF(int64_t, lastCoreBinAddMainFoldCount);
TILING_DATA_FIELD_DEF(int64_t, lastCoreBinAddResultCacheID);
TILING_DATA_FIELD_DEF(int64_t, outputMask); // bits: dx, dweight, dbias
TILING_DATA_FIELD_DEF(float, epsilon);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(BatchNormGradV3_101000000, BatchNormGradV3InferGradRARSplitCoreR1TilingData);

// RAR split-core-R0: every core owns one R0 slice and covers the whole R1 axis, so the per-core fields are
// R0 ones. The last core owns a shorter R0 slice, hence the separate lastCore* fields; the R1 and A tilings
// are identical on every core.
BEGIN_TILING_DATA_DEF(BatchNormGradV3InferGradRARSplitCoreR0TilingData)
TILING_DATA_FIELD_DEF_STRUCT(BatchNormGradV3BaseTilingData, baseTilingData);
TILING_DATA_FIELD_DEF(int64_t, r1Dim);
TILING_DATA_FIELD_DEF(int64_t, aDim);
TILING_DATA_FIELD_DEF(int64_t, aDimAligned);
TILING_DATA_FIELD_DEF(int64_t, r0Dim);
TILING_DATA_FIELD_DEF(int64_t, usedCoreNums);
TILING_DATA_FIELD_DEF(int64_t, r0CoreInner); // 每核负责的 R0 数量
TILING_DATA_FIELD_DEF(int64_t, r0CoreTail);  // 尾核负责的 R0 数量
TILING_DATA_FIELD_DEF(int64_t, r0InnerStg0);
TILING_DATA_FIELD_DEF(int64_t, r0OuterStg0);
TILING_DATA_FIELD_DEF(int64_t, r0TailStg0);
TILING_DATA_FIELD_DEF(int64_t, r0TailAlignedStg0);
TILING_DATA_FIELD_DEF(int64_t, lastCoreR0InnerStg0);
TILING_DATA_FIELD_DEF(int64_t, lastCoreR0OuterStg0);
TILING_DATA_FIELD_DEF(int64_t, lastCoreR0TailStg0);
TILING_DATA_FIELD_DEF(int64_t, lastCoreR0TailAlignedStg0);
TILING_DATA_FIELD_DEF(int64_t, r1InnerStg0);
TILING_DATA_FIELD_DEF(int64_t, r1OuterStg0);
TILING_DATA_FIELD_DEF(int64_t, r1TailStg0);
TILING_DATA_FIELD_DEF(int64_t, aInnerStg0);
TILING_DATA_FIELD_DEF(int64_t, aInnerAlignedStg0);
TILING_DATA_FIELD_DEF(int64_t, aOuterStg0);
TILING_DATA_FIELD_DEF(int64_t, aTailStg0);
TILING_DATA_FIELD_DEF(int64_t, aInnerStg1);
TILING_DATA_FIELD_DEF(int64_t, aOuterStg1);
TILING_DATA_FIELD_DEF(int64_t, aTailStg1);
TILING_DATA_FIELD_DEF(int64_t, r0InnerStg2);
TILING_DATA_FIELD_DEF(int64_t, r0OuterStg2);
TILING_DATA_FIELD_DEF(int64_t, r0TailStg2);
TILING_DATA_FIELD_DEF(int64_t, r0TailAlignedStg2);
TILING_DATA_FIELD_DEF(int64_t, lastCoreR0InnerStg2);
TILING_DATA_FIELD_DEF(int64_t, lastCoreR0OuterStg2);
TILING_DATA_FIELD_DEF(int64_t, lastCoreR0TailStg2);
TILING_DATA_FIELD_DEF(int64_t, lastCoreR0TailAlignedStg2);
TILING_DATA_FIELD_DEF(int64_t, r1InnerStg2);
TILING_DATA_FIELD_DEF(int64_t, r1OuterStg2);
TILING_DATA_FIELD_DEF(int64_t, r1TailStg2);
TILING_DATA_FIELD_DEF(int64_t, aInnerStg2);
TILING_DATA_FIELD_DEF(int64_t, aInnerAlignedStg2);
TILING_DATA_FIELD_DEF(int64_t, aOuterStg2);
TILING_DATA_FIELD_DEF(int64_t, aTailStg2);
TILING_DATA_FIELD_DEF(int64_t, binAddBasicBlockLoop);
TILING_DATA_FIELD_DEF(int64_t, binAddMainFoldCount);
TILING_DATA_FIELD_DEF(int64_t, binAddCacheBufferCount);
TILING_DATA_FIELD_DEF(int64_t, binAddResultCacheID);
TILING_DATA_FIELD_DEF(int64_t, lastCoreBinAddBasicBlockLoop);
TILING_DATA_FIELD_DEF(int64_t, lastCoreBinAddMainFoldCount);
TILING_DATA_FIELD_DEF(int64_t, lastCoreBinAddResultCacheID);
TILING_DATA_FIELD_DEF(int64_t, outputMask); // bits: dx, dweight, dbias
TILING_DATA_FIELD_DEF(float, epsilon);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(BatchNormGradV3_102000000, BatchNormGradV3InferGradRARSplitCoreR0TilingData);

// Base of the inference parameter-gradient templates. It accepts inference nodes only and replaces the
// saved-statistics checks of the training base by checks on running_mean/running_var.
class BatchNormGradV3InferGradTilingBase : public BatchNormGradV3TilingBase {
public:
    explicit BatchNormGradV3InferGradTilingBase(gert::TilingContext* context, BatchNormGradV3BaseTilingData& baseTiling)
        : BatchNormGradV3TilingBase(context, baseTiling)
    {}

protected:
    // 获取INPUT/OUTPUT/ATTR信息
    ge::graphStatus GetShapeAttrsInfo() override;
    ge::graphStatus CheckInferGradStatsValid();
    // dx alone keeps using the inference dx-only templates.
    bool WantsParameterGradients() const { return (outputMask_ & (BNG_V3_OUTPUT_MASK_ALL ^ int64_t{1})) != 0; }
    float epsilon_{BNG_V3_INFER_GRAD_DEFAULT_EPSILON};
};

} // namespace optiling

#endif // BATCH_NORM_GRAD_V3_TILING_INFER_GRAD_H_
