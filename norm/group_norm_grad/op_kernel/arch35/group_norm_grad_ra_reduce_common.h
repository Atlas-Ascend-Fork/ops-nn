/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file group_norm_grad_ra_reduce_common.h
 * \brief stage4 公共kernel：workspace [N][C] fp32 沿 N 轴 RA reduce 成 [C]
 */
#ifndef GROUP_NORM_GRAD_RA_REDUCE_COMMON_H
#define GROUP_NORM_GRAD_RA_REDUCE_COMMON_H

#pragma once

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "group_norm_grad_base.h"
#include "group_norm_grad_common.h"

namespace GroupNormGrad {
using namespace AscendC;

// stage4 buffer pool 类型：与主kernel共享UB区域
static constexpr uint32_t NLAST_REDUCE_BUF_POOL_SIZE = 32;
using NlastReduceBufPool = TBufPool<TPosition::VECCALC, NLAST_REDUCE_BUF_POOL_SIZE>;

// stage4：NC reduce成C的公共kernel，按ra_reduce_common tiling切分
template <typename U>
class GroupNormGradNlastReduceCommon : public GroupNormGradBase {
public:
    __aicore__ inline GroupNormGradNlastReduceCommon() : GroupNormGradBase(){};
    __aicore__ inline ~GroupNormGradNlastReduceCommon(){};

    // 解析tiling，初始化本stage buffer
    __aicore__ inline void Init(const ra_reduce_common* __restrict tilingData, TPipe* pipeIn, uint32_t ubSizeIn,
                                NlastReduceBufPool& basePool, bool dgammaRequired, bool dbetaRequired)
    {
        curBlockIdx_ = GetBlockIdx();
        coreUsed = tilingData->coreNum;
        // 非参与核不解析tiling、不分配buffer
        if (curBlockIdx_ >= static_cast<int32_t>(coreUsed)) {
            return;
        }
        InitCommon(tilingData, pipeIn, ubSizeIn, basePool, dgammaRequired, dbetaRequired);
        if (stage4Mode == STAGE4_MODE_1) {
            InitMode1Buffer();
        } else {
            InitMode2TilingData(tilingData);
            InitMode2Buffer();
        }
    }

    // dgWorkspace/dbWorkspace: [reduceNCnt][C] fp32；dgammaOut/dbetaOut: [C] U类型输出
    __aicore__ inline void Process(const GlobalTensor<float>& dgWorkspace, GlobalTensor<U>& dgammaOut,
                                   const GlobalTensor<float>& dbWorkspace, GlobalTensor<U>& dbetaOut)
    {
        if (curBlockIdx_ >= static_cast<int32_t>(coreUsed)) {
            return;
        }
        if (stage4Mode == STAGE4_MODE_1) {
            ProcessMode1(dgWorkspace, dgammaOut, dbWorkspace, dbetaOut);
        } else {
            ProcessMode2(dgWorkspace, dgammaOut, dbWorkspace, dbetaOut);
        }
    }

private:
    // 公共段init：解析输出require与公共tiling字段，接管pipe/pool
    __aicore__ inline void InitCommon(const ra_reduce_common* __restrict tilingData, TPipe* pipeIn, uint32_t ubSizeIn,
                                      NlastReduceBufPool& basePool, bool dgammaRequired, bool dbetaRequired)
    {
        dgammaRequired_ = dgammaRequired;
        dbetaRequired_ = dbetaRequired;
        cTotal = tilingData->C;
        reduceNCnt = tilingData->N;
        cFactor = tilingData->CFactorAlign;
        cBlockFactor = tilingData->CPerCore;
        cTailBlockFactor = tilingData->CTailCore;
        stage4Mode = tilingData->ReduceMode;
        pipe_ = pipeIn;
        ubSize = ubSizeIn;
        bufPool.Reset();
        pipe_->InitBufPool(bufPool, ubSize, basePool);
    }

    // mode1 buffer分配（2份：输入+输出；b16的cast中间态为共享scratch）
    __aicore__ inline void InitMode1Buffer()
    {
        uint32_t cFactorAlign = (((cFactor * sizeof(U) + BLOCK_BYTES - 1) / BLOCK_BYTES) * BLOCK_BYTES) / sizeof(U);
        bufPool.InitBuffer(inQueueDsDb, DOUBLE_BUFFER,
                           static_cast<uint32_t>(reduceNCnt * static_cast<int64_t>(cFactorAlign) *
                                                 static_cast<int64_t>(sizeof(float))));
        bufPool.InitBuffer(outQueueReduce, DOUBLE_BUFFER, cFactorAlign * sizeof(U));
        if constexpr (IsSameType<U, half>::value || IsSameType<U, bfloat16_t>::value) {
            bufPool.InitBuffer(castTmpBuf, cFactorAlign * sizeof(float));
        }
    }

    // mode2专属tiling字段（loop/tail在init内计算）
    __aicore__ inline void InitMode2TilingData(const ra_reduce_common* __restrict tilingData)
    {
        nFactor = tilingData->NFactor;
        basicBlockLoop = tilingData->BasicBlock;
        resultCacheID = tilingData->ResultCacheId;
        int64_t nFullLoop = reduceNCnt / nFactor; // N轴满块轮数
        nMainFoldCount = nFullLoop - basicBlockLoop;
        nTail = reduceNCnt - nFullLoop * nFactor;
        cacheBufferCount = tilingData->cacheBufferCount;
        int64_t curCoreC = (curBlockIdx_ == static_cast<int32_t>(coreUsed) - 1) ? cTailBlockFactor : cBlockFactor;
        cBlockLoop = CeilDiv(curCoreC, static_cast<int64_t>(cFactor));
        cTail = curCoreC - (cBlockLoop - 1) * cFactor;
    }

    // mode2 buffer分配（3份：输入+输出共享，cacheBuf两流各自独立，cache含tempIndex槽位）
    __aicore__ inline void InitMode2Buffer()
    {
        bufPool.InitBuffer(inQueueDsDbM2, TRIPLE_BUFFER,
                           static_cast<uint32_t>(nFactor) * static_cast<uint32_t>(cFactor) * sizeof(float));
        bufPool.InitBuffer(outQueueReduceM2, DOUBLE_BUFFER, static_cast<uint32_t>(cFactor) * sizeof(U));
        bufPool.InitBuffer(
            cacheBufM2Dg, static_cast<uint32_t>(cacheBufferCount + 1) * static_cast<uint32_t>(cFactor) * sizeof(float));
        bufPool.InitBuffer(
            cacheBufM2Db, static_cast<uint32_t>(cacheBufferCount + 1) * static_cast<uint32_t>(cFactor) * sizeof(float));
    }

    // mode1：cFactor切C轴，dgamma/dbeta各跑一遍
    __aicore__ inline void ProcessMode1(const GlobalTensor<float>& dgWorkspace, GlobalTensor<U>& dgammaOut,
                                        const GlobalTensor<float>& dbWorkspace, GlobalTensor<U>& dbetaOut)
    {
        if (dgammaRequired_) {
            Mode1OneOutput(dgWorkspace, dgammaOut);
        }
        if (dbetaRequired_) {
            Mode1OneOutput(dbWorkspace, dbetaOut);
        }
    }

    // mode1单输出：本核C区间逐tile处理
    __aicore__ inline void Mode1OneOutput(const GlobalTensor<float>& workspace, GlobalTensor<U>& gmOut)
    {
        uint32_t stage4CurCoreCNum = (curBlockIdx_ == (coreUsed - 1)) ? cTailBlockFactor : cBlockFactor;
        uint32_t quotient = (stage4CurCoreCNum + cFactor - 1) / cFactor;
        for (uint32_t ubLoopIdx = 0; ubLoopIdx < quotient; ubLoopIdx++) {
            int64_t cOffset = ubLoopIdx * cFactor + curBlockIdx_ * cBlockFactor;
            uint32_t currentC = (ubLoopIdx == (quotient - 1)) ? (stage4CurCoreCNum - (quotient - 1) * cFactor) :
                                                                cFactor;
            ReduceNMode1Wsp2Ub(inQueueDsDb, workspace, cOffset, currentC);
            Mode1ComputeOnce(inQueueDsDb, outQueueReduce, castTmpBuf, currentC);
            Mode1CopyOutOnce(outQueueReduce, gmOut, cOffset, currentC);
        }
    }

    // mode1计算段：N行求和，b16再转fp32
    __aicore__ inline void Mode1ComputeOnce(TQue<QuePosition::VECIN, 1>& inQueue,
                                            TQue<QuePosition::VECOUT, 1>& outQueue,
                                            TBuf<TPosition::VECCALC>& castTmpBuf, uint32_t currentCNum)
    {
        LocalTensor<float> inUb = inQueue.template DeQue<float>();
        LocalTensor<U> outUb = outQueue.AllocTensor<U>();
        __ubuf__ U* outUbAddr = (__ubuf__ U*)outUb.GetPhyAddr();
        // 归约结果落点：fp32 落输出tensor，b16 落 castTmp
        LocalTensor<float> resultUb;
        if constexpr (IsSameType<U, float>::value) {
            resultUb = outUb;
        } else {
            resultUb = castTmpBuf.Get<float>();
        }
        // N行求和（isReuseSource=true）
        uint32_t currentANumAlign = (((currentCNum * sizeof(float) + BLOCK_BYTES - 1) / BLOCK_BYTES) * BLOCK_BYTES) /
                                    sizeof(float);
        uint32_t reduceShape[] = {static_cast<uint32_t>(reduceNCnt), currentANumAlign};
        ReduceSum<float, AscendC::Pattern::Reduce::RA, true>(resultUb, inUb, reduceShape, false);
        if constexpr (IsSameType<U, half>::value || IsSameType<U, bfloat16_t>::value) {
            VFCastFloat2T<U>(outUbAddr, (__ubuf__ float*)resultUb.GetPhyAddr(), currentCNum, VecLen_);
        }
        inQueue.FreeTensor(inUb);
        outQueue.EnQue(outUb);
    }

    // mode1搬出段
    __aicore__ inline void Mode1CopyOutOnce(TQue<QuePosition::VECOUT, 1>& outQueue, GlobalTensor<U>& gmOut,
                                            int64_t cOffset, uint32_t currentCNum)
    {
        LocalTensor<U> outResultUb = outQueue.template DeQue<U>();
        DataCopyExtParams copyParams{1, static_cast<uint32_t>(currentCNum * sizeof(U)), 0, 0, 0};
        DataCopyPad(gmOut[cOffset], outResultUb, copyParams);
        outQueue.FreeTensor(outResultUb);
    }

    // mode2：N轴nFactor分块，dgamma/dbeta各跑一遍c块
    __aicore__ inline void ProcessMode2(const GlobalTensor<float>& dgWorkspace, GlobalTensor<U>& dgammaOut,
                                        const GlobalTensor<float>& dbWorkspace, GlobalTensor<U>& dbetaOut)
    {
        if (dgammaRequired_) {
            Mode2OneOutput(dgWorkspace, dgammaOut, cacheBufM2Dg);
        }
        if (dbetaRequired_) {
            Mode2OneOutput(dbWorkspace, dbetaOut, cacheBufM2Db);
        }
    }

    // mode2单输出：本核C区间满块逐块处理，再处理尾块
    __aicore__ inline void Mode2OneOutput(const GlobalTensor<float>& workspace, GlobalTensor<U>& gmOut,
                                          TBuf<TPosition::VECCALC>& cacheBuf)
    {
        for (int64_t i = 0; i < cBlockLoop - 1; i++) {
            Stage4Mode2ComputeOnce(i, cFactor, workspace, gmOut, inQueueDsDbM2, outQueueReduceM2, cacheBuf);
        }
        Stage4Mode2ComputeOnce(cBlockLoop - 1, cTail, workspace, gmOut, inQueueDsDbM2, outQueueReduceM2, cacheBuf);
    }
    // ---------------- mode1 ----------------
    __aicore__ inline void ReduceNMode1Wsp2Ub(TQue<QuePosition::VECIN, 1>& inQueue,
                                              const GlobalTensor<float>& workspaceIn, int64_t gmOffset,
                                              uint32_t currentCNum)
    {
        LocalTensor<float> vecInTensor = inQueue.AllocTensor<float>();
        uint32_t currentANumAlign = (((currentCNum * sizeof(float) + BLOCK_BYTES - 1) / BLOCK_BYTES) * BLOCK_BYTES) /
                                    sizeof(float);
        DataCopyPadExtParams<float> dataCopyPadExtParams;
        dataCopyPadExtParams.isPad = (currentCNum != currentANumAlign);
        dataCopyPadExtParams.leftPadding = 0;
        dataCopyPadExtParams.rightPadding = (currentANumAlign - currentCNum);
        dataCopyPadExtParams.paddingValue = 0;
        DataCopyExtParams copyInParams;
        copyInParams.blockCount = static_cast<uint16_t>(reduceNCnt);
        copyInParams.blockLen = currentCNum * sizeof(float);
        copyInParams.srcStride = (cTotal - static_cast<int64_t>(currentCNum)) * static_cast<int64_t>(sizeof(float));
        copyInParams.dstStride = 0;
        DataCopyPad(vecInTensor, workspaceIn[gmOffset], copyInParams, dataCopyPadExtParams);
        inQueue.EnQue(vecInTensor);
    }

    // ---------------- mode2 ----------------
    __aicore__ inline void Stage4Mode2ComputeOnce(int64_t ubTimes, int64_t currentCNum,
                                                  const GlobalTensor<float>& workspace, GlobalTensor<U>& gmOut,
                                                  TQue<QuePosition::VECIN, 1>& inQueueChannel,
                                                  TQue<QuePosition::VECOUT, 1>& outQueueReduce,
                                                  TBuf<TPosition::VECCALC>& cacheBuf)
    {
        int64_t baseOffset = static_cast<int64_t>(cBlockFactor) * curBlockIdx_; // 本核C区间起点
        int64_t resultOffset = baseOffset + ubTimes * cFactor;
        int64_t currentCAlignNum = (currentCNum + (BLOCK_BYTES / sizeof(float)) - 1) / (BLOCK_BYTES / sizeof(float)) *
                                   (BLOCK_BYTES / sizeof(float));
        LocalTensor<float> sumAllCacheUb = cacheBuf.Get<float>();

        for (int64_t basicBlockIdx = 0; basicBlockIdx < basicBlockLoop; basicBlockIdx++) {
            int64_t sum1Offset = ubTimes * cFactor + basicBlockIdx * nFactor * cTotal;
            CopyInMode2(inQueueChannel, workspace[baseOffset], sum1Offset, nFactor, currentCNum);
            LocalTensor<float> sum1Ub = inQueueChannel.DeQue<float>();
            __ubuf__ float* sum1Local = (__ubuf__ float*)sum1Ub.GetPhyAddr();

            int64_t sum2Offset = ubTimes * cFactor + (basicBlockIdx + basicBlockLoop) * nFactor * cTotal;
            if (basicBlockIdx < nMainFoldCount) {
                CopyInMode2(inQueueChannel, workspace[baseOffset], sum2Offset, nFactor, currentCNum);
                LocalTensor<float> sum2Ub = inQueueChannel.DeQue<float>();
                __ubuf__ float* sum2Local = (__ubuf__ float*)sum2Ub.GetPhyAddr();
                FoldSumVF(sum1Local, sum2Local, nFactor * currentCAlignNum);
                inQueueChannel.FreeTensor(sum2Ub);
            } else if ((basicBlockIdx == nMainFoldCount) && (nTail > 0)) {
                CopyInMode2(inQueueChannel, workspace[baseOffset], sum2Offset, nTail, currentCNum);
                LocalTensor<float> sum2Ub = inQueueChannel.DeQue<float>();
                __ubuf__ float* sum2Local = (__ubuf__ float*)sum2Ub.GetPhyAddr();
                FoldSumVF(sum1Local, sum2Local, nTail * currentCAlignNum);
                inQueueChannel.FreeTensor(sum2Ub);
            }
            int64_t cacheId = GetCacheId(basicBlockIdx);
            int64_t tempIndex = cacheBufferCount * cFactor;
            uint32_t shape[] = {static_cast<uint32_t>(nFactor), static_cast<uint32_t>(currentCAlignNum)};
            ReduceSum<float, AscendC::Pattern::Reduce::RA, true>(sumAllCacheUb[tempIndex], sum1Ub, shape, false);
            inQueueChannel.FreeTensor(sum1Ub);
            UpdateCacheStage2Mode2<float>(sumAllCacheUb, sumAllCacheUb[tempIndex], cacheId, cFactor, currentCNum);
        }

        LocalTensor<U> outTensor = outQueueReduce.template AllocTensor<U>();
        if constexpr (IsSameType<U, float>::value) {
            DataCopy(outTensor, sumAllCacheUb[resultCacheID * cFactor],
                     Aligned(static_cast<int64_t>(cFactor), static_cast<int64_t>(GetUbBlockSize() / sizeof(float))));
        } else {
            __ubuf__ U* outLocal = (__ubuf__ U*)outTensor.GetPhyAddr();
            __ubuf__ float* sumResultCacheLocal = (__ubuf__ float*)sumAllCacheUb[resultCacheID * cFactor].GetPhyAddr();
            VFCastFloat2T<U>(outLocal, sumResultCacheLocal, cFactor, VecLen_);
        }
        DataCopyExtParams copyOutParams;
        copyOutParams.blockCount = 1;
        copyOutParams.blockLen = static_cast<uint32_t>(currentCNum * sizeof(U));
        copyOutParams.srcStride = 0;
        copyOutParams.dstStride = 0;
        outQueueReduce.EnQue(outTensor);
        outTensor = outQueueReduce.template DeQue<U>();
        DataCopyPad(gmOut[resultOffset], outTensor, copyOutParams);
        outQueueReduce.FreeTensor(outTensor);
    }

    __aicore__ inline void CopyInMode2(TQue<QuePosition::VECIN, 1>& inQueue, const GlobalTensor<float>& inGm,
                                       int64_t offset, int64_t currentNNum, int64_t currentCNum)
    {
        DataCopyExtParams dataCopyExtParams;
        dataCopyExtParams.blockCount = static_cast<uint16_t>(currentNNum);
        dataCopyExtParams.blockLen = static_cast<uint32_t>(currentCNum * sizeof(float));
        dataCopyExtParams.srcStride = (cTotal - currentCNum) * static_cast<int64_t>(sizeof(float));
        dataCopyExtParams.dstStride = 0;
        DataCopyPadExtParams<float> dataCopyPadExtParams{false, 0, 0, 0};
        LocalTensor<float> sumUb = inQueue.AllocTensor<float>();
        DataCopyPad(sumUb, inGm[offset], dataCopyExtParams, dataCopyPadExtParams);
        inQueue.EnQue(sumUb);
    }

    __aicore__ inline void FoldSumVF(__ubuf__ float* src1, __ubuf__ float* src2, int32_t num)
    {
        uint16_t vlFp32 = GetVRegSize() / sizeof(float);
        __VEC_SCOPE__
        {
            RegTensor<float> src1Reg;
            RegTensor<float> src2Reg;
            MaskReg mask;
            uint16_t foldTimes = CeilDivision(num, vlFp32);
            uint32_t width = num;
            Reg::AddrReg aRow;
            for (uint16_t i = 0; i < foldTimes; i++) {
                mask = UpdateMask<float>(width);
                aRow = Reg::CreateAddrReg<float>(i, vlFp32);
                LoadAlign<float, LoadDist::DIST_NORM>(src1Reg, src1, aRow);
                LoadAlign<float, LoadDist::DIST_NORM>(src2Reg, src2, aRow);
                Add(src1Reg, src1Reg, src2Reg, mask);
                StoreAlign<float, StoreDist::DIST_NORM>(src1, src1Reg, aRow, mask);
            }
        }
    }

private:
    int32_t curBlockIdx_ = 0;
    // 主kernel的pipe与pool
    TPipe* pipe_ = nullptr;
    uint32_t ubSize = 0;
    NlastReduceBufPool bufPool;
    // mode1 buffer（2份：输入+输出）
    TQue<QuePosition::VECIN, 1> inQueueDsDb;
    TQue<QuePosition::VECOUT, 1> outQueueReduce;
    TBuf<TPosition::VECCALC> castTmpBuf;
    // mode2 buffer（3份：输入+输出共享，cache两输出独立）
    TQue<QuePosition::VECIN, 1> inQueueDsDbM2;
    TQue<QuePosition::VECOUT, 1> outQueueReduceM2;
    TBuf<TPosition::VECCALC> cacheBufM2Dg;
    TBuf<TPosition::VECCALC> cacheBufM2Db;
    // 两输出require
    bool dgammaRequired_ = true;
    bool dbetaRequired_ = true;
    // 公共tiling字段
    uint32_t stage4Mode = 1;       // ReduceMode：模式（1/2）
    int64_t cTotal = 0;            // C：输出C总长（workspace行宽）
    uint32_t cFactor = 0;          // CFactorAlign：单次UB处理的C数量（两mode共用）
    uint32_t cBlockFactor = 0;     // CPerCore：主核处理的C数量
    uint32_t cTailBlockFactor = 0; // CTailCore：尾核处理的C数量
    uint32_t coreUsed = 0;         // coreNum：使用的核数
    int64_t reduceNCnt = 0;        // N：reduce的N数量（workspace行数）
    // mode2 tiling字段
    int64_t nFactor = 0;          // NFactor：单次N轴切分数量
    int64_t basicBlockLoop = 0;   // BasicBlock：主块轮数
    int64_t resultCacheID = 0;    // ResultCacheId：cache result索引
    int64_t cacheBufferCount = 0; // cacheBufferCount：cache层数
    // mode2 init内计算（tiling不下发）
    int64_t nMainFoldCount = 0; // 折叠块数 = N/NFactor - BasicBlock
    int64_t nTail = 0;          // N方向尾块
    int64_t cBlockLoop = 0;     // 本核C满块数
    int64_t cTail = 0;          // 本核C尾块

    constexpr static int32_t STAGE4_MODE_1 = 1;
    constexpr static int64_t DOUBLE_BUFFER = 2;
    constexpr static int64_t TRIPLE_BUFFER = 3;
};
} // namespace GroupNormGrad
#endif // GROUP_NORM_GRAD_RA_REDUCE_COMMON_H
