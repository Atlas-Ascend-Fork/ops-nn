/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file group_norm_grad_cpg_hw_recompute.h
 * \brief CpgHwRecompute模板kernel（大Cpg域重计算，tilingKey 701~705）
 */
#ifndef GROUP_NORM_GRAD_CPG_HW_RECOMPUTE_H
#define GROUP_NORM_GRAD_CPG_HW_RECOMPUTE_H

#pragma once

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "group_norm_grad_base.h"
#include "group_norm_grad_common.h"
#include "group_norm_grad_ra_reduce_common.h"

namespace GroupNormGrad {
using namespace AscendC;

template <typename T, typename U>
class GroupNormGradCpgHwRecompute : public GroupNormGradBase {
public:
    __aicore__ inline GroupNormGradCpgHwRecompute() : GroupNormGradBase(){};
    __aicore__ inline ~GroupNormGradCpgHwRecompute(){};

    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x, GM_ADDR gamma, GM_ADDR dx,
                                GM_ADDR dgamma, GM_ADDR dbeta, GM_ADDR workspace, GM_ADDR tilingData, TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    // 总体
    __aicore__ inline void CpgHwRecomputeBaseInit();
    // ==================== stage1：reduce HW得ds/db（NC分核、HW二分折叠分块） ====================
    __aicore__ inline void CpgHwRecomputeStage1Init();
    __aicore__ inline void CpgHwRecomputeStage1Process();
    // 单个HW分块搬入
    __aicore__ inline void CpgHwRecomputeStage1LoadBlock(int64_t ncOff, int64_t hwOff, int64_t curNC, int64_t curHw,
                                                         LocalTensor<T>& dyBlock, LocalTensor<T>& xBlock);
    // 主块：ds=x*dy、db=dy 落 fp32 块
    __aicore__ inline void Stage1ComputeMainBlock(const LocalTensor<T>& dyBlock, const LocalTensor<T>& xBlock,
                                                  const LocalTensor<float>& dsBlock, const LocalTensor<float>& dbBlock,
                                                  int64_t curNC, int64_t curHw);
    // 折叠块累加到主块：ds += x*dy、db += dy
    __aicore__ inline void Stage1ComputeFoldAddBlock(const LocalTensor<T>& dyBlock, const LocalTensor<T>& xBlock,
                                                     const LocalTensor<float>& dsBlock,
                                                     const LocalTensor<float>& dbBlock, int64_t curNC, int64_t foldHw);
    // 二分树结果行搬出到GM
    __aicore__ inline void CpgHwRecomputeStage1CopyOutResult(TQue<QuePosition::VECOUT, 1>& outQueue,
                                                             const GlobalTensor<float>& dstGM,
                                                             const LocalTensor<float>& cacheRow, int64_t curNC);
    // ==================== HW=1高速分支：stage1 flat直出（[NC,1]元素连续） ====================
    __aicore__ inline void CpgHwRecomputeStage1ProcessHw1();
    // N=1 dbeta 直出
    __aicore__ inline void CpgHwRecomputeStage1CopyOutDbetaDirect(const LocalTensor<float>& dbCacheRow, int64_t ncOff,
                                                                  int64_t curNC);
    // HW=1 flat 双流VF：ds=x*dy、db=dy
    __aicore__ inline void Stage1Hw1FlatDualVF(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                               const LocalTensor<float>& dsOut, const LocalTensor<float>& dbOut,
                                               int64_t curNC);
    // fp32 结果行 cast 到 U
    __aicore__ inline void Stage1CastRowToUVF(const LocalTensor<float>& srcRow, const LocalTensor<U>& dstU,
                                              int64_t curNC);
    // ==================== stage2：NC reduce成NG + dgamma中间量 + c2/c3（NGLoop分核） ====================
    __aicore__ inline void CpgHwRecomputeStage2Init();
    __aicore__ inline void CpgHwRecomputeStage2Process();
    // 单个NGLoop数据块处理
    __aicore__ inline void CpgHwRecomputeStage2ComputeBlock(
        int64_t nIdx, int64_t gOffset, int64_t ngOffset, int64_t curG, const LocalTensor<float>& meanF32,
        const LocalTensor<float>& rstdF32, const LocalTensor<float>& dsSumCache, const LocalTensor<float>& dbSumCache,
        const LocalTensor<float>& sumPart, const LocalTensor<float>& reduceSumTmp);
    // mean/rstd整行搬入并落fp32行
    __aicore__ inline void CpgHwRecomputeStage2LoadNgRow(TQue<QuePosition::VECIN, 1>& inQueue,
                                                         const GlobalTensor<U>& srcGM, int64_t curG,
                                                         const LocalTensor<float>& f32Row);
    // [curG,curCpg]数据块搬入
    template <typename V>
    __aicore__ inline LocalTensor<V> CpgHwRecomputeStage2LoadBlock(TQue<QuePosition::VECIN, 1>& inQueue,
                                                                   const GlobalTensor<V>& srcGM, int64_t curG,
                                                                   int64_t curCpg, int64_t cPerG, int64_t cpgAlign);
    // dgamma中间量
    __aicore__ inline void CpgHwRecomputeStage2ComputeDgammaBlock(
        const GlobalTensor<float>& dgammaGM, const LocalTensor<float>& dsBlock, const LocalTensor<float>& dbBlock,
        const LocalTensor<float>& meanF32, const LocalTensor<float>& rstdF32, int64_t curG, uint32_t cpgNum,
        uint32_t cpgAlign, int64_t cPerG, uint16_t vecLoopCnt);
    // N=1 dgamma直出
    __aicore__ inline void CpgHwRecomputeStage2DgammaN1Direct(int64_t cStart, const LocalTensor<float>& dsBlock,
                                                              const LocalTensor<float>& dbBlock,
                                                              const LocalTensor<float>& meanF32,
                                                              const LocalTensor<float>& rstdF32, int64_t curG,
                                                              uint32_t cpgNum, uint32_t cpgAlign, int64_t cPerG,
                                                              uint16_t vecLoopCnt);
    // 数据块乘gamma
    __aicore__ inline void CpgHwRecomputeStage2MulBlockByGamma(const LocalTensor<float>& block,
                                                               const LocalTensor<U>& gammaBlock, int64_t curG,
                                                               uint32_t cpgNum, uint32_t cpgAlign, uint16_t vecLoopCnt);
    // c2/c3行计算（结合顺序不可改写）
    __aicore__ inline void CpgHwRecomputeComputeC2C3Rows(
        const LocalTensor<float>& sum1Res, const LocalTensor<float>& sum2Res, const LocalTensor<float>& meanF32,
        const LocalTensor<float>& rstdF32, const LocalTensor<float>& c2Res, const LocalTensor<float>& c3Res,
        const int64_t ngCount, const float s);
    // ==================== stage3：计算dx（NGCpgLoop分核、cpg切UB） ====================
    __aicore__ inline void CpgHwRecomputeStage3Init();
    // HW1 编译期分支：flat 直出 / 按行计算
    template <bool HW1>
    __aicore__ inline void CpgHwRecomputeStage3Process();
    // 单个NGCpg数据块处理
    __aicore__ inline void CpgHwRecomputeStage3ComputeBlock(int64_t nIdx, int64_t cpgOffset, int64_t curCpg,
                                                            float rstdScalar, float c2, float c3,
                                                            const LocalTensor<float>& rstdMulGamma, int64_t hwBegin,
                                                            int64_t hwEnd);
    // ==================== HW=1高速分支：stage3 flat dx（[Cpg,1]元素连续） ====================
    __aicore__ inline void CpgHwRecomputeStage3ComputeBlockHw1(int64_t nIdx, int64_t cpgOffset, int64_t curCpg,
                                                               float rstdScalar, float c2, float c3,
                                                               const LocalTensor<float>& rstdMulGamma);
    // HW=1 flat dx VF：dx = x*c2 + dy*(rstd*gamma) + c3
    __aicore__ inline void Stage3Hw1FlatDxVF(const LocalTensor<T>& dxTensor, const LocalTensor<T>& dyTensor,
                                             const LocalTensor<T>& xTensor, const LocalTensor<float>& prodRow, float c2,
                                             float c3, int64_t curCpg);
    // rstd*gamma 行
    __aicore__ inline void Stage3ComputeRstdMulGammaRow(const LocalTensor<float>& prodRow,
                                                        const LocalTensor<U>& gammaRow, float rstdScalar,
                                                        int64_t curCpg);
    // 按行计算dx：dx = x*c2 + dy*(rstd*gamma) + c3
    __aicore__ inline void Stage3ComputeDxBlock(const LocalTensor<T>& dxTensor, const LocalTensor<T>& dyTensor,
                                                const LocalTensor<T>& xTensor, const LocalTensor<float>& prodRow,
                                                float c2, float c3, int64_t rows, int64_t hw, int64_t pitch);
    // rstd 标量读取
    __aicore__ inline float LoadRstdScalar(int64_t ngIdx);

private:
    TPipe* pipe_ = nullptr;
    int32_t curBlockIdx_ = 0;
    GM_ADDR tilingDataAddr_ = nullptr;
    GM_ADDR workspaceAddr_ = nullptr;
    // base
    int64_t N = 0;
    int64_t C = 0;
    int64_t G = 0;
    int64_t CPerG = 0;
    int64_t HxW = 1;
    uint32_t ubSize = 0;
    bool dxIsRequire = true;
    bool dgammaIsRequire = true;
    bool dbetaIsRequire = true;
    // 各 stage 使用核数
    uint32_t stage1UsedCoreNum = 0;
    uint32_t stage2UsedCoreNum = 0;
    uint32_t stage3UsedCoreNum = 0;
    // stage1
    uint32_t stage1NcFactor = 0;         // NC方向标准块长度
    uint32_t stage1HwFactor = 0;         // HW方向标准块长度（元素）
    uint32_t stage1HwFactorAlign = 0;    // dy/x HW分块行32B对齐
    int64_t stage1NcCurCore = 0;         // 本核NC行数
    int64_t stage1NcBasicBlockCnt = 0;   // 本核NC主块数量
    int64_t stage1NcTailBlockLen = 0;    // 本核NC尾块大小
    int64_t stage1BasicBlockLoopCnt = 0; // HW方向主块数量（二分树）
    int64_t stage1MainFoldCnt = 0;       // HW方向折叠块数量
    int64_t stage1HwFullBlockCnt = 0;    // HW整块数量
    int64_t stage1HwTail = 0;            // HW尾块大小
    uint32_t stage1ResultCacheId = 0;    // 二分树结果所在 cache 层
    uint32_t stage1RowsAlign = 0;        // reduce 结果行距（32B对齐）
    // stage2
    uint32_t stage2GFactor = 0;             // G方向标准块长度
    uint32_t stage2CpgFactor = 0;           // Cpg方向标准块长度（8VL/4VL/2VL/VL，钳制到CperG）
    uint32_t stage2CpgFactorAlign = 0;      // Cpg方向数据块行32B对齐
    uint32_t stage2GFactorAlign = 0;        // G方向行32B对齐
    uint32_t stage2CacheBufferCount = 0;    // 二分树 cache 层数
    int64_t stage2CpgBasicBlockLoopCnt = 0; // Cpg方向主块数量
    int64_t stage2ResultCacheId = 0;        // 二分树结果所在 cache 层
    int64_t stage2NGLoopCurCore = 0;        // 本核NGLoop块数
    int64_t gCurCoreFirstIdx = 0;           // 本核 g 方向起点块索引
    int64_t stage2GLoopCnt = 0;             // G 方向块数量
    int64_t stage2GTailBlockLen = 0;        // G尾块大小
    int64_t stage2CpgFullBlockCnt = 0;      // Cpg 整块数量
    int64_t stage2CpgMainFoldCnt = 0;       // Cpg方向折叠块数量
    int64_t stage2CpgTailBlockLen = 0;      // Cpg尾块大小
    // stage3
    uint32_t stage3CpgFactor = 0;       // Cpg方向标准块长度
    uint32_t stage3HwAlign = 0;         // dy/x/dx HW分块行32B对齐
    uint32_t stage3HwFactor = 0;        // HW方向标准块长度（VL倍数）
    uint32_t stage3CpgFactorAlign = 0;  // Cpg方向行32B对齐
    int64_t stage3CpgLoopCnt = 0;       // Cpg 方向块数量
    int64_t stage3CpgTail = 0;          // Cpg尾块大小
    int64_t stage3HwBasicBlockCnt = 0;  // HW主块数量
    int64_t stage3HwTail = 0;           // HW尾块大小
    int64_t stage3NGCpgLoopCurCore = 0; // 本核NGCpg块数
    int64_t ngcpgCurCoreFirstIdx = 0;   // 本核 cpg 方向起点块索引
    int64_t stage3HwLoopCnt = 0;
    int64_t stage3WorkStart = 0;
    int64_t stage3WorkEnd = 0;
    // stage4
    GroupNormGradNlastReduceCommon<U> nlastReduce_;
    // GM：全局输入输出
    GlobalTensor<T> dyInTensorGM;
    GlobalTensor<T> xInTensorGM;
    GlobalTensor<T> dxOutTensorGM;
    GlobalTensor<U> meanInTensorGM;
    GlobalTensor<U> rstdInTensorGM;
    GlobalTensor<U> gammaInTensorGM;
    GlobalTensor<U> dgammaOutTensorGM;
    GlobalTensor<U> dbetaOutTensorGM;
    // GM：共享 workspace
    GlobalTensor<float> dbWorkspaceGM;
    GlobalTensor<float> dsWorkspaceGM;
    GlobalTensor<float> dgammaWorkspaceGM;
    GlobalTensor<float> c2GM;
    GlobalTensor<float> c3GM;
    // GM：stage1 本核视图
    GlobalTensor<T> dyInTensorGMStage1;
    GlobalTensor<T> xInTensorGMStage1;
    GlobalTensor<float> dsWorkspaceGMStage1;
    GlobalTensor<float> dbWorkspaceGMStage1;
    // GM：dbeta 输出 stage1 视图
    GlobalTensor<U> dbetaOutTensorGMStage1;
    // buffer pool：各 stage 共用
    NlastReduceBufPool baseBufPool;
    NlastReduceBufPool stageBufPool;
    // stage1 buffer
    TQue<QuePosition::VECIN, 1> inQueueDy;
    TQue<QuePosition::VECIN, 1> inQueueX;
    TQue<QuePosition::VECOUT, 1> outQueueDs;
    TQue<QuePosition::VECOUT, 1> outQueueDb;
    // stage1 专属 buffer
    TBuf<TPosition::VECCALC> dsBlockBuf;
    TBuf<TPosition::VECCALC> dbBlockBuf;
    TBuf<TPosition::VECCALC> reduceTmpBuf;
    TBuf<TPosition::VECCALC> dsCacheBuf;
    TBuf<TPosition::VECCALC> dbCacheBuf;
    // stage2 buffer
    TQue<QuePosition::VECIN, 1> inQueueMean;
    TQue<QuePosition::VECIN, 1> inQueueRstd;
    TQue<QuePosition::VECIN, 1> inQueueDs;
    TQue<QuePosition::VECIN, 1> inQueueDb;
    TQue<QuePosition::VECIN, 1> inQueueGamma;
    TQue<QuePosition::VECOUT, 1> outQueueDgamma;
    TQue<QuePosition::VECOUT, 1> outQueueNgRow;
    TBuf<TPosition::VECCALC> meanF32Buf;
    TBuf<TPosition::VECCALC> rstdF32Buf;
    TBuf<TPosition::VECCALC> dsSumCacheBuf;
    TBuf<TPosition::VECCALC> dbSumCacheBuf;
    TBuf<TPosition::VECCALC> sumPartBuf;
    TBuf<TPosition::VECCALC> reduceSumTmpBuf;
    // stage3 buffer
    TQue<QuePosition::VECIN, 1> inQueueDy3;
    TQue<QuePosition::VECIN, 1> inQueueX3;
    TQue<QuePosition::VECOUT, 1> outQueueDx;
    // gamma 搬入 Que + rstd*gamma 行
    TQue<QuePosition::VECIN, 1> inQueueGamma3;
    TBuf<TPosition::VECCALC> rstdMulGammaBuf;

    constexpr static int64_t DOUBLE_BUFFER = 2;
    constexpr static int64_t CONST_TWO = 2;
    // G/Cpg 方向对齐粒度（元素）
    constexpr static uint32_t GF_CPG_ALIGN_ELEMS = static_cast<uint32_t>(BLOCK_BYTES / sizeof(half));
};

// ============================ 总体 ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeBaseInit()
{
    GET_TILING_DATA_MEMBER(GroupNormGradCpgHwRecomputeTilingData, cPerGBase, baseTd, tilingDataAddr_);
    N = baseTd.N;
    C = baseTd.C;
    G = baseTd.G;
    CPerG = C / G; // Cpg
    HxW = baseTd.HW;
    ubSize = static_cast<uint32_t>(baseTd.ubSize);
    dxIsRequire = (baseTd.dxIsRequire != 0);
    dgammaIsRequire = (baseTd.dgammaIsRequire != 0);
    dbetaIsRequire = (baseTd.dbetaIsRequire != 0);
    stage1UsedCoreNum = baseTd.stage1UsedCoreNum;
    stage2UsedCoreNum = baseTd.stage2UsedCoreNum;
    stage3UsedCoreNum = baseTd.stage3UsedCoreNum;
    // base pool 持有整个 UB
    pipe_->InitBufPool(baseBufPool, ubSize);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::Init(GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x,
                                                               GM_ADDR gamma, GM_ADDR dx, GM_ADDR dgamma, GM_ADDR dbeta,
                                                               GM_ADDR workspace, GM_ADDR tilingData, TPipe* pipeIn)
{
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    pipe_ = pipeIn;
    curBlockIdx_ = GetBlockIdx();
    tilingDataAddr_ = tilingData;
    workspaceAddr_ = workspace;
    CpgHwRecomputeBaseInit();

    // 仅 Init 使用：GM 元素数
    int64_t allEleNum = N * C * HxW;
    int64_t NG = N * G;
    dyInTensorGM.SetGlobalBuffer((__gm__ T*)dy, allEleNum);
    xInTensorGM.SetGlobalBuffer((__gm__ T*)x, allEleNum);
    dxOutTensorGM.SetGlobalBuffer((__gm__ T*)dx, allEleNum);
    meanInTensorGM.SetGlobalBuffer((__gm__ U*)mean, NG);
    rstdInTensorGM.SetGlobalBuffer((__gm__ U*)rstd, NG);
    gammaInTensorGM.SetGlobalBuffer((__gm__ U*)gamma, C);
    dgammaOutTensorGM.SetGlobalBuffer((__gm__ U*)dgamma, C);
    dbetaOutTensorGM.SetGlobalBuffer((__gm__ U*)dbeta, C);
    // workspace 布局：wsDs[NC]（stage2 起复用为 wsDgamma） | wsDb[NC] | c2[NG] | c3[NG]，c2/c3 仅 dxIsRequire 时有效
    int64_t NC = N * C;
    __gm__ float* wsDs = (__gm__ float*)workspaceAddr_;
    __gm__ float* wsDb = wsDs + NC;
    __gm__ float* wsC2 = wsDb + NC;
    __gm__ float* wsC3 = wsC2 + NG;
    dsWorkspaceGM.SetGlobalBuffer(wsDs, NC);
    dbWorkspaceGM.SetGlobalBuffer(wsDb, NC);
    dgammaWorkspaceGM.SetGlobalBuffer(wsDs, NC);
    if (dxIsRequire) {
        c2GM.SetGlobalBuffer(wsC2, NG);
        c3GM.SetGlobalBuffer(wsC3, NG);
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::Process()
{
    // stage1：reduce HW 得 ds/db
    if (curBlockIdx_ < static_cast<int32_t>(stage1UsedCoreNum)) {
        CpgHwRecomputeStage1Init();
        if (HxW == 1) {
            CpgHwRecomputeStage1ProcessHw1();
        } else {
            CpgHwRecomputeStage1Process();
        }
    }
    SyncAll();

    // stage2：NC reduce 成 NG + dgamma + c2/c3
    if (dxIsRequire || dgammaIsRequire) {
        if (curBlockIdx_ < static_cast<int32_t>(stage2UsedCoreNum)) {
            CpgHwRecomputeStage2Init();
            CpgHwRecomputeStage2Process();
        }
    }
    SyncAll();

    // stage3：计算 dx
    if (dxIsRequire) {
        CpgHwRecomputeStage3Init();
        if (stage3WorkStart < stage3WorkEnd) {
            // HW=1 高速分支
            if (HxW == 1) {
                CpgHwRecomputeStage3Process<true>();
            } else {
                CpgHwRecomputeStage3Process<false>();
            }
        }
    }

    // stage4：NC reduce 成 C（dgamma/dbeta）
    if ((!dgammaIsRequire && !dbetaIsRequire) || (N == 1)) {
        return;
    }
    // 前置屏障：等 stage2/stage3 释放 buffer/queue
    SyncAll();
    GET_TILING_DATA_MEMBER(GroupNormGradCpgHwRecomputeTilingData, raReduceCommon, stage4Td, tilingDataAddr_);
    // 双流：dgamma/dbeta
    nlastReduce_.Init(&stage4Td, pipe_, ubSize, baseBufPool, dgammaIsRequire, dbetaIsRequire);
    nlastReduce_.Process(dgammaWorkspaceGM, dgammaOutTensorGM, dbWorkspaceGM, dbetaOutTensorGM);
}

// ============================ stage1: reduce HW得ds/db（NC分核、HW二分折叠分块） ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage1Init()
{
    // ===== tiling 标量下发 =====
    GET_TILING_DATA_MEMBER(GroupNormGradCpgHwRecomputeTilingData, cPerGStage1, stage1Td, tilingDataAddr_);
    stage1NcFactor = stage1Td.stage1NcFactor;
    stage1HwFactor = stage1Td.stage1HwFactor;
    // ---- HW 分块行 pitch（行首 32B 对齐）----
    stage1HwFactorAlign = CeilAlign(stage1HwFactor, static_cast<uint32_t>(BLOCK_BYTES / sizeof(T)));

    // ---- 本核 NC 范围 ----
    uint32_t ncPerCore = stage1Td.stage1NcPerCore;
    stage1NcCurCore = (curBlockIdx_ == static_cast<int32_t>(stage1UsedCoreNum - 1)) ?
                          static_cast<int64_t>(stage1Td.stage1NcTailCore) :
                          static_cast<int64_t>(ncPerCore);
    stage1NcBasicBlockCnt = stage1NcCurCore / stage1NcFactor;
    stage1NcTailBlockLen = stage1NcCurCore % stage1NcFactor;

    // ---- GM 按本核 NC 起点绑定 ----
    int64_t ncOffset = static_cast<int64_t>(curBlockIdx_) * ncPerCore;
    dyInTensorGMStage1.SetGlobalBuffer(dyInTensorGM.GetPhyAddr(ncOffset * HxW), stage1NcCurCore * HxW); // dy
    xInTensorGMStage1.SetGlobalBuffer(xInTensorGM.GetPhyAddr(ncOffset * HxW), stage1NcCurCore * HxW);   // x
    dsWorkspaceGMStage1.SetGlobalBuffer(dsWorkspaceGM.GetPhyAddr(ncOffset), stage1NcCurCore);           // wsDs
    dbWorkspaceGMStage1.SetGlobalBuffer(dbWorkspaceGM.GetPhyAddr(ncOffset), stage1NcCurCore);           // wsDb
    dbetaOutTensorGMStage1.SetGlobalBuffer(dbetaOutTensorGM.GetPhyAddr(ncOffset), stage1NcCurCore);     // dbeta

    // ---- HW 方向派生 ----
    stage1BasicBlockLoopCnt = stage1Td.stage1BasicBlockLoopCnt;
    stage1HwFullBlockCnt = HxW / stage1HwFactor;
    stage1HwTail = HxW % stage1HwFactor;
    stage1MainFoldCnt = stage1HwFullBlockCnt - stage1BasicBlockLoopCnt;
    stage1RowsAlign = CeilAlign(stage1NcFactor, static_cast<uint32_t>(BLOCK_BYTES / sizeof(float)));
    stage1ResultCacheId = stage1Td.stage1ResultCacheId;

    // ===== buffer 分配 =====
    stageBufPool.Reset();
    pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
    uint32_t blockBufSize = stage1NcFactor * stage1HwFactorAlign * sizeof(T);
    stageBufPool.InitBuffer(inQueueDy, DOUBLE_BUFFER, blockBufSize); // dy tile（双 buffer）
    stageBufPool.InitBuffer(inQueueX, DOUBLE_BUFFER, blockBufSize);  // x tile（双 buffer）
    stageBufPool.InitBuffer(dsBlockBuf, stage1NcFactor * stage1HwFactorAlign * sizeof(float)); // ds 块
    stageBufPool.InitBuffer(dbBlockBuf, stage1NcFactor * stage1HwFactorAlign * sizeof(float)); // db 块
    stageBufPool.InitBuffer(sumPartBuf, stage1RowsAlign * sizeof(float)); // 轮内 reduce 结果行
    uint32_t reduceTmpSize = stage1Td.stage1ReduceTmpSize;
    stageBufPool.InitBuffer(reduceTmpBuf, stage1NcFactor * reduceTmpSize * sizeof(float)); // 折叠临时
    stageBufPool.InitBuffer(outQueueDs, DOUBLE_BUFFER, stage1RowsAlign * sizeof(float));   // ds 搬出（双 buffer）
    stageBufPool.InitBuffer(outQueueDb, DOUBLE_BUFFER, stage1RowsAlign * sizeof(float));   // db 搬出（双 buffer）
    uint32_t cacheBufferCount = stage1ResultCacheId + 1;                                   // 二分树 cache 层数
    stageBufPool.InitBuffer(dsCacheBuf, cacheBufferCount * stage1RowsAlign * sizeof(float)); // ds 二分树 cache
    stageBufPool.InitBuffer(dbCacheBuf, cacheBufferCount * stage1RowsAlign * sizeof(float)); // db 二分树 cache
}

// 本核 NC 块 loop
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage1Process()
{
    LocalTensor<float> dsBlock = dsBlockBuf.Get<float>();
    LocalTensor<float> dbBlock = dbBlockBuf.Get<float>();
    LocalTensor<float> sumPart = sumPartBuf.Get<float>();
    LocalTensor<float> reduceTmp = reduceTmpBuf.Get<float>();
    LocalTensor<float> dsCache = dsCacheBuf.Get<float>();
    LocalTensor<float> dbCache = dbCacheBuf.Get<float>();
    int64_t ncLoopCnt = stage1NcBasicBlockCnt + ((stage1NcTailBlockLen != 0) ? 1 : 0);
    // 循环次数：无主块时也处理1个尾块
    int64_t hwLoopCnt = (stage1BasicBlockLoopCnt != 0) ? stage1BasicBlockLoopCnt : 1;
    // N=1：db 行和即 dbeta
    bool wsWriteNeeded = (N != 1) || (dxIsRequire || dgammaIsRequire);
    bool N1Direct = (N == 1) && dbetaIsRequire; // N=1 且 dbeta 有输出
    for (int64_t ncLoopIdx = 0; ncLoopIdx < ncLoopCnt; ncLoopIdx++) {
        int64_t curNC = (ncLoopIdx == stage1NcBasicBlockCnt && stage1NcTailBlockLen != 0) ? stage1NcTailBlockLen :
                                                                                            stage1NcFactor;
        int64_t ncOff = ncLoopIdx * stage1NcFactor; // 核内 NC 行偏移
        for (int64_t hwLoopIdx = 0; hwLoopIdx < hwLoopCnt; hwLoopIdx++) {
            // 主块行数：无主块时即尾块
            int64_t curHW = (stage1BasicBlockLoopCnt != 0) ? stage1HwFactor : stage1HwTail;
            // 主块：ds=x*dy、db=dy
            LocalTensor<T> dyMain;
            LocalTensor<T> xMain;
            CpgHwRecomputeStage1LoadBlock(ncOff, hwLoopIdx * stage1HwFactor, curNC, curHW, dyMain, xMain);
            Stage1ComputeMainBlock(dyMain, xMain, dsBlock, dbBlock, curNC, curHW);
            inQueueDy.FreeTensor(dyMain);
            inQueueX.FreeTensor(xMain);
            // 折叠块累加到主块
            bool hasFold = (stage1BasicBlockLoopCnt != 0) &&
                           ((hwLoopIdx < stage1MainFoldCnt) ||
                            (hwLoopIdx == stage1MainFoldCnt && stage1HwTail > 0 && stage1HwFullBlockCnt != 0));
            if (hasFold) {
                int64_t foldHw = (hwLoopIdx < stage1MainFoldCnt) ? stage1HwFactor : stage1HwTail;
                int64_t foldHwOff = (hwLoopIdx + stage1BasicBlockLoopCnt) * stage1HwFactor;
                LocalTensor<T> dyFold;
                LocalTensor<T> xFold;
                CpgHwRecomputeStage1LoadBlock(ncOff, foldHwOff, curNC, foldHw, dyFold, xFold);
                Stage1ComputeFoldAddBlock(dyFold, xFold, dsBlock, dbBlock, curNC, foldHw);
                inQueueDy.FreeTensor(dyFold);
                inQueueX.FreeTensor(xFold);
            }
            // 数据块按行AR reduce成[curNC]
            int64_t cacheId = GetCacheId(hwLoopIdx);
            LastReduceSum(sumPart, dsBlock, reduceTmp, curNC, curHW, stage1HwFactorAlign);
            UpdateCache(dsCache, sumPart, cacheId, stage1RowsAlign, curNC);
            LastReduceSum(sumPart, dbBlock, reduceTmp, curNC, curHW, stage1HwFactorAlign);
            UpdateCache(dbCache, sumPart, cacheId, stage1RowsAlign, curNC);
        }
        // 二分树结果行搬出到GM
        if (wsWriteNeeded) {
            CpgHwRecomputeStage1CopyOutResult(outQueueDs, dsWorkspaceGMStage1[ncOff],
                                              dsCache[stage1ResultCacheId * stage1RowsAlign], curNC);
            CpgHwRecomputeStage1CopyOutResult(outQueueDb, dbWorkspaceGMStage1[ncOff],
                                              dbCache[stage1ResultCacheId * stage1RowsAlign], curNC);
        }
        if (N1Direct) {
            // N=1：db 行和即 dbeta
            CpgHwRecomputeStage1CopyOutDbetaDirect(dbCache[stage1ResultCacheId * stage1RowsAlign], ncOff, curNC);
        }
    }
}

// 单个HW分块搬入
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage1LoadBlock(int64_t ncOff, int64_t hwOff,
                                                                                        int64_t curNC, int64_t curHw,
                                                                                        LocalTensor<T>& dyBlock,
                                                                                        LocalTensor<T>& xBlock)
{
    int64_t gmOffset = ncOff * HxW + hwOff;
    dyBlock = inQueueDy.AllocTensor<T>();
    CopyIn(dyBlock, dyInTensorGMStage1[gmOffset], curNC, curHw, stage1HwFactorAlign, HxW);
    inQueueDy.EnQue(dyBlock);
    xBlock = inQueueX.AllocTensor<T>();
    CopyIn(xBlock, xInTensorGMStage1[gmOffset], curNC, curHw, stage1HwFactorAlign, HxW);
    inQueueX.EnQue(xBlock);
    dyBlock = inQueueDy.DeQue<T>();
    xBlock = inQueueX.DeQue<T>();
}

// 主块：ds=x*dy、db=dy 落 fp32 块
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::Stage1ComputeMainBlock(const LocalTensor<T>& dyBlock,
                                                                                 const LocalTensor<T>& xBlock,
                                                                                 const LocalTensor<float>& dsBlock,
                                                                                 const LocalTensor<float>& dbBlock,
                                                                                 int64_t curNC, int64_t curHw)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyBlock.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xBlock.GetPhyAddr();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsBlock.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbBlock.GetPhyAddr();
    const uint16_t loopCnt = static_cast<uint16_t>((curHw + VecLen_ - 1) / VecLen_);
    const uint16_t rowCnt = static_cast<uint16_t>(curNC);
    const uint32_t rowStride = static_cast<uint32_t>(stage1HwFactorAlign);
    uint32_t remainCnt = static_cast<uint32_t>(curHw);
    __VEC_SCOPE__
    {
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        Reg::AddrReg aT;   // dy/x 偏移
        Reg::AddrReg aF32; // ds/db 偏移
        MaskReg preg;
        for (uint16_t i = 0; i < loopCnt; i++) {
            preg = UpdateMask<float>(remainCnt);
            for (uint16_t r = 0; r < rowCnt; r++) {
                aT = Reg::CreateAddrReg<T>(i, VecLen_, r, rowStride);
                aF32 = Reg::CreateAddrReg<float>(i, VecLen_, r, rowStride);
                LoadOneTensorForDtypeT<T>(ubDy, vregDy, preg, aT);
                LoadOneTensorForDtypeT<T>(ubX, vregX, preg, aT);
                Mul(vregX, vregX, vregDy, preg);
                StoreAlign(ubDs, vregX, aF32, preg);
                StoreAlign(ubDb, vregDy, aF32, preg);
            }
        }
    }
}

// 折叠块累加到主块：ds += x*dy、db += dy
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::Stage1ComputeFoldAddBlock(const LocalTensor<T>& dyBlock,
                                                                                    const LocalTensor<T>& xBlock,
                                                                                    const LocalTensor<float>& dsBlock,
                                                                                    const LocalTensor<float>& dbBlock,
                                                                                    int64_t curNC, int64_t foldHw)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyBlock.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xBlock.GetPhyAddr();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsBlock.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbBlock.GetPhyAddr();
    const uint16_t loopCnt = static_cast<uint16_t>((foldHw + VecLen_ - 1) / VecLen_);
    const uint16_t rowCnt = static_cast<uint16_t>(curNC);
    const uint32_t rowStride = static_cast<uint32_t>(stage1HwFactorAlign);
    uint32_t remainCnt = static_cast<uint32_t>(foldHw);
    __VEC_SCOPE__
    {
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        RegTensor<float> dsReg;
        RegTensor<float> dbReg;
        Reg::AddrReg aT;   // dy/x 偏移
        Reg::AddrReg aF32; // ds/db 偏移
        MaskReg preg;
        for (uint16_t i = 0; i < loopCnt; i++) {
            preg = UpdateMask<float>(remainCnt);
            for (uint16_t r = 0; r < rowCnt; r++) {
                aT = Reg::CreateAddrReg<T>(i, VecLen_, r, rowStride);
                aF32 = Reg::CreateAddrReg<float>(i, VecLen_, r, rowStride);
                LoadOneTensorForDtypeT<T>(ubDy, vregDy, preg, aT);
                LoadOneTensorForDtypeT<T>(ubX, vregX, preg, aT);
                Mul(vregX, vregX, vregDy, preg);
                LoadAlign(dsReg, ubDs, aF32);
                Add(dsReg, dsReg, vregX, preg);
                StoreAlign(ubDs, dsReg, aF32, preg);
                LoadAlign(dbReg, ubDb, aF32);
                Add(dbReg, dbReg, vregDy, preg);
                StoreAlign(ubDb, dbReg, aF32, preg);
            }
        }
    }
}

// 二分树结果行搬出到GM
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage1CopyOutResult(
    TQue<QuePosition::VECOUT, 1>& outQueue, const GlobalTensor<float>& dstGM, const LocalTensor<float>& cacheRow,
    int64_t curNC)
{
    LocalTensor<float> outT = outQueue.AllocTensor<float>();
    CopyUB2UB(outT, cacheRow, curNC);
    outQueue.EnQue(outT);
    outT = outQueue.DeQue<float>();
    CopyOut(dstGM, outT, curNC);
    outQueue.FreeTensor(outT);
}

// ==================== HW=1高速分支：stage1 flat直出 ====================
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage1ProcessHw1()
{
    bool wsWriteNeeded = (N != 1) || (dxIsRequire || dgammaIsRequire); // wsDs/wsDb 仅 stage2 消费
    bool N1Direct = (N == 1) && dbetaIsRequire;                        // N=1 且 dbeta 有输出
    int64_t ncLoopCnt = stage1NcBasicBlockCnt + ((stage1NcTailBlockLen != 0) ? 1 : 0);
    for (int64_t ncLoopIdx = 0; ncLoopIdx < ncLoopCnt; ncLoopIdx++) {
        int64_t curNC = (ncLoopIdx == stage1NcBasicBlockCnt && stage1NcTailBlockLen != 0) ? stage1NcTailBlockLen :
                                                                                            stage1NcFactor;
        int64_t ncOff = ncLoopIdx * stage1NcFactor; // 核内 NC 行偏移
        // dy/x 1D 搬入：ds=x*dy、db=dy
        LocalTensor<T> dyTile = inQueueDy.AllocTensor<T>();
        CopyIn(dyTile, dyInTensorGMStage1[ncOff], curNC);
        inQueueDy.EnQue(dyTile);
        LocalTensor<T> xTile = inQueueX.AllocTensor<T>();
        CopyIn(xTile, xInTensorGMStage1[ncOff], curNC);
        inQueueX.EnQue(xTile);
        dyTile = inQueueDy.DeQue<T>();
        xTile = inQueueX.DeQue<T>();
        LocalTensor<float> dsOut = outQueueDs.AllocTensor<float>();
        LocalTensor<float> dbOut = outQueueDb.AllocTensor<float>();
        LocalTensor<U> dbetaOut;
        Stage1Hw1FlatDualVF(dyTile, xTile, dsOut, dbOut, curNC);
        if (N1Direct) {
            // db 流即 dbeta
            dbetaOut = outQueueDb.AllocTensor<U>();
            Stage1CastRowToUVF(dbOut, dbetaOut, curNC);
        }
        inQueueDy.FreeTensor(dyTile);
        inQueueX.FreeTensor(xTile);
        // 搬出到 wsDs/wsDb 或 dbetaOut
        if (wsWriteNeeded) {
            outQueueDs.EnQue(dsOut);
            outQueueDb.EnQue(dbOut);
            dsOut = outQueueDs.DeQue<float>();
            dbOut = outQueueDb.DeQue<float>();
            CopyOut(dsWorkspaceGMStage1[ncOff], dsOut, curNC);
            CopyOut(dbWorkspaceGMStage1[ncOff], dbOut, curNC);
        }
        outQueueDs.FreeTensor(dsOut);
        if (N1Direct) {
            outQueueDb.EnQue(dbetaOut);
            dbetaOut = outQueueDb.DeQue<U>();
            CopyOut(dbetaOutTensorGMStage1[ncOff], dbetaOut, curNC); // 核基址视图 + 核内偏移
            outQueueDb.FreeTensor(dbetaOut);
        }
        outQueueDb.FreeTensor(dbOut);
    }
}

// N=1 dbeta 直出
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage1CopyOutDbetaDirect(
    const LocalTensor<float>& dbCacheRow, int64_t ncOff, int64_t curNC)
{
    LocalTensor<U> dbetaOut = outQueueDb.AllocTensor<U>();
    Stage1CastRowToUVF(dbCacheRow, dbetaOut, curNC);
    outQueueDb.EnQue(dbetaOut);
    dbetaOut = outQueueDb.DeQue<U>();
    CopyOut(dbetaOutTensorGMStage1[ncOff], dbetaOut, curNC); // 核基址视图 + 核内偏移
    outQueueDb.FreeTensor(dbetaOut);
}

// HW=1 flat 双流VF：ds=x*dy、db=dy
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::Stage1Hw1FlatDualVF(const LocalTensor<T>& dyTile,
                                                                              const LocalTensor<T>& xTile,
                                                                              const LocalTensor<float>& dsOut,
                                                                              const LocalTensor<float>& dbOut,
                                                                              int64_t curNC)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsOut.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbOut.GetPhyAddr();
    uint16_t loopCnt = static_cast<uint16_t>((curNC + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        MaskReg preg;
        Reg::AddrReg aT;   // dy/x 偏移
        Reg::AddrReg aF32; // ds/db 偏移
        uint32_t sreg = static_cast<uint32_t>(curNC);
        for (uint16_t i = 0; i < loopCnt; i++) {
            preg = UpdateMask<float>(sreg);
            aT = Reg::CreateAddrReg<T>(i, VecLen_);
            aF32 = Reg::CreateAddrReg<float>(i, VecLen_);
            LoadOneTensorForDtypeT<T>(ubDy, vregDy, preg, aT);
            LoadOneTensorForDtypeT<T>(ubX, vregX, preg, aT);
            Mul(vregX, vregX, vregDy, preg);
            StoreAlign(ubDs, vregX, aF32, preg);
            StoreAlign(ubDb, vregDy, aF32, preg);
        }
    }
}

// fp32 结果行 cast 到 U
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::Stage1CastRowToUVF(const LocalTensor<float>& srcRow,
                                                                             const LocalTensor<U>& dstU, int64_t curNC)
{
    __ubuf__ float* ubSrc = (__ubuf__ float*)srcRow.GetPhyAddr();
    __ubuf__ U* ubDst = (__ubuf__ U*)dstU.GetPhyAddr();
    uint16_t loopCnt = static_cast<uint16_t>((curNC + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> srcReg;
        MaskReg preg;
        uint32_t sreg = static_cast<uint32_t>(curNC);
        Reg::AddrReg aSrc; // 源行
        Reg::AddrReg aDst; // 目标行
        for (uint16_t i = 0; i < loopCnt; i++) {
            preg = UpdateMask<float>(sreg);
            aSrc = Reg::CreateAddrReg<float>(i, VecLen_);
            aDst = Reg::CreateAddrReg<U>(i, VecLen_);
            LoadAlign(srcReg, ubSrc, aSrc);
            StoreOneTensorForDtypeT<U>(ubDst, srcReg, preg, aDst);
        }
    }
}

// ==================== stage2: NC reduce成NG + dgamma + c2/c3 ====================
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage2Init()
{
    // ===== tiling 标量下发 =====
    GET_TILING_DATA_MEMBER(GroupNormGradCpgHwRecomputeTilingData, cPerGStage2, stage2Td, tilingDataAddr_);
    stage2GFactor = stage2Td.stage2GFactor;
    stage2CpgFactor = stage2Td.stage2CpgFactor;
    stage2CpgBasicBlockLoopCnt = stage2Td.stage2CpgBasicBlockLoopCnt;

    // ---- G 方向派生 ----
    stage2GLoopCnt = CeilDiv(G, static_cast<int64_t>(stage2GFactor));
    stage2GTailBlockLen = G % stage2GFactor;
    stage2GFactorAlign = CeilAlign(stage2GFactor, GF_CPG_ALIGN_ELEMS);
    stage2CpgFactorAlign = CeilAlign(stage2CpgFactor, GF_CPG_ALIGN_ELEMS);

    // ---- 本核 NGLoop 块范围 ----
    uint32_t ngLoopPerCore = stage2Td.stage2NGLoopPerCore;
    bool isTailCore = (curBlockIdx_ == static_cast<int32_t>(stage2UsedCoreNum - 1));
    int64_t ngLoopBlocks = N * stage2GLoopCnt;
    stage2NGLoopCurCore = isTailCore ? ngLoopBlocks - static_cast<int64_t>(ngLoopPerCore) *
                                                          (static_cast<int64_t>(stage2UsedCoreNum) - 1) :
                                       static_cast<int64_t>(ngLoopPerCore);
    gCurCoreFirstIdx = static_cast<int64_t>(curBlockIdx_) * ngLoopPerCore;

    // ---- Cpg 方向派生 ----
    stage2CpgFullBlockCnt = CPerG / stage2CpgFactor;
    stage2CpgMainFoldCnt = stage2CpgFullBlockCnt - stage2CpgBasicBlockLoopCnt;
    stage2CpgTailBlockLen = CPerG % stage2CpgFactor;
    stage2ResultCacheId = GetCacheId(stage2CpgBasicBlockLoopCnt - 1);
    stage2CacheBufferCount = stage2ResultCacheId + 1;

    // ===== buffer 分配 =====
    stageBufPool.Reset();
    pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
    stageBufPool.InitBuffer(inQueueMean, DOUBLE_BUFFER, stage2GFactorAlign * sizeof(U)); // mean 行（双 buffer）
    stageBufPool.InitBuffer(inQueueRstd, DOUBLE_BUFFER, stage2GFactorAlign * sizeof(U)); // rstd 行（双 buffer）
    stageBufPool.InitBuffer(meanF32Buf, stage2GFactorAlign * sizeof(float));             // mean fp32 行
    stageBufPool.InitBuffer(rstdF32Buf, stage2GFactorAlign * sizeof(float));             // rstd fp32 行
    uint32_t blockBufSize = stage2GFactor * stage2CpgFactorAlign * sizeof(float);
    stageBufPool.InitBuffer(inQueueDs, DOUBLE_BUFFER, blockBufSize); // ds 块（双 buffer）
    stageBufPool.InitBuffer(inQueueDb, DOUBLE_BUFFER, blockBufSize); // db 块（双 buffer）
    if (dgammaIsRequire) {
        stageBufPool.InitBuffer(outQueueDgamma, DOUBLE_BUFFER, blockBufSize); // dgamma 搬出（双 buffer）
    }
    if (dxIsRequire) {
        stageBufPool.InitBuffer(inQueueGamma, DOUBLE_BUFFER,
                                stage2GFactor * stage2CpgFactorAlign * sizeof(U)); // gamma 块（双 buffer）
        stageBufPool.InitBuffer(dsSumCacheBuf, stage2CacheBufferCount * stage2GFactorAlign * sizeof(float)); // ds cache
        stageBufPool.InitBuffer(dbSumCacheBuf, stage2CacheBufferCount * stage2GFactorAlign * sizeof(float)); // db cache
        stageBufPool.InitBuffer(sumPartBuf, stage2GFactorAlign * sizeof(float)); // 轮内 reduce 结果行
        if (stage2CpgFactor > CONST_TWO * VecLen_) {
            int64_t foldPoint = FindNearestPower2(
                CeilDiv(static_cast<int64_t>(stage2CpgFactor), static_cast<int64_t>(VecLen_)));
            uint32_t reduceTmpStride = static_cast<uint32_t>(
                Aligned(foldPoint, static_cast<int64_t>(BLOCK_BYTES / sizeof(float))));
            stageBufPool.InitBuffer(reduceSumTmpBuf, stage2GFactor * reduceTmpStride * sizeof(float)); // 折叠临时
        } else {
            stageBufPool.InitBuffer(reduceSumTmpBuf, VecLen_ * sizeof(float)); // 折叠临时
        }
        stageBufPool.InitBuffer(outQueueNgRow, DOUBLE_BUFFER, stage2GFactorAlign * sizeof(float)); // c2/c3 搬出
    }
}

// 本核NGLoop块loop
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage2Process()
{
    if (!dxIsRequire && !dgammaIsRequire) {
        return;
    }
    LocalTensor<float> meanF32 = meanF32Buf.Get<float>();
    LocalTensor<float> rstdF32 = rstdF32Buf.Get<float>();
    // dx路径专用（无dx时以meanF32占位初始化，避免未初始化对象传入）
    LocalTensor<float> dsSumCache = meanF32;
    LocalTensor<float> dbSumCache = meanF32;
    LocalTensor<float> sumPart = meanF32;
    LocalTensor<float> reduceSumTmp = meanF32;
    if (dxIsRequire) {
        dsSumCache = dsSumCacheBuf.Get<float>();
        dbSumCache = dbSumCacheBuf.Get<float>();
        sumPart = sumPartBuf.Get<float>();
        reduceSumTmp = reduceSumTmpBuf.Get<float>();
    }
    // 循环边界与g方向块数
    const int64_t ngLoopCurCore = stage2NGLoopCurCore;
    const int64_t gLoopCnt = stage2GLoopCnt;
    for (int64_t ngLoopIdx = 0; ngLoopIdx < ngLoopCurCore; ngLoopIdx++) {
        const int64_t ngBlockIdx = gCurCoreFirstIdx + ngLoopIdx;
        const int64_t gIdx = ngBlockIdx % gLoopCnt;
        const int64_t nIdx = ngBlockIdx / gLoopCnt;
        // G尾块行数
        const int64_t curG = (gIdx == gLoopCnt - 1 && stage2GTailBlockLen != 0) ? stage2GTailBlockLen : stage2GFactor;
        const int64_t gOffset = gIdx * stage2GFactor;
        const int64_t ngOffset = nIdx * G + gOffset;
        CpgHwRecomputeStage2ComputeBlock(nIdx, gOffset, ngOffset, curG, meanF32, rstdF32, dsSumCache, dbSumCache,
                                         sumPart, reduceSumTmp);
    }
}

// 单个NGLoop数据块处理
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage2ComputeBlock(
    int64_t nIdx, int64_t gOffset, int64_t ngOffset, int64_t curG, const LocalTensor<float>& meanF32,
    const LocalTensor<float>& rstdF32, const LocalTensor<float>& dsSumCache, const LocalTensor<float>& dbSumCache,
    const LocalTensor<float>& sumPart, const LocalTensor<float>& reduceSumTmp)
{
    // 块内共用的两个行距
    const int64_t cPerG = CPerG;
    const int64_t cpgAlign = stage2CpgFactorAlign;
    // 搬入mean/rstd
    CpgHwRecomputeStage2LoadNgRow(inQueueMean, meanInTensorGM[ngOffset], curG, meanF32);
    CpgHwRecomputeStage2LoadNgRow(inQueueRstd, rstdInTensorGM[ngOffset], curG, rstdF32);
    // 循环次数：无主块时也处理1个尾块
    const int64_t cpgLoopCnt = (stage2CpgBasicBlockLoopCnt != 0) ? stage2CpgBasicBlockLoopCnt : 1;
    for (int64_t cpgLoopIdx = 0; cpgLoopIdx < cpgLoopCnt; cpgLoopIdx++) {
        // 主块列宽：无主块时即尾块
        const int64_t curCpg = (stage2CpgBasicBlockLoopCnt != 0) ? stage2CpgFactor : stage2CpgTailBlockLen;
        const int64_t cpgOff = cpgLoopIdx * stage2CpgFactor;
        const int64_t cStart = gOffset * cPerG + cpgOff; // 组内C起点
        const int64_t ncStart = nIdx * C + cStart;       // NC偏移
        // 块内VF共用的块几何
        const uint32_t cpgNum = static_cast<uint32_t>(curCpg);
        const uint16_t mainVecLoopCnt = static_cast<uint16_t>((cpgNum + VecLen_ - 1) / VecLen_);
        // 主块搬入ds/db/gamma
        LocalTensor<float> dsMain = CpgHwRecomputeStage2LoadBlock(inQueueDs, dsWorkspaceGM[ncStart], curG, curCpg,
                                                                  cPerG, cpgAlign);
        LocalTensor<float> dbMain = CpgHwRecomputeStage2LoadBlock(inQueueDb, dbWorkspaceGM[ncStart], curG, curCpg,
                                                                  cPerG, cpgAlign);
        LocalTensor<U> gammaMain;
        if (dxIsRequire) {
            gammaMain = CpgHwRecomputeStage2LoadBlock(inQueueGamma, gammaInTensorGM[cStart], curG, curCpg, cPerG,
                                                      cpgAlign);
        }
        // dgamma中间量先计算搬出
        if (dgammaIsRequire) {
            if (N == 1) {
                CpgHwRecomputeStage2DgammaN1Direct(cStart, dsMain, dbMain, meanF32, rstdF32, curG, cpgNum, cpgAlign,
                                                   cPerG, mainVecLoopCnt);
            } else {
                CpgHwRecomputeStage2ComputeDgammaBlock(dgammaWorkspaceGM[ncStart], dsMain, dbMain, meanF32, rstdF32,
                                                       curG, cpgNum, cpgAlign, cPerG, mainVecLoopCnt);
            }
        }
        // 主块乘gamma
        if (dxIsRequire) {
            CpgHwRecomputeStage2MulBlockByGamma(dsMain, gammaMain, curG, cpgNum, cpgAlign, mainVecLoopCnt);
            CpgHwRecomputeStage2MulBlockByGamma(dbMain, gammaMain, curG, cpgNum, cpgAlign, mainVecLoopCnt);
            inQueueGamma.FreeTensor(gammaMain);
        }
        // 折叠块计算后 Add 到主块上
        const bool hasFold = (stage2CpgBasicBlockLoopCnt != 0) &&
                             ((cpgLoopIdx < stage2CpgMainFoldCnt) ||
                              (cpgLoopIdx == stage2CpgMainFoldCnt && stage2CpgTailBlockLen > 0 &&
                               stage2CpgFullBlockCnt != 0));
        if (hasFold) {
            const int64_t foldCpg = (cpgLoopIdx < stage2CpgMainFoldCnt) ? stage2CpgFactor : stage2CpgTailBlockLen;
            const int64_t foldCOff = (cpgLoopIdx + stage2CpgBasicBlockLoopCnt) * stage2CpgFactor;
            const int64_t foldCStart = gOffset * cPerG + foldCOff;
            const int64_t foldNcStart = nIdx * C + foldCStart;
            const uint32_t foldCpgNum = static_cast<uint32_t>(foldCpg);
            const uint16_t foldVecLoopCnt = static_cast<uint16_t>((foldCpgNum + VecLen_ - 1) / VecLen_);
            LocalTensor<float> dsFold = CpgHwRecomputeStage2LoadBlock(inQueueDs, dsWorkspaceGM[foldNcStart], curG,
                                                                      foldCpg, cPerG, cpgAlign);
            LocalTensor<float> dbFold = CpgHwRecomputeStage2LoadBlock(inQueueDb, dbWorkspaceGM[foldNcStart], curG,
                                                                      foldCpg, cPerG, cpgAlign);
            LocalTensor<U> gammaFold;
            if (dxIsRequire) {
                gammaFold = CpgHwRecomputeStage2LoadBlock(inQueueGamma, gammaInTensorGM[foldCStart], curG, foldCpg,
                                                          cPerG, cpgAlign);
            }
            if (dgammaIsRequire) {
                if (N == 1) {
                    CpgHwRecomputeStage2DgammaN1Direct(foldCStart, dsFold, dbFold, meanF32, rstdF32, curG, foldCpgNum,
                                                       cpgAlign, cPerG, foldVecLoopCnt);
                } else {
                    CpgHwRecomputeStage2ComputeDgammaBlock(dgammaWorkspaceGM[foldNcStart], dsFold, dbFold, meanF32,
                                                           rstdF32, curG, foldCpgNum, cpgAlign, cPerG, foldVecLoopCnt);
                }
            }
            if (dxIsRequire) {
                CpgHwRecomputeStage2MulBlockByGamma(dsFold, gammaFold, curG, foldCpgNum, cpgAlign, foldVecLoopCnt);
                CpgHwRecomputeStage2MulBlockByGamma(dbFold, gammaFold, curG, foldCpgNum, cpgAlign, foldVecLoopCnt);
                inQueueGamma.FreeTensor(gammaFold);
                VectorAdd(dsMain, dsMain, dsFold, curG, foldCpg, cpgAlign);
                VectorAdd(dbMain, dbMain, dbFold, curG, foldCpg, cpgAlign);
            }
            inQueueDs.FreeTensor(dsFold);
            inQueueDb.FreeTensor(dbFold);
        }
        // 数据块按行AR reduce成[curG]
        if (dxIsRequire) {
            const int64_t cacheId = GetCacheId(cpgLoopIdx);
            LastReduceSum(sumPart, dsMain, reduceSumTmp, curG, curCpg, cpgAlign);
            UpdateCache(dsSumCache, sumPart, cacheId, stage2GFactorAlign, curG);
            LastReduceSum(sumPart, dbMain, reduceSumTmp, curG, curCpg, cpgAlign);
            UpdateCache(dbSumCache, sumPart, cacheId, stage2GFactorAlign, curG);
        }
        inQueueDs.FreeTensor(dsMain);
        inQueueDb.FreeTensor(dbMain);
    }
    // 取出二分树结果（sum1/sum2）计算c2/c3
    if (dxIsRequire) {
        const float d = static_cast<float>(cPerG * HxW);
        const float s = 1.0f / d;
        LocalTensor<float> c2Row = outQueueNgRow.AllocTensor<float>();
        LocalTensor<float> c3Row = outQueueNgRow.AllocTensor<float>();
        CpgHwRecomputeComputeC2C3Rows(dsSumCache[stage2ResultCacheId * stage2GFactorAlign],
                                      dbSumCache[stage2ResultCacheId * stage2GFactorAlign], meanF32, rstdF32, c2Row,
                                      c3Row, curG, s);
        outQueueNgRow.EnQue(c2Row);
        c2Row = outQueueNgRow.DeQue<float>();
        CopyOut(c2GM[ngOffset], c2Row, curG);
        outQueueNgRow.FreeTensor(c2Row);
        outQueueNgRow.EnQue(c3Row);
        c3Row = outQueueNgRow.DeQue<float>();
        CopyOut(c3GM[ngOffset], c3Row, curG);
        outQueueNgRow.FreeTensor(c3Row);
    }
}

// mean/rstd整行搬入并落fp32行
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage2LoadNgRow(
    TQue<QuePosition::VECIN, 1>& inQueue, const GlobalTensor<U>& srcGM, int64_t curG, const LocalTensor<float>& f32Row)
{
    LocalTensor<U> ngRow = inQueue.AllocTensor<U>();
    CopyIn(ngRow, srcGM, curG);
    inQueue.EnQue(ngRow);
    ngRow = inQueue.DeQue<U>();
    if constexpr (IsSameType<U, float>::value) {
        CopyUB2UB(f32Row, ngRow, curG);
    } else {
        CastToFp32From(f32Row, ngRow, curG);
    }
    inQueue.FreeTensor(ngRow);
}

// [curG,curCpg]数据块搬入
template <typename T, typename U>
template <typename V>
__aicore__ inline LocalTensor<V> GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage2LoadBlock(
    TQue<QuePosition::VECIN, 1>& inQueue, const GlobalTensor<V>& srcGM, int64_t curG, int64_t curCpg, int64_t cPerG,
    int64_t cpgAlign)
{
    LocalTensor<V> block = inQueue.AllocTensor<V>();
    CopyIn(block, srcGM, curG, curCpg, cpgAlign, cPerG);
    inQueue.EnQue(block);
    return inQueue.DeQue<V>();
}

// dgamma中间量
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage2ComputeDgammaBlock(
    const GlobalTensor<float>& dgammaGM, const LocalTensor<float>& dsBlock, const LocalTensor<float>& dbBlock,
    const LocalTensor<float>& meanF32, const LocalTensor<float>& rstdF32, int64_t curG, uint32_t cpgNum,
    uint32_t cpgAlign, int64_t cPerG, uint16_t vecLoopCnt)
{
    LocalTensor<float> dgammaBlock = outQueueDgamma.AllocTensor<float>();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsBlock.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbBlock.GetPhyAddr();
    __ubuf__ float* ubMean = (__ubuf__ float*)meanF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ float* ubDgamma = (__ubuf__ float*)dgammaBlock.GetPhyAddr();
    const uint16_t gNum = static_cast<uint16_t>(curG);
    __VEC_SCOPE__
    {
        RegTensor<float> dsReg;
        RegTensor<float> dbReg;
        RegTensor<float> meanReg;
        RegTensor<float> rstdReg;
        Reg::AddrReg aRow;   // mean/rstd逐g偏移
        Reg::AddrReg aBlock; // ds/db/dgamma共用
        MaskReg preg;
        for (uint16_t g = 0; g < gNum; g++) {
            aRow = Reg::CreateAddrReg<float>(g, 1);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(meanReg, ubMean, aRow);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, ubRstd, aRow);
            uint32_t sreg = cpgNum;
            for (uint16_t i = 0; i < vecLoopCnt; i++) {
                preg = UpdateMask<float>(sreg);
                aBlock = Reg::CreateAddrReg<float>(g, cpgAlign, i, VecLen_);
                LoadAlign(dsReg, ubDs, aBlock);
                LoadAlign(dbReg, ubDb, aBlock);
                // dgamma = (ds - db*mean) * rstd
                Neg(dbReg, dbReg, preg);
                MulAddDst(dsReg, dbReg, meanReg, preg);
                Mul(dsReg, dsReg, rstdReg, preg);
                StoreAlign(ubDgamma, dsReg, aBlock, preg);
            }
        }
    }
    outQueueDgamma.EnQue(dgammaBlock);
    dgammaBlock = outQueueDgamma.DeQue<float>();
    CopyOut(dgammaGM, dgammaBlock, curG, cpgNum, cPerG, cpgAlign);
    outQueueDgamma.FreeTensor(dgammaBlock);
}

// N=1 dgamma直出
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage2DgammaN1Direct(
    int64_t cStart, const LocalTensor<float>& dsBlock, const LocalTensor<float>& dbBlock,
    const LocalTensor<float>& meanF32, const LocalTensor<float>& rstdF32, int64_t curG, uint32_t cpgNum,
    uint32_t cpgAlign, int64_t cPerG, uint16_t vecLoopCnt)
{
    LocalTensor<U> dgammaBlock = outQueueDgamma.AllocTensor<U>();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsBlock.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbBlock.GetPhyAddr();
    __ubuf__ float* ubMean = (__ubuf__ float*)meanF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ U* ubDgamma = (__ubuf__ U*)dgammaBlock.GetPhyAddr();
    const uint16_t gNum = static_cast<uint16_t>(curG);
    __VEC_SCOPE__
    {
        RegTensor<float> dsReg;
        RegTensor<float> dbReg;
        RegTensor<float> meanReg;
        RegTensor<float> rstdReg;
        Reg::AddrReg aRow;   // mean/rstd逐g偏移
        Reg::AddrReg aBlock; // ds/db共用
        Reg::AddrReg aOut;   // dgamma落U
        MaskReg preg;
        for (uint16_t g = 0; g < gNum; g++) {
            aRow = Reg::CreateAddrReg<float>(g, 1);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(meanReg, ubMean, aRow);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, ubRstd, aRow);
            uint32_t sreg = cpgNum;
            for (uint16_t i = 0; i < vecLoopCnt; i++) {
                preg = UpdateMask<float>(sreg);
                aBlock = Reg::CreateAddrReg<float>(g, cpgAlign, i, VecLen_);
                aOut = Reg::CreateAddrReg<U>(g, cpgAlign, i, VecLen_);
                LoadAlign(dsReg, ubDs, aBlock);
                LoadAlign(dbReg, ubDb, aBlock);
                // dgamma = (ds - db*mean) * rstd
                Neg(dbReg, dbReg, preg);
                MulAddDst(dsReg, dbReg, meanReg, preg);
                Mul(dsReg, dsReg, rstdReg, preg);
                StoreOneTensorForDtypeT<U>(ubDgamma, dsReg, preg, aOut);
            }
        }
    }
    outQueueDgamma.EnQue(dgammaBlock);
    dgammaBlock = outQueueDgamma.DeQue<U>();
    CopyOut(dgammaOutTensorGM[cStart], dgammaBlock, curG, cpgNum, cPerG, cpgAlign);
    outQueueDgamma.FreeTensor(dgammaBlock);
}

// 数据块乘gamma
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage2MulBlockByGamma(
    const LocalTensor<float>& block, const LocalTensor<U>& gammaBlock, int64_t curG, uint32_t cpgNum, uint32_t cpgAlign,
    uint16_t vecLoopCnt)
{
    __ubuf__ float* ubBlock = (__ubuf__ float*)block.GetPhyAddr();
    __ubuf__ U* ubGamma = (__ubuf__ U*)gammaBlock.GetPhyAddr();
    const uint16_t gNum = static_cast<uint16_t>(curG);
    __VEC_SCOPE__
    {
        RegTensor<float> vReg;
        RegTensor<float> gammaReg;
        Reg::AddrReg aBlock; // block偏移
        Reg::AddrReg aGamma; // gamma偏移
        MaskReg preg;
        for (uint16_t g = 0; g < gNum; g++) {
            uint32_t sreg = cpgNum;
            for (uint16_t i = 0; i < vecLoopCnt; i++) {
                preg = UpdateMask<float>(sreg);
                aBlock = Reg::CreateAddrReg<float>(g, cpgAlign, i, VecLen_);
                aGamma = Reg::CreateAddrReg<U>(g, cpgAlign, i, VecLen_);
                LoadAlign(vReg, ubBlock, aBlock);
                LoadOneTensorForDtypeT<U>(ubGamma, gammaReg, preg, aGamma);
                Mul(vReg, vReg, gammaReg, preg);
                StoreAlign(ubBlock, vReg, aBlock, preg);
            }
        }
    }
}

// c2/c3行计算（结合顺序不可改写）
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeComputeC2C3Rows(
    const LocalTensor<float>& sum1Res, const LocalTensor<float>& sum2Res, const LocalTensor<float>& meanF32,
    const LocalTensor<float>& rstdF32, const LocalTensor<float>& c2Res, const LocalTensor<float>& c3Res,
    const int64_t ngCount, const float s)
{
    __ubuf__ float* ubSum1 = (__ubuf__ float*)sum1Res.GetPhyAddr();
    __ubuf__ float* ubSum2 = (__ubuf__ float*)sum2Res.GetPhyAddr();
    __ubuf__ float* ubMean = (__ubuf__ float*)meanF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ float* ubC2 = (__ubuf__ float*)c2Res.GetPhyAddr();
    __ubuf__ float* ubC3 = (__ubuf__ float*)c3Res.GetPhyAddr();
    uint16_t loopCnt = static_cast<uint16_t>((ngCount + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vSum1;
        RegTensor<float> vSum2;
        RegTensor<float> vMean;
        RegTensor<float> vRstd;
        RegTensor<float> vC2;
        RegTensor<float> vT;
        RegTensor<float> vU;
        MaskReg preg;
        uint32_t sreg = static_cast<uint32_t>(ngCount);
        Reg::AddrReg aRow; // 六流共用
        for (uint16_t i = 0; i < loopCnt; i++) {
            preg = UpdateMask<float>(sreg);
            aRow = Reg::CreateAddrReg<float>(i, VecLen_);
            LoadAlign(vSum1, ubSum1, aRow);
            LoadAlign(vSum2, ubSum2, aRow);
            LoadAlign(vMean, ubMean, aRow);
            LoadAlign(vRstd, ubRstd, aRow);
            // c2 = (sum2*mean + (0 - sum1)) * rstd * rstd * rstd * s
            Neg(vC2, vSum1, preg);
            MulAddDst(vC2, vSum2, vMean, preg);
            Mul(vC2, vC2, vRstd, preg);
            Mul(vC2, vC2, vRstd, preg);
            Mul(vC2, vC2, vRstd, preg);
            Muls(vC2, vC2, s, preg);
            StoreAlign(ubC2, vC2, aRow, preg);
            // c3 = (0 - c2)*mean + (0 - sum2*rstd*s)
            Neg(vT, vC2, preg);
            Mul(vU, vSum2, vRstd, preg);
            Muls(vU, vU, s, preg);
            Neg(vU, vU, preg);
            MulAddDst(vU, vT, vMean, preg);
            StoreAlign(ubC3, vU, aRow, preg);
        }
    }
}

// ============================ stage3: 计算dx（NGCpgLoop分核、cpg切UB） ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage3Init()
{
    // ===== tiling 标量下发 =====
    GET_TILING_DATA_MEMBER(GroupNormGradCpgHwRecomputeTilingData, cPerGStage3, stage3Td, tilingDataAddr_);
    stage3CpgFactor = stage3Td.stage3CpgFactor;
    stage3HwFactor = stage3Td.stage3HwFactor;
    // ---- HW 分块行 pitch（行首 32B 对齐）----
    stage3HwAlign = CeilAlign(stage3HwFactor, static_cast<uint32_t>(BLOCK_BYTES / sizeof(T)));

    // ---- Cpg/HW 方向派生 ----
    stage3CpgLoopCnt = CeilDiv(CPerG, static_cast<int64_t>(stage3CpgFactor));
    stage3CpgTail = CPerG % stage3CpgFactor;
    stage3CpgFactorAlign = CeilAlign(stage3CpgFactor, GF_CPG_ALIGN_ELEMS);
    stage3HwBasicBlockCnt = HxW / stage3HwFactor;
    stage3HwTail = HxW % stage3HwFactor;

    // ---- 本核 NGCpg 块范围 ----
    uint32_t ngcpgPerCore = stage3Td.stage3NGCpgLoopPerCore;
    bool isTailCore = (curBlockIdx_ == static_cast<int32_t>(stage3UsedCoreNum - 1));
    int64_t ngcpgBlocks = N * G * stage3CpgLoopCnt;
    stage3NGCpgLoopCurCore = isTailCore ? ngcpgBlocks - static_cast<int64_t>(ngcpgPerCore) *
                                                            (static_cast<int64_t>(stage3UsedCoreNum) - 1) :
                                          static_cast<int64_t>(ngcpgPerCore);
    ngcpgCurCoreFirstIdx = static_cast<int64_t>(curBlockIdx_) * ngcpgPerCore;

    stage3HwLoopCnt = stage3HwBasicBlockCnt + ((stage3HwTail != 0) ? 1 : 0);
    int64_t workItems = ngcpgBlocks * stage3HwLoopCnt;
    int64_t workPerBlock = CeilDiv(workItems, static_cast<int64_t>(GetBlockNum()));
    stage3WorkStart = static_cast<int64_t>(curBlockIdx_) * workPerBlock;
    stage3WorkEnd = (stage3WorkStart + workPerBlock < workItems) ? stage3WorkStart + workPerBlock : workItems;
    if (stage3WorkStart > workItems) {
        stage3WorkStart = workItems;
    }

    // ===== buffer 分配 =====
    stageBufPool.Reset();
    pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
    uint32_t dxBufSize = stage3CpgFactor * stage3HwAlign * sizeof(T);
    stageBufPool.InitBuffer(inQueueDy3, DOUBLE_BUFFER, dxBufSize); // dy 块（双 buffer）
    stageBufPool.InitBuffer(inQueueX3, DOUBLE_BUFFER, dxBufSize);  // x 块（双 buffer）
    stageBufPool.InitBuffer(outQueueDx, DOUBLE_BUFFER, dxBufSize); // dx 搬出（双 buffer）
    stageBufPool.InitBuffer(inQueueGamma3, DOUBLE_BUFFER, stage3CpgFactorAlign * sizeof(U)); // gamma 块（双 buffer）
    stageBufPool.InitBuffer(rstdMulGammaBuf, stage3CpgFactorAlign * sizeof(float));          // rstd*gamma 行
}

// rstd 标量读取
template <typename T, typename U>
__aicore__ inline float GroupNormGradCpgHwRecompute<T, U>::LoadRstdScalar(int64_t ngIdx)
{
    if constexpr (IsSameType<U, bfloat16_t>::value) {
        return ToFloat(rstdInTensorGM.GetValue(ngIdx));
    } else if constexpr (IsSameType<U, half>::value) {
        return static_cast<float>(rstdInTensorGM.GetValue(ngIdx));
    } else {
        return rstdInTensorGM.GetValue(ngIdx);
    }
}

// 本核 NGCpg 块 loop
template <typename T, typename U>
template <bool HW1>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage3Process()
{
    LocalTensor<float> rstdMulGamma = rstdMulGammaBuf.Get<float>();
    int64_t bBegin = stage3WorkStart / stage3HwLoopCnt;
    int64_t bEnd = CeilDiv(stage3WorkEnd, stage3HwLoopCnt);
    for (int64_t ngcpgBlockIdx = bBegin; ngcpgBlockIdx < bEnd; ngcpgBlockIdx++) {
        int64_t hwBegin = (ngcpgBlockIdx == bBegin) ? stage3WorkStart - bBegin * stage3HwLoopCnt : 0;
        int64_t hwEnd = (ngcpgBlockIdx == bEnd - 1) ? stage3WorkEnd - ngcpgBlockIdx * stage3HwLoopCnt : stage3HwLoopCnt;
        int64_t ngIdx = ngcpgBlockIdx / stage3CpgLoopCnt;
        int64_t cpgIdx = ngcpgBlockIdx % stage3CpgLoopCnt;
        // Cpg尾块定位
        int64_t curCpg = (cpgIdx == stage3CpgLoopCnt - 1 && stage3CpgTail != 0) ? stage3CpgTail : stage3CpgFactor;
        // c2/c3/rstd 标量
        float c2 = c2GM.GetValue(ngIdx);
        float c3 = c3GM.GetValue(ngIdx);
        float rstdScalar = LoadRstdScalar(ngIdx);
        int64_t gIdx = ngIdx % G;
        int64_t nIdx = ngIdx / G;
        int64_t cpgOffset = gIdx * CPerG + cpgIdx * stage3CpgFactor;
        if constexpr (HW1) {
            CpgHwRecomputeStage3ComputeBlockHw1(nIdx, cpgOffset, curCpg, rstdScalar, c2, c3, rstdMulGamma);
        } else {
            CpgHwRecomputeStage3ComputeBlock(nIdx, cpgOffset, curCpg, rstdScalar, c2, c3, rstdMulGamma, hwBegin, hwEnd);
        }
    }
}

// 单个NGCpg数据块计算
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage3ComputeBlock(
    int64_t nIdx, int64_t cpgOffset, int64_t curCpg, float rstdScalar, float c2, float c3,
    const LocalTensor<float>& rstdMulGamma, int64_t hwBegin, int64_t hwEnd)
{
    // gamma 搬入，算 rstd*gamma 行
    LocalTensor<U> gammaU = inQueueGamma3.AllocTensor<U>();
    CopyIn(gammaU, gammaInTensorGM[cpgOffset], curCpg);
    inQueueGamma3.EnQue(gammaU);
    gammaU = inQueueGamma3.DeQue<U>();
    Stage3ComputeRstdMulGammaRow(rstdMulGamma, gammaU, rstdScalar, curCpg);
    inQueueGamma3.FreeTensor(gammaU);
    // HW方向分块内循环
    int64_t gmRowBase = (nIdx * C + cpgOffset) * HxW;
    for (int64_t hwLoopIdx = hwBegin; hwLoopIdx < hwEnd; hwLoopIdx++) {
        int64_t curHw = (hwLoopIdx < stage3HwBasicBlockCnt) ? stage3HwFactor : stage3HwTail;
        int64_t blockOffset = gmRowBase + hwLoopIdx * stage3HwFactor;
        // 搬入 dy/x 数据块
        LocalTensor<T> dyTensor = inQueueDy3.AllocTensor<T>();
        CopyIn(dyTensor, dyInTensorGM[blockOffset], curCpg, curHw, stage3HwAlign, HxW);
        inQueueDy3.EnQue(dyTensor);
        LocalTensor<T> xTensor = inQueueX3.AllocTensor<T>();
        CopyIn(xTensor, xInTensorGM[blockOffset], curCpg, curHw, stage3HwAlign, HxW);
        inQueueX3.EnQue(xTensor);
        dyTensor = inQueueDy3.DeQue<T>();
        xTensor = inQueueX3.DeQue<T>();
        // 计算 dx 数据块
        LocalTensor<T> dxTensor = outQueueDx.AllocTensor<T>();
        Stage3ComputeDxBlock(dxTensor, dyTensor, xTensor, rstdMulGamma, c2, c3, curCpg, curHw, stage3HwAlign);
        inQueueDy3.FreeTensor(dyTensor);
        inQueueX3.FreeTensor(xTensor);
        outQueueDx.EnQue(dxTensor);
        dxTensor = outQueueDx.DeQue<T>();
        // 搬出 dx 数据块
        CopyOut(dxOutTensorGM[blockOffset], dxTensor, curCpg, curHw, HxW, stage3HwAlign);
        outQueueDx.FreeTensor(dxTensor);
    }
}

// ==================== HW=1高速分支：stage3 flat dx ====================
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::CpgHwRecomputeStage3ComputeBlockHw1(
    int64_t nIdx, int64_t cpgOffset, int64_t curCpg, float rstdScalar, float c2, float c3,
    const LocalTensor<float>& rstdMulGamma)
{
    // gamma 搬入，算 rstd*gamma 行
    LocalTensor<U> gammaU = inQueueGamma3.AllocTensor<U>();
    CopyIn(gammaU, gammaInTensorGM[cpgOffset], curCpg);
    inQueueGamma3.EnQue(gammaU);
    gammaU = inQueueGamma3.DeQue<U>();
    Stage3ComputeRstdMulGammaRow(rstdMulGamma, gammaU, rstdScalar, curCpg);
    inQueueGamma3.FreeTensor(gammaU);
    // HW=1：dy/x/dx 1D 直搬
    int64_t gmBase = nIdx * C + cpgOffset;
    LocalTensor<T> dyTensor = inQueueDy3.AllocTensor<T>();
    CopyIn(dyTensor, dyInTensorGM[gmBase], curCpg);
    inQueueDy3.EnQue(dyTensor);
    LocalTensor<T> xTensor = inQueueX3.AllocTensor<T>();
    CopyIn(xTensor, xInTensorGM[gmBase], curCpg);
    inQueueX3.EnQue(xTensor);
    dyTensor = inQueueDy3.DeQue<T>();
    xTensor = inQueueX3.DeQue<T>();
    // flat dx VF
    LocalTensor<T> dxTensor = outQueueDx.AllocTensor<T>();
    Stage3Hw1FlatDxVF(dxTensor, dyTensor, xTensor, rstdMulGamma, c2, c3, curCpg);
    inQueueDy3.FreeTensor(dyTensor);
    inQueueX3.FreeTensor(xTensor);
    outQueueDx.EnQue(dxTensor);
    dxTensor = outQueueDx.DeQue<T>();
    CopyOut(dxOutTensorGM[gmBase], dxTensor, curCpg); // 1D 直搬
    outQueueDx.FreeTensor(dxTensor);
}

// HW=1 flat dx VF：dx = x*c2 + dy*(rstd*gamma) + c3
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::Stage3Hw1FlatDxVF(const LocalTensor<T>& dxTensor,
                                                                            const LocalTensor<T>& dyTensor,
                                                                            const LocalTensor<T>& xTensor,
                                                                            const LocalTensor<float>& prodRow, float c2,
                                                                            float c3, int64_t curCpg)
{
    __ubuf__ T* ubDx = (__ubuf__ T*)dxTensor.GetPhyAddr();
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTensor.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTensor.GetPhyAddr();
    __ubuf__ float* ubProd = (__ubuf__ float*)prodRow.GetPhyAddr();
    uint16_t loopCnt = static_cast<uint16_t>((curCpg + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        RegTensor<float> prodReg;
        RegTensor<float> c2Reg;
        RegTensor<float> c3Reg;
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        MaskReg preg;
        // c2/c3 广播
        Duplicate(c2Reg, c2, pregAll);
        Duplicate(c3Reg, c3, pregAll);
        uint32_t sreg = static_cast<uint32_t>(curCpg);
        Reg::AddrReg aT;   // dy/x/dx 共用
        Reg::AddrReg aF32; // prod 行
        for (uint16_t i = 0; i < loopCnt; i++) {
            preg = UpdateMask<float>(sreg);
            aT = Reg::CreateAddrReg<T>(i, VecLen_);
            aF32 = Reg::CreateAddrReg<float>(i, VecLen_);
            LoadOneTensorForDtypeT<T>(ubDy, vregDy, preg, aT);
            LoadOneTensorForDtypeT<T>(ubX, vregX, preg, aT);
            LoadAlign(prodReg, ubProd, aF32); // rstd*gamma 行
            Mul(vregX, vregX, c2Reg, preg);
            MulAddDst(vregX, vregDy, prodReg, preg);
            Add(vregX, vregX, c3Reg, preg);
            StoreOneTensorForDtypeT<T>(ubDx, vregX, preg, aT);
        }
    }
}

// rstd*gamma 行
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::Stage3ComputeRstdMulGammaRow(
    const LocalTensor<float>& prodRow, const LocalTensor<U>& gammaRow, float rstdScalar, int64_t curCpg)
{
    __ubuf__ U* ubGamma = (__ubuf__ U*)gammaRow.GetPhyAddr();
    __ubuf__ float* ubProd = (__ubuf__ float*)prodRow.GetPhyAddr();
    uint16_t loopCnt = static_cast<uint16_t>((curCpg + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> gammaReg;
        RegTensor<float> prodReg;
        RegTensor<float> rstdReg;
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        MaskReg preg;
        Duplicate(rstdReg, rstdScalar, pregAll);
        uint32_t sreg = static_cast<uint32_t>(curCpg);
        Reg::AddrReg aGamma; // gamma 行
        Reg::AddrReg aProd;  // prod 行
        for (uint16_t i = 0; i < loopCnt; i++) {
            preg = UpdateMask<float>(sreg);
            aGamma = Reg::CreateAddrReg<U>(i, VecLen_);
            aProd = Reg::CreateAddrReg<float>(i, VecLen_);
            LoadOneTensorForDtypeT<U>(ubGamma, gammaReg, preg, aGamma);
            Mul(prodReg, gammaReg, rstdReg, preg);
            StoreAlign(ubProd, prodReg, aProd, preg);
        }
    }
}

// 按行计算dx：dx = x*c2 + dy*(rstd*gamma) + c3
template <typename T, typename U>
__aicore__ inline void GroupNormGradCpgHwRecompute<T, U>::Stage3ComputeDxBlock(
    const LocalTensor<T>& dxTensor, const LocalTensor<T>& dyTensor, const LocalTensor<T>& xTensor,
    const LocalTensor<float>& prodRow, float c2, float c3, int64_t rows, int64_t hw, int64_t pitch)
{
    __ubuf__ T* ubDx = (__ubuf__ T*)dxTensor.GetPhyAddr();
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTensor.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTensor.GetPhyAddr();
    __ubuf__ float* ubProd = (__ubuf__ float*)prodRow.GetPhyAddr();
    const uint32_t hwNum = static_cast<uint32_t>(hw);
    const uint32_t pitchNum = static_cast<uint32_t>(pitch); // 行 pitch
    const uint16_t loopCnt = static_cast<uint16_t>((hwNum + VecLen_ - 1) / static_cast<uint32_t>(VecLen_));
    const uint16_t rowCnt = static_cast<uint16_t>(rows);
    __VEC_SCOPE__
    {
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        RegTensor<float> prodReg;
        RegTensor<float> c2Reg;
        RegTensor<float> c3Reg;
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        // c2/c3 广播
        Duplicate(c2Reg, c2, pregAll);
        Duplicate(c3Reg, c3, pregAll);
        Reg::AddrReg aRow; // prod 行偏移
        Reg::AddrReg aT;   // dy/x/dx 偏移
        MaskReg preg;
        for (uint16_t r = 0; r < rowCnt; r++) {
            aRow = Reg::CreateAddrReg<float>(r, 1);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(prodReg, ubProd, aRow);
            uint32_t remainCnt = hwNum;
            for (uint16_t i = 0; i < loopCnt; i++) {
                preg = UpdateMask<float>(remainCnt);
                aT = Reg::CreateAddrReg<T>(r, pitchNum, i, VecLen_);
                LoadOneTensorForDtypeT<T>(ubDy, vregDy, preg, aT);
                LoadOneTensorForDtypeT<T>(ubX, vregX, preg, aT);
                Mul(vregX, vregX, c2Reg, preg);
                MulAddDst(vregX, vregDy, prodReg, preg);
                Add(vregX, vregX, c3Reg, preg);
                StoreOneTensorForDtypeT<T>(ubDx, vregX, preg, aT);
            }
        }
    }
}

} // namespace GroupNormGrad
#endif // GROUP_NORM_GRAD_CPG_HW_RECOMPUTE_H
