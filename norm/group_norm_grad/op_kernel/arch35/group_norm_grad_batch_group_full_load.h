/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file group_norm_grad_batch_group_full_load.h
 * \brief BatchGroupFullLoad模板kernel（cpg×hw 全载域，tilingKey 601~605）
 */
#ifndef GROUP_NORM_GRAD_BATCH_GROUP_FULL_LOAD_H
#define GROUP_NORM_GRAD_BATCH_GROUP_FULL_LOAD_H

#pragma once

#include "kernel_operator.h"
#include "group_norm_grad_base.h"
#include "group_norm_grad_common.h"
#include "group_norm_grad_ra_reduce_common.h"

namespace GroupNormGrad {
using namespace AscendC;

template <typename T, typename U>
class GroupNormGradBatchGroupFullLoad : public GroupNormGradBase {
public:
    __aicore__ inline GroupNormGradBatchGroupFullLoad() : GroupNormGradBase(){};
    __aicore__ inline ~GroupNormGradBatchGroupFullLoad(){};

    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x, GM_ADDR gamma, GM_ADDR dx,
                                GM_ADDR dgamma, GM_ADDR dbeta, GM_ADDR workspace, GM_ADDR tilingData, TPipe* pipeIn);
    __aicore__ inline void Process();

private:
    // 双 buffer
    constexpr static uint32_t DOUBLE_BUFFER = 2;
    // tile 末尾越界保护元素数（=VecLen_）
    constexpr static uint32_t GUARD_ELEMS = VecLen_;

    // ==================== 主流程 ====================
    __aicore__ inline void FuseStageProcess();
    // dy/x tile 搬入
    __aicore__ inline void FuseStageLoadDyXTile(int64_t tileBase, uint32_t curG, uint32_t rows, uint32_t cpgNum,
                                                uint32_t cpgAlign, uint32_t hwAlign, uint32_t hwSize);

    // ==================== 搬入 ====================
    __aicore__ inline void FuseStageLoadMeanRstd(int64_t ngOffset, uint32_t curG, const LocalTensor<float>& meanF32,
                                                 const LocalTensor<float>& rstdF32);
    // gamma 块搬入并 cast 到 fp32，行距 cpgFactorAlign
    __aicore__ inline void FuseStageLoadGamma(int64_t cStart, uint32_t curG, const LocalTensor<float>& gammaF32,
                                              uint32_t cpgNum, uint32_t cpgAlign);

    // ==================== stage1：ds=x·dy 与 db=dy 的 HW 方向行和 ====================
    __aicore__ inline void Stage1Process(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                         const LocalTensor<float>& dsBlock, const LocalTensor<float>& dbBlock,
                                         uint32_t curG, uint32_t cpgNum, uint32_t cpgAlign, uint32_t hwAlign,
                                         uint32_t hwSize);
    // 小 HW 档归约（宽度<=2*VL）
    template <typename SRC, uint32_t SEG_CNT, bool HAS_MUL>
    __aicore__ inline void FuseStageReduceSmallHwVF(const LocalTensor<SRC>& srcA, const LocalTensor<SRC>& srcB,
                                                    const LocalTensor<float>& dsDst, const LocalTensor<float>& dbDst,
                                                    uint32_t rowCount, uint32_t rowStride, uint32_t rSize,
                                                    uint32_t rowsPerGroup, uint32_t dstGroupStep);
    __aicore__ inline void FuseStageReduceBigHwVF(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                                  const LocalTensor<float>& foldDs, const LocalTensor<float>& foldDb,
                                                  uint32_t rowCount, uint32_t rowStride, uint32_t rSize);
    // Cpg==1 且 HW==1：tile/ds/db 均为 [gF] 扁平
    __aicore__ inline void Stage1Cpg1Hw1VF(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                           const LocalTensor<float>& dsBlock, const LocalTensor<float>& dbBlock,
                                           uint32_t curG);
    // 仅 HW==1（Cpg>1）：tile/ds/db 均为 [g, cpgAlign]
    __aicore__ inline void Stage1Hw1VF(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                       const LocalTensor<float>& dsBlock, const LocalTensor<float>& dbBlock,
                                       uint32_t curG, uint32_t cpgNum, uint32_t cpgAlign);

    // ==================== stage2：dgamma 搬出 + 乘 gamma 求 sum1/sum2 + c2/c3 ====================
    __aicore__ inline void Stage2Process(const LocalTensor<float>& dsBlock, const LocalTensor<float>& dbBlock,
                                         const LocalTensor<float>& meanF32, const LocalTensor<float>& rstdF32,
                                         const LocalTensor<float>& gammaF32, uint32_t curG, uint32_t cpgNum,
                                         uint32_t cpgAlign);
    // dgamma 中间量搬出：OUT=float 落 workspace、OUT=U 为 N==1 直出
    template <typename OUT>
    __aicore__ inline void Stage2WriteDgammaBlock(const LocalTensor<float>& dsBlock, const LocalTensor<float>& dbBlock,
                                                  const LocalTensor<float>& meanF32, const LocalTensor<float>& rstdF32,
                                                  const GlobalTensor<OUT>& outGM, int64_t gmBase, uint32_t curG,
                                                  uint32_t cpgNum, uint32_t cpgAlign);
    // dbeta 搬出（raw db 即最终值）：OUT=float 落 workspace、OUT=U 为 N==1 直出
    template <typename OUT>
    __aicore__ inline void Stage1WriteDbBlock(const LocalTensor<float>& dbBlock, const GlobalTensor<OUT>& outGM,
                                              int64_t gmBase, uint32_t curG, uint32_t cpgNum, uint32_t cpgAlign);
    // ds/db 原位乘 gamma：ds/db[g][:] *= gammaF32[g][:]
    __aicore__ inline void Stage2MulBlocksByGamma(const LocalTensor<float>& dsBlock, const LocalTensor<float>& dbBlock,
                                                  const LocalTensor<float>& gammaF32, uint32_t elems);
    // c2 = (sum2*mean - sum1)*rstd^3*sInv，c3 = -c2*mean - sum2*rstd*sInv
    // 结合顺序不可改写
    __aicore__ inline void ComputeC2C3Rows(const LocalTensor<float>& sum1Res, const LocalTensor<float>& sum2Res,
                                           const LocalTensor<float>& meanF32, const LocalTensor<float>& rstdF32,
                                           const LocalTensor<float>& c2Res, const LocalTensor<float>& c3Res,
                                           uint32_t ngCount);

    // ==================== stage3：dx 计算与搬出（由调用点按 dxIsRequire 分派） ====================
    __aicore__ inline void Stage3Process(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                         const LocalTensor<float>& gammaF32, const LocalTensor<float>& rstdF32,
                                         uint32_t curG, uint32_t rows, int64_t ncStart, uint32_t cpgNum,
                                         uint32_t cpgAlign, uint32_t hwAlign, uint32_t hwSize);
    // Cpg==1 且 HW==1：整段 [gF] flat，rstd/c2/c3/gamma 扁平
    __aicore__ inline void Stage3Cpg1Hw1ComputeDxVF(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                                    const LocalTensor<T>& dxTen, const LocalTensor<float>& gammaF32,
                                                    const LocalTensor<float>& rstdF32, const LocalTensor<float>& c2Row,
                                                    const LocalTensor<float>& c3Row, uint32_t curG);
    // 仅 HW==1（Cpg>1）：逐 g 行，Cpg 切 VL
    __aicore__ inline void Stage3Hw1ComputeDxVF(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                                const LocalTensor<T>& dxTen, const LocalTensor<float>& gammaF32,
                                                const LocalTensor<float>& rstdF32, const LocalTensor<float>& c2Row,
                                                const LocalTensor<float>& c3Row, uint32_t curG, uint32_t cpgNum,
                                                uint32_t cpgAlign);
    // Cpg==1（HW>1）：逐行，行=g，每 g 一个 gamma
    __aicore__ inline void Stage3Cpg1ComputeDxVF(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                                 const LocalTensor<T>& dxTen, const LocalTensor<float>& gammaF32,
                                                 const LocalTensor<float>& rstdF32, const LocalTensor<float>& c2Row,
                                                 const LocalTensor<float>& c3Row, uint32_t curG, uint32_t hwAlign,
                                                 uint32_t hwSize);
    // 其余（HW>1 且 Cpg>1）：按 g 取 rstd/c2/c3，逐 c 取 gamma
    __aicore__ inline void Stage3ComputeDxVF(const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile,
                                             const LocalTensor<T>& dxTen, const LocalTensor<float>& gammaF32,
                                             const LocalTensor<float>& rstdF32, const LocalTensor<float>& c2Row,
                                             const LocalTensor<float>& c3Row, uint32_t curG, uint32_t cpgNum,
                                             uint32_t cpgAlign, uint32_t hwAlign, uint32_t hwSize);

private:
    TPipe* pipe_ = nullptr;
    int64_t curBlockIdx = 0; // 本核 block 序号
    GM_ADDR tilingDataAddr_ = nullptr;
    GM_ADDR workspaceAddr_ = nullptr;
    // tiling 下发成员（Init 绑定一次）
    int64_t N = 0;                 // 样本数 N
    int64_t C = 0;                 // 通道数 C
    int64_t G = 0;                 // 组数 G
    int64_t HxW = 0;               // H*W
    uint32_t ubSize = 0;           // UB 字节数
    bool dxIsRequire = true;       // 是否需要 dx
    bool dgammaIsRequire = true;   // 是否需要 dgamma
    bool dbetaIsRequire = true;    // 是否需要 dbeta
    uint32_t usedCoreNum = 0;      // FuseStage 参与核数
    uint32_t gFactor = 0;          // 每块 g 数
    uint32_t gFactorAlign = 0;     // G 方向行32B对齐
    uint32_t gLoopCnt = 0;         // G 方向块数
    uint32_t gTailBlockLen = 0;    // G 尾块 g 数（0=无尾块）
    uint32_t ngLoopFirstBlock = 0; // 本核 NGLoop 首块序号
    uint32_t ngLoopCurCore = 0;    // 本核 NGLoop 块数
    uint32_t hwFactor = 0;         // HW 逻辑长度（=HW）
    uint32_t hwFactorAlign = 0;    // tile 行32B对齐
    uint32_t cpgFactor = 0;        // Cpg 逻辑长度（=C/G）
    uint32_t cpgFactorAlign = 0;   // ds/db/gamma 块行32B对齐（Cpg==1 取 1）
    uint32_t blockElems = 0;       // 单块 [gFactor,Cpg] 元素容量
    uint32_t hwFoldPoint = 0;      // HW 折叠逻辑点数（tiling 下发）
    uint32_t hwFoldPointAlign = 0; // HW 折叠行距（=CeilAlign(foldPoint,8)，不折叠为 0）

    uint32_t hwFoldTmpElems = 0; // HW 折叠临时单流元素数（tiling 下发）

    float sInv = 0.0f; // 1/(Cpg*HW)
    // 派生开关
    bool n1Direct = false; // N==1：dgamma/dbeta 直出
    // stage4（NC reduce 成 C）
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
    // GM：共享 workspace（float）：wsDb[NC] | wsDg[NC]
    GlobalTensor<float> dbWorkspaceGM;
    GlobalTensor<float> dgWorkspaceGM;
    // buffer pool：base 持有整个 UB，FuseStage 与 stage4 共用
    NlastReduceBufPool baseBufPool;
    NlastReduceBufPool stageBufPool;
    // dy/x tile 搬入队列
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueDy;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueX;
    // dx tile 搬出队列
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outQueueDx;
    // 批级搬入：mean/rstd 单行、gamma 块
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueMean;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueRstd;
    TQue<QuePosition::VECIN, DOUBLE_BUFFER> inQueueGamma;
    TBuf<TPosition::VECCALC> meanF32Buf;
    TBuf<TPosition::VECCALC> rstdF32Buf;
    TBuf<TPosition::VECCALC> gammaF32Buf;
    // 批级搬出：dgamma 中间量 / db 块（ws 路径 fp32、N==1 直出用 U）
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outQueueDgamma;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outQueueDb;
    // ds/db 块（[gFactor,Cpg] fp32，行距 cpgFactorAlign）
    TBuf<TPosition::VECCALC> dsBlockBuf;
    TBuf<TPosition::VECCALC> dbBlockBuf;
    // sum1/sum2 行 + c2/c3 行（[gFactorAlign] fp32）
    TBuf<TPosition::VECCALC> sum1RowBuf;
    TBuf<TPosition::VECCALC> sum2RowBuf;
    TBuf<TPosition::VECCALC> c2RowBuf;
    TBuf<TPosition::VECCALC> c3RowBuf;
    // 归约折叠临时（行距 Aligned(foldPoint,8)）
    TBuf<TPosition::VECCALC> hwReduceTmpBuf;
    TBuf<TPosition::VECCALC> cpgReduceTmpBuf;
};

// ============================ 总体 ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Init(GM_ADDR dy, GM_ADDR mean, GM_ADDR rstd, GM_ADDR x,
                                                                   GM_ADDR gamma, GM_ADDR dx, GM_ADDR dgamma,
                                                                   GM_ADDR dbeta, GM_ADDR workspace, GM_ADDR tilingData,
                                                                   TPipe* pipeIn)
{
    ASSERT(GetBlockNum() != 0 && "block dim can not be zero!");
    pipe_ = pipeIn;
    curBlockIdx = GetBlockIdx();
    tilingDataAddr_ = tilingData;
    workspaceAddr_ = workspace;

    // ===== tiling 标量下发 =====
    GET_TILING_DATA_MEMBER(GroupNormGradBatchGroupFullLoadTilingData, batchGroupFullLoadBase, baseTd, tilingDataAddr_);
    // ---- shape 与 require 开关 ----
    N = baseTd.N;
    C = baseTd.C;
    G = baseTd.G;
    HxW = baseTd.HW;
    ubSize = static_cast<uint32_t>(baseTd.ubSize);
    dxIsRequire = (baseTd.dxIsRequire != 0);
    dgammaIsRequire = (baseTd.dgammaIsRequire != 0);
    dbetaIsRequire = (baseTd.dbetaIsRequire != 0);

    // ---- 分核：本核 NGLoop 范围 ----
    usedCoreNum = baseTd.usedCoreNum;
    const bool isTailCore = (curBlockIdx == static_cast<int64_t>(usedCoreNum) - 1);
    ngLoopCurCore = isTailCore ? baseTd.ngLoopTailCore : baseTd.ngLoopPerCore;
    ngLoopFirstBlock = static_cast<uint32_t>(curBlockIdx) * baseTd.ngLoopPerCore;

    // ---- G 方向块大小与各轴行距/容量 ----
    gFactor = baseTd.gFactor;
    gFactorAlign = baseTd.gFactorAlign;
    gLoopCnt = baseTd.gLoopCnt;
    gTailBlockLen = baseTd.gTailBlockLen;
    hwFactor = static_cast<uint32_t>(HxW); // 与 HW 同值
    hwFactorAlign = baseTd.hwFactorAlign;
    cpgFactor = static_cast<uint32_t>(C / G); // Cpg = C/G
    cpgFactorAlign = baseTd.cpgFactorAlign;
    blockElems = baseTd.blockElems;

    // ---- 归约折叠临时与 c2/c3 系数 ----
    hwFoldPoint = baseTd.hwFoldPoint;
    hwFoldPointAlign = baseTd.hwFoldPointAlign;
    // hwFoldTmpElems 为单流（ds 或 db 一份）元素数
    hwFoldTmpElems = baseTd.hwFoldTmpElems;
    sInv = baseTd.sInv;

    // ===== 派生开关 =====
    n1Direct = (N == 1);

    // ===== GM tensor 绑定 =====
    int64_t allEleNum = N * C * HxW; // dy/x/dx 总元素数
    int64_t ngCount = N * G;         // mean/rstd 行数（[N*G]）
    int64_t ncCount = N * C;         // workspace 单段行数（[NC]）
    __gm__ float* wsBase = (__gm__ float*)workspaceAddr_;

    dyInTensorGM.SetGlobalBuffer((__gm__ T*)dy, allEleNum);
    xInTensorGM.SetGlobalBuffer((__gm__ T*)x, allEleNum);
    dxOutTensorGM.SetGlobalBuffer((__gm__ T*)dx, allEleNum);
    meanInTensorGM.SetGlobalBuffer((__gm__ U*)mean, ngCount);
    rstdInTensorGM.SetGlobalBuffer((__gm__ U*)rstd, ngCount);
    gammaInTensorGM.SetGlobalBuffer((__gm__ U*)gamma, C);
    dgammaOutTensorGM.SetGlobalBuffer((__gm__ U*)dgamma, C);
    dbetaOutTensorGM.SetGlobalBuffer((__gm__ U*)dbeta, C);
    dbWorkspaceGM.SetGlobalBuffer(wsBase, ncCount);           // 共享 workspace：wsDb[NC]
    dgWorkspaceGM.SetGlobalBuffer(wsBase + ncCount, ncCount); // 共享 workspace：wsDg[NC]

    // ===== buffer 分配 =====
    pipe_->InitBufPool(baseBufPool, ubSize);
    if (curBlockIdx >= static_cast<int64_t>(usedCoreNum)) {
        return; // 非参与核不分配
    }
    stageBufPool.Reset();
    pipe_->InitBufPool(stageBufPool, ubSize, baseBufPool);
    // ---- buffer 尺寸量：单块 tile（HW==1 为 [gF, cpgAlign]，HW>1 为 [gF*Cpg, hwAlign]）----
    uint32_t tileElems = (HxW == 1) ? (gFactor * cpgFactorAlign) : (gFactor * cpgFactor * hwFactorAlign);
    uint32_t tileBytes = (tileElems + GUARD_ELEMS) * sizeof(T);
    uint32_t uBlockBytes = blockElems * sizeof(U);       // [gFactor,Cpg] 形 U 块
    uint32_t f32BlockBytes = blockElems * sizeof(float); // [gFactor,Cpg] 形 fp32 块
    uint32_t rowUBytes = gFactorAlign * sizeof(U);       // G 方向 U 行（mean/rstd）
    uint32_t rowF32Bytes = gFactorAlign * sizeof(float); // G 方向 fp32 行（mean/rstd/sum/c2/c3）

    stageBufPool.InitBuffer(inQueueDy, DOUBLE_BUFFER, tileBytes); // dy tile
    stageBufPool.InitBuffer(inQueueX, DOUBLE_BUFFER, tileBytes);  // x tile
    stageBufPool.InitBuffer(dsBlockBuf, f32BlockBytes);           // ds 块（[gF,Cpg] fp32 驻留）
    stageBufPool.InitBuffer(dbBlockBuf, f32BlockBytes);           // db 块（[gF,Cpg] fp32 驻留）

    if (dgammaIsRequire || dxIsRequire) {
        stageBufPool.InitBuffer(inQueueMean, DOUBLE_BUFFER, rowUBytes); // mean U 行
        stageBufPool.InitBuffer(inQueueRstd, DOUBLE_BUFFER, rowUBytes); // rstd U 行
        stageBufPool.InitBuffer(meanF32Buf, rowF32Bytes);               // mean fp32 行
        stageBufPool.InitBuffer(rstdF32Buf, rowF32Bytes);               // rstd fp32 行
    }
    if (dxIsRequire) {
        stageBufPool.InitBuffer(outQueueDx, DOUBLE_BUFFER, tileBytes);     // dx tile
        stageBufPool.InitBuffer(inQueueGamma, DOUBLE_BUFFER, uBlockBytes); // gamma U 块
        stageBufPool.InitBuffer(gammaF32Buf, f32BlockBytes);               // gamma fp32 块（stage2/3 共用）
        stageBufPool.InitBuffer(sum1RowBuf, rowF32Bytes);                  // sum1 行
        stageBufPool.InitBuffer(sum2RowBuf, rowF32Bytes);                  // sum2 行
        stageBufPool.InitBuffer(c2RowBuf, rowF32Bytes);                    // c2 行
        stageBufPool.InitBuffer(c3RowBuf, rowF32Bytes);                    // c3 行
    }
    if (dgammaIsRequire) {
        stageBufPool.InitBuffer(outQueueDgamma, DOUBLE_BUFFER, f32BlockBytes); // dgamma 搬出
    }
    if (dbetaIsRequire) {
        stageBufPool.InitBuffer(outQueueDb, DOUBLE_BUFFER, f32BlockBytes); // db 搬出
    }
    if (HxW > 1) {
        stageBufPool.InitBuffer(hwReduceTmpBuf,
                                DOUBLE_BUFFER * hwFoldTmpElems * sizeof(float)); // HW 折叠临时（ds/db 两份）
    }
    if (dxIsRequire && cpgFactor > 1) {
        // Cpg 折叠临时
        stageBufPool.InitBuffer(cpgReduceTmpBuf, baseTd.cpgFoldTmpElems * sizeof(float));
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Process()
{
    if (!dxIsRequire && !dgammaIsRequire && !dbetaIsRequire) {
        return; // requires 全 false
    }
    // FuseStage：本核 NGLoop 块 loop
    if (curBlockIdx < static_cast<int64_t>(usedCoreNum)) {
        FuseStageProcess();
    }
    // stage4：NC reduce 成 C（dgamma/dbeta）
    // requires 全 false 或 N==1 直出：跳过 stage4
    if ((!dgammaIsRequire && !dbetaIsRequire) || n1Direct) {
        return;
    }
    // 前置屏障：等 FuseStage 的 wsDg/wsDb 落地
    SyncAll();
    GET_TILING_DATA_MEMBER(GroupNormGradBatchGroupFullLoadTilingData, raReduceCommon, stage4Td, tilingDataAddr_);
    nlastReduce_.Init(&stage4Td, pipe_, ubSize, baseBufPool, dgammaIsRequire, dbetaIsRequire);
    nlastReduce_.Process(dgWorkspaceGM, dgammaOutTensorGM, dbWorkspaceGM, dbetaOutTensorGM);
}

// ============================ FuseStage（NGLoop 分核） ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageProcess()
{
    if (ngLoopCurCore == 0) {
        return;
    }
    // 块几何：整段 loop 共用
    const uint32_t cpgNum = static_cast<uint32_t>(cpgFactor);
    const uint32_t cpgAlign = static_cast<uint32_t>(cpgFactorAlign);
    const uint32_t hwAlign = static_cast<uint32_t>(hwFactorAlign);
    const uint32_t hwSize = static_cast<uint32_t>(HxW);
    // 单块按 stage 展开
    for (uint32_t i = 0; i < ngLoopCurCore; i++) {
        // ---- 本块定位：块序号拆成 g/n 下标，末块取 gTailBlockLen ----
        const uint32_t blockIdx = ngLoopFirstBlock + i;
        const uint32_t gIdx = blockIdx % gLoopCnt;
        const uint32_t nIdx = blockIdx / gLoopCnt;
        const uint32_t curG = (gIdx == gLoopCnt - 1 && gTailBlockLen != 0) ? gTailBlockLen : gFactor;

        // ==================== stage1：搬入 dy/x → 计算 ds/db → db 搬出 ====================
        const uint32_t rows = curG * cpgNum;
        const int64_t tileBase = (static_cast<int64_t>(nIdx) * C + static_cast<int64_t>(gIdx) * gFactor * cpgNum) *
                                 hwSize;
        FuseStageLoadDyXTile(tileBase, curG, rows, cpgNum, cpgAlign, hwAlign, hwSize);
        LocalTensor<T> dyTile = inQueueDy.DeQue<T>();
        LocalTensor<T> xTile = inQueueX.DeQue<T>();

        const uint32_t gOffset = gIdx * gFactor;
        const int64_t cStart = static_cast<int64_t>(gOffset) * cpgNum;     // gamma/dgamma/dbeta 的 C 基址
        const int64_t ncStart = static_cast<int64_t>(nIdx) * C + cStart;   // ws 的 [n][c] 行基址
        const int64_t ngOffset = static_cast<int64_t>(nIdx) * G + gOffset; // mean/rstd 的 [n][g] 行基址
        LocalTensor<float> dsBlock = dsBlockBuf.Get<float>();
        LocalTensor<float> dbBlock = dbBlockBuf.Get<float>();
        // ds=x·dy、db=dy 的 HW 行和
        Stage1Process(dyTile, xTile, dsBlock, dbBlock, curG, cpgNum, cpgAlign, hwAlign, hwSize);
        // db 即 dbeta：N==1 直出，否则落 ws
        if (dbetaIsRequire) {
            if (n1Direct) {
                Stage1WriteDbBlock<U>(dbBlock, dbetaOutTensorGM, cStart, curG, cpgNum, cpgAlign);
            } else {
                Stage1WriteDbBlock<float>(dbBlock, dbWorkspaceGM, ncStart, curG, cpgNum, cpgAlign);
            }
        }

        // ==================== stage2：mean/rstd/gamma 搬入 → dgamma 搬出 → sum1/sum2 → c2/c3 ====================
        const bool needMeanRstd = (dgammaIsRequire || dxIsRequire);
        LocalTensor<float> meanF32;
        LocalTensor<float> rstdF32;
        LocalTensor<float> gammaF32;
        if (needMeanRstd) {
            meanF32 = meanF32Buf.Get<float>();
            rstdF32 = rstdF32Buf.Get<float>();
            FuseStageLoadMeanRstd(ngOffset, curG, meanF32, rstdF32);
        }
        if (dxIsRequire) {
            gammaF32 = gammaF32Buf.Get<float>();
            FuseStageLoadGamma(cStart, curG, gammaF32, cpgNum, cpgAlign);
        }
        // dgamma=(ds−db·mean)·rstd，须用原始 ds/db
        // N==1 直出，否则落 ws
        if (dgammaIsRequire) {
            if (n1Direct) {
                Stage2WriteDgammaBlock<U>(dsBlock, dbBlock, meanF32, rstdF32, dgammaOutTensorGM, cStart, curG, cpgNum,
                                          cpgAlign);
            } else {
                Stage2WriteDgammaBlock<float>(dsBlock, dbBlock, meanF32, rstdF32, dgWorkspaceGM, ncStart, curG, cpgNum,
                                              cpgAlign);
            }
        }
        // ==================== stage2(续)+stage3：dx 侧 ====================
        if (dxIsRequire) {
            Stage2Process(dsBlock, dbBlock, meanF32, rstdF32, gammaF32, curG, cpgNum, cpgAlign);
            Stage3Process(dyTile, xTile, gammaF32, rstdF32, curG, rows, ncStart, cpgNum, cpgAlign, hwAlign, hwSize);
        }
        inQueueDy.FreeTensor(dyTile);
        inQueueX.FreeTensor(xTile);
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageLoadDyXTile(int64_t tileBase, uint32_t curG,
                                                                                   uint32_t rows, uint32_t cpgNum,
                                                                                   uint32_t cpgAlign, uint32_t hwAlign,
                                                                                   uint32_t hwSize)
{
    LocalTensor<T> dyTile = inQueueDy.AllocTensor<T>();
    LocalTensor<T> xTile = inQueueX.AllocTensor<T>();
    if (hwSize == 1 && cpgNum == 1) {
        // hw==1 && cpg==1：[gF] 扁平无 pad，一维直搬
        CopyIn(dyTile, dyInTensorGM[tileBase], curG);
        CopyIn(xTile, xInTensorGM[tileBase], curG);
    } else if (hwSize == 1) {
        // 仅 hw==1：GM [g,cpg] → tile [g,cpgAlign]
        CopyIn(dyTile, dyInTensorGM[tileBase], curG, cpgNum, cpgAlign, cpgNum);
        CopyIn(xTile, xInTensorGM[tileBase], curG, cpgNum, cpgAlign, cpgNum);
    } else {
        // other（hw>1）：2D 按行搬，行首 32B 对齐
        CopyIn(dyTile, dyInTensorGM[tileBase], rows, hwFactor, hwAlign, hwFactor);
        CopyIn(xTile, xInTensorGM[tileBase], rows, hwFactor, hwAlign, hwFactor);
    }
    inQueueDy.EnQue(dyTile);
    inQueueX.EnQue(xTile);
}

// ============================ 批级搬入 ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageLoadMeanRstd(int64_t ngOffset, uint32_t curG,
                                                                                    const LocalTensor<float>& meanF32,
                                                                                    const LocalTensor<float>& rstdF32)
{
    LocalTensor<U> meanU = inQueueMean.AllocTensor<U>();
    CopyIn(meanU, meanInTensorGM[ngOffset], curG);
    inQueueMean.EnQue(meanU);
    LocalTensor<U> rstdU = inQueueRstd.AllocTensor<U>();
    CopyIn(rstdU, rstdInTensorGM[ngOffset], curG);
    inQueueRstd.EnQue(rstdU);

    meanU = inQueueMean.DeQue<U>();
    rstdU = inQueueRstd.DeQue<U>();
    if constexpr (IsSameType<U, float>::value) {
        CopyUB2UB(meanF32, meanU, curG); // U==fp32 时行即 fp32，直接搬
        CopyUB2UB(rstdF32, rstdU, curG);
    } else {
        CastToFp32From(meanF32, meanU, curG);
        CastToFp32From(rstdF32, rstdU, curG);
    }
    inQueueMean.FreeTensor(meanU);
    inQueueRstd.FreeTensor(rstdU);
}

// gamma 的 [cStart, cStart+curG*Cpg) 块搬入并 cast 到 fp32
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageLoadGamma(int64_t cStart, uint32_t curG,
                                                                                 const LocalTensor<float>& gammaF32,
                                                                                 uint32_t cpgNum, uint32_t cpgAlign)
{
    LocalTensor<U> gammaU = inQueueGamma.AllocTensor<U>();
    if (cpgNum == 1) {
        CopyIn(gammaU, gammaInTensorGM[cStart], curG); // Cpg==1：gamma 与 g 1:1，一维直搬
    } else {
        CopyIn(gammaU, gammaInTensorGM[cStart], curG, cpgNum, cpgAlign, cpgNum);
    }
    inQueueGamma.EnQue(gammaU);

    gammaU = inQueueGamma.DeQue<U>();
    if (cpgNum == 1) {
        // Cpg==1：[gF] 连续，整段一次 cast
        if constexpr (IsSameType<U, float>::value) {
            CopyUB2UB(gammaF32, gammaU, curG);
        } else {
            CastToFp32From(gammaF32, gammaU, curG);
        }
        inQueueGamma.FreeTensor(gammaU);
        return;
    }
    // 逐 g 行 cast，行距 cpgAlign
    for (uint32_t gi = 0; gi < curG; gi++) {
        const uint32_t gRowOff = gi * cpgAlign;
        if constexpr (IsSameType<U, float>::value) {
            CopyUB2UB(gammaF32[gRowOff], gammaU[gRowOff], cpgNum);
        } else {
            CastToFp32From(gammaF32[gRowOff], gammaU[gRowOff], cpgNum);
        }
    }
    inQueueGamma.FreeTensor(gammaU);
}

// ============================ stage1：ds=x·dy、db=dy 的 HW 行和 ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Stage1Process(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<float>& dsBlock,
    const LocalTensor<float>& dbBlock, uint32_t curG, uint32_t cpgNum, uint32_t cpgAlign, uint32_t hwAlign,
    uint32_t hwSize)
{
    if (hwSize == 1 && cpgNum == 1) {
        // hw==1 && cpg==1：[gF] 扁平，行和=元素本身
        Stage1Cpg1Hw1VF(dyTile, xTile, dsBlock, dbBlock, curG);
        return;
    }
    if (hwSize == 1) {
        // 仅 hw==1：[g, cpgAlign] 逐 g 行，行首恒对齐
        Stage1Hw1VF(dyTile, xTile, dsBlock, dbBlock, curG, cpgNum, cpgAlign);
        return;
    }
    // other（hw>1）：按归约宽度四档分派
    // 行和落点：Cpg 整块对齐时整块连续，否则逐 g 分组
    const uint32_t rSize = hwSize;
    const uint32_t rows = curG * cpgNum;
    const bool contig = (cpgAlign == cpgNum);
    const uint32_t rowsPerGroup = contig ? rows : cpgNum;
    const uint32_t dstGroupStep = contig ? rows : cpgAlign;
    const uint32_t foldPoint = hwFoldPoint; // 折叠逻辑点数由 tiling 下发
    // 折叠档落点：整块折叠成 [行, foldPointAlign] 部分和，前半 ds 后半 db
    LocalTensor<float> foldTmp = hwReduceTmpBuf.Get<float>();
    LocalTensor<float> foldDs = foldTmp;
    LocalTensor<float> foldDb = foldTmp[hwFoldTmpElems];
    if (rSize <= static_cast<uint32_t>(VecLen_)) {
        FuseStageReduceSmallHwVF<T, 1, true>(dyTile, xTile, dsBlock, dbBlock, rows, hwAlign, rSize, rowsPerGroup,
                                             dstGroupStep);
    } else if (rSize <= static_cast<uint32_t>(2 * VecLen_)) {
        FuseStageReduceSmallHwVF<T, 2, true>(dyTile, xTile, dsBlock, dbBlock, rows, hwAlign, rSize, rowsPerGroup,
                                             dstGroupStep);
    } else if (foldPoint <= VecLen_) {
        FuseStageReduceBigHwVF(dyTile, xTile, foldDs, foldDb, rows, hwAlign, rSize);
        FuseStageReduceSmallHwVF<float, 1, false>(foldDs, foldDb, dsBlock, dbBlock, rows, hwFoldPointAlign, foldPoint,
                                                  rowsPerGroup, dstGroupStep);
    } else {
        FuseStageReduceBigHwVF(dyTile, xTile, foldDs, foldDb, rows, hwAlign, rSize);
        FuseStageReduceSmallHwVF<float, 2, false>(foldDs, foldDb, dsBlock, dbBlock, rows, hwFoldPointAlign, foldPoint,
                                                  rowsPerGroup, dstGroupStep);
    }
}

// 小 HW 档归约（宽度<=2*VL，源/目的行首 32B 对齐）
template <typename T, typename U>
template <typename SRC, uint32_t SEG_CNT, bool HAS_MUL>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageReduceSmallHwVF(
    const LocalTensor<SRC>& srcA, const LocalTensor<SRC>& srcB, const LocalTensor<float>& dsDst,
    const LocalTensor<float>& dbDst, uint32_t rowCount, uint32_t rowStride, uint32_t rSize, uint32_t rowsPerGroup,
    uint32_t dstGroupStep)
{
    __ubuf__ SRC* ubA = (__ubuf__ SRC*)srcA.GetPhyAddr();
    __ubuf__ SRC* ubB = (__ubuf__ SRC*)srcB.GetPhyAddr();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsDst.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbDst.GetPhyAddr();
    uint16_t groups = static_cast<uint16_t>(rowCount / rowsPerGroup);
    uint16_t rows = static_cast<uint16_t>(rowsPerGroup);
    uint32_t groupSrcStep = rowsPerGroup * rowStride;
    uint32_t cnt0 = (rSize > static_cast<uint32_t>(VecLen_)) ? static_cast<uint32_t>(VecLen_) : rSize;
    uint32_t cnt1 = (rSize > static_cast<uint32_t>(VecLen_)) ? (rSize - static_cast<uint32_t>(VecLen_)) : 0u;
    __ubuf__ SRC* ubA1 = ubA + static_cast<uint32_t>(VecLen_);
    __ubuf__ SRC* ubB1 = ubB + static_cast<uint32_t>(VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vA0;
        RegTensor<float> vB0;
        RegTensor<float> vA1;
        RegTensor<float> vB1;
        RegTensor<float> mergeReg;
        RegTensor<float> sumReg;
        MaskReg pFull = CreateMask<float, MaskPattern::ALL>();
        uint32_t maskCnt0 = cnt0;
        MaskReg pMask0 = UpdateMask<float>(maskCnt0);
        uint32_t maskCnt1 = cnt1;
        MaskReg pMask1 = UpdateMask<float>(maskCnt1);
        UnalignRegForStore uDs;
        UnalignRegForStore uDb;
        Reg::AddrReg aSrc; // 源的两层偏移（组, 行）
        int32_t groupJump = static_cast<int32_t>(dstGroupStep) - static_cast<int32_t>(rows);
        __ubuf__ float* pDs = ubDs;
        __ubuf__ float* pDb = ubDb;
        for (uint16_t gi = 0; gi < groups; gi++) {
            if constexpr (SEG_CNT == 1) {
                // 单段（rSize<=VL）
                for (uint16_t r = 0; r < rows; r++) {
                    aSrc = Reg::CreateAddrReg<SRC>(gi, groupSrcStep, r, rowStride);
                    LoadOneTensorForDtypeT<SRC>(ubA, vA0, pMask0, aSrc);
                    LoadOneTensorForDtypeT<SRC>(ubB, vB0, pMask0, aSrc);
                    if constexpr (HAS_MUL) {
                        Mul(vB0, vB0, vA0, pMask0); // ds 段 = x*dy
                        Reduce<AscendC::Reg::ReduceType::SUM>(sumReg, vB0, pMask0);
                        StoreUnAlign((__ubuf__ float*&)pDs, sumReg, uDs, 1);
                        Reduce<AscendC::Reg::ReduceType::SUM>(sumReg, vA0, pMask0);
                        StoreUnAlign((__ubuf__ float*&)pDb, sumReg, uDb, 1);
                    } else {
                        Reduce<AscendC::Reg::ReduceType::SUM>(sumReg, vA0, pMask0);
                        StoreUnAlign((__ubuf__ float*&)pDs, sumReg, uDs, 1);
                        Reduce<AscendC::Reg::ReduceType::SUM>(sumReg, vB0, pMask0);
                        StoreUnAlign((__ubuf__ float*&)pDb, sumReg, uDb, 1);
                    }
                }
            } else {
                // 两段（VL<rSize<=2VL）：段0 整 VL，段1 尾段
                for (uint16_t r = 0; r < rows; r++) {
                    aSrc = Reg::CreateAddrReg<SRC>(gi, groupSrcStep, r, rowStride);
                    LoadOneTensorForDtypeT<SRC>(ubA, vA0, pFull, aSrc);
                    LoadOneTensorForDtypeT<SRC>(ubB, vB0, pFull, aSrc);
                    LoadOneTensorForDtypeT<SRC>(ubA1, vA1, pMask1, aSrc);
                    LoadOneTensorForDtypeT<SRC>(ubB1, vB1, pMask1, aSrc);
                    if constexpr (HAS_MUL) {
                        Mul(vB0, vB0, vA0, pFull);  // 段0：ds
                        Mul(vB1, vB1, vA1, pMask1); // 段1：ds
                        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(mergeReg, vB0, vB1, pMask1);
                        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vB0, mergeReg, pMask1);
                        Reduce<AscendC::Reg::ReduceType::SUM>(sumReg, vB0, pFull); // ds 行和
                        StoreUnAlign((__ubuf__ float*&)pDs, sumReg, uDs, 1);
                        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(mergeReg, vA0, vA1, pMask1);
                        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vA0, mergeReg, pMask1);
                        Reduce<AscendC::Reg::ReduceType::SUM>(sumReg, vA0, pFull); // db 行和
                        StoreUnAlign((__ubuf__ float*&)pDb, sumReg, uDb, 1);
                    } else {
                        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(mergeReg, vA0, vA1, pMask1);
                        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vA0, mergeReg, pMask1);
                        Reduce<AscendC::Reg::ReduceType::SUM>(sumReg, vA0, pFull); // ds 行和
                        StoreUnAlign((__ubuf__ float*&)pDs, sumReg, uDs, 1);
                        Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(mergeReg, vB0, vB1, pMask1);
                        Move<float, AscendC::Reg::MaskMergeMode::MERGING>(vB0, mergeReg, pMask1);
                        Reduce<AscendC::Reg::ReduceType::SUM>(sumReg, vB0, pFull); // db 行和
                        StoreUnAlign((__ubuf__ float*&)pDb, sumReg, uDb, 1);
                    }
                }
            }
            StoreUnAlignPost((__ubuf__ float*&)pDs, uDs, groupJump);
            StoreUnAlignPost((__ubuf__ float*&)pDb, uDb, groupJump);
        }
    }
}

// 大 HW 档折叠（rSize>2*VL）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::FuseStageReduceBigHwVF(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<float>& foldDs,
    const LocalTensor<float>& foldDb, uint32_t rowCount, uint32_t rowStride, uint32_t rSize)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ float* ubFoldDs = (__ubuf__ float*)foldDs.GetPhyAddr();
    __ubuf__ float* ubFoldDb = (__ubuf__ float*)foldDb.GetPhyAddr();
    int64_t ceilVLCount = CeilDiv(static_cast<int64_t>(rSize), static_cast<int64_t>(VecLen_));
    int64_t floorVLCount = static_cast<int64_t>(rSize) / VecLen_;
    const int64_t foldPoint = static_cast<int64_t>(hwFoldPoint); // 折叠逻辑点数由 tiling 下发
    uint16_t mainFoldLoopTimes = static_cast<uint16_t>(floorVLCount - foldPoint);
    uint16_t tailFoldLoopTimes = static_cast<uint16_t>(ceilVLCount - floorVLCount);
    uint32_t tailFoldElemCount = static_cast<uint32_t>(static_cast<int64_t>(rSize) - floorVLCount * VecLen_);
    uint16_t unFoldLoopTimes = static_cast<uint16_t>(foldPoint + foldPoint - ceilVLCount);
    uint32_t outerLoopStride = rowStride;
    uint32_t innerLoopStride = VecLen_;
    uint32_t dstStride = Aligned(foldPoint, static_cast<int64_t>(BLOCK_BYTES / sizeof(float)));
    int64_t foldSrcBOffset = foldPoint * VecLen_;
    int64_t tailSrcAOffset = static_cast<int64_t>(mainFoldLoopTimes) * VecLen_;
    int64_t tailSrcBOffset = floorVLCount * VecLen_;
    int64_t unFoldSrcOffset = (static_cast<int64_t>(mainFoldLoopTimes) + tailFoldLoopTimes) * VecLen_;
    uint16_t rows = static_cast<uint16_t>(rowCount);
    __ubuf__ T* ubDyB = ubDy + static_cast<uint32_t>(foldSrcBOffset);
    __ubuf__ T* ubXB = ubX + static_cast<uint32_t>(foldSrcBOffset);
    __ubuf__ T* ubDyTailA = ubDy + static_cast<uint32_t>(tailSrcAOffset);
    __ubuf__ T* ubXTailA = ubX + static_cast<uint32_t>(tailSrcAOffset);
    __ubuf__ T* ubDyTailB = ubDy + static_cast<uint32_t>(tailSrcBOffset);
    __ubuf__ T* ubXTailB = ubX + static_cast<uint32_t>(tailSrcBOffset);
    __ubuf__ T* ubDyUnFold = ubDy + static_cast<uint32_t>(unFoldSrcOffset);
    __ubuf__ T* ubXUnFold = ubX + static_cast<uint32_t>(unFoldSrcOffset);
    uint32_t outerStride = outerLoopStride;
    uint32_t innerStride = innerLoopStride;
    __VEC_SCOPE__
    {
        RegTensor<float> dyA;
        RegTensor<float> dyB;
        RegTensor<float> xA;
        RegTensor<float> xB;
        RegTensor<float> dsA;
        RegTensor<float> dsB;
        RegTensor<float> cReg;
        RegTensor<float> dReg;
        MaskReg pFull = CreateMask<float, MaskPattern::ALL>();
        UnalignRegForStore uDs;
        UnalignRegForStore uDb;
        MaskReg pTail;
        Reg::AddrReg aSrc; // 源的 (行, 段) 两层偏移
        uint32_t tailCnt = 0;
        int32_t rowJump = static_cast<int32_t>(dstStride) - static_cast<int32_t>(foldPoint);
        __ubuf__ float* dstDs = ubFoldDs;
        __ubuf__ float* dstDb = ubFoldDb;
        for (uint16_t i = 0; i < rows; i++) {
            for (uint16_t j = 0; j < mainFoldLoopTimes; j++) {
                aSrc = Reg::CreateAddrReg<T>(i, outerStride, j, innerStride);
                LoadOneTensorForDtypeT<T>(ubDy, dyA, pFull, aSrc);
                LoadOneTensorForDtypeT<T>(ubX, xA, pFull, aSrc);
                LoadOneTensorForDtypeT<T>(ubDyB, dyB, pFull, aSrc);
                LoadOneTensorForDtypeT<T>(ubXB, xB, pFull, aSrc);
                Mul(dsA, xA, dyA, pFull); // ds 流 A 段 = x·dy
                Mul(dsB, xB, dyB, pFull); // ds 流 B 段
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, dsA, dsB, pFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(dReg, cReg, pFull); // ds 部分和
                StoreUnAlign((__ubuf__ float*&)dstDs, dReg, uDs, 1);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, dyA, dyB, pFull); // db 流=原始 dy
                Reduce<AscendC::Reg::ReduceType::SUM>(dReg, cReg, pFull);
                StoreUnAlign((__ubuf__ float*&)dstDb, dReg, uDb, 1);
            }
            for (uint16_t j = 0; j < tailFoldLoopTimes; j++) {
                tailCnt = tailFoldElemCount;
                pTail = UpdateMask<float>(tailCnt);
                aSrc = Reg::CreateAddrReg<T>(i, outerStride, j, innerStride);
                LoadOneTensorForDtypeT<T>(ubDyTailA, dyA, pFull, aSrc);
                LoadOneTensorForDtypeT<T>(ubXTailA, xA, pFull, aSrc);
                LoadOneTensorForDtypeT<T>(ubDyTailB, dyB, pFull, aSrc);
                LoadOneTensorForDtypeT<T>(ubXTailB, xB, pFull, aSrc);
                Mul(dsA, xA, dyA, pFull);
                Mul(dsB, xB, dyB, pTail);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, dsA, dsB, pTail);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(dsA, cReg, pTail); // ds 段合并
                Reduce<AscendC::Reg::ReduceType::SUM>(dReg, dsA, pFull);
                StoreUnAlign((__ubuf__ float*&)dstDs, dReg, uDs, 1);
                Add<float, AscendC::Reg::MaskMergeMode::ZEROING>(cReg, dyA, dyB, pTail);
                Move<float, AscendC::Reg::MaskMergeMode::MERGING>(dyA, cReg, pTail);
                Reduce<AscendC::Reg::ReduceType::SUM>(dReg, dyA, pFull);
                StoreUnAlign((__ubuf__ float*&)dstDb, dReg, uDb, 1);
            }
            for (uint16_t j = 0; j < unFoldLoopTimes; j++) {
                aSrc = Reg::CreateAddrReg<T>(i, outerStride, j, innerStride);
                LoadOneTensorForDtypeT<T>(ubDyUnFold, dyA, pFull, aSrc);
                LoadOneTensorForDtypeT<T>(ubXUnFold, xA, pFull, aSrc);
                Mul(dsA, xA, dyA, pFull);
                Reduce<AscendC::Reg::ReduceType::SUM>(dReg, dsA, pFull);
                StoreUnAlign((__ubuf__ float*&)dstDs, dReg, uDs, 1);
                Reduce<AscendC::Reg::ReduceType::SUM>(dReg, dyA, pFull);
                StoreUnAlign((__ubuf__ float*&)dstDb, dReg, uDb, 1);
            }
            StoreUnAlignPost((__ubuf__ float*&)dstDs, uDs, rowJump);
            StoreUnAlignPost((__ubuf__ float*&)dstDb, uDb, rowJump);
        }
    }
}

// Cpg==1 且 HW==1：tile 与 ds/db 块均为 [gF] 连续
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Stage1Cpg1Hw1VF(const LocalTensor<T>& dyTile,
                                                                              const LocalTensor<T>& xTile,
                                                                              const LocalTensor<float>& dsBlock,
                                                                              const LocalTensor<float>& dbBlock,
                                                                              uint32_t curG)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsBlock.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbBlock.GetPhyAddr();
    uint16_t segCnt = static_cast<uint16_t>((curG + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregDy;
        RegTensor<float> vregX;
        MaskReg preg;
        Reg::AddrReg aT;   // dy/x 元素偏移（T 口径）
        Reg::AddrReg aF32; // ds/db 元素偏移（float 口径）
        uint32_t maskCnt = curG;
        for (uint16_t i = 0; i < segCnt; i++) {
            preg = UpdateMask<float>(maskCnt);
            aT = Reg::CreateAddrReg<T>(i, VecLen_);
            aF32 = Reg::CreateAddrReg<float>(i, VecLen_);
            LoadOneTensorForDtypeT<T>(ubDy, vregDy, preg, aT);
            LoadOneTensorForDtypeT<T>(ubX, vregX, preg, aT);
            Mul(vregX, vregX, vregDy, preg); // ds 段 = x*dy（行和=元素本身）
            StoreOneTensorForDtypeT<float>(ubDs, vregX, preg, aF32);
            StoreOneTensorForDtypeT<float>(ubDb, vregDy, preg, aF32);
        }
    }
}

// 仅 HW==1（Cpg>1）：tile/块尾轴均 cpgAlign，行首恒对齐
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Stage1Hw1VF(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<float>& dsBlock,
    const LocalTensor<float>& dbBlock, uint32_t curG, uint32_t cpgNum, uint32_t cpgAlign)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsBlock.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbBlock.GetPhyAddr();
    const uint16_t segCnt = static_cast<uint16_t>((cpgNum + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregDy;
        RegTensor<float> vregX;
        MaskReg preg;
        Reg::AddrReg aT;   // dy/x 的 [g][i] 两层偏移（T 口径）
        Reg::AddrReg aF32; // ds/db 的 [g][i] 两层偏移（float 口径）
        for (uint16_t g = 0; g < static_cast<uint16_t>(curG); g++) {
            uint32_t remainCnt = cpgNum;
            for (uint16_t i = 0; i < segCnt; i++) {
                preg = UpdateMask<float>(remainCnt);
                aT = Reg::CreateAddrReg<T>(g, cpgAlign, i, VecLen_);
                aF32 = Reg::CreateAddrReg<float>(g, cpgAlign, i, VecLen_);
                LoadOneTensorForDtypeT<T>(ubDy, vregDy, preg, aT);
                LoadOneTensorForDtypeT<T>(ubX, vregX, preg, aT);
                Mul(vregX, vregX, vregDy, preg);
                StoreOneTensorForDtypeT<float>(ubDs, vregX, preg, aF32);
                StoreOneTensorForDtypeT<float>(ubDb, vregDy, preg, aF32);
            }
        }
    }
}

// ============================ stage2：dgamma 搬出 + 乘 gamma 求 sum1/sum2 + c2/c3 ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Stage2Process(
    const LocalTensor<float>& dsBlock, const LocalTensor<float>& dbBlock, const LocalTensor<float>& meanF32,
    const LocalTensor<float>& rstdF32, const LocalTensor<float>& gammaF32, uint32_t curG, uint32_t cpgNum,
    uint32_t cpgAlign)
{
    // ===== dx 侧：块原位乘 gamma → 跨 Cpg 求 sum1/sum2 → c2/c3 =====
    LocalTensor<float> c2Row = c2RowBuf.Get<float>();
    LocalTensor<float> c3Row = c3RowBuf.Get<float>();
    Stage2MulBlocksByGamma(dsBlock, dbBlock, gammaF32, curG * cpgAlign);
    if (cpgNum == 1) {
        // Cpg==1：跨 C 归约退化为恒等，sum 即块本身
        ComputeC2C3Rows(dsBlock, dbBlock, meanF32, rstdF32, c2Row, c3Row, curG);
        return;
    }
    LocalTensor<float> sum1Row = sum1RowBuf.Get<float>();
    LocalTensor<float> sum2Row = sum2RowBuf.Get<float>();
    LocalTensor<float> cpgTmp = cpgReduceTmpBuf.Get<float>();
    LastReduceSum(sum1Row, dsBlock, cpgTmp, curG, cpgNum, cpgAlign);
    LastReduceSum(sum2Row, dbBlock, cpgTmp, curG, cpgNum, cpgAlign);
    ComputeC2C3Rows(sum1Row, sum2Row, meanF32, rstdF32, c2Row, c3Row, curG);
}

template <typename T, typename U>
template <typename OUT>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Stage2WriteDgammaBlock(
    const LocalTensor<float>& dsBlock, const LocalTensor<float>& dbBlock, const LocalTensor<float>& meanF32,
    const LocalTensor<float>& rstdF32, const GlobalTensor<OUT>& outGM, int64_t gmBase, uint32_t curG, uint32_t cpgNum,
    uint32_t cpgAlign)
{
    LocalTensor<OUT> outBlock = outQueueDgamma.AllocTensor<OUT>();
    __ubuf__ float* ubDs = (__ubuf__ float*)dsBlock.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbBlock.GetPhyAddr();
    __ubuf__ float* ubMean = (__ubuf__ float*)meanF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ OUT* ubOut = (__ubuf__ OUT*)outBlock.GetPhyAddr();
    if (cpgNum == 1) {
        // Cpg==1：ds/db/mean/rstd/输出均为 [gF] 连续
        const uint16_t segCnt = static_cast<uint16_t>((curG + VecLen_ - 1) / VecLen_);
        __VEC_SCOPE__
        {
            RegTensor<float> dsReg;
            RegTensor<float> dbReg;
            RegTensor<float> meanReg;
            RegTensor<float> rstdReg;
            Reg::AddrReg aF32; // ds/db/mean/rstd 元素偏移一致
            Reg::AddrReg aOut; // 输出块偏移（OUT 口径）
            MaskReg preg;
            uint32_t maskCnt = curG;
            for (uint16_t i = 0; i < segCnt; i++) {
                preg = UpdateMask<float>(maskCnt);
                aF32 = Reg::CreateAddrReg<float>(i, VecLen_);
                aOut = Reg::CreateAddrReg<OUT>(i, VecLen_);
                LoadAlign(dsReg, ubDs, aF32);
                LoadAlign(dbReg, ubDb, aF32);
                LoadAlign(meanReg, ubMean, aF32);
                LoadAlign(rstdReg, ubRstd, aF32);
                // dgamma=(ds-db*mean)*rstd
                Neg(dbReg, dbReg, preg);
                MulAddDst(dsReg, dbReg, meanReg, preg);
                Mul(dsReg, dsReg, rstdReg, preg);
                if constexpr (IsSameType<OUT, float>::value) {
                    StoreAlign(ubOut, dsReg, aOut, preg);
                } else {
                    StoreOneTensorForDtypeT<OUT>(ubOut, dsReg, preg, aOut);
                }
            }
        }
        outQueueDgamma.EnQue(outBlock);
        outBlock = outQueueDgamma.DeQue<OUT>();
        CopyOut(outGM[gmBase], outBlock, curG);
        outQueueDgamma.FreeTensor(outBlock);
        return;
    }
    const uint16_t loopCnt = static_cast<uint16_t>((cpgNum + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> dsReg;
        RegTensor<float> dbReg;
        RegTensor<float> meanReg;
        RegTensor<float> rstdReg;
        Reg::AddrReg aRow;   // mean/rstd 单元素 BRC 的逐 g 偏移
        Reg::AddrReg aBlock; // 块内 [g][i] 两层偏移
        Reg::AddrReg aOut;
        MaskReg preg;
        for (uint16_t g = 0; g < static_cast<uint16_t>(curG); g++) {
            // mean/rstd 单元素 BRC
            aRow = Reg::CreateAddrReg<float>(g, 1);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(meanReg, ubMean, aRow);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, ubRstd, aRow);
            uint32_t maskCnt = cpgNum;
            for (uint16_t i = 0; i < loopCnt; i++) {
                preg = UpdateMask<float>(maskCnt);
                aBlock = Reg::CreateAddrReg<float>(g, cpgAlign, i, VecLen_);
                aOut = Reg::CreateAddrReg<OUT>(g, cpgAlign, i, VecLen_);
                LoadAlign(dsReg, ubDs, aBlock);
                LoadAlign(dbReg, ubDb, aBlock);
                Neg(dbReg, dbReg, preg);
                MulAddDst(dsReg, dbReg, meanReg, preg);
                Mul(dsReg, dsReg, rstdReg, preg);
                if constexpr (IsSameType<OUT, float>::value) {
                    StoreAlign(ubOut, dsReg, aOut, preg);
                } else {
                    StoreOneTensorForDtypeT<OUT>(ubOut, dsReg, preg, aOut);
                }
            }
        }
    }
    outQueueDgamma.EnQue(outBlock);
    outBlock = outQueueDgamma.DeQue<OUT>();
    CopyOut(outGM[gmBase], outBlock, curG, cpgNum, cpgNum, cpgAlign);
    outQueueDgamma.FreeTensor(outBlock);
}

template <typename T, typename U>
template <typename OUT>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Stage1WriteDbBlock(const LocalTensor<float>& dbBlock,
                                                                                 const GlobalTensor<OUT>& outGM,
                                                                                 int64_t gmBase, uint32_t curG,
                                                                                 uint32_t cpgNum, uint32_t cpgAlign)
{
    LocalTensor<OUT> outBlock = outQueueDb.AllocTensor<OUT>();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbBlock.GetPhyAddr();
    __ubuf__ OUT* ubOut = (__ubuf__ OUT*)outBlock.GetPhyAddr();
    if (cpgNum == 1) {
        // Cpg==1：[gF] 连续，raw db 即最终 dbeta
        const uint16_t segCnt = static_cast<uint16_t>((curG + VecLen_ - 1) / VecLen_);
        __VEC_SCOPE__
        {
            RegTensor<float> dbReg;
            Reg::AddrReg aDb;  // db 块偏移（float 口径）
            Reg::AddrReg aOut; // 输出块偏移（OUT 口径）
            MaskReg preg;
            uint32_t maskCnt = curG;
            for (uint16_t i = 0; i < segCnt; i++) {
                preg = UpdateMask<float>(maskCnt);
                aDb = Reg::CreateAddrReg<float>(i, VecLen_);
                aOut = Reg::CreateAddrReg<OUT>(i, VecLen_);
                LoadAlign(dbReg, ubDb, aDb);
                if constexpr (IsSameType<OUT, float>::value) {
                    StoreAlign(ubOut, dbReg, aOut, preg);
                } else {
                    StoreOneTensorForDtypeT<OUT>(ubOut, dbReg, preg, aOut);
                }
            }
        }
        outQueueDb.EnQue(outBlock);
        outBlock = outQueueDb.DeQue<OUT>();
        CopyOut(outGM[gmBase], outBlock, curG);
        outQueueDb.FreeTensor(outBlock);
        return;
    }
    // Cpg>1：块内 [curG,Cpg] 区域逐段搬
    const uint16_t loopCnt = static_cast<uint16_t>((cpgNum + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> dbReg;
        Reg::AddrReg aDb;
        Reg::AddrReg aOut;
        MaskReg preg;
        for (uint16_t g = 0; g < static_cast<uint16_t>(curG); g++) {
            uint32_t maskCnt = cpgNum;
            for (uint16_t i = 0; i < loopCnt; i++) {
                preg = UpdateMask<float>(maskCnt);
                aDb = Reg::CreateAddrReg<float>(g, cpgAlign, i, VecLen_);
                aOut = Reg::CreateAddrReg<OUT>(g, cpgAlign, i, VecLen_);
                LoadAlign(dbReg, ubDb, aDb);
                if constexpr (IsSameType<OUT, float>::value) {
                    StoreAlign(ubOut, dbReg, aOut, preg);
                } else {
                    StoreOneTensorForDtypeT<OUT>(ubOut, dbReg, preg, aOut);
                }
            }
        }
    }
    outQueueDb.EnQue(outBlock);
    outBlock = outQueueDb.DeQue<OUT>();
    CopyOut(outGM[gmBase], outBlock, curG, cpgNum, cpgNum, cpgAlign);
    outQueueDb.FreeTensor(outBlock);
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Stage2MulBlocksByGamma(const LocalTensor<float>& dsBlock,
                                                                                     const LocalTensor<float>& dbBlock,
                                                                                     const LocalTensor<float>& gammaF32,
                                                                                     uint32_t elems)
{
    __ubuf__ float* ubDs = (__ubuf__ float*)dsBlock.GetPhyAddr();
    __ubuf__ float* ubDb = (__ubuf__ float*)dbBlock.GetPhyAddr();
    __ubuf__ float* ubGamma = (__ubuf__ float*)gammaF32.GetPhyAddr();
    const uint16_t segCnt = static_cast<uint16_t>((elems + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregDs;
        RegTensor<float> vregDb;
        RegTensor<float> vregGamma;
        Reg::AddrReg aBlock; // ds/db/gamma 三块元素偏移一致
        MaskReg preg;
        uint32_t maskCnt = elems;
        for (uint16_t i = 0; i < segCnt; i++) {
            preg = UpdateMask<float>(maskCnt);
            aBlock = Reg::CreateAddrReg<float>(i, VecLen_);
            LoadAlign(vregGamma, ubGamma, aBlock);
            LoadAlign(vregDs, ubDs, aBlock);
            LoadAlign(vregDb, ubDb, aBlock);
            Mul(vregDs, vregDs, vregGamma, preg);
            Mul(vregDb, vregDb, vregGamma, preg);
            StoreAlign(ubDs, vregDs, aBlock, preg);
            StoreAlign(ubDb, vregDb, aBlock, preg);
        }
    }
}

template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::ComputeC2C3Rows(
    const LocalTensor<float>& sum1Res, const LocalTensor<float>& sum2Res, const LocalTensor<float>& meanF32,
    const LocalTensor<float>& rstdF32, const LocalTensor<float>& c2Res, const LocalTensor<float>& c3Res,
    uint32_t ngCount)
{
    __ubuf__ float* ubSum1 = (__ubuf__ float*)sum1Res.GetPhyAddr();
    __ubuf__ float* ubSum2 = (__ubuf__ float*)sum2Res.GetPhyAddr();
    __ubuf__ float* ubMean = (__ubuf__ float*)meanF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ float* ubC2 = (__ubuf__ float*)c2Res.GetPhyAddr();
    __ubuf__ float* ubC3 = (__ubuf__ float*)c3Res.GetPhyAddr();
    const float s = sInv;
    const uint16_t loopCnt = static_cast<uint16_t>((ngCount + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vSum1;
        RegTensor<float> vSum2;
        RegTensor<float> vMean;
        RegTensor<float> vRstd;
        RegTensor<float> vC2;
        RegTensor<float> vT;
        RegTensor<float> vU;
        Reg::AddrReg aRow; // 六流元素偏移一致
        MaskReg preg;
        uint32_t maskCnt = ngCount;
        for (uint16_t i = 0; i < loopCnt; i++) {
            preg = UpdateMask<float>(maskCnt);
            aRow = Reg::CreateAddrReg<float>(i, VecLen_);
            LoadAlign(vSum1, ubSum1, aRow);
            LoadAlign(vSum2, ubSum2, aRow);
            LoadAlign(vMean, ubMean, aRow);
            LoadAlign(vRstd, ubRstd, aRow);
            // c2 = (sum2*mean + (0 - sum1)) * rstd * rstd * rstd * sInv
            Neg(vC2, vSum1, preg);              // vC2 = 0 - sum1
            MulAddDst(vC2, vSum2, vMean, preg); // vC2 = sum2*mean + vC2
            Mul(vC2, vC2, vRstd, preg);
            Mul(vC2, vC2, vRstd, preg);
            Mul(vC2, vC2, vRstd, preg);
            Muls(vC2, vC2, s, preg);
            StoreAlign(ubC2, vC2, aRow, preg);
            // c3 = (0 - c2)*mean + (0 - sum2*rstd*sInv)
            Neg(vT, vC2, preg);             // vT = 0 - c2
            Mul(vU, vSum2, vRstd, preg);    // vU = sum2*rstd
            Muls(vU, vU, s, preg);          // vU = sum2*rstd*sInv
            Neg(vU, vU, preg);              // vU = 0 - (sum2*rstd*sInv)
            MulAddDst(vU, vT, vMean, preg); // vU = vT*mean + vU
            StoreAlign(ubC3, vU, aRow, preg);
        }
    }
}

// ============================ stage3：dx 计算与搬出 ============================
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Stage3Process(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<float>& gammaF32,
    const LocalTensor<float>& rstdF32, uint32_t curG, uint32_t rows, int64_t ncStart, uint32_t cpgNum,
    uint32_t cpgAlign, uint32_t hwAlign, uint32_t hwSize)
{
    LocalTensor<T> dxTen = outQueueDx.AllocTensor<T>();
    const int64_t gmBase = ncStart * static_cast<int64_t>(hwSize); // 本块 dx 的 GM 基址
    LocalTensor<float> c2Row = c2RowBuf.Get<float>();
    LocalTensor<float> c3Row = c3RowBuf.Get<float>();
    if (hwSize == 1 && cpgNum == 1) {
        // hw==1 && cpg==1：[gF] 扁平，一维直搬
        Stage3Cpg1Hw1ComputeDxVF(dyTile, xTile, dxTen, gammaF32, rstdF32, c2Row, c3Row, curG);
        outQueueDx.EnQue(dxTen);
        dxTen = outQueueDx.DeQue<T>();
        CopyOut(dxOutTensorGM[gmBase], dxTen, curG);
    } else if (hwSize == 1) {
        // 仅 hw==1：[g,cpgAlign] 逐 g 行，GM [g,cpg] 按行收回
        Stage3Hw1ComputeDxVF(dyTile, xTile, dxTen, gammaF32, rstdF32, c2Row, c3Row, curG, cpgNum, cpgAlign);
        outQueueDx.EnQue(dxTen);
        dxTen = outQueueDx.DeQue<T>();
        CopyOut(dxOutTensorGM[gmBase], dxTen, curG, cpgNum, cpgNum, cpgAlign);
    } else if (cpgNum == 1) {
        // Cpg==1（HW>1）：逐行，行=g，2D 按行搬出
        Stage3Cpg1ComputeDxVF(dyTile, xTile, dxTen, gammaF32, rstdF32, c2Row, c3Row, rows, hwAlign, hwSize);
        outQueueDx.EnQue(dxTen);
        dxTen = outQueueDx.DeQue<T>();
        CopyOut(dxOutTensorGM[gmBase], dxTen, rows, hwFactor, hwFactor, hwAlign);
    } else {
        // 其余（HW>1 且 Cpg>1）：tile [g,cpg,hwAlign] 逐 g 逐 c，2D 按行搬出
        Stage3ComputeDxVF(dyTile, xTile, dxTen, gammaF32, rstdF32, c2Row, c3Row, curG, cpgNum, cpgAlign, hwAlign,
                          hwSize);
        outQueueDx.EnQue(dxTen);
        dxTen = outQueueDx.DeQue<T>();
        CopyOut(dxOutTensorGM[gmBase], dxTen, rows, hwFactor, hwFactor, hwAlign);
    }
    outQueueDx.FreeTensor(dxTen);
}

// Cpg==1 且 HW==1：整段 [gF] flat，rstd/c2/c3/gamma 扁平
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Stage3Cpg1Hw1ComputeDxVF(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<T>& dxTen,
    const LocalTensor<float>& gammaF32, const LocalTensor<float>& rstdF32, const LocalTensor<float>& c2Row,
    const LocalTensor<float>& c3Row, uint32_t curG)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ T* ubDx = (__ubuf__ T*)dxTen.GetPhyAddr();
    __ubuf__ float* ubGamma = (__ubuf__ float*)gammaF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ float* ubC2 = (__ubuf__ float*)c2Row.GetPhyAddr();
    __ubuf__ float* ubC3 = (__ubuf__ float*)c3Row.GetPhyAddr();
    const uint16_t segCnt = static_cast<uint16_t>((curG + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        RegTensor<float> rstdReg;
        RegTensor<float> c2Reg;
        RegTensor<float> c3Reg;
        RegTensor<float> gammaReg;
        RegTensor<float> rstdGammaReg;
        Reg::AddrReg aT;   // dy/x/dx 三流元素偏移一致（T 口径）
        Reg::AddrReg aF32; // rstd/c2/c3/gamma 四流元素偏移一致（float 口径）
        MaskReg preg;
        uint32_t maskCnt = curG;
        for (uint16_t i = 0; i < segCnt; i++) {
            preg = UpdateMask<float>(maskCnt);
            aT = Reg::CreateAddrReg<T>(i, VecLen_);
            aF32 = Reg::CreateAddrReg<float>(i, VecLen_);
            LoadOneTensorForDtypeT<T>(ubDy, vregDy, preg, aT);
            LoadOneTensorForDtypeT<T>(ubX, vregX, preg, aT);
            LoadOneTensorForDtypeT<float>(ubRstd, rstdReg, preg, aF32);
            LoadOneTensorForDtypeT<float>(ubC2, c2Reg, preg, aF32);
            LoadOneTensorForDtypeT<float>(ubC3, c3Reg, preg, aF32);
            LoadOneTensorForDtypeT<float>(ubGamma, gammaReg, preg, aF32);
            // dx = x*c2 + dy*(rstd*gamma) + c3
            Mul(rstdGammaReg, gammaReg, rstdReg, preg);
            Mul(vregX, vregX, c2Reg, preg);
            MulAddDst(vregX, vregDy, rstdGammaReg, preg);
            Add(vregX, vregX, c3Reg, preg);
            StoreOneTensorForDtypeT<T>(ubDx, vregX, preg, aT);
        }
    }
}

// 仅 HW==1（Cpg>1，行距 32B 整倍）：逐 g 行
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Stage3Hw1ComputeDxVF(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<T>& dxTen,
    const LocalTensor<float>& gammaF32, const LocalTensor<float>& rstdF32, const LocalTensor<float>& c2Row,
    const LocalTensor<float>& c3Row, uint32_t curG, uint32_t cpgNum, uint32_t cpgAlign)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ T* ubDx = (__ubuf__ T*)dxTen.GetPhyAddr();
    __ubuf__ float* ubGamma = (__ubuf__ float*)gammaF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ float* ubC2 = (__ubuf__ float*)c2Row.GetPhyAddr();
    __ubuf__ float* ubC3 = (__ubuf__ float*)c3Row.GetPhyAddr();
    const uint16_t segCnt = static_cast<uint16_t>((cpgNum + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        RegTensor<float> rstdReg;
        RegTensor<float> c2Reg;
        RegTensor<float> c3Reg;
        RegTensor<float> gammaReg;
        RegTensor<float> rstdGammaReg;
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        Reg::AddrReg aRow;   // rstd/c2/c3 单元素 BRC 的逐 g 偏移
        Reg::AddrReg aT;     // dy/x/dx 的 [g][i] 两层偏移（T 口径）
        Reg::AddrReg aGamma; // gamma 的 [g][i] 两层偏移（float 口径）
        MaskReg preg;
        for (uint16_t g = 0; g < static_cast<uint16_t>(curG); g++) {
            // rstd/c2/c3 按 g 单元素 BRC 到 VL
            aRow = Reg::CreateAddrReg<float>(g, 1);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, ubRstd, aRow);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(c2Reg, ubC2, aRow);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(c3Reg, ubC3, aRow);
            uint32_t remainCnt = cpgNum;
            for (uint16_t i = 0; i < segCnt; i++) {
                preg = UpdateMask<float>(remainCnt);
                aT = Reg::CreateAddrReg<T>(g, cpgAlign, i, VecLen_);
                aGamma = Reg::CreateAddrReg<float>(g, cpgAlign, i, VecLen_);
                LoadOneTensorForDtypeT<T>(ubDy, vregDy, preg, aT);
                LoadOneTensorForDtypeT<T>(ubX, vregX, preg, aT);
                LoadAlign(gammaReg, ubGamma, aGamma);
                Mul(rstdGammaReg, gammaReg, rstdReg, pregAll);
                Mul(vregX, vregX, c2Reg, preg);
                MulAddDst(vregX, vregDy, rstdGammaReg, preg);
                Add(vregX, vregX, c3Reg, preg);
                StoreOneTensorForDtypeT<T>(ubDx, vregX, preg, aT);
            }
        }
    }
}

// Cpg==1（HW>1）：每行一个 g（行 r 对应 g 序号 r）
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Stage3Cpg1ComputeDxVF(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<T>& dxTen,
    const LocalTensor<float>& gammaF32, const LocalTensor<float>& rstdF32, const LocalTensor<float>& c2Row,
    const LocalTensor<float>& c3Row, uint32_t curG, uint32_t hwAlign, uint32_t hwSize)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ T* ubDx = (__ubuf__ T*)dxTen.GetPhyAddr();
    __ubuf__ float* ubGamma = (__ubuf__ float*)gammaF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ float* ubC2 = (__ubuf__ float*)c2Row.GetPhyAddr();
    __ubuf__ float* ubC3 = (__ubuf__ float*)c3Row.GetPhyAddr();
    const uint16_t segCnt = static_cast<uint16_t>((hwSize + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        RegTensor<float> rstdReg;
        RegTensor<float> c2Reg;
        RegTensor<float> c3Reg;
        RegTensor<float> gammaReg;
        RegTensor<float> rstdGammaReg;
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        Reg::AddrReg aRow; // rstd/c2/c3/gamma 单元素 BRC 的逐行偏移
        Reg::AddrReg aT;   // dy/x/dx 的 [r][i] 两层偏移（T 口径）
        MaskReg preg;
        for (uint16_t r = 0; r < static_cast<uint16_t>(curG); r++) {
            aRow = Reg::CreateAddrReg<float>(r, 1);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, ubRstd, aRow);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(c2Reg, ubC2, aRow);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(c3Reg, ubC3, aRow);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(gammaReg, ubGamma, aRow);
            Mul(rstdGammaReg, gammaReg, rstdReg, pregAll);
            uint32_t remainCnt = hwSize;
            for (uint16_t i = 0; i < segCnt; i++) {
                preg = UpdateMask<float>(remainCnt);
                aT = Reg::CreateAddrReg<T>(r, hwAlign, i, VecLen_);
                LoadOneTensorForDtypeT<T>(ubDy, vregDy, preg, aT);
                LoadOneTensorForDtypeT<T>(ubX, vregX, preg, aT);
                Mul(vregX, vregX, c2Reg, preg);
                MulAddDst(vregX, vregDy, rstdGammaReg, preg);
                Add(vregX, vregX, c3Reg, preg);
                StoreOneTensorForDtypeT<T>(ubDx, vregX, preg, aT);
            }
        }
    }
}

// 其余（HW>1 且 Cpg>1）per-c：每 g 取 rstd/c2/c3，逐 c 取 gamma
template <typename T, typename U>
__aicore__ inline void GroupNormGradBatchGroupFullLoad<T, U>::Stage3ComputeDxVF(
    const LocalTensor<T>& dyTile, const LocalTensor<T>& xTile, const LocalTensor<T>& dxTen,
    const LocalTensor<float>& gammaF32, const LocalTensor<float>& rstdF32, const LocalTensor<float>& c2Row,
    const LocalTensor<float>& c3Row, uint32_t curG, uint32_t cpgNum, uint32_t cpgAlign, uint32_t hwAlign,
    uint32_t hwSize)
{
    __ubuf__ T* ubDy = (__ubuf__ T*)dyTile.GetPhyAddr();
    __ubuf__ T* ubX = (__ubuf__ T*)xTile.GetPhyAddr();
    __ubuf__ T* ubDx = (__ubuf__ T*)dxTen.GetPhyAddr();
    __ubuf__ float* ubGamma = (__ubuf__ float*)gammaF32.GetPhyAddr();
    __ubuf__ float* ubRstd = (__ubuf__ float*)rstdF32.GetPhyAddr();
    __ubuf__ float* ubC2 = (__ubuf__ float*)c2Row.GetPhyAddr();
    __ubuf__ float* ubC3 = (__ubuf__ float*)c3Row.GetPhyAddr();
    const uint32_t gStride = cpgNum * hwAlign; // dy/x/dx 的 g 轴步长
    const uint16_t segCnt = static_cast<uint16_t>((hwSize + VecLen_ - 1) / VecLen_);
    __VEC_SCOPE__
    {
        RegTensor<float> vregX;
        RegTensor<float> vregDy;
        RegTensor<float> rstdReg;
        RegTensor<float> c2Reg;
        RegTensor<float> c3Reg;
        RegTensor<float> gammaReg;
        RegTensor<float> rstdGammaReg;
        MaskReg pregAll = CreateMask<float, MaskPattern::ALL>();
        Reg::AddrReg aRow;   // rstd/c2/c3 单元素 BRC 的逐 g 偏移
        Reg::AddrReg aGamma; // gamma 单元素 BRC 的 [g][c] 两层偏移
        Reg::AddrReg aT;     // dy/x/dx 的 [g][c][i] 三层偏移（T 口径）
        MaskReg preg;
        for (uint16_t g = 0; g < static_cast<uint16_t>(curG); g++) {
            // rstd/c2/c3 单元素 BRC 到 VL
            aRow = Reg::CreateAddrReg<float>(g, 1);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(rstdReg, ubRstd, aRow);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(c2Reg, ubC2, aRow);
            LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(c3Reg, ubC3, aRow);
            for (uint16_t c = 0; c < static_cast<uint16_t>(cpgNum); c++) {
                // gamma 单元素 BRC 到 VL，乘出该 c 的 rstd*gamma
                aGamma = Reg::CreateAddrReg<float>(g, cpgAlign, c, 1);
                LoadAlign<float, AscendC::Reg::LoadDist::DIST_BRC_B32>(gammaReg, ubGamma, aGamma);
                Mul(rstdGammaReg, gammaReg, rstdReg, pregAll);
                uint32_t remainCnt = hwSize;
                for (uint16_t i = 0; i < segCnt; i++) {
                    preg = UpdateMask<float>(remainCnt);
                    aT = Reg::CreateAddrReg<T>(g, gStride, c, hwAlign, i, VecLen_);
                    LoadOneTensorForDtypeT<T>(ubDy, vregDy, preg, aT);
                    LoadOneTensorForDtypeT<T>(ubX, vregX, preg, aT);
                    Mul(vregX, vregX, c2Reg, preg);
                    MulAddDst(vregX, vregDy, rstdGammaReg, preg);
                    Add(vregX, vregX, c3Reg, preg);
                    StoreOneTensorForDtypeT<T>(ubDx, vregX, preg, aT);
                }
            }
        }
    }
}

} // namespace GroupNormGrad
#endif // GROUP_NORM_GRAD_BATCH_GROUP_FULL_LOAD_H
