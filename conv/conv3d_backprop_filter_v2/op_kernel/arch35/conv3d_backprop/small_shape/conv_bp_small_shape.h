/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv_bp_small_shape.h
 * \brief 小shape模板串联类：每核处理一个基本块，按“batch*dout轮 × 驻留批 × 批内子块”执行。
 *        每个驻留批做一次GM→L1装载（LoadIn），每个子块做一次L1→L0装载和Mmad（MmadCompute），
 *        块尾搬出一次（StoreOut）。L1缓冲集与L0半区按tiling的pbuffer做乒乓，事件自管理：
 *        Init预置释放flag，End对称消费。
 */

#ifndef CONV_BP_SMALL_SHAPE_H
#define CONV_BP_SMALL_SHAPE_H

#include "conv_bp_small_shape_config.h"
#include "conv_bp_small_shape_load.h"
#include "conv_bp_small_shape_compute.h"
#include "conv_bp_small_shape_store.h"

namespace BpSmallShape {

// kSplit2Core：核间切K（streamkType=BATCHDOUT/HWOUT且coreStreamK=2，blockDim=2*基本块数）。
// block_idx/2为两核共享的基本块，block_idx%2为核序号j：HWOUT时核j算K段[j*singleCoreK, +singleCoreK)，
// BATCHDOUT时核j算batch*dout段[j*singleCoreBatchDout, +singleCoreBatchDout)。
// 两核各自fixpipe到同一y区域atomic累加，依赖入口清零。
template <typename SrcT, bool kSplit2Core = false>
class ConvBackpropFilterSmallShape {
public:
    __aicore__ inline void Init(const SmallShapeConfig& cfg, GM_ADDR fmap, GM_ADDR dy, GM_ADDR y)
    {
        ctx_.fmapGm.SetGlobalBuffer(reinterpret_cast<__gm__ SrcT*>(fmap));
        ctx_.dyGm.SetGlobalBuffer(reinterpret_cast<__gm__ SrcT*>(dy));
        ctx_.yGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
        DeriveBlock(cfg);
        // 预置释放flag：各在用的L1缓冲集/L0半区初始可写，由End对称消费
        SetFlag<HardEvent::MTE1_MTE2>(0);
        if (l1Db_ > 1) {
            SetFlag<HardEvent::MTE1_MTE2>(1);
        }
        SetFlag<HardEvent::M_MTE1>(0);
        if (l0Db_ > 1) {
            SetFlag<HardEvent::M_MTE1>(1);
        }
    }

    __aicore__ inline void Process()
    {
        // blockDim不应超过coreNum，防御保留
        if (block_idx >= ctx_.cfg.coreNum) {
            return;
        }
        // 不参与计算的核（越界核、切K后区间为空的核）不计算也不搬出；
        // 其Init预置的flag同样由End消费，与计算核的消费次数一致
        if (!blockValid_ || ctx_.kLenTotal == 0 || ctx_.bdLenTotal == 0) {
            return;
        }
        bool isFirstMmad = true;
        uint32_t l1Seq = 0; // L1缓冲集序号，按批交替
        uint32_t l0Seq = 0; // L0半区序号，按子块交替
        const uint32_t kEnd = ctx_.kOffset + ctx_.kLenTotal;
        for (uint32_t bd = ctx_.bdStart; bd < ctx_.bdStart + ctx_.bdLenTotal; bd++) {
            // 本轮的batch/dout索引及A/B块的GM基址（D向pad=0/stride=1，dinIdx=oIdx+dkIdx恒有效）
            const uint32_t bIdx = bd / ctx_.cfg.dout;
            const uint32_t oIdx = bd % ctx_.cfg.dout;
            const uint64_t dyRound = static_cast<uint64_t>(bIdx) * ctx_.cfg.cout * ctx_.dhwO + ctx_.dyBlockOff +
                                     oIdx * ctx_.howo;
            const uint64_t fmapRound = static_cast<uint64_t>(bIdx) * ctx_.cfg.cin * ctx_.dhwI + ctx_.fmapBlockOff +
                                       oIdx * ctx_.hwI;
            for (uint32_t bStart = ctx_.kOffset; bStart < kEnd;) {
                const BatchInfo batch = CalBatch(ctx_, bStart);
                const uint32_t l1Set = l1Seq & l1DbMask_;
                l1Seq++;
                BindL1Set(l1Set);
                WaitFlag<HardEvent::MTE1_MTE2>(l1Set); // 缓冲集空闲
                LoadIn<SrcT>(ctx_, dyRound, fmapRound, batch);
                SetFlag<HardEvent::MTE2_MTE1>(l1Set);
                WaitFlag<HardEvent::MTE2_MTE1>(l1Set); // 整批数据就绪

                for (uint32_t j = 0; j < batch.nChunk; j++) {
                    const uint32_t l0Half = l0Seq & l0DbMask_;
                    l0Seq++;
                    BindL0Half(l0Half);
                    WaitFlag<HardEvent::M_MTE1>(l0Half); // L0半区空闲
                    MmadCompute<SrcT>(ctx_, batch, j, l0Half, l1Set, isFirstMmad);
                }
                bStart += batch.bKLen;
            }
        }

        // 末个Mmad写入L0C后再搬出
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        StoreOut<SrcT>(ctx_);
    }

    __aicore__ inline void End()
    {
        // 消费残留的释放flag（每个在用缓冲集/半区各1个），避免影响同核后续kernel
        WaitFlag<HardEvent::MTE1_MTE2>(0);
        if (l1Db_ > 1) {
            WaitFlag<HardEvent::MTE1_MTE2>(1);
        }
        WaitFlag<HardEvent::M_MTE1>(0);
        if (l0Db_ > 1) {
            WaitFlag<HardEvent::M_MTE1>(1);
        }
    }

private:
    __aicore__ inline void DeriveBlock(const SmallShapeConfig& cfg)
    {
        InitCtx(cfg);
        DeriveRange();
        DeriveBlockShape();
        InitBuffer();
    }

    __aicore__ inline void InitCtx(const SmallShapeConfig& cfg)
    {
        ctx_.cfg = cfg;
        ctx_.hwK = cfg.hk * cfg.wk;
        ctx_.dhwK = cfg.dk * ctx_.hwK;
        ctx_.howo = cfg.ho * cfg.wo;
        ctx_.dhwO = cfg.dout * ctx_.howo;
        ctx_.dhwI = cfg.di * cfg.hi * cfg.wi;
        ctx_.hwI = cfg.hi * cfg.wi;
        // 驻留批K长：min(stepKa,stepKb)个baseK（A/B同批装载同批消费，取较小的深度），与通用路径的L1装载
        // 粒度一致：一次GM→L1装载供stepK个baseK子块消费。不超过单个batch*dout的K全长，且受load3d参数的
        // uint16范围限制。批首不在行首时不再缩短批长，由BatchInfo.colDrift修正load3d起点，B侧窗口两端各多装载
        // 一个不完整行（行数上界与host的GetHiCal同式，L1预算已按该上界校验）
        const uint32_t stepK = (cfg.stepKa < cfg.stepKb) ? cfg.stepKa : cfg.stepKb;
        const uint32_t cap = (ctx_.howo < SS_BATCH_K_MAX) ? ctx_.howo : SS_BATCH_K_MAX;
        const uint32_t residencyK = (stepK > 0 ? stepK : 1) * cfg.baseK;
        ctx_.residencyK = (residencyK < cap) ? residencyK : cap;
    }

    // 本核的K区间与batch*dout区间（不切K时均为全量）
    __aicore__ inline void DeriveRange()
    {
        const SmallShapeConfig& cfg = ctx_.cfg;
        const uint32_t batchDout = cfg.batch * cfg.dout;
        ctx_.kOffset = 0;
        ctx_.kLenTotal = ctx_.howo;
        ctx_.bdStart = 0;
        ctx_.bdLenTotal = batchDout;
        if constexpr (kSplit2Core) {
            const uint32_t coreIdx = block_idx % SS_SPLIT_CORE_NUM;
            if (cfg.streamkType == SS_STREAMK_HWOUT) {
                // K段[coreIdx*singleCoreK, +singleCoreK)，尾核截断到howo
                const uint64_t kStart = static_cast<uint64_t>(coreIdx) * cfg.singleCoreK;
                ctx_.kOffset = static_cast<uint32_t>(kStart);
                uint64_t kLen = 0;
                if (ctx_.howo > kStart) {
                    kLen = ctx_.howo - kStart;
                    kLen = (kLen < cfg.singleCoreK) ? kLen : cfg.singleCoreK;
                }
                ctx_.kLenTotal = static_cast<uint32_t>(kLen);
            } else {
                // batch*dout段[coreIdx*singleCoreBatchDout, +singleCoreBatchDout)，尾核截断
                const uint64_t bdStart = static_cast<uint64_t>(coreIdx) * cfg.singleCoreBatchDout;
                ctx_.bdStart = static_cast<uint32_t>(bdStart);
                uint64_t bdLen = 0;
                if (batchDout > bdStart) {
                    bdLen = batchDout - bdStart;
                    bdLen = (bdLen < cfg.singleCoreBatchDout) ? bdLen : cfg.singleCoreBatchDout;
                }
                ctx_.bdLenTotal = static_cast<uint32_t>(bdLen);
            }
        }
    }

    // 本核基本块索引（dk为最快变化的轴）、段长、Mmad参数与GM基址
    __aicore__ inline void DeriveBlockShape()
    {
        const SmallShapeConfig& cfg = ctx_.cfg;
        const uint64_t nTotal = static_cast<uint64_t>(cfg.cin) * ctx_.hwK;
        const uint32_t nCnt = CeilDivU64(nTotal, cfg.baseN);
        const uint32_t mCnt = CeilDivU64(cfg.cout, cfg.baseM);
        const uint64_t blockIdx = kSplit2Core ? block_idx / SS_SPLIT_CORE_NUM : block_idx;
        const uint32_t dkIdx = static_cast<uint32_t>(blockIdx % cfg.dk);
        const uint32_t nIdx = static_cast<uint32_t>(blockIdx / cfg.dk % nCnt);
        const uint32_t mIdx = static_cast<uint32_t>(blockIdx / (static_cast<uint64_t>(nCnt) * cfg.dk));
        // blockDim可能大于基本块总数（如切K时的奇数尾核），越界核不参与计算
        blockValid_ = blockIdx < static_cast<uint64_t>(mCnt) * nCnt * cfg.dk;
        // 尾块取尾值；baseN为hk*wk*16整倍，nLen恒为hwK整倍
        const uint32_t nLen = (nIdx == nCnt - 1) ? static_cast<uint32_t>(nTotal - (nCnt - 1) * cfg.baseN) : cfg.baseN;
        ctx_.mLen = (mIdx == mCnt - 1) ? (cfg.cout - (mCnt - 1) * cfg.baseM) : cfg.baseM;
        ctx_.mLen16 = CeilDivU64(ctx_.mLen, SS_C0) * SS_C0;
        ctx_.mmadM = (ctx_.mLen == 1) ? SS_C0 : ctx_.mLen; // Mmad的m不能为1，补齐到16
        ctx_.ciSlice = nLen / ctx_.hwK;
        ctx_.ci16 = CeilDivU64(ctx_.ciSlice, SS_C0) * SS_C0;
        ctx_.nLenPad = ctx_.ci16 * ctx_.hwK;
        ctx_.mmadBarrier = ctx_.mmadM * ctx_.nLenPad < SS_MMAD_BARRIER_THRESHOLD;
        const uint32_t ciBase = cfg.baseN / ctx_.hwK; // 相邻N块在cin方向的步长
        ctx_.dyBlockOff = static_cast<uint64_t>(mIdx) * cfg.baseM * ctx_.dhwO;
        ctx_.fmapBlockOff = static_cast<uint64_t>(nIdx) * ciBase * ctx_.dhwI + static_cast<uint64_t>(dkIdx) * ctx_.hwI;
        ctx_.yBase = (static_cast<uint64_t>(mIdx) * cfg.baseM * cfg.cin + static_cast<uint64_t>(nIdx) * ciBase) *
                         ctx_.dhwK +
                     static_cast<uint64_t>(dkIdx) * ctx_.hwK;
    }

    // L1缓冲集布局为[B区bMax][A区aMax)，按驻留批上界取足迹，不超过host校验过的AL1/BL1预算；
    // L0A/L0B按半区乒乓；L0C按cl0Pbuffer分半
    __aicore__ inline void InitBuffer()
    {
        const SmallShapeConfig& cfg = ctx_.cfg;
        constexpr uint32_t srcSize = sizeof(SrcT);
        aMaxBytes_ = ctx_.mLen16 * CeilDivU64(ctx_.residencyK, SS_C0) * SS_C0 * srcSize;
        const uint32_t bRows = (CalHoRows(ctx_.residencyK, cfg.wo) - 1) * cfg.strideH + cfg.hk;
        bMaxBytes_ = bRows * cfg.wi * ctx_.ci16 * srcSize;
        l1Db_ = ClampDb(cfg.al1Pbuffer, cfg.bl1Pbuffer);
        l0Db_ = ClampDb(cfg.al0Pbuffer, cfg.bl0Pbuffer);
        l1DbMask_ = l1Db_ - 1;
        l0DbMask_ = l0Db_ - 1;
        BindL1Set(0);
        BindL0Half(0);
        const uint32_t l0cDb = (cfg.cl0Pbuffer > 1) ? SS_MAX_DB : SS_MIN_DB;
        ctx_.l0c = LocalTensor<float>(TPosition::CO1, 0, TOTAL_L0C_SIZE / l0cDb / sizeof(float));
    }

    // A/B同批装载同批消费，缓冲深度取两者pbuffer的较小值并限制在[SS_MIN_DB, SS_MAX_DB]
    static __aicore__ inline uint32_t ClampDb(uint32_t dbA, uint32_t dbB)
    {
        const uint32_t db = (dbA < dbB) ? dbA : dbB;
        return (db < SS_MIN_DB) ? SS_MIN_DB : ((db > SS_MAX_DB) ? SS_MAX_DB : db);
    }

    __aicore__ inline void BindL1Set(uint32_t set)
    {
        const uint32_t base = set * (bMaxBytes_ + aMaxBytes_);
        ctx_.l1b = LocalTensor<SrcT>(TPosition::A1, base, bMaxBytes_ / sizeof(SrcT));
        ctx_.l1a = LocalTensor<SrcT>(TPosition::A1, base + bMaxBytes_, aMaxBytes_ / sizeof(SrcT));
    }

    __aicore__ inline void BindL0Half(uint32_t half)
    {
        const uint32_t l0aBytes = TOTAL_L0A_SIZE / l0Db_;
        const uint32_t l0bBytes = TOTAL_L0B_SIZE / l0Db_;
        ctx_.l0a = LocalTensor<SrcT>(TPosition::A2, half * l0aBytes, l0aBytes / sizeof(SrcT));
        ctx_.l0b = LocalTensor<SrcT>(TPosition::B2, half * l0bBytes, l0bBytes / sizeof(SrcT));
    }

    SmallShapeCtx<SrcT> ctx_ = {};
    bool blockValid_ = true;    // 本核是否为有效基本块
    uint32_t l1Db_ = SS_MIN_DB; // L1缓冲集深度，取值1/2
    uint32_t l0Db_ = SS_MIN_DB; // L0半区深度，取值1/2
    uint32_t l1DbMask_ = 0;     // l1Db_-1，用于按“&掩码”交替
    uint32_t l0DbMask_ = 0;     // l0Db_-1
    uint32_t aMaxBytes_ = 0;    // 单个L1缓冲集内A区（dedy）的大小
    uint32_t bMaxBytes_ = 0;    // 单个L1缓冲集内B区（fmap）的大小
};

} // namespace BpSmallShape

#endif // CONV_BP_SMALL_SHAPE_H
