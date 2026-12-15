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
 * \brief 小shape模板串联类：每核单基本块（blockDim=totalCnt），
 *        外层batch*dout轮（A/B源步进）× 内层K分块（baseK）循环，
 *        每分块 LoadIn(GM→L1) → MmadCompute(L1→L0+Mmad，L0C全量累加) → 块尾 StoreOut(L0C→GM)一次。
 * 缓冲与事件（按tiling pbuffer开关，自管理无dw_依赖）：
 *   L1缓冲集：深度l1Db=min(al1Pbuffer,bl1Pbuffer)（A/B同轮装载同轮消费，取min；
 *     集布局=B区[bMax)+A区[aMax)连续，双集足迹2*(bMax+aMax)不超过tiling按
 *     dbL1A*AL1+dbL1B*BL1的L1预算）。事件对MTE2_MTE1/MTE1_MTE2按集索引0/1：
 *     双缓冲时MTE2(k+1)仅等MTE1(k-1)读毕，形成MTE2/MTE1/M三级流水
 *   L0A/L0B：深度l0Db=min(al0Pbuffer,bl0Pbuffer)半区乒乓，事件对M_MTE1/MTE1_M按半区索引0/1，
 *     MTE1(k+1)与M(k)重叠；分块占用=Ceil(段长,16)*16*Ceil(kLen,16)≤半区（GetBaseK的DB_ON约束）
 *   L0C：单子块全量累加+块尾单次搬出，无乒乓对象；视图按cl0Pbuffer分半
 *     （块足迹≤L0C/cl0Pbuffer由tiling dbL0C约束保证）。M_FIX=id0单次同步（末个Mmad→fixpipe）
 *   End：对称消费Init预置与末轮残留Set（各在用集/半区+未用者Init预置），防flag污染同核后续kernel
 * 基本块索引（group=1，与通用路径CalBasicBlock展开一致）：
 *   dkIdx = blockIdx % dk；nIdx = (blockIdx/dk) % nCnt；mIdx = blockIdx/(nCnt*dk)
 *   A/B/y块基址：NCDHW偏移（mIdx*baseM/nIdx*ciBase*均匀步长 + dkIdx），ciBase=baseN/hk/wk
 */

#ifndef CONV_BP_SMALL_SHAPE_H
#define CONV_BP_SMALL_SHAPE_H

#include "conv_bp_small_shape_config.h"
#include "conv_bp_small_shape_load.h"
#include "conv_bp_small_shape_compute.h"
#include "conv_bp_small_shape_store.h"

namespace BpSmallShape {

template <typename SrcT>
class ConvBackpropFilterSmallShape {
public:
    __aicore__ inline void Init(const SmallShapeConfig& cfg, GM_ADDR fmap, GM_ADDR dy, GM_ADDR y)
    {
        fmapGm_.SetGlobalBuffer(reinterpret_cast<__gm__ SrcT*>(fmap));
        dyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ SrcT*>(dy));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(y));
        DeriveBlock(cfg);
        // 释放向预置（End对称消费）：各在用L1集/L0半区初始可写（未用者不预置不消费）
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
        // blockDim = coreNum = totalCnt，每核恰一个基本块；防御保留
        if (block_idx >= ctx_.cfg.coreNum) {
            return;
        }
        bool isFirstMmad = true;
        uint32_t chunkSeq = 0; // 跨batch*dout轮持续递增，保证集/半区严格交替
        const uint32_t batchDout = ctx_.cfg.batch * ctx_.cfg.dout;
        for (uint32_t bd = 0; bd < batchDout; bd++) {
            const uint32_t bIdx = bd / ctx_.cfg.dout;
            const uint32_t oIdx = bd - bIdx * ctx_.cfg.dout;
            // 本轮A/B源基址：dedy[batch][cout段][dout]、fmap[batch][cin段][din=oIdx+dkIdx]
            const uint64_t dyRound = (static_cast<uint64_t>(bIdx) * ctx_.cfg.cout + mIdx_ * ctx_.cfg.baseM) *
                                         ctx_.dhwO +
                                     oIdx * ctx_.howo;
            const uint64_t fmapRound = (static_cast<uint64_t>(bIdx) * ctx_.cfg.cin + nIdx_ * ciBase_) * ctx_.dhwI +
                                       (oIdx + dkIdx_) * ctx_.hwI;
            for (uint32_t k = 0; k < ctx_.kIter; k++) {
                const uint32_t l1Set = chunkSeq & l1DbMask_;
                const uint32_t l0pp = chunkSeq & l0DbMask_;
                chunkSeq++;
                BindL1Set(l1Set);
                WaitFlag<HardEvent::MTE1_MTE2>(l1Set); // 集空闲（双缓冲时等2轮前MTE1读毕）
                LoadIn<SrcT>(ctx_, dyRound, fmapRound, k);
                SetFlag<HardEvent::MTE2_MTE1>(l1Set);

                BindL0Half(l0pp);
                WaitFlag<HardEvent::M_MTE1>(l0pp); // 半区空闲
                MmadCompute<SrcT>(ctx_, k, l0pp, l1Set, isFirstMmad);
            }
        }

        // 块尾单次搬出（M_FIX保证末个Mmad落L0C后才fixpipe）
        SetFlag<HardEvent::M_FIX>(0);
        WaitFlag<HardEvent::M_FIX>(0);
        StoreOut<SrcT>(ctx_);
    }

    __aicore__ inline void End()
    {
        // 消费残留Set：末轮各在用集/半区释放 + 未用者Init预置，防污染同核后续kernel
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
        ctx_.cfg = cfg;
        ctx_.hwK = cfg.hk * cfg.wk;
        ctx_.dhwK = cfg.dk * ctx_.hwK;
        ctx_.howo = cfg.ho * cfg.wo;
        ctx_.dhwO = cfg.dout * ctx_.howo;
        ctx_.dhwI = cfg.di * cfg.hi * cfg.wi;
        ctx_.hwI = cfg.hi * cfg.wi;
        ctx_.kIter = CeilDivU64(ctx_.howo, cfg.baseK);

        // 本核基本块索引与段长（尾核取尾值；baseN为hk*wk*16整倍保证nLen恒为hwK整倍）
        const uint64_t nTotal = static_cast<uint64_t>(cfg.cin) * ctx_.hwK;
        const uint32_t nCnt = CeilDivU64(nTotal, cfg.baseN);
        const uint32_t mCnt = CeilDivU64(cfg.cout, cfg.baseM);
        const uint64_t blockIdx = block_idx;
        dkIdx_ = static_cast<uint32_t>(blockIdx % cfg.dk);
        nIdx_ = static_cast<uint32_t>((blockIdx / cfg.dk) % nCnt);
        mIdx_ = static_cast<uint32_t>(blockIdx / (static_cast<uint64_t>(nCnt) * cfg.dk));
        ctx_.mLen = (mIdx_ == mCnt - 1) ? (cfg.cout - (mCnt - 1) * cfg.baseM) : cfg.baseM;
        ctx_.nLen = static_cast<uint32_t>((nIdx_ == nCnt - 1) ? (nTotal - (nCnt - 1) * cfg.baseN) : cfg.baseN);
        ctx_.ciSlice = ctx_.nLen / ctx_.hwK;
        ciBase_ = cfg.baseN / ctx_.hwK; // cin均匀核间步长（=singleCoreCin）

        // y NCDHW块基址：[co][ci][dk][hk][wk]
        ctx_.yBase = (static_cast<uint64_t>(mIdx_) * cfg.baseM * cfg.cin + static_cast<uint64_t>(nIdx_) * ciBase_) *
                         ctx_.dhwK +
                     static_cast<uint64_t>(dkIdx_) * ctx_.hwK;

        ctx_.dyGm = dyGm_;
        ctx_.fmapGm = fmapGm_;
        ctx_.yGm = yGm_;
        // L1缓冲集布局：集s=B区[s*setStride, +bMax)+A区[+bMax, +aMax)。按本核段长取分块占用上界
        // （tiling的L1校验按dbL1A*AL1+dbL1B*BL1预算，min深度下集足迹恒不超界）
        aMaxBytes_ = CeilDivU64(ctx_.mLen, SS_C0) * SS_C0 * CeilDivU64(cfg.baseK, SS_C0) * SS_C0 *
                     static_cast<uint32_t>(sizeof(SrcT));
        const uint32_t bRows = (cfg.baseK - 1) / cfg.wo + 1 + cfg.hk - 1;
        bMaxBytes_ = bRows * cfg.wi * CeilDivU64(ctx_.ciSlice, SS_C0) * SS_C0 * static_cast<uint32_t>(sizeof(SrcT));
        l1Db_ = ClampDb(cfg.al1Pbuffer, cfg.bl1Pbuffer);
        l0Db_ = ClampDb(cfg.al0Pbuffer, cfg.bl0Pbuffer);
        l1DbMask_ = l1Db_ - 1;
        l0DbMask_ = l0Db_ - 1;
        setStride_ = bMaxBytes_ + aMaxBytes_;
        BindL1Set(0);
        BindL0Half(0);
        // L0C单视图按cl0Pbuffer分半（单子块全量累加无乒乓对象；块足迹≤L0C/cl0Pbuffer由dbL0C约束保证）
        const uint32_t cl0Db = (cfg.cl0Pbuffer > 1) ? SS_MAX_DB : 1;
        ctx_.l0c = LocalTensor<float>(TPosition::CO1, 0, TOTAL_L0C_SIZE / cl0Db / sizeof(float));
    }

    // A/B同轮装载同轮消费，缓冲深度取两者pbuffer的min并收敛到[1,2]
    static __aicore__ inline uint32_t ClampDb(uint32_t dbA, uint32_t dbB)
    {
        uint32_t db = (dbA < dbB) ? dbA : dbB;
        return (db < 1) ? 1 : ((db > SS_MAX_DB) ? SS_MAX_DB : db);
    }

    __aicore__ inline void BindL1Set(uint32_t set)
    {
        const uint32_t base = set * setStride_;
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
    GlobalTensor<SrcT> fmapGm_;
    GlobalTensor<SrcT> dyGm_;
    GlobalTensor<float> yGm_;
    uint32_t mIdx_ = 0;
    uint32_t nIdx_ = 0;
    uint32_t dkIdx_ = 0;
    uint32_t ciBase_ = 1;
    uint32_t l1Db_ = 1; // L1缓冲集深度（min(al1Pbuffer,bl1Pbuffer)）
    uint32_t l0Db_ = 1; // L0A/L0B半区深度（min(al0Pbuffer,bl0Pbuffer)）
    uint32_t l1DbMask_ = 0;
    uint32_t l0DbMask_ = 0;
    uint32_t aMaxBytes_ = 0;
    uint32_t bMaxBytes_ = 0;
    uint32_t setStride_ = 0;
};

} // namespace BpSmallShape

#endif // CONV_BP_SMALL_SHAPE_H
