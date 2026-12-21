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
 * \file lamb_brc_kernel_nddma.h
 * \brief LambNextMV 私有的大分片搬运骨架(搬入即铺平, 一个分片一次连续 DMA)
 *
 * 与共享骨架 lamb_apply_common/op_kernel/arch35/lamb_brc_kernel.h 的差别只在"搬运层":
 *   - SAME 输入(与输出同形的 4 个满 shape 输入)与 4 个输出: 一个分片只发一次连续 DataCopyPad,
 *     不再按 "行 x 输入" 逐行搬;
 *   - 唯一的部分广播输入: 一个分片只搬一次"连续源段", 再用一次多维 Broadcast 把该段按
 *     numpy 广播语义铺满分片(广播轴在最内/中间/最外都由 Broadcast 的 strides 表达), 不再逐行搬+逐行铺;
 *   - 可选双缓冲: 输入槽位分两套, 预取下一分片的同时计算当前分片。
 *
 * 计算段 LambNextMVVf<false> 通过模板参数传入, 逐字节未改(见 lamb_next_mv_vf_nddma.h)。
 *
 * 分片形态(host 决定, 见 lamb_brc_tiling_plan_nddma.h):
 *   FLAT: 无广播输入, 纯线性分片;
 *   TILE: 一个分片 = rowsPerTile 个"尾段行块"(blockLen 个元素), 且不跨 splitAxis-1 轴边界;
 *   LONG: 最内轴大于一个分片, 分片是最内轴内的一段连续元素。
 *
 * 多个部分广播输入按输入逐个 copy->Broadcast 串行展开, 不共用暂存槽。
 */

#ifndef LAMB_BRC_KERNEL_NDDMA_H
#define LAMB_BRC_KERNEL_NDDMA_H

#include "kernel_operator.h"
#include "op_kernel/platform_util.h"
#include "../../lamb_apply_common/arch35/lamb_brc_tiling_data.h"

namespace LambBrc {
using namespace AscendC;

static constexpr Reg::CastTrait LAMB_CAST_UP = {Reg::RegLayout::ZERO, Reg::SatMode::UNKNOWN,
                                                Reg::MaskMergeMode::ZEROING, RoundMode::UNKNOWN};
static constexpr Reg::CastTrait LAMB_CAST_DOWN = {Reg::RegLayout::ZERO, Reg::SatMode::NO_SAT,
                                                  Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};

constexpr uint32_t LAMB_VF_LEN = Ops::Base::GetVRegSize() / sizeof(float);

// host 侧无法调用 __aicore__ 的平台接口, 只能在共用头里写常量; 这里回连校验, 防止两侧走偏。
static_assert(Ops::Base::GetUbBlockSize() == LAMB_BRC_GM_BLOCK_BYTES, "UB block size mismatch");
static_assert(Ops::Base::GetVRegSize() == LAMB_BRC_VREG_BYTES, "vector register size mismatch");

// 本规划写回 tilingKey 的两个新取值(与 tiling_data.h 的 LAMB_BRC_KEY_FLAT 共用同一字段)。
constexpr uint32_t LAMB_BRC_KEY_TILE = 2;
constexpr uint32_t LAMB_BRC_KEY_LONG = 3;

// 精度档: 默认的 DivAlgo/SqrtAlgo::INTRINSIC 是硬件近似实现, 且按 FTZ(非规格数归零)处理 ——
// 非规格中间量被冲刷成 ±0 后, sqrt(-tiny) 应得的 NaN 会退化成 sqrt(-0)=-0, 再除即成 inf,
// 与 CPU 参照定性不符。取仓内通行的 0ULP + FTZ_FALSE 档(见 index/scatter_reduce_common、
// loss/soft_margin_loss_grad 等), 由库完成非规格数的完整处理。
static constexpr AscendC::Reg::DivSpecificMode LAMB_PRECISE_DIV = {AscendC::Reg::MaskMergeMode::ZEROING, false,
                                                                   AscendC::DivAlgo::PRECISION_0ULP_FTZ_FALSE};
static constexpr AscendC::Reg::SqrtSpecificMode LAMB_PRECISE_SQRT = {AscendC::Reg::MaskMergeMode::ZEROING, false,
                                                                     AscendC::SqrtAlgo::PRECISION_0ULP_FTZ_FALSE};
static constexpr AscendC::Reg::ExpSpecificMode LAMB_PRECISE_EXP = {AscendC::Reg::MaskMergeMode::ZEROING,
                                                                   AscendC::ExpAlgo::PRECISION_1ULP_FTZ_FALSE};
static constexpr AscendC::Reg::LnSpecificMode LAMB_PRECISE_LN = {AscendC::Reg::MaskMergeMode::ZEROING,
                                                                 AscendC::LnAlgo::PRECISION_1ULP_FTZ_FALSE};
// FTZ_TRUE 档: exp 的下溢结果按冲刷到 ±0 处理。ln(b)*steps 小于 fp32 exp 的下溢边界时,
// b^steps 的数学真值本就小于最小非规格数, 冲刷到 0 即是正确结果(b_corr=1)。
static constexpr AscendC::Reg::ExpSpecificMode LAMB_PRECISE_EXP_FTZT = {AscendC::Reg::MaskMergeMode::ZEROING,
                                                                        AscendC::ExpAlgo::PRECISION_1ULP_FTZ_TRUE};
static constexpr AscendC::Reg::LnSpecificMode LAMB_PRECISE_LN_FTZT = {AscendC::Reg::MaskMergeMode::ZEROING,
                                                                      AscendC::LnAlgo::PRECISION_1ULP_FTZ_TRUE};

// corr = 1 - exp(x)。x -> 0 时 exp(x) -> 1, 直写 1-exp(x) 是灾难性抵消(fp32 在 1.0 附近
// 间距 6e-8), 与 exp 实现多准无关。故 |x| < 0.1 走 5 项 Horner 多项式直算 expm1(x) 绕开该减法,
// 否则直算 exp(x)-1。同式同阈值见 activation/elu。
__aicore__ inline void OneMinusExp(Reg::RegTensor<float>& dst, Reg::RegTensor<float>& x, Reg::RegTensor<float>& t1,
                                   Reg::RegTensor<float>& t2, Reg::MaskReg& cmp, Reg::MaskReg& preg)
{
    Reg::Muls(t1, x, 1.0f / 120.0f, preg);
    Reg::Adds(t1, t1, 1.0f / 24.0f, preg);
    Reg::Mul(t1, t1, x, preg);
    Reg::Adds(t1, t1, 1.0f / 6.0f, preg);
    Reg::Mul(t1, t1, x, preg);
    Reg::Adds(t1, t1, 0.5f, preg);
    Reg::Mul(t1, t1, x, preg);
    Reg::Adds(t1, t1, 1.0f, preg);
    Reg::Mul(t1, t1, x, preg); // t1 = expm1(x), 多项式支
    Reg::Exp<float, &LAMB_PRECISE_EXP_FTZT>(t2, x, preg);
    Reg::Adds(t2, t2, -1.0f, preg); // t2 = expm1(x), exp 支
    Reg::Abs(dst, x, preg);         // x 之后不再用, dst 可与 x 同寄存器
    Reg::Compares<float, CMPMODE::LT>(cmp, dst, 0.1f, preg);
    Reg::Select<float>(dst, t1, t2, cmp);
    Reg::Muls(dst, dst, -1.0f, preg); // 1 - exp(x) = -expm1(x)
}

template <typename T>
__aicore__ inline void Load(__local_mem__ T* base, Reg::RegTensor<float>& dst, Reg::MaskReg& preg, uint32_t offset)
{
    if constexpr (std::is_same_v<T, float>) {
        Reg::LoadAlign<float, Reg::LoadDist::DIST_NORM>(dst, base + offset);
    } else {
        Reg::RegTensor<T> narrow;
        Reg::LoadAlign<T, Reg::LoadDist::DIST_UNPACK_B16>(narrow, base + offset);
        Reg::Cast<float, T, LAMB_CAST_UP>(dst, narrow, preg);
    }
}

template <typename T>
__aicore__ inline void Store(__local_mem__ T* base, Reg::RegTensor<float>& src, Reg::MaskReg& preg, uint32_t offset)
{
    if constexpr (std::is_same_v<T, float>) {
        Reg::StoreAlign<float, Reg::StoreDist::DIST_NORM>(base + offset, src, preg);
    } else {
        Reg::RegTensor<T> narrow;
        Reg::Cast<T, float, LAMB_CAST_DOWN>(narrow, src, preg);
        Reg::StoreAlign<T, Reg::StoreDist::DIST_PACK_B32>(base + offset, narrow, preg);
    }
}

template <typename T, uint32_t NIN, uint32_t NOUT, class Compute>
class BrcElementwiseKernel {
public:
    using Tiling = LambBrcTilingData<NIN, NOUT>;
    static constexpr uint32_t SLOT_NUM = NIN + NOUT + 1;
    static constexpr uint32_t TMP_SLOT = SLOT_NUM - 1;
    static constexpr uint32_t MAX_SET = 2;
    static constexpr uint32_t MAX_RANK = 9;

    __aicore__ inline BrcElementwiseKernel() {}

    __aicore__ inline void Init(GM_ADDR (&inAddr)[NIN], GM_ADDR (&outAddr)[NOUT], const Tiling* tiling, TPipe* pipe)
    {
        tiling_ = tiling;
        blockIdx_ = GetBlockIdx();
        for (uint32_t i = 0; i < NIN; i++) {
            inGm_[i].SetGlobalBuffer((__gm__ T*)inAddr[i]);
        }
        for (uint32_t o = 0; o < NOUT; o++) {
            outGm_[o].SetGlobalBuffer((__gm__ T*)outAddr[o]);
        }
        setCount_ = (tiling_->innerChunkCnt != 0) ? MAX_SET : 1U;
        uint32_t totalSlots = SLOT_NUM * setCount_;
        // 槽位 + fp32 暂存区(4*tileLen): 计算段过长时可拆成两个 __VEC_SCOPE__,
        // 中间量用 fp32 暂存传递, 与单段版数值完全一致(不经 T 的舍入)。
        pipe->InitBuffer(ubBuf_, totalSlots * tiling_->tileLen * sizeof(T) + 4U * tiling_->tileLen * sizeof(float));
        LocalTensor<T> all = ubBuf_.Get<T>();
        for (uint32_t s = 0; s < totalSlots; s++) {
            slot_[s] = all[s * tiling_->tileLen];
        }
        scratch_ = (__local_mem__ float*)((__local_mem__ uint8_t*)all.GetPhyAddr() +
                                          totalSlots * tiling_->tileLen * sizeof(T));
        FillScalarSlots();
    }

    __aicore__ inline void Process()
    {
        if (blockIdx_ >= tiling_->usedCoreNum) {
            return;
        }
        if (tiling_->tilingKey == LAMB_BRC_KEY_FLAT) {
            ProcessFlat();
            return;
        }
        ProcessTiled();
    }

private:
    __aicore__ inline LocalTensor<T> Slot(uint32_t set, uint32_t s) { return slot_[set * SLOT_NUM + s]; }

    // 单元素输入是常量, 只铺一次, 后续分片不再重复搬运。
    __aicore__ inline void FillScalarSlots()
    {
        event_t e2s = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_S>());
        event_t s2v = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::S_V>());
        event_t v2m2 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>());
        for (uint32_t i = 0; i < NIN; i++) {
            if (tiling_->inKind[i] != LAMB_BRC_KIND_SCALAR) {
                continue;
            }
            for (uint32_t st = 0; st < setCount_; st++) {
                DataCopyExtParams cp{1, static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
                DataCopyPadExtParams<T> pad{false, 0, 0, 0};
                DataCopyPad(Slot(st, TMP_SLOT), inGm_[i], cp, pad);
                SetFlag<HardEvent::MTE2_S>(e2s);
                WaitFlag<HardEvent::MTE2_S>(e2s);
                T v = Slot(st, TMP_SLOT).GetValue(0);
                SetFlag<HardEvent::S_V>(s2v);
                WaitFlag<HardEvent::S_V>(s2v);
                Duplicate(Slot(st, i), v, static_cast<int32_t>(tiling_->tileLen));
                // 暂存槽下一轮会被 MTE2 覆写, 需等本轮标量读取(S)与 Duplicate(V) 完成。
                SetFlag<HardEvent::V_MTE2>(v2m2);
                WaitFlag<HardEvent::V_MTE2>(v2m2);
            }
        }
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_S>(e2s);
        GetTPipePtr()->ReleaseEventID<HardEvent::S_V>(s2v);
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(v2m2);
        PipeBarrier<PIPE_V>();
    }

    // 无广播输入: 纯线性分片(与原实现一致)。
    __aicore__ inline void ProcessFlat()
    {
        uint64_t total = tiling_->totalNum;
        uint64_t perCore = tiling_->perCoreElems;
        uint64_t begin = perCore * blockIdx_;
        uint64_t end = (begin + perCore < total) ? (begin + perCore) : total;
        for (uint64_t off = begin; off < end; off += tiling_->tileLen) {
            uint32_t len = static_cast<uint32_t>(((end - off) < tiling_->tileLen) ? (end - off) : tiling_->tileLen);
            for (uint32_t i = 0; i < NIN; i++) {
                if (tiling_->inKind[i] == LAMB_BRC_KIND_SAME) {
                    CopyInRun(0, i, i, off, len);
                }
            }
            ComputeAndOut(off, len, 0);
        }
    }

    // 分片(行块 / 轴内段)模式。
    __aicore__ inline void ProcessTiled()
    {
        uint64_t total = tiling_->totalRows;
        uint64_t perCore = tiling_->rowsPerCore;
        if (perCore == 0) {
            return;
        }
        uint64_t begin = perCore * blockIdx_;
        uint64_t end = (begin + perCore < total) ? (begin + perCore) : total;
        if (begin >= end) {
            return;
        }
        if (setCount_ == 1) {
            uint64_t u = begin;
            while (u < end) {
                uint32_t span = Span(u, end);
                CopyInTile(u, span, 0);
                WaitTileReady(0);
                ComputeAndOutTile(u, span, 0);
                u += span;
            }
            return;
        }
        // 双缓冲: 输入/输出槽位各两套, 预取下一分片的同时计算当前分片。
        event_t m2v0 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>());
        event_t m2v1 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>());
        event_t v2m0 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>());
        event_t v2m1 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>());
        event_t m2v[2] = {m2v0, m2v1};
        event_t v2m[2] = {v2m0, v2m1};
        SetFlag<HardEvent::V_MTE2>(v2m[1]); // 第 1 套槽位首次使用, 先放行

        uint64_t u = begin;
        uint32_t span = Span(u, end);
        CopyInTile(u, span, 0);
        SetFlag<HardEvent::MTE2_V>(m2v[0]);
        uint32_t cur = 0;
        while (u < end) {
            WaitFlag<HardEvent::MTE2_V>(m2v[cur]);
            uint64_t un = u + span;
            uint32_t spanN = 0;
            if (un < end) {
                spanN = Span(un, end);
                WaitFlag<HardEvent::V_MTE2>(v2m[cur ^ 1]);
                CopyInTile(un, spanN, cur ^ 1);
                SetFlag<HardEvent::MTE2_V>(m2v[cur ^ 1]);
            }
            ComputeAndOutTile(u, span, cur);
            if (un < end) {
                SetFlag<HardEvent::V_MTE2>(v2m[cur]); // 当前套槽位本分片已读完, 下一轮可覆写
            }
            u = un;
            span = spanN;
            cur ^= 1;
        }
        WaitFlag<HardEvent::V_MTE2>(v2m[cur]); // 消费最后一次预取放行 token, 保证 Set/Wait 成对
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(m2v0);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(m2v1);
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(v2m0);
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(v2m1);
    }

    __aicore__ inline void WaitTileReady(uint32_t set)
    {
        event_t e2v = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>());
        SetFlag<HardEvent::MTE2_V>(e2v);
        WaitFlag<HardEvent::MTE2_V>(e2v);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(e2v);
        (void)set;
    }

    // 一个分片攒多少行(仅 TILE): 行数上限 / 剩余 / 不跨 splitAxis-1 轴边界。
    __aicore__ inline uint32_t Span(uint64_t u, uint64_t end) const
    {
        if (tiling_->tilingKey != LAMB_BRC_KEY_TILE) {
            return 1u;
        }
        uint64_t cnt = tiling_->rowsPerTile;
        if (end - u < cnt) {
            cnt = end - u;
        }
        uint32_t a = tiling_->splitAxis;
        if (a > 0) {
            uint64_t co = tiling_->outShape[a - 1];
            if (co != 0) {
                uint64_t rem = co - (u % co);
                if (rem < cnt) {
                    cnt = rem;
                }
            }
        }
        return static_cast<uint32_t>((cnt == 0) ? 1 : cnt);
    }

    struct TileDesc {
        uint64_t off; // 输出/同形输入的元素起始偏移
        uint32_t len; // 本分片元素数
        uint64_t row; // 行索引(TILE) / 外层行索引(LONG)
        uint32_t sub; // 行内段号(LONG)
    };

    __aicore__ inline TileDesc Describe(uint64_t u, uint32_t span) const
    {
        TileDesc d{};
        if (tiling_->tilingKey == LAMB_BRC_KEY_TILE) {
            d.row = u;
            d.sub = 0;
            d.off = u * static_cast<uint64_t>(tiling_->blockLen);
            d.len = static_cast<uint32_t>(static_cast<uint64_t>(span) * tiling_->blockLen);
        } else {
            uint32_t cpr = tiling_->rowsPerTile;
            d.row = u / cpr;
            d.sub = static_cast<uint32_t>(u % cpr);
            uint64_t rowLen = tiling_->innerChunk;
            uint64_t start = static_cast<uint64_t>(d.sub) * tiling_->blockLen;
            d.off = d.row * rowLen + start;
            uint64_t rem = rowLen - start;
            d.len = static_cast<uint32_t>((rem < tiling_->blockLen) ? rem : tiling_->blockLen);
        }
        return d;
    }

    // 广播输入在本分片内的连续源段: 起址 + 长度。行/段维步长为 0 的轴不推进源地址。
    __aicore__ inline uint64_t BrcSrc(uint32_t i, const TileDesc& d, uint32_t span, uint32_t& srcLen) const
    {
        uint32_t a = tiling_->splitAxis;
        uint64_t off = 0;
        uint64_t rem = d.row;
        for (int32_t j = static_cast<int32_t>(a) - 1; j >= 0; j--) {
            uint64_t dim = tiling_->outShape[j];
            if (dim == 0) {
                break;
            }
            off += (rem % dim) * tiling_->effStride[i * LAMB_BRC_MAX_DIM + j];
            rem /= dim;
        }
        if (tiling_->tilingKey == LAMB_BRC_KEY_TILE) {
            uint64_t sb = tiling_->srcBlockLen[i];
            uint32_t lastBc = (a > 0 && tiling_->inShape[i * LAMB_BRC_MAX_DIM + a - 1] == 1) ? 1U : 0U;
            uint64_t bs = lastBc ? 1 : static_cast<uint64_t>(span);
            srcLen = static_cast<uint32_t>(bs * sb);
            return off;
        }
        uint32_t rc = tiling_->collapsedRank;
        uint32_t lastBc = (rc > 0 && tiling_->inShape[i * LAMB_BRC_MAX_DIM + rc - 1] == 1) ? 1U : 0U;
        if (lastBc) {
            srcLen = 1;
            return off;
        }
        srcLen = d.len;
        return off + static_cast<uint64_t>(d.sub) * tiling_->blockLen;
    }

    __aicore__ inline void CopyInRun(uint32_t set, uint32_t slotIdx, uint32_t gmIdx, uint64_t srcOff, uint32_t len)
    {
        DataCopyExtParams cp{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> pad{false, 0, 0, 0};
        DataCopyPad(Slot(set, slotIdx), inGm_[gmIdx][srcOff], cp, pad);
    }

    // 一个分片的 MTE2: 同形输入各一次连续搬; 部分广播输入逐输入串行
    // "搬连续源段 -> MTE2_V -> 铺满 Slot(i)"，避免多个 BRC 输入共用 TMP_SLOT 互相覆写。
    __aicore__ inline void CopyInTile(uint64_t u, uint32_t span, uint32_t set)
    {
        TileDesc d = Describe(u, span);
        for (uint32_t i = 0; i < NIN; i++) {
            if (tiling_->inKind[i] != LAMB_BRC_KIND_SAME) {
                continue;
            }
            CopyInRun(set, i, i, d.off, d.len);
        }
        bool hasExpand = false;
        for (uint32_t i = 0; i < NIN; i++) {
            if (tiling_->inKind[i] != LAMB_BRC_KIND_BRC) {
                continue;
            }
            uint32_t srcLen = 0;
            uint64_t srcOff = BrcSrc(i, d, span, srcLen);
            if (srcLen == d.len) {
                CopyInRun(set, i, i, srcOff, d.len);
            } else {
                hasExpand = true;
            }
        }
        if (!hasExpand) {
            return;
        }
        event_t v2m = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE2>());
        event_t m2v = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>());
        SetFlag<HardEvent::V_MTE2>(v2m); // 首个 BRC 输入可直接写 TMP
        for (uint32_t i = 0; i < NIN; i++) {
            if (tiling_->inKind[i] != LAMB_BRC_KIND_BRC) {
                continue;
            }
            uint32_t srcLen = 0;
            uint64_t srcOff = BrcSrc(i, d, span, srcLen);
            if (srcLen == d.len) {
                continue;
            }
            WaitFlag<HardEvent::V_MTE2>(v2m); // 上一次 Broadcast 已读完 TMP
            CopyInRun(set, TMP_SLOT, i, srcOff, srcLen);
            if (tiling_->tilingKey != LAMB_BRC_KEY_TILE) {
                // LONG: 分片恒在一行内, 源段只可能是 1 个元素(广播轴)或整段(直搬)。
                DupFromTmp(set, i, srcLen, d.len);
            } else {
                SetFlag<HardEvent::MTE2_V>(m2v);
                WaitFlag<HardEvent::MTE2_V>(m2v);
                ExpandBrcTile(set, i, span);
            }
            SetFlag<HardEvent::V_MTE2>(v2m); // TMP 可被下一个 BRC 输入覆写
        }
        WaitFlag<HardEvent::V_MTE2>(v2m); // 吃掉末尾 token, 保证退出时事件成对
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE2>(v2m);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(m2v);
        PipeBarrier<PIPE_V>();
    }

    // 把 TMP_SLOT 中的连续源段按 numpy 广播语义铺满本分片(TILE 路径)。
    __aicore__ inline void ExpandBrcTile(uint32_t set, uint32_t i, uint32_t span)
    {
        uint32_t a = tiling_->splitAxis;
        uint32_t rc = tiling_->collapsedRank;
        uint32_t rank = rc - a + 1;
        uint32_t dstShape[MAX_RANK];
        uint32_t srcShape[MAX_RANK];
        uint32_t lastBc = (a > 0 && tiling_->inShape[i * LAMB_BRC_MAX_DIM + a - 1] == 1) ? 1U : 0U;
        dstShape[0] = span;
        srcShape[0] = lastBc ? 1U : span;
        for (uint32_t dd = a; dd < rc; dd++) {
            dstShape[dd - a + 1] = tiling_->outShape[dd];
            srcShape[dd - a + 1] = tiling_->inShape[i * LAMB_BRC_MAX_DIM + dd];
        }
        BroadcastTiling bt;
        GetBroadcastTilingInfo<T>(rank, dstShape, srcShape, false, bt);
        Broadcast<T>(Slot(set, i), Slot(set, TMP_SLOT), dstShape, srcShape, &bt);
    }

    // 从暂存槽取一个标量铺满 dst(标量广播)。
    __aicore__ inline void DupFromTmp(uint32_t set, uint32_t i, uint32_t srcLen, uint32_t len)
    {
        event_t e2s = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_S>());
        SetFlag<HardEvent::MTE2_S>(e2s);
        WaitFlag<HardEvent::MTE2_S>(e2s);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_S>(e2s);
        LocalTensor<T> tmp = Slot(set, TMP_SLOT);
        T v = tmp.GetValue(0);
        event_t s2v = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::S_V>());
        SetFlag<HardEvent::S_V>(s2v);
        WaitFlag<HardEvent::S_V>(s2v);
        GetTPipePtr()->ReleaseEventID<HardEvent::S_V>(s2v);
        Duplicate(Slot(set, i), v, static_cast<int32_t>(len));
        (void)srcLen;
    }

    __aicore__ inline void ComputeAndOutTile(uint64_t u, uint32_t span, uint32_t set)
    {
        TileDesc d = Describe(u, span);
        ComputeAndOut(d.off, d.len, set);
    }

    __aicore__ inline void ComputeAndOut(uint64_t dstOff, uint32_t len, uint32_t set)
    {
        event_t e2v = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE2_V>());
        SetFlag<HardEvent::MTE2_V>(e2v);
        WaitFlag<HardEvent::MTE2_V>(e2v);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE2_V>(e2v);

        __local_mem__ T* inPtr[NIN];
        __local_mem__ T* outPtr[NOUT];
        for (uint32_t i = 0; i < NIN; i++) {
            inPtr[i] = (__local_mem__ T*)Slot(set, i).GetPhyAddr();
        }
        for (uint32_t o = 0; o < NOUT; o++) {
            outPtr[o] = (__local_mem__ T*)Slot(set, NIN + o).GetPhyAddr();
        }
        // 暂存区按 tileLen 跨距切分: tileLen 已对齐到向量寄存器长度, 保证 Load/StoreAlign 的
        // 地址对齐要求; 若按当前分片长度 len 切分, len=1 这类用例会得到 4 字节偏移而触发对齐错误。
        __local_mem__ float* sc[4] = {scratch_, scratch_ + tiling_->tileLen, scratch_ + 2U * tiling_->tileLen,
                                      scratch_ + 3U * tiling_->tileLen};
        Compute::template Run<T>(inPtr, outPtr, sc, len);

        event_t v2m3 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::V_MTE3>());
        SetFlag<HardEvent::V_MTE3>(v2m3);
        WaitFlag<HardEvent::V_MTE3>(v2m3);
        GetTPipePtr()->ReleaseEventID<HardEvent::V_MTE3>(v2m3);

        DataCopyExtParams cp{1, static_cast<uint32_t>(len * sizeof(T)), 0, 0, 0};
        for (uint32_t o = 0; o < NOUT; o++) {
            DataCopyPad(outGm_[o][dstOff], Slot(set, NIN + o), cp);
        }

        // 搬出未完成前不得让下轮的 V/S 覆写输出槽(MTE3->MTE2 挡不住 V), 也不得让 MTE2 覆写输入槽。
        event_t m32v = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE3_V>());
        SetFlag<HardEvent::MTE3_V>(m32v);
        WaitFlag<HardEvent::MTE3_V>(m32v);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_V>(m32v);
        event_t m32m2 = static_cast<event_t>(GetTPipePtr()->AllocEventID<HardEvent::MTE3_MTE2>());
        SetFlag<HardEvent::MTE3_MTE2>(m32m2);
        WaitFlag<HardEvent::MTE3_MTE2>(m32m2);
        GetTPipePtr()->ReleaseEventID<HardEvent::MTE3_MTE2>(m32m2);
    }

    const Tiling* tiling_ = nullptr;
    uint32_t blockIdx_ = 0;
    uint32_t setCount_ = 1;
    GlobalTensor<T> inGm_[NIN];
    GlobalTensor<T> outGm_[NOUT];
    TBuf<TPosition::VECCALC> ubBuf_;
    LocalTensor<T> slot_[MAX_SET * SLOT_NUM];
    __local_mem__ float* scratch_ = nullptr;
};
} // namespace LambBrc
#endif // LAMB_BRC_KERNEL_NDDMA_H
