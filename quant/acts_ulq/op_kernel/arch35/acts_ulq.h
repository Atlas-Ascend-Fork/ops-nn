/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// ActsULQKernel：ULQ 量化 elewise kernel。x 线性切 tile 恒双缓冲
// （xQue 深度 2），每 tile 融合寄存器驻留 VF 链（fp16 寄存器内 Cast 升/降精度）；输出 TBuf
// 半 tile 乒乓（每半区一套 V↔MTE3 令牌）；round=Truncate<CAST_RINT>（half-even），
// 除法 0-ULP Reg::Div（溢出档半值等价代数兜底），mask 按 MASK_IS_BOOL 编译期分派。
#ifndef __ACTS_ULQ_KERNEL_H_
#define __ACTS_ULQ_KERNEL_H_

#include "kernel_operator.h"
#include "acts_ulq_tiling_data.h"

namespace ActsULQ {

using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;

constexpr float ACTS_ULQ_STEP = 255.0f;            // 量化级数 2^8−1（num_bits=8）
constexpr float ACTS_ULQ_EPS = 1.192092896e-07f;   // 2^-23（fp32 机器 epsilon）
constexpr float ACTS_ULQ_INV_STEP = 1.0f / 255.0f; // Muls 语义（乘 1/255 标量）

// 向量除精度档：vdiv 默认 1 ULP 舍入会在 tie 精确商（clamped/scale 恰为 k+0.5）上
// 翻转 CAST_RINT 方向（y 偏一整量化级、loss 变号）；PRECISION_0ULP_FTZ_FALSE=0 ULP
// 正确舍入 + 完整 IEEE 语义（含次正规数），溢出档 Div by half 后 ×127.5 结构不变。
constexpr AscendC::Reg::DivSpecificMode ACTS_ULQ_DIV_0ULP = {AscendC::Reg::MaskMergeMode::ZEROING, true,
                                                             AscendC::DivAlgo::PRECISION_0ULP_FTZ_FALSE};

// 核内多流水同步（arch35）：Mutex Lock/Unlock 令牌，不用 SetFlag/WaitFlag——mutexScalar_
// =MTE2→S 标量交接；mutexOutA_/mutexOutB_=输出 TBuf 按半区轮转的 V↔MTE3 令牌（V 产出
// 半区 h→MTE3 搬出→V 复写同集半区；两半区物理不相交，重叠即机制）。MutexID 经
// AllocMutexID 从全局池申请（共 3 个），避免与 TQue 事件/ID 冲突。

struct ActsULQScalarParams {
    float scale = 0.0f;
    float clipMin = 0.0f;
    float clipMax = 0.0f;
    float lossM = 0.0f;
    uint32_t ovfAlgebra = 0; // 溢出档路径选择：1=溢出档等价代数 (clamped/half)×127.5；0=直接除 scale
    float spanDiv = 1.0f;    // 量化除法除数（溢出档=half；非溢出档=scale，随 ovfAlgebra 装载）
    float spanMul = 0.0f;    // 溢出档代数乘子（127.5；非溢出档不消费）
};

// 非溢出档 scale=fl32(exact(hi-lo)/255)：fp32 减法自身舍入 1ulp 会在 tie 商上翻转
// CAST_RINT；TwoSum 精确差+Dekker 乘积补余量得正确舍入商。
__aicore__ inline float ActsULQExactSpanDivStep(float hi, float lo)
{
    const float nb = -lo;
    const float s = hi + nb;
    const float bb = s - hi;
    const float err = (hi - (s - bb)) + (nb - bb);
    const float q0 = s / ACTS_ULQ_STEP;
    // 减法精确（含 oriMin=0 极值档）时无双重舍入；极大商下 Dekker 拆分溢出，同回退。
    if (err == 0.0f || q0 > 1.0e34f || q0 < -1.0e34f) {
        return q0;
    }
    constexpr float SPLIT = 4097.0f; // 2^12 + 1（Dekker 拆分）
    const float c = q0 * SPLIT;
    const float qhi = c - (c - q0);
    const float qlo = q0 - qhi;
    const float prod = q0 * ACTS_ULQ_STEP;
    const float prodErr = (qhi * ACTS_ULQ_STEP - prod) + qlo * ACTS_ULQ_STEP;
    const float rem = (s - prod) - prodErr;
    return q0 + (rem + err) / ACTS_ULQ_STEP;
}

// ---- 标量链（下界/上界/scale/round_m/raw_m 派生；每核一次；取整点经 1 元素向量 Truncate<CAST_RINT> 保语义统一）----
__aicore__ inline void ActsULQScalarChain(const AscendC::LocalTensor<float>& work, uint32_t fixedMin,
                                          ActsULQScalarParams& p)
{
    // ori_clip_min = fixedMin ? 0 : min(clamp_min, 0)
    if (fixedMin != 0) {
        work.SetValue(0, 0.0f);
    } else {
        const float cmin = work.GetValue(0);
        work.SetValue(0, cmin < 0.0f ? cmin : 0.0f);
    }
    // ori_clip_max = max(clamp_max, 255*eps)（下限保证 scale > 0）
    float oriMax = work.GetValue(8);
    if (oriMax < ACTS_ULQ_STEP * ACTS_ULQ_EPS) {
        oriMax = ACTS_ULQ_STEP * ACTS_ULQ_EPS;
    }
    const float oriMin = work.GetValue(0);
    // scale=(oriMax−oriMin)/255。span 跨 ±fp32-max 时 fp32 减法溢出 +inf 毒化全链——
    // 溢出档切半张弛代数 half=oriMax/2−oriMin/2（减半精确），scale=half×(1/255)×2（×2 幂次
    // 缩放格点不变，退化路径 y 全 0、mask 全 1，1ulp 差不改输出位）。
    constexpr float ACTS_ULQ_FLT_MAX = 3.402823466e+38f;
    const float span = oriMax - oriMin;
    const bool spanOvf = span > ACTS_ULQ_FLT_MAX;
    const float spanDiv = spanOvf ? ((oriMax * 0.5f) - (oriMin * 0.5f)) : span;
    // 非溢出档单次除法（IEEE 正确舍入；双舍入 span×fl32(1/255) 高 1ulp 会偏移 clip 边界、
    // 翻转闭比较 mask）；溢出档 ×2 必须最后做（half=fp32-max 时先乘溢出 inf）。
    p.scale = spanOvf ? ((spanDiv * ACTS_ULQ_INV_STEP) * 2.0f) : ActsULQExactSpanDivStep(oriMax, oriMin);
    // raw_m=oriMin/scale。等价代数 (oriMin/span)×255 在 ±0.5 类精确 tie（−127.5）上
    // half-even→−128；非 tie 域 ≤1ulp 传导 loss_m 容差内位差（核内禁 double，正确舍入需
    // 多分支 Dekker 链）；溢出档同取半商（端点商恰为精确 tie）。
    const float ratio = spanOvf ? ((oriMin * 0.5f) / spanDiv) : (oriMin / spanDiv);
    float rawM = ratio * ACTS_ULQ_STEP;
    // round_m=纯标量域 nearbyint（half-even；规避 scalar 写 UB→VEC 读跨管可见性竞态）
    const float roundM = (rawM + 12582912.0f) - 12582912.0f; // 魔数法 half-even（FP 加法默认舍入；rawM 有界 < 2^22）
    p.clipMin = p.scale * roundM;
    p.clipMax = p.scale * (roundM + ACTS_ULQ_STEP);
    p.lossM = (roundM - rawM) * ACTS_ULQ_INV_STEP;
    // 量化除法路径：非溢出档 Div by scale（与向量链同运算序 fl32(clamped/fl32(scale))）——
    // (clamped/span)×255 会在 dyadic span 的 x=−1 端点把商精确化到 tie −127.5（half-even→−128）
    // 而 fp32 除落 −127，y 偏一整量化级、loss 变号；溢出档维持 (clamped/half)×127.5
    // （fp16 分支 span≤131008 不可达；退化路径对 1ulp 不敏感）。
    p.ovfAlgebra = spanOvf ? 1U : 0U;
    p.spanDiv = spanOvf ? spanDiv : p.scale;
    p.spanMul = spanOvf ? 127.5f : 0.0f;
}

// ---- 融合 VF 链（__simd_vf__ 具名函数 + asc_vf_call 启动；每 tile 一次）----
// 模板分派 T/MASK_IS_BOOL/OVF_ALGEBRA；VF 体内无运行期 if/break/continue（运行期分派在
// 调用方）；mask 谓词（clamp 前原始 x，闭边界 GE/LE）一次计算、mask 物化与 loss 级联共用；
// 常量寄存器每 tile hoist（循环外）；尾拍 UpdateMask 递减计数自动窄化。
// fp16 入 DIST_UNPACK_B16+Cast 升精度/出 Cast 回落（无 UB staging）；
// BOOL mask Select(uint8)+DIST_PACK4_B32 直写。
// CastTrait 与 kernel 侧 Cast 降低同构（dav_3510：SAT 饱和；CAST_NONE 升/CAST_RINT 回落）。
static constexpr AscendC::Reg::CastTrait ACTS_ULQ_CAST_UP = {AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::SAT,
                                                             AscendC::Reg::MaskMergeMode::ZEROING,
                                                             AscendC::RoundMode::CAST_NONE};
static constexpr AscendC::Reg::CastTrait ACTS_ULQ_CAST_DOWN = {
    AscendC::Reg::RegLayout::ZERO, AscendC::Reg::SatMode::SAT, AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT};

// ---- mask 物化相（min/max 谓词物化；__simd_callee__ 内联入 VF 体）----
// BOOL=Select(uint8 1/0) 直写 1 字节；浮点=Select(1.0f/0.0f)（fp16 经 Cast 回落半域）。
template <typename T, bool MASK_IS_BOOL>
__simd_callee__ inline void ActsULQMaterializeMasks(
    AscendC::Reg::MaskReg& preg, AscendC::Reg::MaskReg& cmpMin, AscendC::Reg::MaskReg& cmpMax,
    AscendC::Reg::RegTensor<float>& oneReg, AscendC::Reg::RegTensor<float>& zeroReg,
    AscendC::Reg::RegTensor<uint8_t>& one8Reg, AscendC::Reg::RegTensor<uint8_t>& zero8Reg,
    typename std::conditional<MASK_IS_BOOL, __ubuf__ uint8_t*, __ubuf__ T*>::type minP,
    typename std::conditional<MASK_IS_BOOL, __ubuf__ uint8_t*, __ubuf__ T*>::type maxP, uint32_t offset)
{
    if constexpr (MASK_IS_BOOL) {
        AscendC::Reg::RegTensor<uint8_t> sel8Reg;
        AscendC::Reg::Select<uint8_t>(sel8Reg, one8Reg, zero8Reg, cmpMin);
        AscendC::Reg::StoreAlign<uint8_t, AscendC::Reg::StoreDist::DIST_PACK4_B32>(minP + offset, sel8Reg, preg);
        AscendC::Reg::Select<uint8_t>(sel8Reg, one8Reg, zero8Reg, cmpMax);
        AscendC::Reg::StoreAlign<uint8_t, AscendC::Reg::StoreDist::DIST_PACK4_B32>(maxP + offset, sel8Reg, preg);
    } else {
        AscendC::Reg::RegTensor<float> selReg;
        AscendC::Reg::Select(selReg, oneReg, zeroReg, cmpMin);
        if constexpr (std::is_same_v<T, half>) {
            AscendC::Reg::RegTensor<T> packReg;
            AscendC::Reg::Cast<T, float, ACTS_ULQ_CAST_DOWN>(packReg, selReg, preg);
            AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(minP + offset, packReg, preg);
        } else {
            AscendC::Reg::StoreAlign(minP + offset, selReg, preg);
        }
        AscendC::Reg::Select(selReg, oneReg, zeroReg, cmpMax);
        if constexpr (std::is_same_v<T, half>) {
            AscendC::Reg::RegTensor<T> packReg;
            AscendC::Reg::Cast<T, float, ACTS_ULQ_CAST_DOWN>(packReg, selReg, preg);
            AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(maxP + offset, packReg, preg);
        } else {
            AscendC::Reg::StoreAlign(maxP + offset, selReg, preg);
        }
    }
}

// ---- 主链相（clamp→量化→loss→y 全链；__simd_callee__ 内联入 VF 体）----
template <typename T, bool OVF_ALGEBRA>
__simd_callee__ inline void ActsULQComputeAndStore(AscendC::Reg::RegTensor<float>& xReg, AscendC::Reg::MaskReg& preg,
                                                   AscendC::Reg::MaskReg& cmpMin, AscendC::Reg::MaskReg& cmpMax,
                                                   AscendC::Reg::RegTensor<float>& spanReg,
                                                   AscendC::Reg::RegTensor<float>& lmReg, __ubuf__ T* yP,
                                                   __ubuf__ T* lossP, uint32_t offset, float scale, float clipMin,
                                                   float clipMax, float spanMul)
{
    AscendC::Reg::RegTensor<float> tmpReg, rawReg, roundReg, clReg;
    AscendC::Reg::RegTensor<T> packReg;
    // clamped_x = min(max(x, clip_min), clip_max)（原地）
    AscendC::Reg::Maxs(tmpReg, xReg, clipMin, preg);
    AscendC::Reg::Mins(xReg, tmpReg, clipMax, preg);
    // raw = clamped / scale —— 0-ULP Reg::Div；溢出档除半值后 ×127.5 等价代数。
    if constexpr (OVF_ALGEBRA) {
        AscendC::Reg::Div<float, &ACTS_ULQ_DIV_0ULP>(rawReg, xReg, spanReg, preg);
        AscendC::Reg::Muls(rawReg, rawReg, spanMul, preg);
    } else {
        AscendC::Reg::Div<float, &ACTS_ULQ_DIV_0ULP>(rawReg, xReg, spanReg, preg);
    }
    // round_x = round(raw)（CAST_RINT half-to-even）
    AscendC::Reg::Truncate<float, AscendC::RoundMode::CAST_RINT>(roundReg, rawReg, preg);
    // clamped_loss = (round_x - raw) / 255
    AscendC::Reg::Sub(tmpReg, roundReg, rawReg, preg);
    AscendC::Reg::Muls(tmpReg, tmpReg, ACTS_ULQ_INV_STEP, preg);
    // mask ? clamped_loss : loss_m（谓词复用 cmpMin/cmpMax，先下界后上界级联）
    AscendC::Reg::Select(clReg, tmpReg, lmReg, cmpMin);
    AscendC::Reg::Select(clReg, clReg, lmReg, cmpMax);
    if constexpr (std::is_same_v<T, half>) {
        AscendC::Reg::Cast<T, float, ACTS_ULQ_CAST_DOWN>(packReg, clReg, preg);
        AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(lossP + offset, packReg, preg);
    } else {
        AscendC::Reg::StoreAlign(lossP + offset, clReg, preg);
    }
    // y = round_x * scale（roundReg 输出位）
    AscendC::Reg::Muls(roundReg, roundReg, scale, preg);
    if constexpr (std::is_same_v<T, half>) {
        AscendC::Reg::Cast<T, float, ACTS_ULQ_CAST_DOWN>(packReg, roundReg, preg);
        AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_PACK_B32>(yP + offset, packReg, preg);
    } else {
        AscendC::Reg::StoreAlign(yP + offset, roundReg, preg);
    }
}

// ---- 融合 VF 链主入口（tileCount 由调用方计算；elems/tileCount 形参）----
template <typename T, bool MASK_IS_BOOL, bool OVF_ALGEBRA>
__simd_vf__ inline void ActsULQFusedChain(
    __ubuf__ T* xP, __ubuf__ T* yP, typename std::conditional<MASK_IS_BOOL, __ubuf__ uint8_t*, __ubuf__ T*>::type minP,
    typename std::conditional<MASK_IS_BOOL, __ubuf__ uint8_t*, __ubuf__ T*>::type maxP, __ubuf__ T* lossP,
    uint32_t elems, uint16_t tileCount, float scale, float clipMin, float clipMax, float lossM, float spanDiv,
    float spanMul)
{
    constexpr uint32_t VL = AscendC::GetVecLen() / sizeof(float); // 每拍 64 个 fp32 元素
    uint32_t remaining = elems;
    RegTensor<float> xReg, spanReg, lmReg, oneReg, zeroReg;
    RegTensor<uint8_t> one8Reg, zero8Reg;
    MaskReg preg, cmpMin, cmpMax;

    // —— tile 级常量 hoist（量化除数/loss_m/mask 常量；溢出档与非溢出档统一消费除数寄存器）——
    AscendC::Reg::Duplicate(spanReg, spanDiv);
    AscendC::Reg::Duplicate(lmReg, lossM);
    if constexpr (MASK_IS_BOOL) {
        AscendC::Reg::Duplicate(one8Reg, static_cast<uint8_t>(1));
        AscendC::Reg::Duplicate(zero8Reg, static_cast<uint8_t>(0));
    } else {
        AscendC::Reg::Duplicate(oneReg, 1.0f);
        AscendC::Reg::Duplicate(zeroReg, 0.0f);
    }

    for (uint16_t i = 0; i < tileCount; ++i) {
        preg = AscendC::Reg::UpdateMask<float>(remaining);
        const uint32_t offset = static_cast<uint32_t>(i) * VL; // 元素线性步进（无 CreateAddrReg）

        if constexpr (std::is_same_v<T, half>) {
            RegTensor<T> packInReg;
            AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_UNPACK_B16>(packInReg, xP + offset);
            AscendC::Reg::Cast<float, T, ACTS_ULQ_CAST_UP>(xReg, packInReg, preg);
        } else {
            AscendC::Reg::LoadAlign(xReg, xP + offset);
        }

        // —— mask 谓词：clamp 改写 xReg 前的原始 x，闭边界 GE/LE；一次计算两处复用 ——
        AscendC::Reg::Compares<float, AscendC::CMPMODE::GE>(cmpMin, xReg, clipMin, preg);
        AscendC::Reg::Compares<float, AscendC::CMPMODE::LE>(cmpMax, xReg, clipMax, preg);

        // —— mask 物化相（min/max 谓词物化；谓词复用 cmpMin/cmpMax）——
        ActsULQMaterializeMasks<T, MASK_IS_BOOL>(preg, cmpMin, cmpMax, oneReg, zeroReg, one8Reg, zero8Reg, minP, maxP,
                                                 offset);
        // —— 主链相（clamp→量化→loss→y 全链）——
        ActsULQComputeAndStore<T, OVF_ALGEBRA>(xReg, preg, cmpMin, cmpMax, spanReg, lmReg, yP, lossP, offset, scale,
                                               clipMin, clipMax, spanMul);
    }
}

template <typename T, bool MASK_IS_BOOL>
class ActsULQKernel {
public:
    static constexpr uint32_t kQueueDepth = 2; // 恒双缓冲

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR clampMin, GM_ADDR clampMax, GM_ADDR y, GM_ADDR maskMin,
                                GM_ADDR maskMax, GM_ADDR loss, const ActsULQTilingData* tiling)
    {
        td_ = tiling;
        // 先从全局 buffer-id 池预留 MutexID（早于 InitBuffer 避免与 TQue 事件/ID 冲突；半区 A/B 各一）
        mutexScalar_ = AscendC::AllocMutexID();
        mutexOutA_ = AscendC::AllocMutexID();
        mutexOutB_ = AscendC::AllocMutexID();
        mutexReady_ = true;
        gmIn_[0].SetGlobalBuffer((__gm__ T*)x);
        gmIn_[1].SetGlobalBuffer((__gm__ T*)clampMin);
        gmIn_[2].SetGlobalBuffer((__gm__ T*)clampMax);
        gmY_.SetGlobalBuffer((__gm__ T*)y);
        gmLoss_.SetGlobalBuffer((__gm__ T*)loss);
        if constexpr (MASK_IS_BOOL) {
            gmMaskMin_.SetGlobalBuffer((__gm__ int8_t*)maskMin);
            gmMaskMax_.SetGlobalBuffer((__gm__ int8_t*)maskMax);
        } else {
            gmMaskMinF_.SetGlobalBuffer((__gm__ T*)maskMin);
            gmMaskMaxF_.SetGlobalBuffer((__gm__ T*)maskMax);
        }

        const uint32_t L = td_->tileLength;
        // UB 份额（host tiling 口径）：fp32=xQue 2×L×4B+round/loss/mask 各 L×4B（BOOL mask
        // 位 int8 各 L×1B）+clampBuf 128B；fp16=xQue 2×L×2B+T 域输出位各 L×2B。
        pipe_.InitBuffer(xQue_, kQueueDepth, L * sizeof(T));
        pipe_.InitBuffer(roundBuf_, L * sizeof(T)); // round_x → y（T 域）
        pipe_.InitBuffer(lossBuf_, L * sizeof(T));  // x_clamped_loss（T 域）
        if constexpr (MASK_IS_BOOL) {
            pipe_.InitBuffer(boolMinBuf_, L * sizeof(int8_t));
            pipe_.InitBuffer(boolMaxBuf_, L * sizeof(int8_t));
        } else {
            pipe_.InitBuffer(maskMinBuf_, L * sizeof(T));
            pipe_.InitBuffer(maskMaxBuf_, L * sizeof(T));
        }
        pipe_.InitBuffer(clampBuf_, 32 * sizeof(float)); // 标量链工作位（8 槽）
    }

    __aicore__ inline ~ActsULQKernel()
    {
        if (mutexReady_) {
            AscendC::ReleaseMutexID(mutexScalar_);
            AscendC::ReleaseMutexID(mutexOutA_);
            AscendC::ReleaseMutexID(mutexOutB_);
        }
    }

    __aicore__ inline void Process()
    {
        uint32_t blockIdx = static_cast<uint32_t>(AscendC::GetBlockIdx());
        uint64_t start = 0, cnt = 0;
        if (blockIdx < td_->coresTail) {
            start = blockIdx * (td_->tilesPerCore + 1);
            cnt = td_->tilesPerCore + 1;
        } else {
            start = td_->coresTail * (td_->tilesPerCore + 1) + (blockIdx - td_->coresTail) * td_->tilesPerCore;
            cnt = td_->tilesPerCore;
        }

        LoadScalarsAndChain();

        AscendC::DataCopyExtParams ext;
        ext.blockCount = 1;
        ext.srcStride = 0;
        ext.dstStride = 0;
        ext.rsv = 0;

        // 半区粒度：halfL = tileLength/2（tileLength 恒 128 对齐 → halfL 64 对齐 ≥ VL）
        const uint32_t halfL = td_->tileLength / 2U;
        for (uint64_t t = 0; t < cnt; ++t) {
            const uint64_t tileIdx = start + t;
            uint32_t elems = (tileIdx == td_->tileCount - 1) ? td_->tileTail : td_->tileLength;
            const uint64_t offset = tileIdx * td_->tileLength;
            ext.blockLen = elems * sizeof(T);

            AscendC::LocalTensor<T> xIn = xQue_.template AllocTensor<T>();
            AscendC::DataCopyPad(xIn, gmIn_[0][offset], ext, {false, 0, 0, static_cast<T>(0)});
            xQue_.EnQue(xIn);
            AscendC::LocalTensor<T> xT = xQue_.template DeQue<T>();
            __ubuf__ T* xP = (__ubuf__ T*)xT.GetPhyAddr();

            RunHalfWindow(0U, (elems < halfL) ? elems : halfL, xP, offset, ext);
            // 半区 B 元素数为 0（尾 tile 且 tileTail ≤ halfL）时整体跳过（首半区恒处理）
            if (elems > halfL) {
                RunHalfWindow(1U, elems - halfL, xP, offset, ext);
            }
            // xQue 槽位释放在本 tile 最后一个 MTE3 解锁之后（全部 V 读已在该窗口之前 issued）
            xQue_.FreeTensor(xT);
        }
    }

private:
    // ---- 半 tile 窗口 ----
    // 半区 h（h=0→A/令牌 mutexOutA_，h=1→B/令牌 mutexOutB_）：Lock<PIPE_V>(token)【等上一
    // 同集半区 MTE3 排空；两半区物理不相交，V(halfB) 不等 MTE3(halfA)】→ 融合 VF 链写半区
    // h（指针偏移/元素数参数化）→ Unlock<PIPE_V> → Lock<PIPE_MTE3> → 4 路 DataCopyPad →
    // Unlock<PIPE_MTE3>；TBuf 跨 tile 复用由同集令牌显式保序，xQue 槽位复用由队列承载。
    __aicore__ inline void RunHalfWindow(uint32_t halfIdx, uint32_t halfElems, __ubuf__ T* xBase, uint64_t tileOffset,
                                         AscendC::DataCopyExtParams& ext)
    {
        const uint32_t halfOff = halfIdx * (td_->tileLength / 2U); // 半区元素偏移（64 对齐）
        const AscendC::MutexID token = (halfIdx == 0U) ? mutexOutA_ : mutexOutB_;
        // 融合 VF 链（asc_vf_call 启动，运行期分派点在此）：xQue 槽直读（MTE2→V 由队列
        // DeQue 事件承载；半区指针偏移）
        __ubuf__ T* xP = xBase + halfOff;
        __ubuf__ T* yP = (__ubuf__ T*)roundBuf_.template Get<T>().GetPhyAddr() + halfOff;
        __ubuf__ T* lossP = (__ubuf__ T*)lossBuf_.template Get<T>().GetPhyAddr() + halfOff;
        constexpr uint32_t VL = AscendC::GetVecLen() / sizeof(float);
        const uint16_t tileCount = (uint16_t)AscendC::CeilDivision((int64_t)halfElems, (int64_t)VL);
        AscendC::Mutex::Lock<PIPE_V>(token);
        if constexpr (MASK_IS_BOOL) {
            __ubuf__ uint8_t* minP = (__ubuf__ uint8_t*)boolMinBuf_.template Get<int8_t>().GetPhyAddr() + halfOff;
            __ubuf__ uint8_t* maxP = (__ubuf__ uint8_t*)boolMaxBuf_.template Get<int8_t>().GetPhyAddr() + halfOff;
            if (params_.ovfAlgebra != 0U) {
                asc_vf_call<ActsULQFusedChain<T, true, true>>(xP, yP, minP, maxP, lossP, halfElems, tileCount,
                                                              params_.scale, params_.clipMin, params_.clipMax,
                                                              params_.lossM, params_.spanDiv, params_.spanMul);
            } else {
                asc_vf_call<ActsULQFusedChain<T, true, false>>(xP, yP, minP, maxP, lossP, halfElems, tileCount,
                                                               params_.scale, params_.clipMin, params_.clipMax,
                                                               params_.lossM, params_.spanDiv, params_.spanMul);
            }
        } else {
            __ubuf__ T* minP = (__ubuf__ T*)maskMinBuf_.template Get<T>().GetPhyAddr() + halfOff;
            __ubuf__ T* maxP = (__ubuf__ T*)maskMaxBuf_.template Get<T>().GetPhyAddr() + halfOff;
            if (params_.ovfAlgebra != 0U) {
                asc_vf_call<ActsULQFusedChain<T, false, true>>(xP, yP, minP, maxP, lossP, halfElems, tileCount,
                                                               params_.scale, params_.clipMin, params_.clipMax,
                                                               params_.lossM, params_.spanDiv, params_.spanMul);
            } else {
                asc_vf_call<ActsULQFusedChain<T, false, false>>(xP, yP, minP, maxP, lossP, halfElems, tileCount,
                                                                params_.scale, params_.clipMin, params_.clipMax,
                                                                params_.lossM, params_.spanDiv, params_.spanMul);
            }
        }

        // CopyOut（半区窗口）：Unlock<PIPE_V>（RLS_BUF_V，V 管内序）→ Lock<PIPE_MTE3>
        // （GET_BUF.MTE3 等令牌）→ 4 路 DataCopyPad → Unlock<PIPE_MTE3>；令牌归还后
        // 下 tile 同集半区 V 可复写。
        ext.blockLen = halfElems * sizeof(T);
        AscendC::Mutex::Unlock<PIPE_V>(token);
        AscendC::Mutex::Lock<PIPE_MTE3>(token);
        AscendC::DataCopyPad(gmY_[tileOffset + halfOff], roundBuf_.template Get<T>()[halfOff], ext); // k=0: y
        AscendC::DataCopyPad(gmLoss_[tileOffset + halfOff], lossBuf_.template Get<T>()[halfOff],
                             ext); // k=3: x_clamped_loss
        if constexpr (!MASK_IS_BOOL) {
            AscendC::DataCopyPad(gmMaskMinF_[tileOffset + halfOff], maskMinBuf_.template Get<T>()[halfOff], ext); // k=1
            AscendC::DataCopyPad(gmMaskMaxF_[tileOffset + halfOff], maskMaxBuf_.template Get<T>()[halfOff], ext); // k=2
        }
        if constexpr (MASK_IS_BOOL) {
            ext.blockLen = halfElems * sizeof(int8_t);
            AscendC::DataCopyPad(gmMaskMin_[tileOffset + halfOff], boolMinBuf_.template Get<int8_t>()[halfOff], ext);
            AscendC::DataCopyPad(gmMaskMax_[tileOffset + halfOff], boolMaxBuf_.template Get<int8_t>()[halfOff], ext);
        }
        AscendC::Mutex::Unlock<PIPE_MTE3>(token);
    }

    __aicore__ inline void LoadScalarsAndChain()
    {
        // GM 标量（2 元素）→ UB 工作位（[0]=cmin、[8]=cmax，fp32 域）→ 标量链
        AscendC::LocalTensor<float> work = clampBuf_.template Get<float>();
        AscendC::DataCopyExtParams ext;
        ext.blockCount = 1;
        ext.blockLen = sizeof(T);
        ext.srcStride = 0;
        ext.dstStride = 0;
        ext.rsv = 0;
        AscendC::Mutex::Lock<PIPE_MTE2>(mutexScalar_);
        if constexpr (std::is_same_v<T, half>) {
            // 纯标量路径：half 搬入后 GetValue 标量读 → C++ 转 float（避免 count=1 向量 Cast 粒度越界）
            AscendC::LocalTensor<half> h0 = clampBuf_.template Get<half>();
            AscendC::DataCopyPad(h0, gmIn_[1][0], ext, {false, 0, 0, static_cast<half>(0)});
            AscendC::DataCopyPad(h0[16], gmIn_[2][0], ext, {false, 0, 0, static_cast<half>(0)});
        } else {
            AscendC::DataCopyPad(work, gmIn_[1][0], ext, {false, 0, 0, 0.0f});
            AscendC::DataCopyPad(work[8], gmIn_[2][0], ext, {false, 0, 0, 0.0f});
        }
        AscendC::Mutex::Unlock<PIPE_MTE2>(mutexScalar_);
        // MTE2→S 交接：标量搬入完成后方可 GetValue / 标量链读写 clampBuf_
        AscendC::Mutex::Lock<PIPE_S>(mutexScalar_);
        if constexpr (std::is_same_v<T, half>) {
            AscendC::LocalTensor<half> h0 = clampBuf_.template Get<half>();
            work.SetValue(0, static_cast<float>(h0.GetValue(0)));
            work.SetValue(8, static_cast<float>(h0[16].GetValue(0)));
        }
        ActsULQScalarChain(work, td_->fixedMin, params_);
        AscendC::Mutex::Unlock<PIPE_S>(mutexScalar_);
    }

    const ActsULQTilingData* td_ = nullptr;
    AscendC::GlobalTensor<T> gmIn_[3];
    AscendC::GlobalTensor<T> gmY_;
    AscendC::GlobalTensor<T> gmLoss_;
    AscendC::GlobalTensor<int8_t> gmMaskMin_;
    AscendC::GlobalTensor<int8_t> gmMaskMax_;
    AscendC::GlobalTensor<T> gmMaskMinF_;
    AscendC::GlobalTensor<T> gmMaskMaxF_;
    AscendC::TPipe pipe_;
    AscendC::TQue<AscendC::QuePosition::VECIN, kQueueDepth> xQue_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> roundBuf_;   // y 输出位（T 域）
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskMinBuf_; // 浮点形态 mask 输出位（T 域）
    AscendC::TBuf<AscendC::TPosition::VECCALC> maskMaxBuf_;
    AscendC::TBuf<AscendC::TPosition::VECCALC> boolMinBuf_; // BOOL 形态 int8 直写位
    AscendC::TBuf<AscendC::TPosition::VECCALC> boolMaxBuf_; // BOOL 形态 int8 直写位
    AscendC::TBuf<AscendC::TPosition::VECCALC> lossBuf_;    // loss 输出位（T 域）
    AscendC::TBuf<AscendC::TPosition::VECCALC> clampBuf_;   // 标量链工作位
    ActsULQScalarParams params_;
    AscendC::MutexID mutexScalar_ = 0; // MTE2→S 标量交接
    AscendC::MutexID mutexOutA_ = 0;   // V↔MTE3 半区 A 令牌
    AscendC::MutexID mutexOutB_ = 0;   // V↔MTE3 半区 B 令牌
    bool mutexReady_ = false;
};

} // namespace ActsULQ

#endif // __ACTS_ULQ_KERNEL_H_
