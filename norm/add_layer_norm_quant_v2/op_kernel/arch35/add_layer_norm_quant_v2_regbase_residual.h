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
 * \file add_layer_norm_quant_v2_regbase_residual.h
 * \brief ascend950 (arch35/regbase) x-load helpers local to AddLayerNormQuantV2.
 *
 *        The shared arch35 family loader (add_layer_norm_regbase_common.h
 *        LoadInputsToRegWithBias) accumulates x = (x2 + bias) + x1, while the 910-family
 *        kernels of this operator and the frozen golden compute x = (x1 + x2) + bias.
 *        Float addition is not associative, so x (and every downstream output derived
 *        from it, including the int8 quantized ones) must be summed in exactly that
 *        order to stay comparable. The shared loader is deliberately left untouched:
 *        any edit to it recompiles add_layer_norm / add_layer_norm_quant arch35, which
 *        this change cannot cover-verify. Same approach as the existing precedent
 *        norm/quantize_add_layer_norm/op_kernel/arch35/quantize_add_layer_norm_regbase_residual.h.
 *
 *        The helpers below are local copies of the shared originals with only the
 *        association order corrected -- keep them in sync with
 *        add_layer_norm_regbase_common.h otherwise. They are __simd_callee__ helpers so
 *        they can be called from the __VEC_SCOPE__ bodies of this operator (cf.
 *        add_rms_norm_quant arch35 QuantDiv, also a callee called from __VEC_SCOPE__).
 */

#ifndef ADD_LAYER_NORM_QUANT_V2_REGBASE_RESIDUAL_H
#define ADD_LAYER_NORM_QUANT_V2_REGBASE_RESIDUAL_H

#include "kernel_tiling/kernel_tiling.h"
#include "kernel_operator.h"
#include "../../add_layer_norm/arch35/add_layer_norm_regbase_common.h"

namespace AddLayerNormQuantRegbase {
using namespace AddLayerNorm;
using namespace AscendC;

// 行和溢出 fp32 时的均值兜底：精确和（Neumaier）上溢成 ±inf/NaN 时，改用「xd × 2^-100」的补偿和
// 算 mean = fl32((Σscaled/n) × 2^100)，与 golden 的 fl32(fp64_Σxd/n) 同口径（真值超 FLT_MAX 时
// 同样上溢成 ±inf）。2^-100 把最大值 6.8e38 缩到 5.4e13、行和上限 ~1e18，不会再上溢；幂次缩放
// 与舍入可交换，精确和未溢出时仍走原路径、结果逐位不变。详见 helper 中 SUM_SCALE 注释。
constexpr float SUM_SCALE_IN = 7.8886090522101180541172856528278622e-31F; // 2^-100
constexpr float SUM_SCALE_OUT = 1.267650600228229401496703205376e+30F;    // 2^100

// load one operand and cast to fp32; same instruction shape as the inline blocks of the shared loader
template <typename T>
__simd_callee__ inline void LoadInputToFp32V2(__ubuf__ T* addr, uint32_t offset, RegTensor<float>& dst, MaskReg& preg)
{
    if constexpr (IsSameType<T, float>::value) {
        LoadAlign(dst, (__ubuf__ T*)addr + offset);
    } else {
        RegTensor<T> raw;
        LoadAlign<T, LoadDist::DIST_UNPACK_B16>(raw, (__ubuf__ T*)addr + offset);
        Cast<float, T, castTraitB162B32>(dst, raw, preg);
    }
}

// x1+x2 first, then + bias: matches the 910-family kernels and the frozen golden.
// Local variant of AddLayerNorm::LoadInputsToRegWithBias (which is (x2 + bias) + x1).
template <typename X1_TYPE, typename X2_TYPE, typename BIAS_TYPE>
__simd_callee__ inline void LoadInputsToRegWithBiasX1X2First(__ubuf__ X1_TYPE* x1Addr, __ubuf__ X2_TYPE* x2Addr,
                                                             __ubuf__ BIAS_TYPE* biasAddr, RegTensor<float>& dst,
                                                             MaskReg& preg, uint32_t offset0, uint32_t offset1,
                                                             uint32_t offset2)
{
    RegTensor<float> x1Fp32, x2Fp32, biasFp32;

    LoadInputToFp32V2(x1Addr, offset0, x1Fp32, preg);
    LoadInputToFp32V2(x2Addr, offset1, x2Fp32, preg);
    Add<float>(dst, x1Fp32, x2Fp32, preg);
    LoadInputToFp32V2(biasAddr, offset2, biasFp32, preg);
    Add<float>(dst, dst, biasFp32, preg);
}

// dispatcher mirroring AddLayerNorm::LoadInputsToReg. The bias-none path is a plain
// two-operand add (no association-order question) and is inlined via LoadInputToFp32V2
// with the exact instruction sequence of AddLayerNorm::LoadInputsToRegWithBiasNone.
template <typename X1_TYPE, typename X2_TYPE, typename BIAS_TYPE, int TILING_KEY>
__simd_callee__ inline void LoadInputsToRegX1X2First(__ubuf__ X1_TYPE* x1Addr, __ubuf__ X2_TYPE* x2Addr,
                                                     __ubuf__ BIAS_TYPE* biasAddr, RegTensor<float>& dst, MaskReg& preg,
                                                     uint32_t offset0, uint32_t offset1, uint32_t offset2)
{
    if constexpr (IS_BIAS_NONE) {
        RegTensor<float> x1Fp32, x2Fp32;
        LoadInputToFp32V2(x1Addr, offset0, x1Fp32, preg);
        LoadInputToFp32V2(x2Addr, offset1, x2Fp32, preg);
        Add<float>(dst, x1Fp32, x2Fp32, preg);
    } else {
        LoadInputsToRegWithBiasX1X2First<X1_TYPE, X2_TYPE, BIAS_TYPE>(x1Addr, x2Addr, biasAddr, dst, preg, offset0,
                                                                      offset1, offset2);
    }
}

// 单元素广播版：装一个元素（DIST_BRC）并展开到所有 lane，用于取「行首元素」作为中心化基准。
// 注意不能复用 LoadInputToFp32V2：它是常规向量装载（DIST_NORM/DIST_UNPACK_B16），
// 传全掩码只会装到前 VL 个元素，会被误当成 x0 广播出去（实测会把 y 整体算错）。
template <typename T>
__simd_callee__ inline void LoadInputBroadcastToFp32V2(__ubuf__ T* addr, uint32_t offset, RegTensor<float>& dst,
                                                       MaskReg& preg)
{
    if constexpr (IsSameType<T, float>::value) {
        LoadAlign<float, LoadDist::DIST_BRC_B32>(dst, (__ubuf__ float*)addr + offset);
    } else {
        RegTensor<T> raw;
        LoadAlign<T, LoadDist::DIST_BRC_B16>(raw, (__ubuf__ T*)addr + offset);
        Cast<float, T, castTraitB162B32>(dst, raw, preg);
    }
}

template <typename X1_TYPE, typename X2_TYPE, typename BIAS_TYPE>
__simd_callee__ inline void LoadInputsToRegBcastWithBiasX1X2First(__ubuf__ X1_TYPE* x1Addr, __ubuf__ X2_TYPE* x2Addr,
                                                                  __ubuf__ BIAS_TYPE* biasAddr, RegTensor<float>& dst,
                                                                  MaskReg& preg, uint32_t offset0, uint32_t offset1,
                                                                  uint32_t offset2)
{
    RegTensor<float> x1Fp32, x2Fp32, biasFp32;

    LoadInputBroadcastToFp32V2(x1Addr, offset0, x1Fp32, preg);
    LoadInputBroadcastToFp32V2(x2Addr, offset1, x2Fp32, preg);
    Add<float>(dst, x1Fp32, x2Fp32, preg);
    LoadInputBroadcastToFp32V2(biasAddr, offset2, biasFp32, preg);
    Add<float>(dst, dst, biasFp32, preg);
}

// LoadInputsToRegX1X2First 的广播版：同样的 (x1+x2)+bias 结合序，但只取首元素并广播
template <typename X1_TYPE, typename X2_TYPE, typename BIAS_TYPE, int TILING_KEY>
__simd_callee__ inline void LoadInputsToRegBcastX1X2First(__ubuf__ X1_TYPE* x1Addr, __ubuf__ X2_TYPE* x2Addr,
                                                          __ubuf__ BIAS_TYPE* biasAddr, RegTensor<float>& dst,
                                                          MaskReg& preg, uint32_t offset0, uint32_t offset1,
                                                          uint32_t offset2)
{
    if constexpr (IS_BIAS_NONE) {
        RegTensor<float> x1Fp32, x2Fp32;
        LoadInputBroadcastToFp32V2(x1Addr, offset0, x1Fp32, preg);
        LoadInputBroadcastToFp32V2(x2Addr, offset1, x2Fp32, preg);
        Add<float>(dst, x1Fp32, x2Fp32, preg);
    } else {
        LoadInputsToRegBcastWithBiasX1X2First<X1_TYPE, X2_TYPE, BIAS_TYPE>(x1Addr, x2Addr, biasAddr, dst, preg, offset0,
                                                                           offset1, offset2);
    }
}

// Neumaier 补偿累加：把 chunk 和并入 (accHi, accLo)，得到相对误差 ~2^-48 的精确行和。
// 用途见 VFRefineMeanFromAcc：welford/tree 的 mean 只有 ~1ULP，|gamma|≈dtype上限时会放大成单点 1e31。
__simd_callee__ inline void CompensatedAdd(RegTensor<float>& accHi, RegTensor<float>& accLo, RegTensor<float>& chunk,
                                           MaskReg& preg)
{
    RegTensor<float> t;
    RegTensor<float> e;
    RegTensor<float> eBig;
    RegTensor<float> eSmall;
    RegTensor<float> absAcc;
    RegTensor<float> absChunk;
    MaskReg accSmaller;
    Add(t, accHi, chunk, preg);
    // 完整 Neumaier：误差项必须按「较大者减 t 再加较小者」取，否则 FastTwoSum 前提
    // （|acc| ≥ |chunk|）不成立时误差项本身就不准。以行首元素为中心化基准后行和天然接近 0，
    // 该前提会经常失败（实测简化版只把 mare 从 1e31 降到 1.4e2）。
    Abs(absAcc, accHi, preg);
    Abs(absChunk, chunk, preg);
    AscendC::Reg::Compare<float, AscendC::CMPMODE::LT>(accSmaller, absAcc, absChunk, preg);
    Sub(eBig, accHi, t, preg);
    Add(eBig, eBig, chunk, preg); // |acc| ≥ |chunk|
    Sub(eSmall, chunk, t, preg);
    Add(eSmall, eSmall, accHi, preg); // |acc| < |chunk|
    Select(e, eSmall, eBig, accSmaller);
    Add(accLo, accLo, e, preg);
    Select(accHi, t, t, preg);
}

// 3 字补偿累加：在 (accHi, accLo) 之外，再把 accLo 自身的舍入补到 accLo2。
// 动机（实测 L1_normal_distribution_122，单行 2.45e8 元素、Σdev²≈2e13）：
// 2 字 Neumaier 的误差按 ~2u·Σ|x| 增长（u=2^-24），该行实测相对误差 -1.57e-7，
// 使 var 与参考侧 fl32(fp64 精确和/n) 差 2 ULP → rstd 差 1 ULP → y=(dev·rstd)·γ+β
// 在 |y|≈100 处差 1.5e-5，正好压满 small_value_atol（实测 150 个元素判超差，三方腿 0 个）。
// 补上第三字后同数据实测相对误差 3.5e-13，var 逐位一致；纯正数长和（Σdev²）才需要，
// 均值侧（Σxd，正负抵消）2 字已足够（实测 0.02 ULP）。
__simd_callee__ inline void CompensatedAdd3(RegTensor<float>& accHi, RegTensor<float>& accLo, RegTensor<float>& accLo2,
                                            RegTensor<float>& chunk, MaskReg& preg)
{
    RegTensor<float> t;
    RegTensor<float> e;
    RegTensor<float> eBig;
    RegTensor<float> eSmall;
    RegTensor<float> absAcc;
    RegTensor<float> absChunk;
    RegTensor<float> u;
    RegTensor<float> f;
    RegTensor<float> fBig;
    RegTensor<float> fSmall;
    RegTensor<float> absLo;
    RegTensor<float> absE;
    MaskReg accSmaller;
    MaskReg loSmaller;
    Add(t, accHi, chunk, preg);
    Abs(absAcc, accHi, preg);
    Abs(absChunk, chunk, preg);
    AscendC::Reg::Compare<float, AscendC::CMPMODE::LT>(accSmaller, absAcc, absChunk, preg);
    Sub(eBig, accHi, t, preg);
    Add(eBig, eBig, chunk, preg); // |acc| ≥ |chunk|
    Sub(eSmall, chunk, t, preg);
    Add(eSmall, eSmall, accHi, preg); // |acc| < |chunk|
    Select(e, eSmall, eBig, accSmaller);
    Select(accHi, t, t, preg);
    // 第二层：e 并入 (accLo, accLo2)，同样用完整 Neumaier（|accLo| ≥ |e| 不保证）
    Add(u, accLo, e, preg);
    Abs(absLo, accLo, preg);
    Abs(absE, e, preg);
    AscendC::Reg::Compare<float, AscendC::CMPMODE::LT>(loSmaller, absLo, absE, preg);
    Sub(fBig, accLo, u, preg);
    Add(fBig, fBig, e, preg);
    Sub(fSmall, e, u, preg);
    Add(fSmall, fSmall, accLo, preg);
    Select(f, fSmall, fBig, loSmaller);
    Add(accLo2, accLo2, f, preg);
    Select(accLo, u, u, preg);
}

// local copy of AddLayerNorm::VFWelfordParallelUpdateCommon with the x order fixed;
// the register instruction sequence is a verbatim copy of the shared original except
// for the loader call and the address extraction done by the caller-side wrapper.
template <bool INIT, typename X1_TYPE, typename X2_TYPE, typename BIAS_TYPE, int TILING_KEY>
__aicore__ inline void VFWelfordParallelUpdateX1X2First(__ubuf__ X1_TYPE* x1Local, __ubuf__ X2_TYPE* x2Local,
                                                        __ubuf__ BIAS_TYPE* biasLocal, __ubuf__ BIAS_TYPE* xOutLocal,
                                                        uint64_t calLen, uint16_t loopCount,
                                                        __ubuf__ float* meanAccLocal, float colsNum)
{
    __VEC_SCOPE__
    {
        RegTensor<float> x1;

        // 行和的补偿累加（Neumaier）：welford 的 mean 只保证 ~1ULP，而 y = (x-mean)*rstd*gamma
        // 在 |gamma| ≈ dtype 上限时会把 mean 最后一位的舍入差放大成单点 1e31 的相对误差
        // （实测 L0_055：真实偏差 1.8e-8 小于 ULP(x)=4.8e-7 的元素，mean 差 1ULP 就让 y 从 beta 变成 -6.9e31）。
        //
        // ⚠ 必须「逐 lane 累加 + 结束时整体 Reduce 一次」，不能「每个 chunk 先 Reduce 再把 chunk 和累加」：
        // 每做一次 Reduce 都带 ~1ULP(chunk 和) 的舍入，几乎同值同号的数据舍入方向一致（系统性偏置），
        // 上万个 chunk 累起来就是 |mean| 的 2.7e-5 相对误差（实测 L0_057 cols=1.25e8：mean 偏 1.798；
        // 同数据 cols=2e5 只偏 0.0022 —— 误差与 chunk 个数成正比，与每元素除法无关）。
        // 逐 lane 累加时每个 lane 只有一次最终舍入，跨 lane 只再 Reduce 一次，整体 ~1ULP(行和)。
        //
        // x 先减去本行首元素 x0（中心化）：x 的量级远大于行内波动时（x≡-FLT_MAX、x≡-3.39e38），
        // 未中心化会让行和上溢成 inf、让 x-mean 灾难性消去（实测 L0_056/L0_149 y 全成 NaN）。
        // 中心化后与 golden 的 xd = x - x[:, :1] 同域，dev = xd - mean(xd) 两段减法均精确。
        //
        // 本段只负责 Σxd（均值用）。方差已由第二遍 VFAccVarFromX 从 dev=xd-mean 重算，
        // 第一遍原先顺带累加的 Σ(xd-c)² 没有任何消费者（槽位 [2VL,4VL) 无读取方），已删除：
        // 长行（2.45e8 元素）上它每元素约 14 条向量指令，删掉后 3 字 Σxd 的增量被完全抵消。
        //
        // meanAccLocal 布局（float 下标）：
        //   [0,VL) accHi(Σxd)  [VL,2VL) accLo  [6VL+16,7VL+16) accLo2(Σxd 第三字)
        //   [4VL+16,6VL+16) 2^-100 缩放补偿和   4VL 中心化基准 x0
        RegTensor<float> accHi;
        RegTensor<float> accLo;
        RegTensor<float> accLo2;
        RegTensor<float> accScaleHi;
        RegTensor<float> accScaleLo;
        RegTensor<float> scaledChunk;
        RegTensor<float> anchor;
        RegTensor<float> chunkMasked;
        RegTensor<float> zero;
        MaskReg pregAcc = CreateMask<float, MaskPattern::ALL>();
        MaskReg pregOne = CreateMask<float, MaskPattern::VL1>();
        Duplicate(zero, 0.0f, pregAcc);
        if constexpr (INIT) {
            Duplicate(accHi, 0.0f, pregAcc);
            Duplicate(accLo, 0.0f, pregAcc);
            Duplicate(accLo2, 0.0f, pregAcc);
            Duplicate(accScaleHi, 0.0f, pregAcc);
            Duplicate(accScaleLo, 0.0f, pregAcc);
            // 本行首元素（x1+x2+bias 的中心化基准），广播装载，并存回 UB 供后续 chunk 与 y 阶段复用
            LoadInputsToRegBcastX1X2First<X1_TYPE, X2_TYPE, BIAS_TYPE, TILING_KEY>(x1Local, x2Local, biasLocal, anchor,
                                                                                   pregAcc, 0, 0, 0);
            StoreAlign<float, StoreDist::DIST_FIRST_ELEMENT_B32>(meanAccLocal + 4 * VL_FP32, anchor, pregOne);
        } else {
            LoadAlign(accHi, meanAccLocal);
            LoadAlign(accLo, meanAccLocal + VL_FP32);
            LoadAlign(accLo2, meanAccLocal + 6 * VL_FP32 + 16);
            LoadAlign(accScaleHi, meanAccLocal + 4 * VL_FP32 + 16);
            LoadAlign(accScaleLo, meanAccLocal + 5 * VL_FP32 + 16);
            LoadAlign<float, LoadDist::DIST_BRC_B32>(anchor, meanAccLocal + 4 * VL_FP32);
        }
        (void)colsNum;

        MaskReg pregLoop;
        uint32_t sreg0 = calLen;
        for (uint16_t i = 0; i < loopCount; i++) {
            pregLoop = UpdateMask<float>(sreg0);
            LoadInputsToRegX1X2First<X1_TYPE, X2_TYPE, BIAS_TYPE, TILING_KEY>(x1Local, x2Local, biasLocal, x1, pregLoop,
                                                                              i * VL_FP32, i * VL_FP32, i * VL_FP32);

            StoreRegToOutput(xOutLocal, x1, pregLoop, i * VL_FP32); // x 输出口径不变：写原值
            Sub(x1, x1, anchor, pregLoop);                          // xd = x - x0
            // 尾块非活跃 lane 补 0：累加器用全掩码更新，而掩码算术是 ZEROING 归并，
            // 直接带 pregLoop 调用会把 acc 的尾部 lane 清零、丢掉前序 chunk 的累积。
            Select(chunkMasked, x1, zero, pregLoop);
            // Σxd 必须 3 字补偿：长行（实测 cols=2.45e8）2 字相对误差 ~1.6e-10，
            // 使 mean 偶尔差 1 ULP；而 y=(dev·rstd)·γ+β 在 |γ|≈65504、rstd≈3.5e-3 时
            // dY/dmean ≈ 229，mean 差 1 ULP 就让零穿越点附近的 y 差 1.4e-2（L1_209 类满量程）。
            CompensatedAdd3(accHi, accLo, accLo2, chunkMasked, pregAcc);
            // 2^-100 缩放的补偿和：精确和上溢（±inf/NaN）时用它算 mean（见 SUM_SCALE_IN 注释）
            // 兜底和也走 Neumaier：它决定「mean 有限 / 上溢 ±inf」的判定，普通求和 ~n·eps
            // 的相对误差（cols=35100 时可达 2e-3）会把贴边行判反。
            // fp16 输入的行和不可能上溢 fp32：|x|≤65504 ⇒ |xd|≤1.31e5，Σxd 需 n>2.6e26 才溢出，
            // 永不可达；含 ±inf/NaN 时主和与缩放和同值。编译期跳过 2^-100 缩放和；bf16/fp32 保留。
            if constexpr (!IsSameType<X1_TYPE, half>::value) {
                Muls(scaledChunk, chunkMasked, SUM_SCALE_IN, pregAcc);
                CompensatedAdd(accScaleHi, accScaleLo, scaledChunk, pregAcc);
            }
        }
        StoreAlign(meanAccLocal, accHi, pregAcc);
        StoreAlign(meanAccLocal + VL_FP32, accLo, pregAcc);
        StoreAlign(meanAccLocal + 6 * VL_FP32 + 16, accLo2, pregAcc);
        StoreAlign(meanAccLocal + 4 * VL_FP32 + 16, accScaleHi, pregAcc);
        StoreAlign(meanAccLocal + 5 * VL_FP32 + 16, accScaleLo, pregAcc);
    }
}

} // namespace AddLayerNormQuantRegbase

#endif // ADD_LAYER_NORM_QUANT_V2_REGBASE_RESIDUAL_H
