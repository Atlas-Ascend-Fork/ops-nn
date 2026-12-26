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
 * \file fake_quant_affine_cachemask_common.h
 * \brief 共用常量、Cast trait 引用、VL 常量、mode 枚举
 *
 * 三种 mode 实现拆分到独立头：
 *   - fake_quant_affine_cachemask_pt.h
 *   - fake_quant_affine_cachemask_pc.h
 *   - fake_quant_affine_cachemask_ph.h
 *
 * 主头 fake_quant_affine_cachemask.h 串联以上三份并提供顶层
 * `FakeQuantAffineCachemaskOp<T, MODE, HAS_ZP>::Run(...)` 入口。
 */
#ifndef FAKE_QUANT_AFFINE_CACHEMASK_COMMON_H
#define FAKE_QUANT_AFFINE_CACHEMASK_COMMON_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "fake_quant_affine_cachemask_tiling_data.h"
#include "fake_quant_affine_cachemask_tiling_key.h"

namespace NsFakeQuantAffineCachemask {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

constexpr int64_t MODE_PT = 0;
constexpr int64_t MODE_PC = 1;
constexpr int64_t MODE_PC_NDDMA = 2;
constexpr int64_t MODE_PH = 3;

// 量化除法使用 0-ULP 精度（IEEE 754 correctly rounded，含 subnormal）：默认 INTRINSIC
// 直通除法在半整数 tie 处有 1-ULP 误差，经 CAST_RINT 放大为 1 个量化级翻转。
constexpr Reg::DivSpecificMode DIV_0ULP_MODE = {Reg::MaskMergeMode::ZEROING, false,
                                                AscendC::DivAlgo::PRECISION_0ULP_FTZ_FALSE};

// FP32 Reg::Div 对 subnormal 操作数做 FTZ（除法器把 subnormal 输入当 0）：
// scale 或 x 为 subnormal 时双边乘 2^23 归一化（子正规域仅跨 23 个 bit 阶），
// 反量化仍用原始 scale。subnormal scale 处真实商远超量化域，x 放大溢出到 inf
// 经哨兵/饱和后与真值 clamp 结论一致。
constexpr float FP32_MIN_NORMAL_F = 1.1754943508222875e-38f; // 2^-126
constexpr float SUBNORMAL_UP_SCALE_F = 8388608.0f;           // 2^23
// |scale| < 2*FLT_MIN 时 subnormal x 的商可能 >= 0.5（影响两步式取整）；
// scale >= 2*FLT_MIN 时 subnormal x 被 flush 成 0 与真值 rint 0 等价
constexpr float DIV_SCALE_NORMALIZE_LIMIT_F = 2.350988701644575e-38f;

// VL（一次 VF 处理的 fp32 数量）= VECTOR_REG_WIDTH / sizeof(fp32) = 256/4 = 64
constexpr int32_t VL_FP32 = 256 / sizeof(float);
// VF 整寄存器访问粒度（字节）：16 位 dtype 整寄存器 unpack 同样按 256B 粒度读
constexpr int64_t VL_BYTES_K = 256;

// 将字节长度向上对齐到 VF 整寄存器粒度，保证 Buffer 容得下末次整寄存器加载
static __aicore__ inline int64_t AlignBytesToVL(int64_t bytes)
{
    return ((bytes + VL_BYTES_K - 1) / VL_BYTES_K) * VL_BYTES_K;
}

// 2D DataCopyPad（Normal 模式）在 UB 侧按 32B 对齐行距落位：返回行距元素数
template <typename ElemT>
static __aicore__ inline int64_t UbRowStrideElems(int64_t segLen)
{
    int64_t bytes = segLen * static_cast<int64_t>(sizeof(ElemT));
    return ((bytes + 31) / 32 * 32) / static_cast<int64_t>(sizeof(ElemT));
}

// AscendC 提供的 CastTrait 常量（在 AscendC::namespace，定义于 dav_c310 vconv impl）
//   layoutZSatSMrgZRndR : fp32 → int32 / fp32 → fp16 / fp32 → bf16（带 Sat + RINT）
//   layoutZMrgZRndR     : int32 → fp32（指定 RoundMode::R，不允许 UNKNOWN）
//   layoutZMrgZ         : 同位宽 / fp16<->fp32 等无 round 的变换

template <typename T, typename ZpT>
struct CommonBuffers {
    TBuf<TPosition::VECCALC> tmpFp32Buf_;
    TBuf<TPosition::VECCALC> qFp32Buf_;
    TBuf<TPosition::VECCALC> m1Fp32Buf_;
    TBuf<TPosition::VECCALC> m2Fp32Buf_;
    TBuf<TPosition::VECCALC> halfMaskBuf_;

    GlobalTensor<T> inputGMX_;
    GlobalTensor<T> inputGMScale_;
    GlobalTensor<ZpT> inputGMZp_;
    GlobalTensor<T> outputGMY_;
    GlobalTensor<uint8_t> outputGMMask_;
};

// 特殊值契约（docs「特殊值语义」与 PyTorch 对齐，issue #7537）：NaN/±Inf → mask=False，
// out=(边界−zero_point)·scale：NaN/−Inf 钳到 quant_min、+Inf 钳到 quant_max。
// VF 的 Cast+RINT+Sat 对 NaN 不产生 INT32_MIN（实测为 0），故在 Cast 前显式替换：
//   第一步 (v > -FLT_MAX) 为假的元素（NaN、-Inf）替换为 -FLT_MAX（NaN 与任何比较均为假）；
//   第二步 (v < +FLT_MAX) 为假的元素（+Inf）替换为 +FLT_MAX。
// 经 RINT+Sat 后分别落入 INT32_MIN/INT32_MAX，必然越出 [quant_min, quant_max] 使
// mask=False，并被边界 min/max 钳位。±FLT_MAX 精确有限值替换后值不变，行为一致。
__aicore__ inline void ForceNonFiniteToSentinel(Reg::RegTensor<float>& vreg, Reg::MaskReg mask)
{
    constexpr float FLT_MAX_F = 3.4028234663852886e+38F;
    Reg::MaskReg mFinite;
    Reg::RegTensor<float> vregSentinel;
    Reg::Compares<float, CMPMODE::GT>(mFinite, vreg, -FLT_MAX_F, mask);
    Reg::Duplicate<float>(vregSentinel, -FLT_MAX_F);
    Reg::Select(vreg, vreg, vregSentinel, mFinite); // mFinite 位为 1 取原值，否则取哨兵
    Reg::Compares<float, CMPMODE::LT>(mFinite, vreg, FLT_MAX_F, mask);
    Reg::Duplicate<float>(vregSentinel, FLT_MAX_F);
    Reg::Select(vreg, vreg, vregSentinel, mFinite);
}

// 按 scale 生成除法除数与分子放大因子（int32 zp / 无 zp 用）：|scale| < 2*FLT_MIN
// 时双边乘 2^23（2^23 把 subnormal 域整体抬入 normal 域且商值数学等价），其余因子为 1。
// scale 原始值保留在 vregSc 供反量化，除法用 vregScDiv。
__aicore__ inline void PrepareDivScale(Reg::RegTensor<float>& vregScDiv, Reg::RegTensor<float>& vregBoost,
                                       Reg::RegTensor<float>& vregSc, Reg::MaskReg mask)
{
    Reg::MaskReg mSub;
    Reg::RegTensor<float> vregOne;
    Reg::RegTensor<float> vregUp;
    Reg::Compares<float, CMPMODE::GT>(mSub, vregSc, -DIV_SCALE_NORMALIZE_LIMIT_F, mask);
    Reg::Compares<float, CMPMODE::LT>(mSub, vregSc, DIV_SCALE_NORMALIZE_LIMIT_F, mSub);
    Reg::Duplicate<float>(vregOne, 1.0f);
    Reg::Duplicate<float>(vregUp, SUBNORMAL_UP_SCALE_F);
    Reg::Select(vregBoost, vregUp, vregOne, mSub);
    Reg::Mul<float>(vregScDiv, vregSc, vregBoost, mask);
}

// 一步式浮点 zp（rint(x/scale + zp)）时 x/scale 小于 0.5 也可能改变舍入，
// 故按 x 逐 lane 判定：|x| 或 |scale| < FLT_MIN 时双边同乘 2^23 归一化。
__aicore__ inline void PrepareDivOperands(Reg::RegTensor<float>& vregX, Reg::RegTensor<float>& vregScDiv,
                                          Reg::RegTensor<float>& vregSc, Reg::MaskReg mask)
{
    Reg::MaskReg mSubX;
    Reg::MaskReg mSubSc;
    Reg::MaskReg mNeed;
    Reg::RegTensor<float> vregOne;
    Reg::RegTensor<float> vregUp;
    Reg::RegTensor<float> vregBoost;
    Reg::Compares<float, CMPMODE::GT>(mSubSc, vregSc, -FP32_MIN_NORMAL_F, mask);
    Reg::Compares<float, CMPMODE::LT>(mSubSc, vregSc, FP32_MIN_NORMAL_F, mSubSc);
    Reg::Compares<float, CMPMODE::GT>(mSubX, vregX, -FP32_MIN_NORMAL_F, mask);
    Reg::Compares<float, CMPMODE::LT>(mSubX, vregX, FP32_MIN_NORMAL_F, mSubX);
    Reg::Or(mNeed, mSubSc, mSubX, mask);
    Reg::Duplicate<float>(vregOne, 1.0f);
    Reg::Duplicate<float>(vregUp, SUBNORMAL_UP_SCALE_F);
    Reg::Select(vregBoost, vregUp, vregOne, mNeed);
    Reg::Mul<float>(vregX, vregX, vregBoost, mask);
    Reg::Mul<float>(vregScDiv, vregSc, vregBoost, mask);
}

template <typename T, typename ZpT, int HAS_ZP>
__aicore__ inline void ComputeQuantMaskBody(Reg::RegTensor<float>& vregTmp, Reg::RegTensor<float>& vregSc,
                                            Reg::RegTensor<float>& vregZp, Reg::RegTensor<float>& vregQ,
                                            Reg::RegTensor<float>& vregM1, Reg::RegTensor<float>& vregM2,
                                            Reg::RegTensor<int32_t>& vregInt32, Reg::MaskReg mask, uint16_t i,
                                            __ubuf__ float* m1Ptr, __ubuf__ T* yPtr, float qMinF, float qMaxF,
                                            float qMinMinus1F, float qMaxPlus1F)
{
    // 取整次序按 zero_point dtype 分支（对齐 ATen 实测语义与 aclnn 文档公式）：
    //   int32 zp：两步式 q = rint(x/scale) + zp（vregTmp 此处为 x/scale，不含 zp）
    //   浮点 zp：一步式 q = rint(x/scale + zp)（调用方已把 zp 加进 vregTmp）
    // 半整数商配奇数 zp 时两种次序相差一个量化级（x/s=2.5, zp=3：两步=2+3=5，一步=rint(5.5)=6）
    ForceNonFiniteToSentinel(vregTmp, mask);
    Reg::Cast<int32_t, float, layoutZSatSMrgZRndR>(vregInt32, vregTmp, mask);
    Reg::Cast<float, int32_t, layoutZMrgZRndR>(vregQ, vregInt32, mask);
    if constexpr (HAS_ZP == 1 && std::is_same<ZpT, int32_t>::value) {
        Reg::Add<float>(vregQ, vregQ, vregZp, mask);
    }
    Reg::Adds<float, float>(vregM1, vregQ, -qMinMinus1F, mask);
    Reg::Mins<float, float>(vregM1, vregM1, 1.0f, mask);
    Reg::Maxs<float, float>(vregM1, vregM1, 0.0f, mask);
    Reg::Muls<float, float>(vregM2, vregQ, -1.0f, mask);
    Reg::Adds<float, float>(vregM2, vregM2, qMaxPlus1F, mask);
    Reg::Mins<float, float>(vregM2, vregM2, 1.0f, mask);
    Reg::Maxs<float, float>(vregM2, vregM2, 0.0f, mask);
    Reg::Mul<float>(vregM1, vregM1, vregM2, mask);
    Reg::DataCopy<float, Reg::StoreDist::DIST_NORM_B32>(m1Ptr + i * VL_FP32, vregM1, mask);
    Reg::Maxs<float, float>(vregTmp, vregQ, qMinF, mask);
    Reg::Mins<float, float>(vregTmp, vregTmp, qMaxF, mask);
    if constexpr (HAS_ZP == 1) {
        Reg::Sub<float>(vregTmp, vregTmp, vregZp, mask);
    }
    Reg::Mul<float>(vregTmp, vregTmp, vregSc, mask);
    if constexpr (std::is_same<T, float>::value) {
        Reg::DataCopy<float, Reg::StoreDist::DIST_NORM_B32>(yPtr + i * VL_FP32, vregTmp, mask);
    } else {
        Reg::RegTensor<T> vregY;
        Reg::Cast<T, float, layoutZSatSMrgZRndR>(vregY, vregTmp, mask);
        Reg::DataCopy<T, Reg::StoreDist::DIST_PACK_B32>(yPtr + i * VL_FP32, vregY, mask);
    }
}

template <typename T>
__aicore__ inline void FinalizeCompute(AscendC::LocalTensor<float>& m1Buf, AscendC::LocalTensor<half>& hBuf,
                                       AscendC::LocalTensor<uint8_t>& mLocal, AscendC::LocalTensor<T>& yLocal,
                                       AscendC::LocalTensor<T>& xLocal,
                                       TQue<QuePosition::VECOUT, BUFFER_NUM>& outQueueMask,
                                       TQue<QuePosition::VECOUT, BUFFER_NUM>& outQueueY,
                                       TQue<QuePosition::VECIN, BUFFER_NUM>& inQueueX, int64_t dataCount)
{
    AscendC::Cast<half, float>(hBuf, m1Buf, AscendC::RoundMode::CAST_NONE, static_cast<int32_t>(dataCount));
    AscendC::Cast<uint8_t, half>(mLocal, hBuf, AscendC::RoundMode::CAST_NONE, static_cast<int32_t>(dataCount));
    outQueueMask.template EnQue<uint8_t>(mLocal);
    outQueueY.template EnQue<T>(yLocal);
    inQueueX.FreeTensor(xLocal);
}

} // namespace NsFakeQuantAffineCachemask

#endif // FAKE_QUANT_AFFINE_CACHEMASK_COMMON_H
