/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
/*!
 * \file conv3d_dx_v2_vec_impl_tap.h
 * \brief Conv3DBackpropInput vector 兜底 kernel 的 tap 搬运与累加实现。
 *        由 conv3d_dx_v2_vec_impl.h 在类定义末尾 include。
 */
#ifndef CONV3D_DX_V2_VEC_IMPL_TAP_H
#define CONV3D_DX_V2_VEC_IMPL_TAP_H

template <typename T>
__aicore__ inline void KernelConv3dBackpropInputVecImpl<T>::AccumulateBf16Tap(uint64_t goRowBase, uint32_t dw, float wv,
                                                                              LocalTensor<float>& rowAcc,
                                                                              LocalTensor<float>& prod,
                                                                              LocalTensor<T>& gradRow)
{
    const int32_t delta = static_cast<int32_t>(dw) - padLDx;
    const int32_t first = delta < 0 ? -delta : 0;
    const int64_t endExclusive64 = static_cast<int64_t>(gradOutW) - delta;
    if (endExclusive64 <= first) {
        return;
    }
    uint32_t endExclusive = static_cast<uint32_t>(endExclusive64);
    if (endExclusive > gradInW) {
        endExclusive = gradInW;
    }
    const uint32_t leftPad = static_cast<uint32_t>(first);
    if (leftPad >= endExclusive) {
        return;
    }
    const uint32_t validLen = endExclusive - leftPad;
    if (validLen == 0) {
        return;
    }
    const uint32_t rightPad = gradInW - endExclusive;
    const uint32_t srcStart = delta > 0 ? static_cast<uint32_t>(delta) : 0;
    if (srcStart >= gradOutW) {
        return;
    }

    LoadTapGradRow(goRowBase, srcStart, validLen, leftPad, rightPad, gradRow);
    AccumulateTapProd(wv, rowAcc, prod, gradRow);
}

// 单个 tap 的 GM->UB 搬运：按左右 pad 把 gradOutput 一行搬入 gradRow（V/MTE2 双向同步）
template <typename T>
__aicore__ inline void KernelConv3dBackpropInputVecImpl<T>::LoadTapGradRow(uint64_t goRowBase, uint32_t srcStart,
                                                                           uint32_t validLen, uint32_t leftPad,
                                                                           uint32_t rightPad, LocalTensor<T>& gradRow)
{
    Duplicate(gradRow, static_cast<T>(0), alignedWi);
    SetFlag<HardEvent::V_MTE2>(evtVToMte2_);
    WaitFlag<HardEvent::V_MTE2>(evtVToMte2_);
    DataCopyExtParams tapParams(1, validLen * sizeof(T), 0, 0, 0);
    DataCopyPadExtParams<T> tapPad(true, static_cast<uint8_t>(leftPad), static_cast<uint8_t>(rightPad),
                                   static_cast<T>(0));
    DataCopyPad<T>(gradRow, gradOutputGm[goRowBase + srcStart], tapParams, tapPad);
    SetFlag<HardEvent::MTE2_V>(evtMte2ToV_);
    WaitFlag<HardEvent::MTE2_V>(evtMte2ToV_);
}

// 单个 tap 的乘加：gradRow 转 fp32 后按权重 wv 缩放，累加进 rowAcc（含 FP32 Kahan 补偿）
template <typename T>
__aicore__ inline void KernelConv3dBackpropInputVecImpl<T>::AccumulateTapProd(float wv, LocalTensor<float>& rowAcc,
                                                                              LocalTensor<float>& prod,
                                                                              LocalTensor<T>& gradRow)
{
    if constexpr (std::is_same<T, float>::value) {
        // 同型 Cast 不被 AscendC 支持，fp32 用 Adds+0 等价拷贝
        Adds(prod, gradRow, 0.0f, alignedWi);
    } else {
        Cast(prod, gradRow, RoundMode::CAST_NONE, alignedWi);
    }
    SetFlag<HardEvent::V_S>(evtVToS_); // V->S 屏障：Cast 完成后 Muls 才能读 prod
    WaitFlag<HardEvent::V_S>(evtVToS_);
    Muls(prod, prod, wv, alignedWi);
    SetFlag<HardEvent::V_S>(evtVToS_); // V->S 屏障：Muls 完成后 Add 才能读 prod
    WaitFlag<HardEvent::V_S>(evtVToS_);
    if constexpr (std::is_same<T, float>::value) {
        // FP32 用 Kahan 补偿累加，抑制长链舍入漂移
        LocalTensor<float> tmpT = gradRow;
        LocalTensor<float> tmpE = tmpBufOutH.Get<float>();
        LocalTensor<float> comp = tmpBufRowComp.Get<float>();
        Add(tmpT, rowAcc, prod, alignedWi);
        Sub(tmpE, rowAcc, tmpT, alignedWi);
        Add(tmpE, tmpE, prod, alignedWi);
        Add(comp, comp, tmpE, alignedWi);
        Adds(rowAcc, tmpT, 0.0f, alignedWi);
    } else if constexpr (std::is_same<T, half>::value || std::is_same<T, bfloat16_t>::value) {
        LocalTensor<float> tmpT = tmpBufRowTmp.Get<float>(), tmpE = tmpBufRowTmp2.Get<float>();
        LocalTensor<float> comp = tmpBufRowComp.Get<float>();
        Add(tmpT, rowAcc, prod, alignedWi);
        Sub(tmpE, rowAcc, tmpT, alignedWi);
        Add(tmpE, tmpE, prod, alignedWi);
        Add(comp, comp, tmpE, alignedWi);
        Adds(rowAcc, tmpT, 0.0f, alignedWi);
    } else {
        Add(rowAcc, rowAcc, prod, alignedWi);
    }
}

template <typename T>
__aicore__ inline void KernelConv3dBackpropInputVecImpl<T>::CastAndWriteRow(uint64_t rowBase,
                                                                            const LocalTensor<float>& acc,
                                                                            const LocalTensor<T>& outH)
{
    if constexpr (std::is_same<T, float>::value) {
        Adds(outH, acc, 0.0f, alignedWi);
    } else {
        Cast(outH, acc, RoundMode::CAST_RINT, alignedWi);
    }
    SetFlag<HardEvent::V_MTE3>(evtVToMte3_);
    WaitFlag<HardEvent::V_MTE3>(evtVToMte3_);
    DataCopyExtParams outParams(1, static_cast<uint32_t>(gradInW) * sizeof(T), 0, 0, 0);
    DataCopyPad<T>(gradInputGm[rowBase], outH, outParams);
    SetFlag<HardEvent::MTE3_V>(evtMte3ToV_);
    WaitFlag<HardEvent::MTE3_V>(evtMte3ToV_);
}

template <typename T>
__aicore__ inline void KernelConv3dBackpropInputVecImpl<T>::AccumulateBf16TapBlocked(uint64_t goRowBase, uint32_t dw,
                                                                                     float wv,
                                                                                     LocalTensor<float>& rowAcc,
                                                                                     LocalTensor<float>& prod,
                                                                                     LocalTensor<T>& gradRow)
{
    const int32_t delta = static_cast<int32_t>(dw) - padLDx;
    const uint32_t pFirst = delta < 0 ? static_cast<uint32_t>(-delta) : 0U;
    const uint32_t m0 = delta > 0 ? static_cast<uint32_t>(delta) : 0U;
    if (m0 >= gradOutW || pFirst >= gradInW) {
        return;
    }
    const uint32_t availOut = static_cast<uint32_t>(gradOutW) - m0;
    const uint32_t availIn = static_cast<uint32_t>(gradInW) - pFirst;
    const uint32_t validLen = (availOut < availIn) ? availOut : availIn;
    if (validLen == 0) {
        return;
    }
    const uint32_t dstOffset = (pFirst / dataPerBlock) * dataPerBlock;
    const uint32_t leftPad = pFirst - dstOffset;
    const uint32_t written = pFirst + validLen;
    const uint32_t writtenAligned = ((written + dataPerBlock - 1) / dataPerBlock) * dataPerBlock;
    uint32_t rightPad = writtenAligned - written;
    if (rightPad > dataPerBlock) {
        rightPad = dataPerBlock;
    }

    Duplicate(gradRow, static_cast<T>(0), alignedWi);
    SetFlag<HardEvent::V_MTE2>(evtVToMte2_);
    WaitFlag<HardEvent::V_MTE2>(evtVToMte2_);
    DataCopyExtParams tapParams(1, validLen * sizeof(T), 0, 0, 0);
    DataCopyPadExtParams<T> tapPad(true, static_cast<uint8_t>(leftPad), static_cast<uint8_t>(rightPad),
                                   static_cast<T>(0));
    DataCopyPad<T>(gradRow[dstOffset], gradOutputGm[goRowBase + m0], tapParams, tapPad);
    SetFlag<HardEvent::MTE2_V>(evtMte2ToV_);
    WaitFlag<HardEvent::MTE2_V>(evtMte2ToV_);

    if constexpr (std::is_same<T, float>::value) {
        Adds(prod, gradRow, 0.0f, alignedWi);
    } else {
        Cast(prod, gradRow, RoundMode::CAST_NONE, alignedWi);
    }
    SetFlag<HardEvent::V_S>(evtVToS_);
    WaitFlag<HardEvent::V_S>(evtVToS_);
    Muls(prod, prod, wv, alignedWi);
    SetFlag<HardEvent::V_S>(evtVToS_);
    WaitFlag<HardEvent::V_S>(evtVToS_);
    Add(rowAcc, rowAcc, prod, alignedWi);
}

// 相位分解 tap 累加：与 AccumulateBf16Tap 同构，作用于紧凑类缓冲
template <typename T>
__aicore__ inline void KernelConv3dBackpropInputVecImpl<T>::AccumulateBf16TapClass(uint64_t goRowBase, int32_t delta,
                                                                                   float wv, LocalTensor<float>& rowAcc,
                                                                                   LocalTensor<float>& prod,
                                                                                   LocalTensor<T>& gradRow,
                                                                                   uint32_t outLen, uint32_t alignedLen)
{
    const int32_t first = delta < 0 ? -delta : 0;
    const int64_t endExclusive64 = static_cast<int64_t>(gradOutW) - delta;
    if (endExclusive64 <= first) {
        return;
    }
    uint32_t endExclusive = static_cast<uint32_t>(endExclusive64);
    if (endExclusive > outLen) {
        endExclusive = outLen;
    }
    const uint32_t leftPad = static_cast<uint32_t>(first);
    if (leftPad >= endExclusive) {
        return;
    }
    const uint32_t validLen = endExclusive - leftPad;
    if (validLen == 0) {
        return;
    }
    const uint32_t rightPad = alignedLen - endExclusive;
    // DataCopyPad 每侧填充按字节计不能超 32B：超限 clamp 到 32B（置 0 会污染有效位置）
    const uint32_t maxPad = 32U / static_cast<uint32_t>(sizeof(T));
    const uint32_t copyRightPad = (rightPad > maxPad) ? maxPad : rightPad;
    const uint32_t srcStart = delta > 0 ? static_cast<uint32_t>(delta) : 0;
    if (srcStart >= gradOutW) {
        return;
    }

    Duplicate(gradRow, static_cast<T>(0), alignedLen);
    SetFlag<HardEvent::V_MTE2>(evtVToMte2_);
    WaitFlag<HardEvent::V_MTE2>(evtVToMte2_);
    DataCopyExtParams tapParams(1, validLen * sizeof(T), 0, 0, 0);
    DataCopyPadExtParams<T> tapPad(true, static_cast<uint8_t>(leftPad), static_cast<uint8_t>(copyRightPad),
                                   static_cast<T>(0));
    DataCopyPad<T>(gradRow, gradOutputGm[goRowBase + srcStart], tapParams, tapPad);
    SetFlag<HardEvent::MTE2_V>(evtMte2ToV_);
    WaitFlag<HardEvent::MTE2_V>(evtMte2ToV_);

    Cast(prod, gradRow, RoundMode::CAST_NONE, alignedLen);
    SetFlag<HardEvent::V_S>(evtVToS_);
    WaitFlag<HardEvent::V_S>(evtVToS_);
    Muls(prod, prod, wv, alignedLen);
    SetFlag<HardEvent::V_S>(evtVToS_);
    WaitFlag<HardEvent::V_S>(evtVToS_);
    LocalTensor<float> alt = tmpBufRowComp.Get<float>();
    if ((scalarTapParity ^= 1U) == 0U) {
        Add(alt, alt, prod, alignedLen);
    } else {
        Add(rowAcc, rowAcc, prod, alignedLen);
    }
}

#endif // CONV3D_DX_V2_VEC_IMPL_TAP_H
