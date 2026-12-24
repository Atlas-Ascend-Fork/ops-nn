/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef MAX_POOL_V3_SMALL_KERNEL_S1_ARCH51_H_
#define MAX_POOL_V3_SMALL_KERNEL_S1_ARCH51_H_

#include "kernel_operator.h"
#include "../arch35/max_pool_v3_common.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 5162)

namespace MaxPoolV3 {
using namespace AscendC;

template <typename T>
__aicore__ inline int64_t S1HmaxElements(const MaxPoolV3SmallKernelTilingData* tilingData)
{
    constexpr uint32_t vlElm = Ops::Base::GetVRegSize() / sizeof(T);
    int64_t rowsUpper = tilingData->splitMode == SPLIT_BATCHS ?
                            tilingData->hInDim :
                            (tilingData->outUbFactorH - 1) * tilingData->sH + tilingData->kH;
    return rowsUpper * static_cast<int64_t>(vlElm);
}

constexpr int64_t S1_MIN_W_IN = 3;

template <typename T>
__aicore__ inline uint32_t S1DirectRowAlign(int64_t cols, int64_t outCols, int64_t colStart, uint16_t kW)
{
    constexpr uint32_t vlElm = Ops::Base::GetVRegSize() / sizeof(T);
    int64_t rightSpan = outCols + static_cast<int64_t>(kW) - 1 - colStart; // 末列末 tap 行内位置+1
    int64_t span = cols + colStart;                                        // 左侧下溢借上一行 gap 所需行宽
    if (rightSpan > span) {
        span = rightSpan;
    }
    return Ops::Base::CeilAlign(static_cast<uint32_t>(span), vlElm);
}

template <typename M>
__aicore__ inline void DuplicateNegInfPlain(__ubuf__ M* dstAddr, uint32_t totalElm, M negInf)
{
    constexpr uint32_t vlElm = Ops::Base::GetVRegSize() / sizeof(M);
    uint16_t loop = static_cast<uint16_t>(totalElm / vlElm);
    __VEC_SCOPE__
    {
        Reg::RegTensor<M> v0;
        Reg::Duplicate(v0, negInf);
        Reg::MaskReg maskAll = Reg::CreateMask<M, Reg::MaskPattern::ALL>();
        __ubuf__ M* dst = dstAddr;
        for (uint16_t i = 0; i < loop; i++) {
            Reg::StoreAlign(dst, v0, maskAll);
            dst += vlElm;
        }
    }
}

template <typename M, typename U, bool IS_PAD>
__aicore__ inline void DirectMaxTwoPhase(__ubuf__ M* dstLocalAddr, __ubuf__ M* inLocalAddr, __ubuf__ M* hBase,
                                         uint16_t loopN, uint16_t loopH, uint32_t outCols, uint16_t rowStart,
                                         uint32_t colStart, uint16_t realRows, uint16_t kH, uint16_t kW, uint16_t sH,
                                         uint32_t rowAlign, uint16_t row0Stores, U oneChannelInElements,
                                         U oneChannelOutElements, M negInf)
{
    constexpr uint32_t vlElm = Ops::Base::GetVRegSize() / sizeof(M);
    uint16_t groups = static_cast<uint16_t>((outCols + vlElm - 1) / vlElm);
    int64_t hStride = static_cast<int64_t>(vlElm); // hmax 行距（元素）

    for (uint16_t g = 0; g < groups; g++) {
        uint32_t colBase = static_cast<uint32_t>(g) * vlElm;
        uint32_t cnt = outCols - colBase;
        if (cnt > vlElm) {
            cnt = vlElm;
        }
        uint32_t rowStride = outCols - cnt; // 纵向 store 行间补进（单组时为 0）
        __VEC_SCOPE__
        {
            Reg::RegTensor<M> res;
            Reg::RegTensor<M> vd;
            Reg::RegTensor<M> vNeg;
            Reg::UnalignRegForLoad uLoad;
            Reg::UnalignRegForStore u0;
            Reg::MaskReg maskAll = Reg::CreateMask<M, Reg::MaskPattern::ALL>();
            Reg::Duplicate(vNeg, negInf);                 // 行 0 区填充值（编译器提升为寄存器传播）
            constexpr uint32_t srcOff = IS_PAD ? 1U : 0U; // pad：行 0 区（按行宽比例，下方乘 rowAlign）
            __ubuf__ M* srcBase = inLocalAddr + srcOff * rowAlign - static_cast<int64_t>(colStart); // 批 0 行 0 起点
            __ubuf__ M* dstOut = dstLocalAddr + colBase; // 批 0 输出行 0 起点
            __ubuf__ M* hPad = inLocalAddr; // pad 行 0 区游标（nopad TU 编译期剪枝，无引用）
            for (uint16_t i = 0; i < loopN; i++) {
                if constexpr (IS_PAD) {
                    __ubuf__ M* hPadRow = hPad;
                    for (uint16_t hh = 0; hh < row0Stores; hh++) {
                        Reg::StoreAlign(hPadRow, vNeg, maskAll);
                        hPadRow += vlElm;
                    }
                    hPad += oneChannelInElements;
                }
                // 横向 phase
                __ubuf__ M* xRow = srcBase + colBase;
                __ubuf__ M* hRow = hBase + rowStart * hStride;
                for (uint16_t r = 0; r < realRows; r++) {
                    Reg::Duplicate(res, negInf);
                    __ubuf__ M* tapAddr = xRow;
                    for (uint16_t c = 0; c < kW; c++) {
                        Reg::LoadUnAlignPre(uLoad, tapAddr);
                        Reg::LoadUnAlign(vd, uLoad, tapAddr, 0);
                        Reg::Max(res, vd, res, maskAll);
                        tapAddr += 1;
                    }
                    Reg::StoreAlign(hRow, res, maskAll);
                    xRow += rowAlign;
                    hRow += hStride;
                }
                Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
                // 纵向 phase
                __ubuf__ M* dstAddr = dstOut;
                for (uint16_t j = 0; j < loopH; j++) {
                    Reg::Duplicate(res, negInf);
                    __ubuf__ M* hAddr = hBase + static_cast<int64_t>(j) * sH * hStride;
                    for (uint16_t t = 0; t < kH; t++) {
                        Reg::LoadAlign(vd, hAddr);
                        Reg::Max(res, vd, res, maskAll);
                        hAddr += hStride;
                    }
                    Reg::StoreUnAlign(dstAddr, res, u0, cnt);
                    Reg::StoreUnAlignPost(dstAddr, u0, 0);
                    dstAddr += rowStride;
                }
                srcBase += oneChannelInElements;
                dstOut += oneChannelOutElements;
            }
        }
    }
}

template <typename T, bool IS_PAD>
__aicore__ inline bool IsDirectMaxEligible(const MaxPoolV3SmallKernelTilingData* tilingData, bool compact, int64_t n,
                                           int64_t rows, int64_t cols, int64_t outRows, int64_t outCols,
                                           int64_t colStart, uint32_t& rowAlign)
{
    if constexpr (!IsSame<T, int8_t>::value && !IsSame<T, half>::value && !IsSame<T, bfloat16_t>::value) {
        rowAlign = 0;
        return false; // dtype：仅 b8/b16（单 VL 行宽可行域）
    } else {
        if (tilingData->sW != 1 || compact || tilingData->wInDim < S1_MIN_W_IN) {
            rowAlign = 0;
            return false; // 形态：sW==1 直通 / compact 走整块搬运 / W≤2 窄行回落
        }
        constexpr uint32_t vlElm = Ops::Base::GetVRegSize() / sizeof(T);
        if constexpr (IS_PAD) {
            rowAlign = S1DirectRowAlign<T>(cols, outCols, colStart, static_cast<uint16_t>(tilingData->kW));
        } else {
            rowAlign = Ops::Base::CeilAlign(static_cast<uint32_t>(cols), vlElm); // nopad：窗口恒在行内，自然对齐即终值
        }
        bool inCapable;
        if constexpr (IS_PAD) {
            inCapable = static_cast<uint32_t>(colStart) <= vlElm &&
                        static_cast<uint32_t>(n) * (static_cast<uint32_t>(rows) + 1) * rowAlign <=
                            static_cast<uint32_t>(tilingData->inUbSize);
        } else {
            inCapable = static_cast<uint32_t>(n) * static_cast<uint32_t>(rows) * rowAlign <=
                        static_cast<uint32_t>(tilingData->inUbSize);
        }
        if (!inCapable) {
            return false; // 资源·输入容量：tile 输入 ≤ inUbSize（pad 含行 0 区）
        }
        if constexpr (!IS_PAD) {
            if (S1HmaxElements<T>(tilingData) > tilingData->hmaxUbAvail) {
                return false;
            }
        }
        int64_t outSpill = (outCols + vlElm - 1) / vlElm * vlElm - outCols; // 资源·输出越量：vstus 整 VL 写
        return n * outRows * outCols + outSpill <= tilingData->outUbSize;
    }
}

template <typename T, bool IS_PAD>
__aicore__ inline bool AllTilesDirectMax(const MaxPoolV3SmallKernelTilingData* tilingData, bool compact)
{
    int64_t maxN = tilingData->ubFactorN;
    int64_t maxRows;
    if constexpr (IS_PAD) {
        maxRows = (tilingData->outUbFactorH - 1) * tilingData->sH + tilingData->kH;
        if (maxRows > tilingData->hInDim) {
            maxRows = tilingData->hInDim; // realRows 双钳上界
        }
    } else {
        maxRows = tilingData->splitMode == SPLIT_BATCHS ?
                      tilingData->hInDim :
                      (tilingData->outUbFactorH - 1) * tilingData->sH + tilingData->kH;
    }
    int64_t maxCols = tilingData->splitMode != SPLIT_COLS ?
                          tilingData->wInDim :
                          (tilingData->outUbFactorW - 1) * tilingData->sW + tilingData->kW;
    int64_t maxColStart = IS_PAD ? tilingData->lPad : 0;
    uint32_t rowAlignIgnored = 0; // 最坏参数版仅判过/不过，行距由正/尾 tile 实算
    return IsDirectMaxEligible<T, IS_PAD>(tilingData, compact, maxN, maxRows, maxCols, tilingData->outUbFactorH,
                                          tilingData->outUbFactorW, maxColStart, rowAlignIgnored);
}

template <typename T, int32_t BUFFER_NUM, bool IS_PAD>
__aicore__ inline void CopyInDirectRows(AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM>& inputQue,
                                        const AscendC::GlobalTensor<T>& xGm, int64_t offset, int64_t n,
                                        int64_t blockCount, int64_t blockLen, int64_t rowAlign, int64_t wInDim,
                                        int64_t hInDim)
{
    AscendC::LocalTensor<T> xLocal = inputQue.template AllocTensor<T>();
    constexpr uint32_t vlElm = Ops::Base::GetVRegSize() / sizeof(T);
    uint32_t naturalAlign = Ops::Base::CeilAlign(static_cast<uint32_t>(blockLen), vlElm);
    int64_t row0Off = IS_PAD ? rowAlign : 0;
    AscendC::DataCopyPadExtParams<T> padExtParams;
    padExtParams.isPad = IS_PAD;
    padExtParams.leftPadding = 0;
    padExtParams.rightPadding = (IS_PAD && rowAlign > naturalAlign) ? static_cast<uint8_t>(rowAlign - blockLen) : 0;
    padExtParams.paddingValue = GetNegInf<T>();
    AscendC::DataCopyExtParams extParams;
    extParams.blockCount = blockCount;         // 数据行数
    extParams.blockLen = blockLen * sizeof(T); // 数据列字节
    extParams.srcStride = (wInDim - blockLen) * sizeof(T);
    extParams.dstStride = 0;
    int64_t channelStride = (blockCount + (IS_PAD ? 1 : 0)) * rowAlign; // 元素
    if (n > 1) {
        AscendC::LoopModeParams loopParams;
        loopParams.loop2Size = 1;
        loopParams.loop1Size = n;
        loopParams.loop2SrcStride = 0;
        loopParams.loop2DstStride = 0;
        loopParams.loop1SrcStride = wInDim * hInDim * sizeof(T);
        loopParams.loop1DstStride = channelStride * sizeof(T);
        AscendC::SetLoopModePara(loopParams, AscendC::DataCopyMVType::OUT_TO_UB);
        AscendC::DataCopyPad<T>(xLocal[row0Off], xGm[offset], extParams, padExtParams); // dst 偏移行 0 区
        AscendC::ResetLoopModePara(AscendC::DataCopyMVType::OUT_TO_UB);
    } else {
        AscendC::DataCopyPad<T>(xLocal[row0Off], xGm[offset], extParams, padExtParams);
    }
    inputQue.EnQue(xLocal);
}

template <typename T, int32_t BUFFER_NUM, bool IS_PAD>
__aicore__ inline bool CopyInDirectRowsIfOk(AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM>& inputQue,
                                            const AscendC::GlobalTensor<T>& xGm,
                                            const MaxPoolV3SmallKernelTilingData* tilingData, int64_t srcOffset,
                                            int64_t n, int64_t rows, int64_t cols, int64_t outRows, int64_t outCols,
                                            int64_t colStart, bool compact, uint32_t& rowAlign)
{
    if (!IsDirectMaxEligible<T, IS_PAD>(tilingData, compact, n, rows, cols, outRows, outCols, colStart, rowAlign)) {
        return false; // 不动队列（rowAlign 置 0）
    }
    CopyInDirectRows<T, BUFFER_NUM, IS_PAD>(inputQue, xGm, srcOffset, n, rows, cols, rowAlign, tilingData->wInDim,
                                            tilingData->hInDim);
    return true;
}

template <typename T, typename M, typename U, bool IS_PAD>
__aicore__ inline void ComputeDirectMaxInt8(AscendC::TQue<AscendC::QuePosition::VECOUT, BUFFER_NUM>& maxUBOutput,
                                            AscendC::TQue<AscendC::QuePosition::VECIN, BUFFER_NUM>& inputQue,
                                            AscendC::TBuf<AscendC::QuePosition::VECCALC>& tmpBuf,
                                            const MaxPoolV3SmallKernelTilingData* tilingData, int64_t n, int64_t inRows,
                                            int64_t outRows, int64_t outCols, int64_t rowStart, int64_t colStart,
                                            int64_t realRows, int64_t realCols, uint32_t rowAlign)
{
    LocalTensor<M> maxOutLocal = maxUBOutput.template AllocTensor<M>();
    LocalTensor<M> inLocal = inputQue.template DeQue<M>();
    LocalTensor<M> hLocal = tmpBuf.template Get<M>();
    __ubuf__ M* inLocalAddr = (__ubuf__ M*)inLocal.GetPhyAddr();
    __ubuf__ M* hBase = (__ubuf__ M*)hLocal.GetPhyAddr();
    __ubuf__ M* dstLocalAddr = (__ubuf__ M*)maxOutLocal.GetPhyAddr();

    constexpr uint32_t vlElm = Ops::Base::GetVRegSize() / sizeof(M); // VL 元素（b8=32/b16=16）
    uint16_t row0Stores = static_cast<uint16_t>(rowAlign / vlElm);   // pad 行 0 区整行预填次数
    U oneChannelInElements = static_cast<U>((realRows + (IS_PAD ? 1 : 0)) * rowAlign); // 通道距（元素）
    U oneChannelOutElements = static_cast<U>(outRows * outCols);
    M negInf = GetNegInf<M>();

    DuplicateNegInfPlain<M>(hBase, static_cast<uint32_t>(inRows) * vlElm, negInf);

    DirectMaxTwoPhase<M, U, IS_PAD>(dstLocalAddr, inLocalAddr, hBase, static_cast<uint16_t>(n),
                                    static_cast<uint16_t>(outRows), static_cast<uint32_t>(outCols),
                                    static_cast<uint16_t>(rowStart), static_cast<uint32_t>(colStart),
                                    static_cast<uint16_t>(realRows), static_cast<uint16_t>(tilingData->kH),
                                    static_cast<uint16_t>(tilingData->kW), static_cast<uint16_t>(tilingData->sH),
                                    rowAlign, row0Stores, oneChannelInElements, oneChannelOutElements, negInf);
    inputQue.template FreeTensor<M>(inLocal);
    maxUBOutput.template EnQue<M>(maxOutLocal);
}

} // namespace MaxPoolV3
#endif // __NPU_ARCH__ == 5162

#endif // MAX_POOL_V3_SMALL_KERNEL_S1_ARCH51_H_
