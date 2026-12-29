/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Instruction tools of the smallkernel for this chip.
#ifndef CONV2D_SMALL_KERNEL_TILE_OPS_5162_H
#define CONV2D_SMALL_KERNEL_TILE_OPS_5162_H

#include "conv2d_small_kernel_traits_5162.h"

namespace small_conv_5162 {

using small_conv::GM0;
using small_conv::GN0;

constexpr uint32_t CP_BLK_BYTES_5162 = 32;

constexpr uint32_t L1C_STRIDE_FACTOR = sizeof(int32_t) / sizeof(half);

// Required to convert an int32 accumulator to the output type.
constexpr uint8_t SHIFT_VAL_5162 = 42;
// Alignment of the scale blocks in the PPB, in 32-byte blocks
constexpr uint32_t QUANT_PRE_FACTOR_5162 = 4;

template <typename BlockCtx>
struct LoadBL0Tool5162 {
    using WeightT = typename BlockCtx::WeightT;

    __aicore__ inline void operator()(const BlockCtx& blockCtx, LocalTensor<WeightT>& bl0, LocalTensor<WeightT>& bl1,
                                      uint32_t kOff, uint32_t curK, uint32_t nOff, uint32_t curN) const
    {
        uint32_t kStep = static_cast<uint32_t>(CeilDiv(curK, BlockCtx::GK0));
        uint32_t nLoad = static_cast<uint32_t>(AlignB(curN, GN0));
        uint32_t mStep = nLoad / GN0;
        Load2DBitModeParam param;
        param.SetMStartPosition(nOff / GN0);
        param.SetKStartPosition(kOff / BlockCtx::GK0);
        param.SetMStep(static_cast<uint16_t>(mStep));
        param.SetKStep(static_cast<uint16_t>(kStep));
        param.SetSrcStride(static_cast<int32_t>(blockCtx.n1PerCore));
        param.SetDstStride(static_cast<uint16_t>(mStep));
        param.SetIfTranspose(false);
        LoadData<TPosition::B2, TPosition::B1, WeightT>(bl0, bl1, param);
    }
};

// The window layout does not change: the destination stride is that of the whole window.
template <typename BlockCtx, typename TilingData>
struct LoadFmapWindowBandTool5162 {
    using FmapT = typename BlockCtx::FmapT;

    __aicore__ inline void operator()(const TilingData& tiling, const GlobalTensor<FmapT>& fmapGm,
                                      LocalTensor<FmapT>& al1, uint32_t rStart, uint32_t bandRows, uint32_t orgWin,
                                      uint32_t windowElems, uint32_t hiStart, uint32_t wiStart, uint32_t curCin) const
    {
        if constexpr (BlockCtx::isNHWCin) {
            Nd2NzParams copyParams;
            if (orgWin == static_cast<uint32_t>(tiling.win)) {
                copyParams.ndNum = 1;
                copyParams.nValue = bandRows * orgWin;
                copyParams.srcNdMatrixStride = 0;
                copyParams.dstNzMatrixStride = 0;
            } else {
                copyParams.ndNum = bandRows;
                copyParams.nValue = orgWin;
                copyParams.srcNdMatrixStride = static_cast<uint32_t>(tiling.win * tiling.cin);
                copyParams.dstNzMatrixStride = orgWin * BlockCtx::GK0Fmap;
            }
            copyParams.dValue = curCin;
            copyParams.srcDValue = static_cast<uint32_t>(tiling.cin);
            copyParams.dstNzC0Stride = windowElems;
            copyParams.dstNzNStride = 1;
            uint64_t gmOff = static_cast<uint64_t>(hiStart + rStart) * tiling.win * tiling.cin +
                             static_cast<uint64_t>(wiStart) * tiling.cin;
            DataCopy(al1[rStart * orgWin * BlockCtx::GK0Fmap], fmapGm[gmOff], copyParams);
        } else {
            Dn2NzParams copyParams;
            if (orgWin == static_cast<uint32_t>(tiling.win)) {
                copyParams.dnNum = 1;
                copyParams.nValue = bandRows * orgWin;
                copyParams.srcDnMatrixStride = 0;
                copyParams.dstNzMatrixStride = 0;
            } else {
                copyParams.dnNum = bandRows;
                copyParams.nValue = orgWin;
                copyParams.srcDnMatrixStride = static_cast<uint32_t>(tiling.win);
                copyParams.dstNzMatrixStride = orgWin * BlockCtx::GK0Fmap;
            }
            copyParams.dValue = curCin;
            copyParams.srcDValue = static_cast<uint32_t>(tiling.hin * tiling.win);
            copyParams.dstNzC0Stride = windowElems;
            copyParams.dstNzNStride = 1;
            uint64_t gmOff = static_cast<uint64_t>(hiStart + rStart) * tiling.win + wiStart;
            DataCopy(al1[rStart * orgWin * BlockCtx::GK0Fmap], fmapGm[gmOff], copyParams);
        }
    }
};

// All bands share one id. The next band is issued only after the Wait of the current one, so Set and Wait
// alternate. The caller calls WaitAndIssueNext once per band.
template <typename BlockCtx, typename TilingData>
struct A1BandLoader5162 {
    using FmapT = typename BlockCtx::FmapT;
    static constexpr event_t EVT_READY = EVT5162_L1_LOAD_DONE;

    LoadFmapWindowBandTool5162<BlockCtx, TilingData> loadBand_;

    // First window row read by the output row hoOff.
    __aicore__ inline uint32_t BandStart(const TilingData& tiling, const small_conv::FmapRange& w, uint32_t hoOff) const
    {
        uint32_t pos = hoOff * static_cast<uint32_t>(tiling.strideH);
        uint32_t padTop = static_cast<uint32_t>(w.padTop);
        return pos > padTop ? pos - padTop : 0;
    }

    __aicore__ inline uint32_t BandReadEnd(const TilingData& tiling, const small_conv::FmapRange& w, uint32_t hoOff,
                                           uint32_t curHo) const
    {
        uint32_t dilatedKH = 1 + (static_cast<uint32_t>(tiling.kh) - 1) * static_cast<uint32_t>(tiling.dilationH);
        uint32_t end = BandStart(tiling, w, hoOff) + (curHo - 1) * static_cast<uint32_t>(tiling.strideH) + dilatedKH;
        if (end > static_cast<uint32_t>(w.curHi)) {
            end = static_cast<uint32_t>(w.curHi);
        }
        return end;
    }

    __aicore__ inline void IssueBand(const TilingData& tiling, const GlobalTensor<FmapT>& fmapGm,
                                     LocalTensor<FmapT>& al1, const small_conv::FmapRange& w, uint32_t hoOff,
                                     uint32_t curHo, uint32_t windowElems, uint32_t curCin) const
    {
        uint32_t bandStart = BandStart(tiling, w, hoOff);
        uint32_t lastRow = BandReadEnd(tiling, w, hoOff, curHo);
        if (lastRow <= bandStart) {
            SetFlag<HardEvent::MTE2_MTE1>(EVT_READY);
            return;
        }
        uint32_t bandRows = lastRow - bandStart;
        loadBand_(tiling, fmapGm, al1, bandStart, bandRows, w.orgWin, windowElems, w.hiStart, w.wiStart, curCin);
        SetFlag<HardEvent::MTE2_MTE1>(EVT_READY);
    }

    __aicore__ inline void IssueFirstBand(const BlockCtx& blockCtx, const TilingData& tiling,
                                          const GlobalTensor<FmapT>& fmapGm, LocalTensor<FmapT>& al1,
                                          const small_conv::FmapRange& w, uint32_t windowElems, uint32_t curCin) const
    {
        uint32_t firstRows = blockCtx.hoL0;
        if (firstRows > blockCtx.actualHo) {
            firstRows = blockCtx.actualHo;
        }
        IssueBand(tiling, fmapGm, al1, w, 0, firstRows, windowElems, curCin);
    }

    __aicore__ inline void WaitAndIssueNext(const BlockCtx& blockCtx, const TilingData& tiling,
                                            const GlobalTensor<FmapT>& fmapGm, LocalTensor<FmapT>& al1,
                                            const small_conv::FmapRange& w, uint32_t windowElems, uint32_t curCin,
                                            uint32_t hoOff, uint32_t curHo) const
    {
        WaitFlag<HardEvent::MTE2_MTE1>(EVT_READY);
        uint32_t nextHoOff = hoOff + blockCtx.hoL0;
        if (nextHoOff >= blockCtx.actualHo) {
            return;
        }
        uint32_t nextRows = blockCtx.hoL0;
        if (nextHoOff + nextRows > blockCtx.actualHo) {
            nextRows = blockCtx.actualHo - nextHoOff;
        }
        IssueBand(tiling, fmapGm, al1, w, nextHoOff, nextRows, windowElems, curCin);
    }
};

// The padding value of the L0B load is offsetx in the quantization scene and 0 otherwise.
template <typename BlockCtx>
__aicore__ inline constexpr bool IsQuantScene5162()
{
    constexpr bool isFixedPoint = AscendC::IsSameType<typename BlockCtx::WeightT, half>::value &&
                                  AscendC::IsSameType<typename BlockCtx::L0cT, int32_t>::value;
    constexpr bool int32Acc = AscendC::IsSameType<typename BlockCtx::L0cT, int32_t>::value;
    return !isFixedPoint && ((int32Acc && AscendC::IsSameType<typename BlockCtx::OutputT, half>::value) ||
                             (int32Acc && AscendC::IsSameType<typename BlockCtx::OutputT, int8_t>::value));
}

template <typename BlockCtx, typename TilingData>
struct InitConvFixParamsTool5162 {
    // hKernel: the kernel rows of the cut-k step, the whole kernel when 0.
    __aicore__ inline void SetKernel(const TilingData& tiling, uint32_t kernelNum, uint32_t hKernel = 0) const
    {
        ConvKernelBitModeParams kernelParams;
        kernelParams.SetWStride(tiling.strideW);
        kernelParams.SetHStride(tiling.strideH);
        kernelParams.SetWKernel(tiling.kernelW);
        kernelParams.SetHKernel(hKernel == 0 ? tiling.kernelH : hKernel);
        kernelParams.SetWDilation(tiling.dilationW);
        kernelParams.SetHDilation(tiling.dilationH);
        kernelParams.SetKernelNum(kernelNum);
        SetConvKernel(kernelParams);
    }

    __aicore__ inline void SetFMatrixWindow(const small_conv::FmapRange& w, const TilingData& tiling) const
    {
        ConvFMatrixBitModeParams fMatrixParam;
        fMatrixParam.SetHFmap(w.curHi);
        fMatrixParam.SetWFmap(w.orgWin);
        fMatrixParam.SetLeftPaddingSize(w.padLeft);
        fMatrixParam.SetRightPaddingSize(w.padRight);
        fMatrixParam.SetTopPaddingSize(w.padTop);
        fMatrixParam.SetBottomPaddingSize(w.padBottom);
        SetConvFMatrix(fMatrixParam);
        ConvPaddingBitModeParams<typename BlockCtx::FmapT> paddingParams;
        typename BlockCtx::FmapT paddingValue = IsQuantScene5162<BlockCtx>() ?
                                                    static_cast<typename BlockCtx::FmapT>(tiling.offsetx) :
                                                    0;
        paddingParams.SetPaddingValue(paddingValue);
        SetConvPadding<typename BlockCtx::FmapT>(paddingParams);
    }

    // hRowOff: the first kernel row of the cut-k step inside the A window.
    __aicore__ inline void SetChunkStepPos(uint32_t curHo, uint32_t curWo, uint32_t hOff, uint32_t wOff,
                                           const TilingData& tiling, uint32_t hRowOff = 0) const
    {
        ConvFMatrixStepPosBitModeParams stepParams;
        stepParams.SetHStep(static_cast<uint16_t>((curHo - 1) * tiling.strideH + 1));
        stepParams.SetWStep(static_cast<uint16_t>((curWo - 1) * tiling.strideW + 1));
        stepParams.SetHStartPos(static_cast<uint16_t>(hOff * tiling.strideH + hRowOff * tiling.dilationH));
        stepParams.SetWStartPos(static_cast<uint16_t>(wOff * tiling.strideW));
        SetConvFMatrixStepPos(stepParams);
    }

    __aicore__ inline void SetL0CStridePara(uint32_t curHo, uint32_t curWo, bool isTail) const
    {
        uint32_t factor = isTail ? 1 : L1C_STRIDE_FACTOR;
        ConvStrideBitModeParams strideParams;
        strideParams.SetLoop3DstStride(curWo * factor);
        strideParams.SetLoop4DstStride(curHo * curWo * factor);
        SetConvStridePara(strideParams);
    }

    // RestorationCtrl must be set only for fp16 weights: with int8 weights it scales the result by 2^-16 and
    // the int8 output becomes 0.
    template <typename L0cT>
    __aicore__ inline void SetFixPipeConfigForRestore(LocalTensor<uint64_t>& scaleFB, LocalTensor<float>& reluFB) const
    {
        FixPipeConfigBitModeParams param;
        param.SetShiftValue(SHIFT_VAL_5162);
        if constexpr (AscendC::IsSameType<typename BlockCtx::WeightT, half>::value &&
                      AscendC::IsSameType<typename BlockCtx::L0cT, int32_t>::value) {
            uint8_t restorationCtrl = 1;
            param.SetRestorationCtrl(restorationCtrl);
        }
        if (scaleFB.GetPhyAddr() != 0) {
            param.SetPreQuantAddr(CeilDiv(scaleFB.GetPhyAddr(), DST_MEM_BLOCK_PRE_QUANT_UINT));
        }
        if (reluFB.GetPhyAddr() != 0) {
            param.SetPreReluAddr(CeilDiv(reluFB.GetPhyAddr(), DST_MEM_BLOCK_PRE_RELU_UINT));
        }
        SetFixPipeConfig(param);
    }

    template <typename L0cT>
    __aicore__ inline void SetFixPipeConfigFB(bool vecQuant, uint64_t quantAddr, bool vecRelu, uint64_t reluAddr) const
    {
        FixPipeConfigBitModeParams param;
        param.SetShiftValue(SHIFT_VAL_5162);
        if constexpr (AscendC::IsSameType<typename BlockCtx::WeightT, half>::value &&
                      AscendC::IsSameType<typename BlockCtx::L0cT, int32_t>::value) {
            uint8_t restorationCtrl = 1;
            param.SetRestorationCtrl(restorationCtrl);
        }
        if (vecQuant) {
            param.SetPreQuantAddr(static_cast<uint8_t>(quantAddr));
        }
        if (vecRelu) {
            param.SetPreReluAddr(static_cast<uint8_t>(reluAddr));
        }
        SetFixPipeConfig(param);
    }
    // Without quantization or relu
    template <typename L0cT>
    __aicore__ inline void SetFixPipeConfigForRestore() const
    {
        FixPipeConfigBitModeParams param;
        param.SetShiftValue(SHIFT_VAL_5162);
        if constexpr (AscendC::IsSameType<typename BlockCtx::WeightT, half>::value &&
                      AscendC::IsSameType<typename BlockCtx::L0cT, int32_t>::value) {
            uint8_t restorationCtrl = 1;
            param.SetRestorationCtrl(restorationCtrl);
        }
        SetFixPipeConfig(param);
    }

    // The block length of the scale is aligned to QUANT_PRE_FACTOR_5162 blocks for PRE_QUANT.
    template <typename T>
    __aicore__ inline void LoadChannelWiseFB(LocalTensor<T>& fb, LocalTensor<T>& l1, uint32_t count,
                                             PostProcBufBlockMode mode) const
    {
        DataCopyParams param;
        param.blockCount = 1;
        param.blockLen = CeilDiv(count * sizeof(T), CP_BLK_BYTES_5162);
        param.srcStride = 0;
        param.dstStride = 0;
        if (mode == PostProcBufBlockMode::PRE_QUANT) {
            param.blockLen = AlignB(param.blockLen, QUANT_PRE_FACTOR_5162);
        }
        param.postProcBufBlock = static_cast<uint8_t>(mode);
        DataCopy<T>(fb, l1, param);
    }
};

// Includes the over-read of the copy for the last tile.
template <typename T>
__aicore__ inline constexpr uint32_t ChannelWiseL1Bytes5162(uint32_t co, uint32_t nL0, PostProcBufBlockMode mode)
{
    // 128B
    constexpr uint32_t preQuantBlocks = CP_BLK_BYTES_5162 * QUANT_PRE_FACTOR_5162;
    uint32_t lastCount = (co % nL0 == 0) ? nL0 : (co % nL0);
    uint32_t lastCopyBytes = AlignB(lastCount * sizeof(T), CP_BLK_BYTES_5162);
    if (mode == PostProcBufBlockMode::PRE_QUANT) {
        lastCopyBytes = AlignB(lastCopyBytes, preQuantBlocks);
    }
    uint32_t lastTileStart = co - lastCount;
    return AlignB(lastTileStart * sizeof(T) + lastCopyBytes, C0_SIZE);
}

template <typename BlockCtx, typename TilingData>
struct ComputeTool5162 {
    using FmapT = typename BlockCtx::FmapT;
    using WeightT = typename BlockCtx::WeightT;
    using L0cT = typename BlockCtx::L0cT;
    using OutputT = typename BlockCtx::OutputT;

    __aicore__ inline ConvFixBitModeParams MakeParams(bool hasBias, bool firstK, bool singleK) const
    {
        ConvFixBitModeParams fixParams;
        if (singleK) {
            if (hasBias) {
                fixParams.SetBiasMatrixInitVal(false);
                fixParams.SetBiasMatrixBroadcast(true);
            } else {
                fixParams.SetBiasMatrixInitVal(true);
                fixParams.SetBiasMatrixBroadcast(false);
            }
            fixParams.SetDependEnable(false);
            return fixParams;
        }
        if (firstK) {
            if (hasBias) {
                fixParams.SetBiasMatrixInitVal(false);
                fixParams.SetBiasMatrixBroadcast(true);
            } else {
                fixParams.SetBiasMatrixInitVal(true);
                fixParams.SetBiasMatrixBroadcast(false);
            }
            fixParams.SetDependEnable(false);
        } else {
            fixParams.SetBiasMatrixInitVal(false);
            fixParams.SetBiasMatrixBroadcast(false);
            fixParams.SetDependEnable(true);
        }
        return fixParams;
    }

    // int8 output must use REQS8: with a DEQF16 mode the result is wrong. actType selects the LUT activation of
    // the tail block (swish), reluMode is ignored then.
    template <typename OutputT>
    __aicore__ inline void SetTailPostProc(ConvFixBitModeParams& fixParams, bool vectorQuant, uint8_t reluMode,
                                           uint8_t actType = 0) const
    {
        if constexpr (AscendC::IsSameType<OutputT, int8_t>::value) {
            fixParams.SetPreQuantMode(vectorQuant ? pre_quant_t::REQS8_Vector : pre_quant_t::REQS8_Scalar);
        } else {
            fixParams.SetPreQuantMode(vectorQuant ? pre_quant_t::DEQF16_Vector : pre_quant_t::DEQF16_Scalar);
        }
        if (actType == static_cast<uint8_t>(ActType::SILU)) {
            fixParams.SetPreReluMode(ReluMode_t::LUTActivation);
        } else {
            fixParams.SetPreReluMode(static_cast<ReluMode_t>(reluMode));
        }
    }

    __aicore__ inline void ConvFixAccum(LocalTensor<L0cT>& dst, LocalTensor<FmapT>& a, LocalTensor<WeightT>& b,
                                        LocalTensor<L0cT>& src, ConvFixBitModeParams& fixParams) const
    {
        ConvFix<L0cT, FmapT, WeightT, L0cT>(dst, a, b, src, fixParams);
    }

    // ConvFixAccum cannot be used here: its overloads start from the bias table or the other half of L0C.
    __aicore__ inline void ConvFixZeroInit(LocalTensor<L0cT>& dst, LocalTensor<FmapT>& a, LocalTensor<WeightT>& b,
                                           ConvFixBitModeParams& fixParams) const
    {
        ConvFix<L0cT, FmapT, WeightT>(dst, a, b, fixParams);
    }

    // The last step of a tile: dst takes the result (the output type, or fp16 when the vector unit works on it in UB).
    template <typename T>
    __aicore__ inline void ConvFixFinalFor(LocalTensor<T>& dst, LocalTensor<FmapT>& a, LocalTensor<WeightT>& b,
                                           LocalTensor<L0cT>& src, ConvFixBitModeParams& p) const
    {
        ConvFix<T, FmapT, WeightT, L0cT>(dst, a, b, src, p);
    }

    template <typename T>
    __aicore__ inline void ConvFixSingleFor(LocalTensor<T>& dst, LocalTensor<FmapT>& a, LocalTensor<WeightT>& b,
                                            LocalTensor<L0cT>& biasBt, bool hasBias, ConvFixBitModeParams& p) const
    {
        if (hasBias) {
            ConvFix<T, FmapT, WeightT, L0cT>(dst, a, b, biasBt, p);
        } else {
            ConvFix<T, FmapT, WeightT>(dst, a, b, p);
        }
    }

    __aicore__ inline void ConvFixFinal(LocalTensor<OutputT>& dst, LocalTensor<FmapT>& a, LocalTensor<WeightT>& b,
                                        LocalTensor<L0cT>& src, ConvFixBitModeParams& fixParams) const
    {
        ConvFix<OutputT, FmapT, WeightT, L0cT>(dst, a, b, src, fixParams);
    }

    __aicore__ inline void ConvFixSingle(LocalTensor<OutputT>& dst, LocalTensor<FmapT>& a, LocalTensor<WeightT>& b,
                                         LocalTensor<L0cT>& biasBt, bool hasBias, ConvFixBitModeParams& fixParams) const
    {
        if (hasBias) {
            ConvFix<OutputT, FmapT, WeightT, L0cT>(dst, a, b, biasBt, fixParams);
        } else {
            ConvFix<OutputT, FmapT, WeightT>(dst, a, b, fixParams);
        }
    }
};

// The caller must make sure that the preceding ConvFix has read BT.
// The copy starts at the base of BT and covers whole groups of 16 channels, as in the legacy kernel.
template <typename BlockCtx, typename TilingData>
struct LoadBiasBTTool5162 {
    using BiasT = typename BlockCtx::BiasT;
    using L0cT = typename BlockCtx::L0cT;

    __aicore__ inline void operator()(LocalTensor<L0cT>& biasBt, LocalTensor<BiasT>& biasL1, uint32_t nOff,
                                      uint32_t curN) const
    {
        // The padding channels read the zeros of the L1 pre-clear.
        uint32_t blkCnt = static_cast<uint32_t>(AlignB(AlignB(curN, GN0) * sizeof(BiasT), CP_BLK_BYTES_5162)) /
                          CP_BLK_BYTES_5162;
        DataCopyParams cp(1, static_cast<uint16_t>(blkCnt), 0, 0);
        DataCopy<L0cT, BiasT>(biasBt, biasL1[nOff], cp);
    }
};

// srcStride is the valid M, not aligned to 16: the last ConvFix writes the channels at that distance.
template <typename BlockCtx, typename TilingData>
struct CopyOutTool5162 {
    template <typename OutputT, typename L0cT>
    __aicore__ inline void DoCopyOut(const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR yAddr,
                                     LocalTensor<OutputT>& l1res, uint32_t resHalfIdx, uint32_t l0cHalfElems,
                                     uint32_t outOffset, uint32_t fpMSize, uint32_t curM, uint32_t actualCo,
                                     uint32_t fpDnNum, uint32_t fpDstDnStride, uint32_t nOff,
                                     uint32_t groupCoutOff) const
    {
        uint64_t hwOut = static_cast<uint64_t>(tiling.hout) * tiling.wout;
        uint64_t effectiveCout = (tiling.strideWriteDstStride != 0) ? tiling.total_shape_cout : tiling.cout;
        uint64_t batchOutOff = static_cast<uint64_t>(blockCtx.curBatchIdx) * hwOut * effectiveCout;
        uint64_t nOutOff = (groupCoutOff + blockCtx.nIdxStart + nOff) * hwOut;
        uint64_t outOff = static_cast<uint64_t>(outOffset);

        GlobalTensor<OutputT> outputGm;
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ OutputT*>(yAddr) + batchOutOff + nOutOff);

        FixpipeParamsV516 intriParams;
        if (fpDnNum == 1) {
            intriParams.mSize = fpMSize;
            intriParams.srcNdStride = 0;
            intriParams.ndNum = 1;
            intriParams.dstNdStride = 0;
        } else {
            intriParams.mSize = fpMSize;
            intriParams.srcNdStride = fpMSize;
            intriParams.ndNum = fpDnNum;
            intriParams.dstNdStride = fpDstDnStride;
        }
        intriParams.nSize = actualCo;
        intriParams.srcStride = curM;
        intriParams.dstStride = static_cast<uint32_t>(hwOut);

        uint32_t l1ResFactor = sizeof(L0cT) / sizeof(OutputT);
        uint32_t resOff = resHalfIdx * l0cHalfElems * l1ResFactor;
        Fixpipe<OutputT, OutputT, CFG_COLUMN_MAJOR>(outputGm[outOff], l1res[resOff], intriParams);
    }
};

} // namespace small_conv_5162

#endif // CONV2D_SMALL_KERNEL_TILE_OPS_5162_H
