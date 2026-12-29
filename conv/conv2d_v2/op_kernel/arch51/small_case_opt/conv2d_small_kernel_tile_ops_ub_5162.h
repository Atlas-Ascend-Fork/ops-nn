/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// UB fusion (FusedExtendConv2D) and cut kernel additions of the smallkernel tile ops of this chip.
#ifndef CONV2D_SMALL_KERNEL_TILE_OPS_UB_5162_H
#define CONV2D_SMALL_KERNEL_TILE_OPS_UB_5162_H

#include "conv2d_small_kernel_tile_ops_5162.h"
#include "conv2d_small_case_opt_util_5162.h"
#include "conv2d_small_kernel_traits_ub_5162.h"

namespace small_conv_5162_ub {
using namespace small_conv_5162;

constexpr uint32_t BIAS_BT_N0_LANES = 16;

__aicore__ inline uint32_t BiasBtLanes(uint32_t curN) { return static_cast<uint32_t>(AlignB(curN, BIAS_BT_N0_LANES)); }

__aicore__ inline uint32_t BiasL1ReservedBytes(uint32_t co, uint32_t biasDtypeSize, uint32_t alignBytes)
{
    return static_cast<uint32_t>(AlignB(BiasBtLanes(co) * biasDtypeSize, alignBytes));
}

struct DualOutputTailArgs5162 {
    uint32_t resHalf;    // L0C half written by path 0
    uint32_t halfElems;  // int32 elements of one L0C half
    uint32_t resFactor1; // sizeof(L0cT) / sizeof(Output1T)
    uint32_t nOff;       // channel offset of the tile
    uint32_t curN;       // channels of the tile
    uint32_t outOff;
    uint32_t fpMSize;
    uint32_t curM;
    uint32_t fpDnNum;
    uint32_t fpDstDnStride;
    uint32_t groupCoutOff;
    bool singleK;     // the tile has one K step: path 1 starts from zero
    uint16_t lastCin; // input channels of the last K step
    bool hasBias;
    bool path0UsesPpb;       // path 0 reads its scale / relu from the post-processing buffer
    bool path1UsesPpb;       // path 1 reads its scale / relu from the post-processing buffer
    bool path1OwnsPpbConfig; // only path 1 uses the buffer: the fixpipe configuration is written by path 1
    bool vecQuant1;
    bool vecRelu1;
    uint8_t reluMode1;
    event_t resRingId[2];
};

__aicore__ inline void DualOutputWaitPpbPath0Ready(uint32_t& ppbPath0Pend)
{
    if (ppbPath0Pend > 0) {
        WaitFlag<HardEvent::FIX_MTE1>(EVT5162_PPB_PATH0_READY);
        ppbPath0Pend--;
    }
}

__aicore__ inline void DualOutputSignalPpbPath1Ready(bool path1UsesPpb)
{
    if (path1UsesPpb) {
        SetFlag<HardEvent::FIX_MTE1>(EVT5162_PPB_PATH1_READY);
    }
}

__aicore__ inline void DualOutputDrainPpbPath0(uint32_t ppbPath0Pend)
{
    if (ppbPath0Pend > 0) {
        WaitFlag<HardEvent::FIX_MTE1>(EVT5162_PPB_PATH0_READY);
    }
}

template <typename BlockCtx, typename TilingData>
__aicore__ inline void RunDualOutputTail5162(
    const CopyOutTool5162<BlockCtx, TilingData>& copyOut, const ComputeTool5162<BlockCtx, TilingData>& compute,
    const InitConvFixParamsTool5162<BlockCtx, TilingData>& initConvFix, const BlockCtx& blockCtx,
    const TilingData& tiling, GM_ADDR y1, const DualOutputTailArgs5162& a,
    LocalTensor<typename BlockCtx::Output1T>& wholeL1Res1, LocalTensor<typename BlockCtx::L0cT>& wholeCl0,
    LocalTensor<uint64_t>& scale1L1, LocalTensor<float>& relu1L1, LocalTensor<uint64_t>& scale1Fb,
    LocalTensor<float>& relu1Fb, LocalTensor<typename BlockCtx::FmapT>& lastASlice,
    LocalTensor<typename BlockCtx::WeightT>& lastBl0, LocalTensor<typename BlockCtx::L0cT>& biasBT,
    uint32_t ringPend[2], uint32_t& ppbPath0Pend)
{
    using L0cT = typename BlockCtx::L0cT;
    using Output1T = typename BlockCtx::Output1T;

    uint32_t dstHalf1 = a.resHalf ^ 1;
    event_t dstRingId1 = a.resRingId[dstHalf1 & 1];
    if (ringPend[dstHalf1 & 1] > 0) {
        WaitFlag<HardEvent::FIX_M>(dstRingId1);
        ringPend[dstHalf1 & 1]--;
    }

    if (a.path1UsesPpb) {
        WaitFlag<HardEvent::FIX_MTE1>(EVT5162_PPB_PATH1_READY);
        if (a.vecQuant1) {
            LocalTensor<uint64_t> scale1L1Src = scale1L1[a.nOff];
            initConvFix.template LoadChannelWiseFB<uint64_t>(scale1Fb, scale1L1Src, a.curN,
                                                             PostProcBufBlockMode::PRE_QUANT);
        }
        if (a.vecRelu1) {
            LocalTensor<float> relu1L1Src = relu1L1[a.nOff];
            initConvFix.template LoadChannelWiseFB<float>(relu1Fb, relu1L1Src, a.curN, PostProcBufBlockMode::PRE_RELU);
        }
        SetFlag<HardEvent::MTE1_FIX>(EVT5162_PPB_READY_FIX);
        SetFlag<HardEvent::MTE1_M>(EVT5162_PPB_PATH1_DONE);
    }
    // The registers point at the path-0 buffers after the tile head (no relu address when path 0 only quantizes), so
    // they are set again for path 1 whenever it uses the PPB. The next tile head restores the configuration of path 0.
    if (a.path1UsesPpb) {
        LocalTensor<uint64_t> scale1FbTile;
        LocalTensor<float> relu1FbTile;
        if (a.vecQuant1) {
            scale1FbTile = scale1Fb;
        }
        if (a.vecRelu1) {
            relu1FbTile = relu1Fb;
        }
        initConvFix.template SetFixPipeConfigForRestore<L0cT>(scale1FbTile, relu1FbTile);
    }

    LocalTensor<Output1T> res1Dst = wholeL1Res1[dstHalf1 * a.halfElems * a.resFactor1];
    LocalTensor<L0cT> cl0Src1 = wholeCl0[dstHalf1 * a.halfElems];
    ConvFixBitModeParams convFixParams1 = compute.MakeParams(a.hasBias, a.singleK, a.singleK);
    convFixParams1.SetCin(a.lastCin);
    compute.template SetTailPostProc<Output1T>(convFixParams1, a.vecQuant1, a.reluMode1, 0);
    if (a.path1UsesPpb) {
        WaitFlag<HardEvent::MTE1_M>(EVT5162_PPB_PATH1_DONE);
    }
    if (a.singleK) {
        compute.template ConvFixSingleFor<Output1T>(res1Dst, lastASlice, lastBl0, biasBT, a.hasBias, convFixParams1);
    } else {
        compute.template ConvFixFinalFor<Output1T>(res1Dst, lastASlice, lastBl0, cl0Src1, convFixParams1);
    }
    SetFlag<HardEvent::M_FIX>(EVT5162_M_FIX);
    WaitFlag<HardEvent::M_FIX>(EVT5162_M_FIX);
    if (a.path1UsesPpb) {
        WaitFlag<HardEvent::MTE1_FIX>(EVT5162_PPB_READY_FIX);
    }

    copyOut.template DoCopyOut<Output1T, L0cT>(blockCtx, tiling, y1, wholeL1Res1, dstHalf1, a.halfElems, a.outOff,
                                               a.fpMSize, a.curM, a.curN, a.fpDnNum, a.fpDstDnStride, a.nOff,
                                               a.groupCoutOff);
    SetFlag<HardEvent::FIX_M>(dstRingId1);
    ringPend[dstHalf1 & 1]++;
    if (a.path0UsesPpb) {
        SetFlag<HardEvent::FIX_MTE1>(EVT5162_PPB_PATH0_READY);
        ppbPath0Pend++;
    }
}

constexpr FixpipeConfig CFG_DUAL_OUTPUT_UB = {CO2Layout::COLUMN_MAJOR, true};

constexpr uint32_t UB_FLOW_BUDGET_BYTES = 108 * 1024;
constexpr uint32_t DUAL_UB_MAX_ELEMS = 36864;
constexpr uint32_t DUAL_UB_ROW_ALIGN_ELEMS = 32; // row pitch granularity in UB (elements)
constexpr uint32_t FIX_TO_UB_N_ALIGN = 16;       // channels must be aligned to this when fixpipe writes UB
constexpr uint32_t FIX_TO_UB_M_ALIGN = 16;       // mSize must be aligned to this when fixpipe writes UB
constexpr uint32_t FIX_FROM_CO1_SRC_STRIDE_ELEMS = 16;

struct UbBatchPlan {
    uint32_t capElems = 0;  // element limit of one batch
    bool doubleBuf = false; // two buffer sets alternate
    uint32_t setStride = 0; // bytes between the two buffer sets (64B aligned)
};

struct UbFlowState {
    bool started = false; // a batch has been processed
    bool planned = false; // the plan has been fixed by the first tile
    UbBatchPlan plan;
    uint32_t vfixPend[2] = {0, 0}; // V_FIX: the vector unit has finished reading the fp16 buffer
    uint32_t int8Pend[2] = {0, 0}; // MTE3_V: the int8 result has been copied out
    uint32_t mte2Pend[2] = {0, 0}; // V_MTE2: the addend buffer has been read (UB post-processing only)
    bool addPrelaunched = false;
    uint32_t batchIdx = 0; // batches done so far (over tiles), tells whether a buffer must be waited for
    // Scalar parameters of the UB tail requant, resolved once per core on the first UB tail use
    bool quantReady = false;
    half quantScale = static_cast<half>(0.0f);
    half quantOffset = static_cast<half>(0.0f);
};

// Resolve the UB tail requant scalars once per core from the Fused v2 runtime GM inputs
// scaleReq / offsetReq (DT_FLOAT[1]); a missing scaleReq means 1.0f and a missing offsetReq means 0.0f.
template <typename TilingData>
__aicore__ inline void InitUbTailQuant5162(UbFlowState& st, const TilingData& tiling, const ExtendParams* ep)
{
    if (st.quantReady) {
        return;
    }
    st.quantReady = true;
    if (ep != nullptr && ep->IsFusedV2()) {
        const FusedExtendV2Params& fusedParams = ep->FusedV2();
        float scaleReq = 1.0f;
        float offsetReq = 0.0f;
        if (fusedParams.scaleReq != nullptr) {
            GlobalTensor<float> scaleReqGm;
            scaleReqGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(fusedParams.scaleReq), 1);
            scaleReq = scaleReqGm.GetValue(0);
        }
        if (fusedParams.offsetReq != nullptr) {
            GlobalTensor<float> offsetReqGm;
            offsetReqGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(fusedParams.offsetReq), 1);
            offsetReq = offsetReqGm.GetValue(0);
        }
        st.quantScale = static_cast<half>(scaleReq);
        st.quantOffset = static_cast<half>(offsetReq);
        return;
    }
    (void)tiling;
    st.quantScale = static_cast<half>(1.0f);
    st.quantOffset = static_cast<half>(0.0f);
}

__aicore__ inline const UbBatchPlan& UbPlanBatch(UbFlowState& st, uint32_t tileElems, uint32_t bytesPerElem,
                                                 uint32_t singleCap)
{
    if (!st.planned) {
        uint32_t maxBatch = (tileElems < singleCap) ? tileElems : singleCap;
        st.plan.capElems = singleCap;
        st.plan.doubleBuf = (maxBatch > 0 && maxBatch <= UB_FLOW_BUDGET_BYTES / (2 * bytesPerElem));
        if (st.plan.doubleBuf) {
            st.plan.capElems = maxBatch;
        }
        st.plan.setStride = static_cast<uint32_t>(
            AlignB(st.plan.capElems * bytesPerElem, 2 * static_cast<uint32_t>(sizeof(half)) * DUAL_UB_ROW_ALIGN_ELEMS));
        st.planned = true;
    }
    return st.plan;
}

// GM offset of the tile in the NHWC output.
template <typename BlockCtx, typename TilingData>
__aicore__ inline uint64_t UbOutBase(const BlockCtx& blockCtx, const TilingData& tiling, uint32_t outOff, uint32_t nOff,
                                     uint32_t groupCoutOff)
{
    uint64_t hwOut = static_cast<uint64_t>(tiling.hout) * tiling.wout;
    uint64_t effectiveCout = (tiling.strideWriteDstStride != 0) ? tiling.total_shape_cout : tiling.cout;
    return static_cast<uint64_t>(blockCtx.curBatchIdx) * hwOut * effectiveCout +
           static_cast<uint64_t>(groupCoutOff + blockCtx.nIdxStart + nOff) * hwOut + outOff;
}

// Batch plan of a tile: a row of m elements and the channels are padded to the UB granularities.
__aicore__ inline UbBatchPlan UbPlanTile(UbFlowState& st, uint32_t fpMSize, uint32_t fpDnNum, uint32_t curN,
                                         uint32_t bytesPerElem, uint32_t singleCap)
{
    uint32_t rowPitch = static_cast<uint32_t>(AlignB(fpMSize, DUAL_UB_ROW_ALIGN_ELEMS));
    uint32_t nPad = static_cast<uint32_t>(AlignB(curN, FIX_TO_UB_N_ALIGN));
    return UbPlanBatch(st, nPad * fpDnNum * rowPitch, bytesPerElem, singleCap);
}

// Longest row segment of one batch.
__aicore__ inline uint32_t UbSegMax(uint32_t capElems, uint32_t nPad)
{
    uint32_t segMax = (capElems / nPad / DUAL_UB_ROW_ALIGN_ELEMS) * DUAL_UB_ROW_ALIGN_ELEMS;
    return (segMax == 0) ? DUAL_UB_ROW_ALIGN_ELEMS : segMax;
}

struct UbSetEvent {
    event_t fixMte3;  // FIX_MTE3: fixpipe wrote UB, MTE3 may copy the fp16 result out (swish flow)
    event_t fixV;     // FIX_V: fixpipe wrote UB, the vector unit may read
    event_t vMte3;    // V_MTE3: the vector computation is done, MTE3 may copy out (addend added, int8 derived)
    event_t vMte3Res; // V_MTE3: add (+relu) is done, the fp16 result may be copied out (fp16 and int8 are both written)
    event_t mte3vRes; // MTE3_V: the fp16 result has been copied out
    event_t mte3vInt8; // MTE3_V: the int8 result has been copied out
    event_t vFix;      // V_FIX: all reads of the fp16 buffer are done
    event_t mte2v;     // MTE2_V: the addend has been copied in (UB post-processing)
    event_t vMte2;     // V_MTE2: the addend buffer has been read (UB post-processing)
};

constexpr event_t EVT5162_UBPOST_MTE2_V = EVT5162_UB_EVT;  // 0
constexpr event_t EVT5162_UBPOST_V_MTE2 = EVT5162_UB_EVT2; // 1

__aicore__ inline UbSetEvent UbSetEventOf(uint32_t setIdx)
{
    if (setIdx == 0) {
        return {EVT5162_UB_EVT,  EVT5162_UB_EVT,  EVT5162_UB_EVT,        EVT5162_UB_EVT7,      EVT5162_UB_EVT2,
                EVT5162_UB_EVT3, EVT5162_UB_EVT2, EVT5162_UBPOST_MTE2_V, EVT5162_UBPOST_V_MTE2};
    }
    return {EVT5162_UB_EVT4, EVT5162_UB_EVT4, EVT5162_UB_EVT4, EVT5162_UB_EVT8, EVT5162_UB_EVT5,
            EVT5162_UB_EVT6, EVT5162_UB_EVT5, EVT5162_UB_EVT3, EVT5162_UB_EVT4};
}

__aicore__ inline void UbFlowDrain5162(UbFlowState& st)
{
    for (uint32_t setIdx = 0; setIdx < 2; setIdx++) {
        UbSetEvent ev = UbSetEventOf(setIdx);
        while (st.vfixPend[setIdx] > 0) {
            WaitFlag<HardEvent::V_FIX>(ev.vFix);
            st.vfixPend[setIdx]--;
        }
        while (st.int8Pend[setIdx] > 0) {
            WaitFlag<HardEvent::MTE3_V>(ev.mte3vInt8);
            st.int8Pend[setIdx]--;
        }
        while (st.mte2Pend[setIdx] > 0) {
            WaitFlag<HardEvent::V_MTE2>(ev.vMte2);
            st.mte2Pend[setIdx]--;
        }
    }
    SetFlag<HardEvent::MTE3_S>(EVT5162_UB_EVT);
    WaitFlag<HardEvent::MTE3_S>(EVT5162_UB_EVT);
}

template <typename T>
__aicore__ inline void DualOutputUbCopyOut(const GlobalTensor<T>& gm, const LocalTensor<T>& ub, uint32_t channels,
                                           uint32_t chanElems, uint32_t blockCount, uint32_t blockElems,
                                           uint32_t ubPitch, uint32_t hwOut, uint32_t gmBlockStride, uint32_t gmOff)
{
    uint32_t blockBytes = blockElems * sizeof(T);
    uint32_t ubStride = static_cast<uint32_t>(ubPitch * sizeof(T) - AlignB(blockBytes, CP_BLK_BYTES_5162)) /
                        CP_BLK_BYTES_5162;
    if (blockCount == 1) {
        uint32_t gmStride = (channels > 1) ? ((hwOut - blockElems) * sizeof(T)) : 0;
        DataCopyExtParams params(static_cast<uint16_t>(channels), blockBytes, ubStride, gmStride, 0);
        DataCopyPad(gm[gmOff], ub, params);
    } else {
        uint32_t gmStride = (gmBlockStride - blockElems) * sizeof(T);
        DataCopyExtParams params(static_cast<uint16_t>(blockCount), blockBytes, ubStride, gmStride, 0);
        for (uint32_t n = 0; n < channels; n++) {
            DataCopyPad(gm[n * hwOut + gmOff], ub[n * chanElems], params);
        }
    }
}

__aicore__ inline void DualOutputUbQuant5162(const LocalTensor<half>& ubIn, const LocalTensor<int8_t>& ubQuant,
                                             half quantScale, half quantOffset, uint32_t count)
{
    __ubuf__ half* src = reinterpret_cast<__ubuf__ half*>(ubIn.GetPhyAddr());
    __ubuf__ int8_t* dst = reinterpret_cast<__ubuf__ int8_t*>(ubQuant.GetPhyAddr());
    const uint32_t vl = static_cast<uint32_t>(GetVecLen()) / sizeof(half);
    static constexpr Reg::CastTrait CAST_HALF_TO_INT8 = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                         Reg::MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    uint32_t sreg = count;
    uint16_t repeatTime = static_cast<uint16_t>((count + vl - 1) / vl);
    __VEC_SCOPE__
    {
        Reg::MaskReg mask;
        Reg::RegTensor<half> vregX;
        Reg::RegTensor<half> vregY;
        Reg::RegTensor<int8_t> vregOut;
        for (uint16_t i = 0; i < repeatTime; ++i) {
            mask = Reg::UpdateMask<half>(sreg);
            Reg::LoadAlign(vregX, src + i * vl);
            Reg::Muls(vregY, vregX, quantScale, mask);
            Reg::Adds(vregY, vregY, quantOffset, mask);
            Reg::Cast<int8_t, half, CAST_HALF_TO_INT8>(vregOut, vregY, mask);
            Reg::StoreAlign<int8_t, Reg::StoreDist::DIST_PACK_B16>(dst + i * vl, vregOut, mask);
        }
    }
}

template <bool WRITE_FP16>
__aicore__ inline void DualOutputUbRunBatch5162(const GlobalTensor<half>& yFp16Gm, const GlobalTensor<int8_t>& yInt8Gm,
                                                LocalTensor<half>& resHalf, bool reuseWait, uint32_t setIdx,
                                                uint32_t setStride, uint32_t capElems, UbFlowState& st, uint32_t curN,
                                                uint32_t curM, uint32_t m, uint32_t dn0, uint32_t rows, uint32_t col,
                                                uint32_t seg, uint32_t hwOut, uint32_t fpDstDnStride, half quantScale,
                                                half quantOffset)
{
    uint32_t curSeg = (seg < m - col) ? seg : (m - col);
    seg = curSeg;
    uint32_t pitch = static_cast<uint32_t>(AlignB(seg, DUAL_UB_ROW_ALIGN_ELEMS));
    uint32_t chanElems = rows * pitch;
    uint32_t total = curN * chanElems;
    uint32_t nPad = static_cast<uint32_t>(AlignB(curN, FIX_TO_UB_N_ALIGN));
    uint32_t totalPad = nPad * chanElems;
    uint32_t setBase = setIdx * setStride;
    LocalTensor<half> ubIn(TPosition::VECCALC, setBase, totalPad);
    LocalTensor<int8_t> ubQuant(TPosition::VECCALC, setBase + capElems * 2, total);
    uint32_t gmOff = dn0 * fpDstDnStride + col;
    UbSetEvent ev = UbSetEventOf(setIdx);

    if (reuseWait) {
        WaitFlag<HardEvent::V_FIX>(ev.vFix);
        st.vfixPend[setIdx]--;
    }
    FixpipeParamsV516 fp;
    fp.mSize = static_cast<uint16_t>(AlignB(seg, FIX_TO_UB_M_ALIGN));
    fp.nSize = static_cast<uint16_t>(nPad);
    fp.srcStride = static_cast<uint16_t>(curM);
    fp.dstStride = chanElems;
    fp.ndNum = static_cast<uint16_t>(rows);
    fp.srcNdStride = static_cast<uint16_t>(m);
    fp.dstNdStride = static_cast<uint16_t>(pitch);
    Fixpipe<half, half, CFG_DUAL_OUTPUT_UB>(ubIn, resHalf[(dn0 * m + col) * FIX_FROM_CO1_SRC_STRIDE_ELEMS], fp);
    SetFlag<HardEvent::FIX_V>(ev.fixV);
    if constexpr (WRITE_FP16) {
        SetFlag<HardEvent::FIX_MTE3>(ev.fixMte3);
    }

    if constexpr (WRITE_FP16) {
        WaitFlag<HardEvent::FIX_MTE3>(ev.fixMte3);
        DualOutputUbCopyOut(yFp16Gm, ubIn, curN, chanElems, rows, seg, pitch, hwOut, fpDstDnStride, gmOff);
        SetFlag<HardEvent::MTE3_V>(ev.mte3vRes);
    }

    WaitFlag<HardEvent::FIX_V>(ev.fixV);
    if (reuseWait) {
        WaitFlag<HardEvent::MTE3_V>(ev.mte3vInt8);
        st.int8Pend[setIdx]--;
    }
    DualOutputUbQuant5162(ubIn, ubQuant, quantScale, quantOffset, total);
    SetFlag<HardEvent::V_MTE3>(ev.vMte3);
    if constexpr (WRITE_FP16) {
        WaitFlag<HardEvent::MTE3_V>(ev.mte3vRes);
    }
    SetFlag<HardEvent::V_FIX>(ev.vFix);
    st.vfixPend[setIdx]++;

    WaitFlag<HardEvent::V_MTE3>(ev.vMte3);
    DualOutputUbCopyOut(yInt8Gm, ubQuant, curN, chanElems, rows, seg, pitch, hwOut, fpDstDnStride, gmOff);
    SetFlag<HardEvent::MTE3_V>(ev.mte3vInt8);
    st.int8Pend[setIdx]++;
}

constexpr uint32_t UB_POST_MAX_ELEMS = 18432;

__aicore__ inline void UbPostLoadAdd(const GlobalTensor<half>& addGm, const LocalTensor<half>& ubAdd, uint32_t curN,
                                     uint32_t rows, uint32_t seg, uint32_t pitch, uint32_t chanElems, uint32_t hwOut,
                                     uint32_t fpDstDnStride, uint32_t gmOff)
{
    uint32_t blockBytes = seg * sizeof(half);
    uint32_t ubStride = (pitch * sizeof(half) - static_cast<uint32_t>(AlignB(blockBytes, CP_BLK_BYTES_5162))) /
                        CP_BLK_BYTES_5162;
    if (rows == 1) {
        uint32_t gmStride = (curN > 1) ? ((hwOut - seg) * sizeof(half)) : 0;
        DataCopyExtParams params(static_cast<uint16_t>(curN), blockBytes, gmStride, ubStride, 0);
        DataCopyPad(ubAdd, addGm[gmOff], params, DataCopyPadExtParams<half>());
    } else {
        uint32_t gmStride = (fpDstDnStride - seg) * sizeof(half);
        DataCopyExtParams params(static_cast<uint16_t>(rows), blockBytes, gmStride, ubStride, 0);
        for (uint32_t n = 0; n < curN; n++) {
            DataCopyPad(ubAdd[n * chanElems], addGm[n * hwOut + gmOff], params, DataCopyPadExtParams<half>());
        }
    }
}

__aicore__ inline void UbPostAddRelu5162(const LocalTensor<half>& ubRes, const LocalTensor<half>& ubAdd, bool relu,
                                         uint32_t count)
{
    __ubuf__ half* res = reinterpret_cast<__ubuf__ half*>(ubRes.GetPhyAddr());
    __ubuf__ half* add = reinterpret_cast<__ubuf__ half*>(ubAdd.GetPhyAddr());
    const uint32_t vl = static_cast<uint32_t>(GetVecLen()) / sizeof(half);
    uint32_t sreg = count;
    uint16_t repeatTime = static_cast<uint16_t>((count + vl - 1) / vl);
    __VEC_SCOPE__
    {
        Reg::MaskReg mask;
        Reg::RegTensor<half> vregRes;
        Reg::RegTensor<half> vregAdd;
        for (uint16_t i = 0; i < repeatTime; ++i) {
            mask = Reg::UpdateMask<half>(sreg);
            Reg::LoadAlign(vregRes, res + i * vl);
            Reg::LoadAlign(vregAdd, add + i * vl);
            Reg::Add(vregRes, vregRes, vregAdd, mask);
            if (relu) {
                Reg::Relu(vregRes, vregRes, mask);
            }
            Reg::StoreAlign(res + i * vl, vregRes, mask);
        }
    }
}

template <bool WRITE_FP16, bool ADD_LOADED>
__aicore__ inline void UbPostRunBatch5162(const GlobalTensor<half>& addGm, const GlobalTensor<half>& yFp16Gm,
                                          const GlobalTensor<int8_t>& yInt8Gm, LocalTensor<half>& resHalf,
                                          bool reuseWait, uint32_t setIdx, uint32_t setStride, uint32_t capElems,
                                          UbFlowState& st, bool relu, bool quant, uint32_t curN, uint32_t curM,
                                          uint32_t m, uint32_t dn0, uint32_t rows, uint32_t col, uint32_t seg,
                                          uint32_t hwOut, uint32_t fpDstDnStride, half quantScale, half quantOffset)
{
    uint32_t curSeg = (seg < m - col) ? seg : (m - col);
    seg = curSeg;
    uint32_t pitch = static_cast<uint32_t>(AlignB(seg, DUAL_UB_ROW_ALIGN_ELEMS));
    uint32_t chanElems = rows * pitch;
    uint32_t total = curN * chanElems;
    uint32_t nPad = static_cast<uint32_t>(AlignB(curN, FIX_TO_UB_N_ALIGN));
    uint32_t totalPad = nPad * chanElems;
    uint32_t setBase = setIdx * setStride;
    LocalTensor<half> ubRes(TPosition::VECCALC, setBase, totalPad);
    LocalTensor<half> ubAdd(TPosition::VECCALC, setBase + capElems * 2, totalPad);
    LocalTensor<int8_t> ubQuant(TPosition::VECCALC, setBase + capElems * 4, total);
    uint32_t gmOff = dn0 * fpDstDnStride + col;
    UbSetEvent ev = UbSetEventOf(setIdx);

    if constexpr (!ADD_LOADED) {
        if (reuseWait) {
            WaitFlag<HardEvent::V_MTE2>(ev.vMte2);
            st.mte2Pend[setIdx]--;
        }
        UbPostLoadAdd(addGm, ubAdd, curN, rows, seg, pitch, chanElems, hwOut, fpDstDnStride, gmOff);
        SetFlag<HardEvent::MTE2_V>(ev.mte2v);
    }

    if (reuseWait) {
        WaitFlag<HardEvent::V_FIX>(ev.vFix);
        st.vfixPend[setIdx]--;
    }
    FixpipeParamsV516 fp;
    fp.mSize = static_cast<uint16_t>(AlignB(seg, FIX_TO_UB_M_ALIGN));
    fp.nSize = static_cast<uint16_t>(nPad);
    fp.srcStride = static_cast<uint16_t>(curM);
    fp.dstStride = chanElems;
    fp.ndNum = static_cast<uint16_t>(rows);
    fp.srcNdStride = static_cast<uint16_t>(m);
    fp.dstNdStride = static_cast<uint16_t>(pitch);
    Fixpipe<half, half, CFG_DUAL_OUTPUT_UB>(ubRes, resHalf[(dn0 * m + col) * FIX_FROM_CO1_SRC_STRIDE_ELEMS], fp);
    SetFlag<HardEvent::FIX_V>(ev.fixV);

    WaitFlag<HardEvent::FIX_V>(ev.fixV);
    WaitFlag<HardEvent::MTE2_V>(ev.mte2v);
    if (quant && reuseWait) {
        WaitFlag<HardEvent::MTE3_V>(ev.mte3vInt8);
        st.int8Pend[setIdx]--;
    }
    UbPostAddRelu5162(ubRes, ubAdd, relu, total);
    SetFlag<HardEvent::V_MTE2>(ev.vMte2);
    st.mte2Pend[setIdx]++;
    if constexpr (WRITE_FP16) {
        if (quant) {
            SetFlag<HardEvent::V_MTE3>(ev.vMte3Res);
        } else {
            SetFlag<HardEvent::V_MTE3>(ev.vMte3);
        }
    }
    if (quant) {
        DualOutputUbQuant5162(ubRes, ubQuant, quantScale, quantOffset, total);
        SetFlag<HardEvent::V_MTE3>(ev.vMte3);
    }

    if constexpr (WRITE_FP16) {
        if (quant) {
            WaitFlag<HardEvent::V_MTE3>(ev.vMte3Res);
        } else {
            WaitFlag<HardEvent::V_MTE3>(ev.vMte3);
        }
        DualOutputUbCopyOut(yFp16Gm, ubRes, curN, chanElems, rows, seg, pitch, hwOut, fpDstDnStride, gmOff);
    } else {
        if (quant) {
            WaitFlag<HardEvent::V_MTE3>(ev.vMte3);
        }
    }
    SetFlag<HardEvent::MTE3_V>(ev.mte3vRes);
    if (quant) {
        if constexpr (WRITE_FP16) {
            WaitFlag<HardEvent::V_MTE3>(ev.vMte3);
        }
        DualOutputUbCopyOut(yInt8Gm, ubQuant, curN, chanElems, rows, seg, pitch, hwOut, fpDstDnStride, gmOff);
        SetFlag<HardEvent::MTE3_V>(ev.mte3vInt8);
        st.int8Pend[setIdx]++;
    }

    WaitFlag<HardEvent::MTE3_V>(ev.mte3vRes);
    SetFlag<HardEvent::V_FIX>(ev.vFix);
    st.vfixPend[setIdx]++;
}

__aicore__ inline void UbPostFirstBatch5162(const UbBatchPlan& plan, uint32_t nPad, uint32_t rowPitch, uint32_t fpDnNum,
                                            uint32_t m, uint32_t& rows, uint32_t& seg)
{
    uint32_t capElems = plan.capElems;
    if (nPad * rowPitch <= capElems) {
        uint32_t maxRows = capElems / (nPad * rowPitch);
        rows = (maxRows < fpDnNum) ? maxRows : fpDnNum;
        seg = m;
    } else {
        rows = 1;
        uint32_t segMax = (capElems / nPad / DUAL_UB_ROW_ALIGN_ELEMS) * DUAL_UB_ROW_ALIGN_ELEMS;
        if (segMax == 0) {
            segMax = DUAL_UB_ROW_ALIGN_ELEMS;
        }
        seg = (segMax < m) ? segMax : m;
    }
}

template <bool WRITE_FP16, typename BlockCtx, typename TilingData>
__aicore__ inline void RunUbPostTail5162(const BlockCtx& blockCtx, const TilingData& tiling, const ExtendParams* ep,
                                         GM_ADDR addAddr, GM_ADDR y0, GM_ADDR y1, LocalTensor<half>& resHalf,
                                         UbFlowState& st, uint32_t outOff, uint32_t fpMSize, uint32_t fpDnNum,
                                         uint32_t fpDstDnStride, uint32_t curM, uint32_t curN, uint32_t nOff,
                                         uint32_t groupCoutOff)
{
    uint64_t hwOut = static_cast<uint64_t>(tiling.hout) * tiling.wout;
    uint64_t outBase = UbOutBase(blockCtx, tiling, outOff, nOff, groupCoutOff);
    bool quant = ep != nullptr && ep->FusedRequantEnabled();
    bool relu = FuseTypeHasRelu(GetFuseType(tiling));
    half quantScale = static_cast<half>(0.0f);
    half quantOffset = static_cast<half>(0.0f);
    if (quant) {
        InitUbTailQuant5162(st, tiling, ep);
        quantScale = st.quantScale;
        quantOffset = st.quantOffset;
    }

    GlobalTensor<half> addGm;
    addGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(addAddr) + outBase);
    GlobalTensor<int8_t> yInt8Gm;
    yInt8Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(WRITE_FP16 ? y1 : y0) + outBase);
    GlobalTensor<half> yFp16Gm;
    if constexpr (WRITE_FP16) {
        yFp16Gm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(y0) + outBase);
    }

    uint32_t m = fpMSize;
    uint32_t rowPitch = static_cast<uint32_t>(AlignB(m, DUAL_UB_ROW_ALIGN_ELEMS));
    uint32_t nPad = static_cast<uint32_t>(AlignB(curN, FIX_TO_UB_N_ALIGN));
    UbBatchPlan plan = UbPlanTile(st, fpMSize, fpDnNum, curN, quant ? 5U : 4U, UB_POST_MAX_ELEMS);
    uint32_t capElems = plan.capElems;
    bool rowFits = (nPad * rowPitch <= capElems);
    uint32_t segMax = UbSegMax(capElems, nPad);
    bool firstBatch = true;
    for (uint32_t dn0 = 0; dn0 < fpDnNum;) {
        uint32_t rows = 1;
        uint32_t seg = m;
        if (dn0 == 0) {
            UbPostFirstBatch5162(plan, nPad, rowPitch, fpDnNum, m, rows, seg);
        } else if (rowFits) {
            uint32_t maxRows = capElems / (nPad * rowPitch);
            rows = (maxRows < fpDnNum - dn0) ? maxRows : (fpDnNum - dn0);
        } else {
            seg = (segMax < m) ? segMax : m;
        }
        for (uint32_t col = 0; col < m; col += seg) {
            bool reuseWait = plan.doubleBuf ? (st.batchIdx >= 2) : (st.batchIdx >= 1);
            uint32_t setIdx = plan.doubleBuf ? (st.batchIdx & 1U) : 0U;
            if (firstBatch && st.addPrelaunched) {
                UbPostRunBatch5162<WRITE_FP16, true>(addGm, yFp16Gm, yInt8Gm, resHalf, reuseWait, setIdx,
                                                     plan.setStride, capElems, st, relu, quant, curN, curM, m, dn0,
                                                     rows, col, seg, static_cast<uint32_t>(hwOut), fpDstDnStride,
                                                     quantScale, quantOffset);
                st.addPrelaunched = false;
            } else {
                UbPostRunBatch5162<WRITE_FP16, false>(addGm, yFp16Gm, yInt8Gm, resHalf, reuseWait, setIdx,
                                                      plan.setStride, capElems, st, relu, quant, curN, curM, m, dn0,
                                                      rows, col, seg, static_cast<uint32_t>(hwOut), fpDstDnStride,
                                                      quantScale, quantOffset);
            }
            firstBatch = false;
            st.batchIdx++;
        }
        dn0 += rows;
    }
    st.started = true;
}

template <bool WRITE_FP16, typename BlockCtx, typename TilingData>
__aicore__ inline void UbPostPrelaunchAdd5162(const BlockCtx& blockCtx, const TilingData& tiling,
                                              const ExtendParams* ep, GM_ADDR addAddr, UbFlowState& st, uint32_t outOff,
                                              uint32_t fpMSize, uint32_t fpDnNum, uint32_t fpDstDnStride, uint32_t curN,
                                              uint32_t nOff, uint32_t groupCoutOff)
{
    uint64_t hwOut = static_cast<uint64_t>(tiling.hout) * tiling.wout;
    uint64_t outBase = UbOutBase(blockCtx, tiling, outOff, nOff, groupCoutOff);
    bool quant = ep != nullptr && ep->FusedRequantEnabled();
    GlobalTensor<half> addGm;
    addGm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(addAddr) + outBase);

    uint32_t m = fpMSize;
    uint32_t rowPitch = static_cast<uint32_t>(AlignB(m, DUAL_UB_ROW_ALIGN_ELEMS));
    uint32_t nPad = static_cast<uint32_t>(AlignB(curN, FIX_TO_UB_N_ALIGN));
    UbBatchPlan plan = UbPlanTile(st, fpMSize, fpDnNum, curN, quant ? 5U : 4U, UB_POST_MAX_ELEMS);
    uint32_t rows;
    uint32_t seg;
    UbPostFirstBatch5162(plan, nPad, rowPitch, fpDnNum, m, rows, seg);
    uint32_t pitch = static_cast<uint32_t>(AlignB(seg, DUAL_UB_ROW_ALIGN_ELEMS));
    uint32_t chanElems = rows * pitch;
    bool reuseWait = plan.doubleBuf ? (st.batchIdx >= 2) : (st.batchIdx >= 1);
    uint32_t setIdx = plan.doubleBuf ? (st.batchIdx & 1U) : 0U;
    UbSetEvent ev = UbSetEventOf(setIdx);
    LocalTensor<half> ubAdd(TPosition::VECCALC, setIdx * plan.setStride + plan.capElems * 2, nPad * chanElems);
    if (reuseWait) {
        WaitFlag<HardEvent::V_MTE2>(ev.vMte2);
        st.mte2Pend[setIdx]--;
    }
    UbPostLoadAdd(addGm, ubAdd, curN, rows, seg, pitch, chanElems, static_cast<uint32_t>(hwOut), fpDstDnStride, 0);
    SetFlag<HardEvent::MTE2_V>(ev.mte2v);
    st.addPrelaunched = true;
}

template <bool WRITE_FP16, typename TilingData>
__aicore__ inline bool UbPostIsDoubleBuffered(UbFlowState& st, const TilingData& tiling, const ExtendParams* ep,
                                              uint32_t fpMSize, uint32_t fpDnNum, uint32_t curN)
{
    bool quant = ep != nullptr && ep->FusedRequantEnabled();
    return UbPlanTile(st, fpMSize, fpDnNum, curN, quant ? 5U : 4U, UB_POST_MAX_ELEMS).doubleBuf;
}

using UbFp16T = half;

template <bool SrcIsPath1, bool WRITE_FP16, typename BlockCtx, typename TilingData>
__aicore__ inline void RunDualOutputUbTail5162(const BlockCtx& blockCtx, const TilingData& tiling,
                                               const ExtendParams* ep, GM_ADDR y0, GM_ADDR y1,
                                               LocalTensor<half>& resHalf, UbFlowState& st, uint32_t outOff,
                                               uint32_t fpMSize, uint32_t fpDnNum, uint32_t fpDstDnStride,
                                               uint32_t curM, uint32_t curN, uint32_t nOff, uint32_t groupCoutOff)
{
    static_assert(!SrcIsPath1 || WRITE_FP16, "single-output UB quant keeps the fp16 result on path 0");
    uint64_t hwOut = static_cast<uint64_t>(tiling.hout) * tiling.wout;
    uint64_t outBase = UbOutBase(blockCtx, tiling, outOff, nOff, groupCoutOff);
    GM_ADDR yFp16 = SrcIsPath1 ? y1 : y0;
    GM_ADDR yInt8 = WRITE_FP16 ? (SrcIsPath1 ? y0 : y1) : y0;

    GlobalTensor<half> yFp16Gm;
    if constexpr (WRITE_FP16) {
        yFp16Gm.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yFp16) + outBase);
    }
    GlobalTensor<int8_t> yInt8Gm;
    yInt8Gm.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(yInt8) + outBase);

    InitUbTailQuant5162(st, tiling, ep);
    half quantScale = st.quantScale;
    half quantOffset = st.quantOffset;

    uint32_t m = fpMSize;
    uint32_t rowPitch = static_cast<uint32_t>(AlignB(m, DUAL_UB_ROW_ALIGN_ELEMS));
    uint32_t nPad = static_cast<uint32_t>(AlignB(curN, FIX_TO_UB_N_ALIGN));
    UbBatchPlan plan = UbPlanTile(st, fpMSize, fpDnNum, curN, 3, DUAL_UB_MAX_ELEMS);
    uint32_t capElems = plan.capElems;
    bool rowFits = (nPad * rowPitch <= capElems);
    uint32_t segMax = UbSegMax(capElems, nPad);
    for (uint32_t dn0 = 0; dn0 < fpDnNum;) {
        uint32_t rows = 1;
        uint32_t seg = m;
        if (rowFits) {
            uint32_t maxRows = capElems / (nPad * rowPitch);
            rows = (maxRows < fpDnNum - dn0) ? maxRows : (fpDnNum - dn0);
        } else {
            seg = (segMax < m) ? segMax : m;
        }
        for (uint32_t col = 0; col < m; col += seg) {
            bool reuseWait = plan.doubleBuf ? (st.batchIdx >= 2) : (st.batchIdx >= 1);
            uint32_t setIdx = plan.doubleBuf ? (st.batchIdx & 1U) : 0U;
            DualOutputUbRunBatch5162<WRITE_FP16>(yFp16Gm, yInt8Gm, resHalf, reuseWait, setIdx, plan.setStride, capElems,
                                                 st, curN, curM, m, dn0, rows, col, seg, static_cast<uint32_t>(hwOut),
                                                 fpDstDnStride, quantScale, quantOffset);
            st.batchIdx++;
        }
        dn0 += rows;
    }
    st.started = true;
}

} // namespace small_conv_5162_ub

#endif // CONV2D_SMALL_KERNEL_TILE_OPS_UB_5162_H
