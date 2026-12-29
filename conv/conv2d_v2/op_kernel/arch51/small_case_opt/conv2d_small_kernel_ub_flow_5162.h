/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// Context and common steps shared by the UB fusion flows (full_load / weight_partload / fm_partload) of this chip.
#ifndef CONV2D_SMALL_KERNEL_UB_FLOW_5162_H
#define CONV2D_SMALL_KERNEL_UB_FLOW_5162_H

#include "conv2d_small_kernel_tile_ops_ub_5162.h"

namespace small_conv_5162_ub {
using namespace small_conv_5162;
using small_conv::FmapRange;
using small_conv::GroupPlan;
using small_conv::SpatialChunk;

// State shared by the UB fusion flows: the two output paths, the UB flow selection, the ping-pong counters and the
// tile being processed. A flow derives its own context from it for the state only that flow has.

// Tools and steps shared by the UB fusion flows. A flow derives its processor from its own base processor and
// from this class.
template <typename BlockCtx, typename TilingData, typename Scheme, bool EnableUbPost>
struct UbFlowBase5162 {
    using FmapT = typename BlockCtx::FmapT;
    using WeightT = typename BlockCtx::WeightT;
    using L0cT = typename BlockCtx::L0cT;
    using OutputT = typename BlockCtx::OutputT;
    using BiasT = typename BlockCtx::BiasT;
    using Output1T = typename BlockCtx::Output1T;

    InitConvFixParamsTool5162<BlockCtx, TilingData> initConvFix_;
    ComputeTool5162<BlockCtx, TilingData> compute_;
    CopyOutTool5162<BlockCtx, TilingData> copyOut_;
    LoadBiasBTTool5162<BlockCtx, TilingData> loadBiasToBt_;

    // Output of one tile: the UB post-processing (add / relu / quant in UB), or the int8 of the dual output written by
    // the vector unit, or the plain fixpipe copy-out of path 0. WAIT_PPB_READY: path 0 reloads its scale / relu into
    // the post-processing buffer per tile and is told by MTE1_FIX.
    template <bool WAIT_PPB_READY>
    __aicore__ inline void WriteTileOutputs(uint32_t nOff, uint32_t resHalf, uint32_t halfElems,
                                            LocalTensor<UbFp16T>& ubResHalf, const BlockCtx& blockCtx,
                                            const TilingData& tiling, GM_ADDR y, const ExtendParams* ep, bool& vecQuant,
                                            bool& vecRelu, bool& dualOutput, LocalTensor<OutputT>& wholeL1Res,
                                            UbFlowState& ubFlow, bool& path1UsesPpb, bool& ubPost, GroupPlan& groupPlan,
                                            SpatialChunk& chunk, uint32_t& curN, bool& dualUbFlow,
                                            const event_t ppbReadyId = EVT5162_PPB_READY_FIX) const
    {
        if (dualUbFlow) {
            if (ubPost) {
                GM_ADDR addAddr = (ep != nullptr) ? ep->FusedV2().x2 : nullptr;
                if (AscendC::IsSameType<OutputT, int8_t>::value) {
                    RunUbPostTail5162<false>(blockCtx, tiling, ep, addAddr, y, 0, ubResHalf, ubFlow, chunk.outOff,
                                             chunk.fpMSize, chunk.fpDnNum, chunk.fpDstDnStride, chunk.curM, curN, nOff,
                                             groupPlan.groupCoutOff);
                } else {
                    RunUbPostTail5162<true>(blockCtx, tiling, ep, addAddr, y, (ep != nullptr) ? ep->FusedV2().yReq : 0,
                                            ubResHalf, ubFlow, chunk.outOff, chunk.fpMSize, chunk.fpDnNum,
                                            chunk.fpDstDnStride, chunk.curM, curN, nOff, groupPlan.groupCoutOff);
                }
            } else if (dualOutput) {
                RunDualOutputUbTail5162<UbFlowTraits5162<OutputT, Output1T, EnableUbPost>::dualUbSrcIsPath1, true>(
                    blockCtx, tiling, ep, y, (ep != nullptr) ? ep->FusedV2().yReq : 0, ubResHalf, ubFlow, chunk.outOff,
                    chunk.fpMSize, chunk.fpDnNum, chunk.fpDstDnStride, chunk.curM, curN, nOff, groupPlan.groupCoutOff);
            } else {
                RunDualOutputUbTail5162<false, false>(blockCtx, tiling, ep, y, 0, ubResHalf, ubFlow, chunk.outOff,
                                                      chunk.fpMSize, chunk.fpDnNum, chunk.fpDstDnStride, chunk.curM,
                                                      curN, nOff, groupPlan.groupCoutOff);
            }
        } else {
            DualOutputSignalPpbPath1Ready(path1UsesPpb);
            if constexpr (WAIT_PPB_READY) {
                if (vecQuant || vecRelu) {
                    WaitFlag<HardEvent::MTE1_FIX>(ppbReadyId);
                }
            }
            copyOut_.template DoCopyOut<OutputT, L0cT>(blockCtx, tiling, y, wholeL1Res, resHalf, halfElems,
                                                       chunk.outOff, chunk.fpMSize, chunk.curM, curN, chunk.fpDnNum,
                                                       chunk.fpDstDnStride, nOff, groupPlan.groupCoutOff);
        }
    }

    // Second output of the dual output: the int8 result of path 1 is derived from the last A / B0 of the tile by
    // another ConvFix step and copied out.
    template <event_t EV_FIX_RING0, event_t EV_FIX_RING1>
    __aicore__ inline void RunDualOutputTail(uint32_t nOff, uint32_t resHalf, bool singleK, const BlockCtx& blockCtx,
                                             const TilingData& tiling, const ExtendParams* ep, uint32_t& l1ResFactor1,
                                             bool& vecQuant1, bool& vecRelu1, LocalTensor<uint64_t>& scale1L1,
                                             LocalTensor<float>& relu1L1, LocalTensor<uint64_t>& scale1Fb,
                                             LocalTensor<float>& relu1Fb, LocalTensor<L0cT>& wholeCl0,
                                             LocalTensor<Output1T>& wholeL1Res1, uint32_t (&ringPend)[2],
                                             uint32_t& ppbPath0Pend, bool& path0UsesPpb, bool& path1UsesPpb,
                                             bool& path1OwnsPpbConfig, GroupPlan& groupPlan, SpatialChunk& chunk,
                                             uint32_t& curN, LocalTensor<L0cT>& biasBT, LocalTensor<FmapT>& lastASlice,
                                             LocalTensor<WeightT>& lastBl0, uint16_t& lastCin) const
    {
        DualOutputTailArgs5162 tailArgs;
        tailArgs.resHalf = resHalf;
        tailArgs.halfElems = L1C_HALF_ELEMS;
        tailArgs.resFactor1 = l1ResFactor1;
        tailArgs.nOff = nOff;
        tailArgs.curN = curN;
        tailArgs.outOff = chunk.outOff;
        tailArgs.fpMSize = chunk.fpMSize;
        tailArgs.curM = chunk.curM;
        tailArgs.fpDnNum = chunk.fpDnNum;
        tailArgs.fpDstDnStride = chunk.fpDstDnStride;
        tailArgs.groupCoutOff = groupPlan.groupCoutOff;
        tailArgs.singleK = singleK;
        tailArgs.lastCin = lastCin;
        tailArgs.hasBias = tiling.hasBias != 0;
        tailArgs.path0UsesPpb = path0UsesPpb;
        tailArgs.path1UsesPpb = path1UsesPpb;
        tailArgs.path1OwnsPpbConfig = path1OwnsPpbConfig;
        tailArgs.vecQuant1 = vecQuant1;
        tailArgs.vecRelu1 = vecRelu1;
        tailArgs.reluMode1 = static_cast<uint8_t>(tiling.reluMode1);
        tailArgs.resRingId[0] = EV_FIX_RING0;
        tailArgs.resRingId[1] = EV_FIX_RING1;
        RunDualOutputTail5162(copyOut_, compute_, initConvFix_, blockCtx, tiling, (ep != nullptr) ? ep->y1 : 0,
                              tailArgs, wholeL1Res1, wholeCl0, scale1L1, relu1L1, scale1Fb, relu1Fb, lastASlice,
                              lastBl0, biasBT, ringPend, ppbPath0Pend);
    }

    // Waits for the pending handshakes of the two output paths and for the UB batches of the last tiles.
    template <event_t EV_PPB_READ_DONE>
    __aicore__ inline void DrainUbFlow(uint32_t& ppbPath0Pend, UbFlowState& ubFlow, uint32_t& ubPpbPend) const
    {
        DualOutputDrainPpbPath0(ppbPath0Pend);
        if (ubFlow.started) {
            UbFlowDrain5162(ubFlow);
        }
        if (ubPpbPend > 0) {
            WaitFlag<HardEvent::M_MTE1>(EV_PPB_READ_DONE);
            ubPpbPend--;
        }
    }

    // fixpipe configuration of a tile: the UB flow takes its own scale / relu, path 0 takes slot btPp & 1 of its
    // buffers (slot 0 in the dual output), otherwise the configuration is restored to the default.
    __aicore__ inline void ConfigFixpipeForTile(bool& vecQuant, bool& vecRelu, bool& dualOutput,
                                                LocalTensor<uint64_t>& scaleFb, LocalTensor<float>& reluFb,
                                                uint32_t& nL0AlignScale, uint32_t& nL0AlignRelu, uint32_t& btPp,
                                                bool& path0UsesPpb, bool& path1OwnsPpbConfig, bool& ubVecQuant,
                                                bool& ubVecRelu, bool& ubUsesPpb, LocalTensor<uint64_t>& ubScaleFb,
                                                LocalTensor<float>& ubReluFb, bool& dualUbFlow) const
    {
        if (dualUbFlow) {
            if (ubUsesPpb) {
                LocalTensor<uint64_t> ubScaleFbTile;
                LocalTensor<float> ubReluFbTile;
                if (ubVecQuant) {
                    ubScaleFbTile = ubScaleFb;
                }
                if (ubVecRelu) {
                    ubReluFbTile = ubReluFb;
                }
                initConvFix_.template SetFixPipeConfigForRestore<L0cT>(ubScaleFbTile, ubReluFbTile);
            } else {
                initConvFix_.template SetFixPipeConfigForRestore<L0cT>();
            }
        } else if (path0UsesPpb) {
            LocalTensor<uint64_t> scaleFbTile;
            LocalTensor<float> reluFbTile;
            uint32_t ppbSlot = dualOutput ? 0 : (btPp & 1);
            if (vecQuant) {
                scaleFbTile = scaleFb[ppbSlot * (nL0AlignScale / sizeof(uint64_t))];
            }
            if (vecRelu) {
                reluFbTile = reluFb[ppbSlot * (nL0AlignRelu / sizeof(float))];
            }
            initConvFix_.template SetFixPipeConfigForRestore<L0cT>(scaleFbTile, reluFbTile);
        } else if (!path1OwnsPpbConfig) {
            initConvFix_.template SetFixPipeConfigForRestore<L0cT>();
        }
    }

    // Scale / relu of the UB flow are copied from L1 into the post-processing buffer for the tile; the caller waits
    // EVT5162_PPB_PATH1_DONE before the last ConvFix step reads the buffer.
    template <event_t EV_PPB_READ_DONE>
    __aicore__ inline void LoadUbPpb(uint32_t nOff, uint32_t curN, uint32_t& ubPpbPend, bool& ubVecQuant,
                                     bool& ubVecRelu, LocalTensor<uint64_t>& ubScaleFb, LocalTensor<float>& ubReluFb,
                                     LocalTensor<uint64_t>& ubScaleL1, LocalTensor<float>& ubReluL1) const
    {
        if (ubPpbPend > 0) {
            WaitFlag<HardEvent::M_MTE1>(EV_PPB_READ_DONE);
            ubPpbPend--;
        }
        if (ubVecQuant) {
            LocalTensor<uint64_t> ubScaleL1Src = ubScaleL1[nOff];
            initConvFix_.template LoadChannelWiseFB<uint64_t>(ubScaleFb, ubScaleL1Src, curN,
                                                              PostProcBufBlockMode::PRE_QUANT);
        }
        if (ubVecRelu) {
            LocalTensor<float> ubReluL1Src = ubReluL1[nOff];
            initConvFix_.template LoadChannelWiseFB<float>(ubReluFb, ubReluL1Src, curN, PostProcBufBlockMode::PRE_RELU);
        }
        SetFlag<HardEvent::MTE1_M>(EVT5162_PPB_PATH1_DONE);
    }

    // ConvFix parameters of one K step: the accumulation mode (first K / single K / accumulate), the number of input
    // channels of the step, and the post-processing of the last step of path 0.
    __aicore__ inline ConvFixBitModeParams MakeConvFixParams(bool hasBias, bool firstK, bool singleK, bool isLast,
                                                             uint32_t curKAL0, uint32_t khkw, uint32_t& processCinOut,
                                                             const TilingData& tiling, bool& vecQuant,
                                                             bool& dualUbFlow) const
    {
        ConvFixBitModeParams convFixParams = compute_.MakeParams(hasBias, firstK, singleK);
        uint32_t processCin = curKAL0 / khkw;
        if (isLast && processCin > 0) {
            uint32_t modValue = static_cast<uint32_t>(tiling.orgCi) % processCin;
            if (modValue > 0) {
                processCin = modValue;
            }
        }
        convFixParams.SetCin(static_cast<uint16_t>(processCin));
        if (isLast && !dualUbFlow) {
            compute_.template SetTailPostProc<OutputT>(convFixParams, vecQuant, static_cast<uint8_t>(tiling.reluMode0),
                                                       static_cast<uint8_t>(tiling.actType));
        }
        processCinOut = processCin;
        return convFixParams;
    }

    // One ConvFix step of a tile: accumulation for the steps that are not the last; the last step writes the fp16
    // result for the UB flow (from the other L0C half, or from the bias table when the step is the only one) or the
    // output of path 0.
    template <event_t EV_PPB_READ_DONE>
    __aicore__ inline void IssueConvFixStep(ConvFixBitModeParams& convFixParams, LocalTensor<FmapT>& aSlice,
                                            LocalTensor<WeightT>& bl0, LocalTensor<L0cT>& biasBT, bool hasBias,
                                            LocalTensor<L0cT>& cl0Dst, LocalTensor<L0cT>& cl0Src,
                                            LocalTensor<OutputT>& resDst, bool firstK, bool isLast, bool singleK,
                                            uint32_t half, const TilingData& tiling, uint32_t& ubPpbPend,
                                            bool& ubSrcIsPath1, bool& ubVecQuant, uint8_t& ubReluMode, bool& ubUsesPpb,
                                            bool& dualUbFlow) const
    {
        if (!isLast) {
            if (firstK && tiling.hasBias) {
                compute_.ConvFixAccum(cl0Dst, aSlice, bl0, biasBT, convFixParams);
            } else {
                compute_.ConvFixAccum(cl0Dst, aSlice, bl0, cl0Src, convFixParams);
            }
        } else if (dualUbFlow) {
            if (ubUsesPpb) {
                WaitFlag<HardEvent::MTE1_M>(EVT5162_PPB_PATH1_DONE);
            }
            compute_.template SetTailPostProc<UbFp16T>(convFixParams, ubVecQuant, ubReluMode,
                                                       ubSrcIsPath1 ? 0 : static_cast<uint8_t>(tiling.actType));
            LocalTensor<UbFp16T> ubResDst(TPosition::CO1, half * L1C_HALF_SIZE_5162, L1C_HALF_ELEMS);
            if (singleK) {
                compute_.template ConvFixSingleFor<UbFp16T>(ubResDst, aSlice, bl0, biasBT, tiling.hasBias != 0,
                                                            convFixParams);
            } else {
                compute_.template ConvFixFinalFor<UbFp16T>(ubResDst, aSlice, bl0, cl0Src, convFixParams);
            }
            if (ubUsesPpb) {
                SetFlag<HardEvent::M_MTE1>(EV_PPB_READ_DONE);
                ubPpbPend++;
            }
        } else {
            if (singleK) {
                compute_.ConvFixSingle(resDst, aSlice, bl0, biasBT, tiling.hasBias != 0, convFixParams);
            } else {
                compute_.ConvFixFinal(resDst, aSlice, bl0, cl0Src, convFixParams);
            }
        }
    }

    // fixpipe scalars: the dequant scale read from GM (1.0 otherwise), the slope of the leaky relu of path 0 read from
    // GM, and the LUT (swish) activation.
    __aicore__ inline void InitFixpipeScalars(const TilingData& tiling, const ExtendParams* ep) const
    {
        uint8_t quantMode0 = static_cast<uint8_t>(tiling.quantMode0);
        bool scalarQuant = (quantMode0 == static_cast<uint8_t>(QuantModeType::SCALAR_QUANT));
        if (scalarQuant && ep != nullptr && ep->scale0 != nullptr) {
            GlobalTensor<uint64_t> scaleScalarGm;
            scaleScalarGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(ep->scale0), 1);
            SetFixpipePreQuantFlag(scaleScalarGm.GetValue(0));
        } else {
            SetFixpipePreQuantFlag(DEQ_SCALAR_ONE);
        }
        if (static_cast<uint8_t>(tiling.reluMode0) == static_cast<uint8_t>(ReluMode::SCALAR_RELU) && ep != nullptr &&
            ep->reluWeight0 != nullptr) {
            GlobalTensor<float> reluScalarGm;
            reluScalarGm.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(ep->reluWeight0), 1);
            float reluAlpha = reluScalarGm.GetValue(0);
            uint64_t reluAlphaBits = 0;
            reinterpret_cast<float&>(reluAlphaBits) = reluAlpha;
            FixPipeReluAlphaBitModeParams leakyReluParam;
            leakyReluParam.SetPreValue(static_cast<uint32_t>(reluAlphaBits));
            SetFixPipeReluAlphaCal(leakyReluParam);
        }
        if (tiling.actType == static_cast<uint8_t>(ActType::SILU)) {
            FixPipeReluAlphaBitModeParams lutAlphaParam;
            lutAlphaParam.SetLut(lut_mode_t::Silu);
            lutAlphaParam.SetPreValue(0);
            SetFixPipeReluAlphaCal(lutAlphaParam);
        }
    }

    // Whether the two output paths read their scale / relu through the post-processing buffer, and whether path 1
    // is the only user of it (its configuration is then kept instead of the one of path 0).
    __aicore__ inline void InitUbFlowPpbFlags(const TilingData& tiling, bool& vecQuant, bool& vecRelu, bool& dualOutput,
                                              bool& vecQuant1, bool& vecRelu1, bool& path0UsesPpb, bool& path1UsesPpb,
                                              bool& path1OwnsPpbConfig) const
    {
        path0UsesPpb = vecQuant || vecRelu;
        path1UsesPpb = dualOutput && (vecQuant1 || vecRelu1);
        path1OwnsPpbConfig = dualOutput && !path0UsesPpb && path1UsesPpb;
    }

    // Which path feeds the UB flow and whether its scale / relu are read through the post-processing buffer. The UB
    // flow is the UB post-processing (add / relu / quant), or the int8 of a single output, or the fp16 result feeding
    // the vector unit in the dual output (then the int8 comes from path 1).
    __aicore__ inline void InitUbFlowSelection(
        const TilingData& tiling, bool& vecQuant, bool& vecRelu, bool& dualOutput, bool& vecQuant1, bool& vecRelu1,
        LocalTensor<uint64_t>& scaleL1, LocalTensor<float>& reluL1, LocalTensor<uint64_t>& scaleFb,
        LocalTensor<float>& reluFb, LocalTensor<uint64_t>& scale1L1, LocalTensor<float>& relu1L1,
        LocalTensor<uint64_t>& scale1Fb, LocalTensor<float>& relu1Fb, bool& path0UsesPpb, bool& path1UsesPpb,
        bool& singleUbQuant, bool& ubPost, bool& ubSrcIsPath1, bool& ubVecQuant, bool& ubVecRelu, uint8_t& ubReluMode,
        bool& ubUsesPpb, LocalTensor<uint64_t>& ubScaleFb, LocalTensor<float>& ubReluFb,
        LocalTensor<uint64_t>& ubScaleL1, LocalTensor<float>& ubReluL1) const
    {
        singleUbQuant = EnableUbPost && !dualOutput && AscendC::IsSameType<OutputT, int8_t>::value;
        ubPost = EnableUbPost && FuseTypeHasAdd(GetFuseType(tiling));
        ubSrcIsPath1 = !singleUbQuant && !ubPost && UbFlowTraits5162<OutputT, Output1T, EnableUbPost>::dualUbSrcIsPath1;
        ubVecQuant = ubSrcIsPath1 ? vecQuant1 : vecQuant;
        ubVecRelu = ubSrcIsPath1 ? vecRelu1 : vecRelu;
        ubReluMode = ubSrcIsPath1 ? static_cast<uint8_t>(tiling.reluMode1) : static_cast<uint8_t>(tiling.reluMode0);
        ubUsesPpb = ubSrcIsPath1 ? path1UsesPpb : path0UsesPpb;
        ubScaleFb = ubSrcIsPath1 ? scale1Fb : scaleFb;
        ubReluFb = ubSrcIsPath1 ? relu1Fb : reluFb;
        ubScaleL1 = ubSrcIsPath1 ? scale1L1 : scaleL1;
        ubReluL1 = ubSrcIsPath1 ? relu1L1 : reluL1;
    }
};

} // namespace small_conv_5162_ub

#endif // CONV2D_SMALL_KERNEL_UB_FLOW_5162_H
