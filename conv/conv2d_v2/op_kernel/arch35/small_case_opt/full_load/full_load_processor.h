/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/**
 * FullLoadProcessor: fmap + weight fully resident in L1, scheme-driven chunk
 * loop with L0A/L0B ping-pong and a K-loop per chunk. Keeps the FULL ops-nn
 * feature set: group-axis loop (M-mode), inner-batch double buffering, N-split,
 * dual-output.
 *
 * Mode-agnostic: the M-mode / HW-mode spatial iteration (partition, group
 * loop, chunk loop, fixpipe geometry, block-window Load3D) is delegated to the
 * Scheme module, so this processor composes with either scheme.
 */
#ifndef FULL_LOAD_PROCESSOR_H
#define FULL_LOAD_PROCESSOR_H

#include "../conv2d_small_kernel_common.h"
#include "../conv2d_small_kernel_block_ctx.h"
#include "../conv2d_small_kernel_tile_ops.h"

namespace small_conv {

// ================= Group-axis preload (unified block stream) =================
// "Consume block j, prefetch block j+1" ping-pong: the next block's copy
// is issued at the block's FIRST kIter into the (pointer+1)&1 half (the
// Wait takes only the targeted half-free event fed by the previous block's
// last-kIter release Set); the release Set rides at the block's LAST kIter
// end. Single-slot prologue + initial free arms for the second halves.
// bias/scale run the serial head chain in both modes. No drain gate.
//
// Event registry (pipe, id, Set -> Wait); ids are per template instance
// and may reuse ids of NON-COEXISTING paths:
//   MTE2_MTE1: 6/7 fmap halves  (prologue / first-kIter prefetch -> unit entry)
//              3/4 weight halves (prologue / weight(g+1) -> first batch entry)
//   MTE1_MTE2: 1/5 fmap half free  (unit last kIter -> next unit's prefetch)
//              0/2 weight half free (group tail's last kIter -> next group's)
//              6/7 EVT_GROUP_L1/BIAS_DONE group chains (shared with serial)
//   MTE2_FIX: 0 = the head's scale-copy drain pair (both modes).
static constexpr event_t EVT_GP_FMAP0 = static_cast<event_t>(6);
static constexpr event_t EVT_GP_FMAP1 = static_cast<event_t>(7);
static constexpr event_t EVT_GP_W0 = static_cast<event_t>(3);
static constexpr event_t EVT_GP_W1 = static_cast<event_t>(4);
static constexpr event_t EVT_GP_FM0_FREE = static_cast<event_t>(1);
static constexpr event_t EVT_GP_FM1_FREE = static_cast<event_t>(5);
static constexpr event_t EVT_GP_W0_FREE = static_cast<event_t>(0);
static constexpr event_t EVT_GP_W1_FREE = static_cast<event_t>(2);

// Per-unit engine hooks for the preload mode (null in the serial mode).
struct GroupPfPlan {
    uint32_t batchIdx;
    bool hasFmapNext; // first kIter: prefetch the next unit's fmap half
    uint32_t fmapNextGroup;
    uint32_t fmapNextBatch;
    uint32_t fmapNextHalf;
    uint32_t fmapNextCin; // next unit's group cin, clamped to tiling.cin
    bool weightNext;      // group's first unit: prefetch weight(g+1)
    bool groupTail;       // group's last batch: weight half release
};

// Per-unit plan for the preload mode's flat (group x batch) stream.
// batchCount=1 degenerates: the fmap block IS the group window.
template <typename BlockCtx, typename TilingData>
__aicore__ inline GroupPfPlan MakeGpUnitPlan(const BlockCtx& blockCtx, const TilingData& tiling, uint32_t groupIter,
                                             uint32_t b, uint32_t batchCount, uint32_t validGroups, uint32_t totalUnits,
                                             uint32_t dbPingpong)
{
    GroupPfPlan plan;
    plan.batchIdx = b;
    const uint32_t u = groupIter * batchCount + b;
    plan.hasFmapNext = (u + 1 < totalUnits);
    if (plan.hasFmapNext) {
        if (b + 1 < batchCount) {
            plan.fmapNextGroup = groupIter;
            plan.fmapNextBatch = b + 1;
        } else {
            plan.fmapNextGroup = groupIter + 1;
            plan.fmapNextBatch = 0;
        }
        plan.fmapNextHalf = (dbPingpong + 1) & 1;
        plan.fmapNextCin = ClampGroupCinTool<BlockCtx, TilingData>()(blockCtx, tiling, plan.fmapNextGroup);
    } else {
        plan.fmapNextGroup = 0;
        plan.fmapNextBatch = 0;
        plan.fmapNextHalf = 0;
        plan.fmapNextCin = 0;
    }
    plan.weightNext = (b == 0) && (groupIter + 1 < validGroups);
    plan.groupTail = (b + 1 == batchCount);
    return plan;
}

template <typename BlockCtx, typename TilingData, typename Scheme, int8_t InnerBatchMode = 0,
          bool IsL0BFullLoad = false, typename CopyOutT = CopyOutTool<BlockCtx, TilingData>>
struct FullLoadProcessor {
    // InnerBatchMode is the tiling-key InnerBatch SEL value (defaults to
    // SINGLE): the folded mode's small per-instruction branches live here so
    // the innerbatch processor (a subclass) reuses these functions as-is.
    static constexpr bool isInnerBatchFlag = InnerBatchMode != 0;
    static constexpr bool isKernel1x1InnerBatch = InnerBatchMode ==
                                                  static_cast<int8_t>(ConvInnerBatch::KERNEL_1X1_MULTI_BATCH);
    static constexpr bool isL0BFullLoad = IsL0BFullLoad;

    using FmapT = typename BlockCtx::FmapT;
    using WeightT = typename BlockCtx::WeightT;
    using BiasT = typename BlockCtx::BiasT;
    using OutputT = typename BlockCtx::OutputT;
    using Output1T = typename BlockCtx::Output1T;
    using L0cT = typename BlockCtx::L0cT;
    static constexpr uint32_t GK0 = BlockCtx::GK0;
    static constexpr uint32_t GK0Fmap = BlockCtx::GK0Fmap;

    Scheme scheme_;
    ComputeL1LayoutTool<BlockCtx, TilingData> l1Layout_;
    SetupGmTool<BlockCtx, TilingData> setupGm_;
    SetupFmapGmBatchTool<BlockCtx, TilingData> setupFmapGmBatch_;
    LoadWeightL1Tool<BlockCtx, TilingData> loadWeight_;
    LoadBiasScaleL1Tool<BlockCtx, TilingData> loadBiasScale_;
    LoadBiasToBTTool<BlockCtx, TilingData> loadBiasToBt_;
    SetupLoad3DBaseTool<BlockCtx, TilingData, InnerBatchMode> setupLoad3d_;
    LoadAL0Tool<BlockCtx> loadAl0_;
    LoadBL0Tool<BlockCtx> loadBl0_;
    LoadBL0FullTool<BlockCtx> loadBl0Full_;
    InitMmadParamsTool<BlockCtx, TilingData> initMmadParams_;
    CopyOutT copyOut_;
    SetupWeightGmNextTool<BlockCtx, TilingData> setupWeightGmNext_;
    ClampGroupCinTool<BlockCtx, TilingData> clampGroupCin_;

    __aicore__ inline void operator()(const BlockCtx& blockCtx, const TilingData& tiling, GM_ADDR x, GM_ADDR filter,
                                      GM_ADDR bias, GM_ADDR y, const ExtendParams* ep) const
    {
        if constexpr (AscendC::IsSameType<FmapT, float>::value) {
            if (tiling.hf32Enable) {
                SetHF32Mode(tiling.hf32Enable);
                SetHF32TransMode(tiling.hf32TransMode);
            } else {
                SetHF32Mode(0);
                SetHF32TransMode(0);
            }
        }
        FmapRange blockWindow = scheme_.ResolveBlockWindow(blockCtx, tiling);
        uint32_t al1ElemPerBuf = blockWindow.curHi * blockWindow.orgWin * blockCtx.cinAligned;
        uint32_t bl1ElemCount = blockCtx.k1Total * blockCtx.n1PerCore * GN0 * GK0;

        // enableBatchDoubleBuffer: only when the complete two-buffer layout
        // (fmap x2 + weight + bias/scale/relu tails) fits in L1.
        L1Layout l1Two = l1Layout_(tiling, DOUBLE_BUFFER_NUM, al1ElemPerBuf, bl1ElemCount);
        bool enableBatchDoubleBuffer = (blockCtx.singleCoreBatch > 1) && (l1Two.endBytes <= TOTAL_L1_SIZE);
        L1Layout l1Layout = enableBatchDoubleBuffer ? l1Two : l1Layout_(tiling, 1, al1ElemPerBuf, bl1ElemCount);

        LocalTensor<FmapT> al1(TPosition::A1, 0, l1Layout.al1ElemCount);
        LocalTensor<WeightT> bl1(TPosition::B1, l1Layout.bl1OffBytes, l1Layout.bl1ElemCount);

        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        uint32_t l0pp = 0;

        // Group-axis preload (ping-pong halves): groups > 1 and both halved
        // regions fit L1. One Process flow handles both modes; the L1
        // data-loading layer is the only mode-dependent part (prologue +
        // per-unit entry waits + engine plan hooks vs the serial
        // whole-region group-head loads).
        bool preload = false;
        if (scheme_.GroupIters(blockCtx) > 1) {
            L1Layout l1Full = l1Layout_(tiling, DOUBLE_BUFFER_NUM, al1ElemPerBuf, bl1ElemCount * DOUBLE_BUFFER_NUM);
            if (l1Full.endBytes <= TOTAL_L1_SIZE) {
                preload = true;
                l1Layout = l1Full;
            }
        }
        Process(blockCtx, tiling, blockWindow, l1Layout, x, filter, bias, y, ep, enableBatchDoubleBuffer, al1, bl1,
                l0pp, preload);

        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
        WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
    }

protected:
    // Unified group-axis / inner-batch / spatial-chunk / N-tile flow for BOTH
    // L1-loading modes. The modes differ only in the L1-load layer:
    // - preload: single-slot prologue + per-unit entry waits; the engine's
    //   plan hooks drive the first-kIter prefetch / last-kIter release; the
    //   halves carry their own free events (no L1_DONE).
    // - serial: whole-region group-head loads (L1_DONE serializes the L1
    //   reuse); the batch axis picks full reload / serial swap / batch DB.
    // The bias/scale head chain and the chunk engine are shared.
    __aicore__ inline void Process(const BlockCtx& blockCtx, const TilingData& tiling, const FmapRange& blockWindow,
                                   const L1Layout& l1Layout, GM_ADDR x, GM_ADDR filter, GM_ADDR bias, GM_ADDR y,
                                   const ExtendParams* ep, bool enableBatchDoubleBuffer, LocalTensor<FmapT>& al1,
                                   LocalTensor<WeightT>& bl1, uint32_t& l0pp, bool preload) const
    {
        GM_ADDR y1 = (tiling.dualOutput != 0) ? ep->y1 : y;
        bool needLoadBias = true;
        SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
        SetFlag<HardEvent::FIX_MTE2>(EVT_GROUP_SCALE_DONE);
        if (!preload) {
            SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_L1_DONE);
        }
        // Preload unit numbering: only the tail group can be invalid.
        uint32_t validGroups = 0;
        if (preload) {
            const uint32_t groupCount = scheme_.GroupIters(blockCtx);
            if (groupCount > 0) {
                GroupPlan lastPlan = scheme_.GroupAt(blockCtx, tiling, groupCount - 1);
                validGroups = lastPlan.valid ? groupCount : groupCount - 1;
            }
        }
        const uint32_t totalUnits = validGroups * blockCtx.singleCoreBatch;
        uint32_t dbPingpong = 0;
        // Single-slot prologue (preload): block 0 + the free arms for the
        // second halves; block 1's copies ride at block 0's first kIter.
        if (preload && validGroups > 0) {
            uint32_t proCin = clampGroupCin_(blockCtx, tiling, 0);
            GlobalTensor<FmapT> fmapGm0;
            setupFmapGmBatch_(
                tiling, x, blockCtx.batchStart,
                static_cast<uint32_t>(blockCtx.groupIdx) * blockCtx.groupBlockStride * blockCtx.groupCinStep, fmapGm0);
            LocalTensor<FmapT> al1Buf0(TPosition::A1, 0, l1Layout.al1ElemCount / DOUBLE_BUFFER_NUM);
            scheme_.LoadFmapWindow(tiling, fmapGm0, al1Buf0, blockWindow.curHi, blockWindow.hiStart, blockWindow.curWi,
                                   blockWindow.wiStart, 0, proCin);
            SetFlag<HardEvent::MTE2_MTE1>(EVT_GP_FMAP0);
            GlobalTensor<WeightT> filterGm0;
            setupWeightGmNext_(blockCtx, tiling, filter, 0, filterGm0);
            LocalTensor<WeightT> bl1Half0(TPosition::B1, l1Layout.bl1OffBytes,
                                          l1Layout.bl1ElemCount / DOUBLE_BUFFER_NUM);
            loadWeight_(blockCtx, tiling, filterGm0, bl1Half0);
            SetFlag<HardEvent::MTE2_MTE1>(EVT_GP_W0);
            SetFlag<HardEvent::MTE1_MTE2>(EVT_GP_FM1_FREE); // second halves initially free
            SetFlag<HardEvent::MTE1_MTE2>(EVT_GP_W1_FREE);
        }
        for (uint32_t groupIter = 0; groupIter < scheme_.GroupIters(blockCtx); groupIter++) {
            GroupPlan groupPlan = scheme_.GroupAt(blockCtx, tiling, groupIter);
            if (!groupPlan.valid) {
                continue;
            }
            // Per-group actualCo: all downstream consumers (N loop bounds,
            // bias/scale loads, fixpipe nSize) must see this iteration's value.
            blockCtx.actualCo = groupPlan.actualCo;
            // Tail merged group: clamp the load extent to the remaining channels.
            uint32_t curGroupCin = blockCtx.groupCinStep;
            if (groupPlan.groupChanOff + blockCtx.groupCinStep > static_cast<uint32_t>(tiling.cin)) {
                curGroupCin = static_cast<uint32_t>(tiling.cin) - groupPlan.groupChanOff;
            }
            // Tail merged group: clamp the Mmad K extent likewise, or the last K blocks Mmad stale A1.
            uint32_t kTotalCur = blockCtx.kTotalFmap;
            if (curGroupCin < blockCtx.groupCinStep) {
                kTotalCur = static_cast<uint32_t>(AlignB(curGroupCin, GK0Fmap)) * tiling.kh * tiling.kw;
            }

            if (!preload) {
                WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_L1_DONE);
            }
            GlobalTensor<FmapT> fmapGm;
            GlobalTensor<WeightT> filterGm;
            GlobalTensor<BiasT> biasGm;
            GlobalTensor<OutputT> outputGm;
            GlobalTensor<Output1T> output1Gm;
            GlobalTensor<uint64_t> scale0Gm, scale1Gm;
            GlobalTensor<float> reluWeight0Gm, reluWeight1Gm;
            setupGm_(blockCtx, tiling, x, filter, bias, y, ep, groupIter, groupPlan.groupCoutOff,
                     groupPlan.groupChanOff, scheme_.OutBaseOff(blockCtx, tiling), fmapGm, filterGm, biasGm, outputGm,
                     output1Gm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);

            Load3DCtx ctx = setupLoad3d_(blockCtx, tiling, blockWindow, scheme_.BlockBasePosM(blockCtx, tiling));
            if (preload) {
                // The preload L1-load layer: flat (group x batch) unit stream.
                // Bias/scale deferred past the prologue DMAs (MTE2 overlap).
                LoadBiasScaleL1Deferred(blockCtx, tiling, biasGm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm,
                                        l1Layout);
                const uint32_t batchCount = blockCtx.singleCoreBatch;
                for (uint32_t b = 0; b < batchCount; b++) {
                    GroupPfPlan plan = MakeGpUnitPlan(blockCtx, tiling, groupIter, b, batchCount, validGroups,
                                                      totalUnits, dbPingpong);
                    // Entry waits + half views (the serial branches' shape).
                    uint32_t curBuf = dbPingpong & 1;
                    uint32_t wHalf = groupIter & 1;
                    blockCtx.curBatchIdx = blockCtx.batchStart + b;
                    WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(curBuf == 0 ? EVT_GP_FMAP0 : EVT_GP_FMAP1));
                    LocalTensor<FmapT> al1Cur(TPosition::A1, curBuf * l1Layout.al1BufBytes,
                                              l1Layout.al1ElemCount / DOUBLE_BUFFER_NUM);
                    LocalTensor<WeightT> bl1Cur(
                        TPosition::B1,
                        l1Layout.bl1OffBytes + wHalf * (l1Layout.bl1ElemCount / DOUBLE_BUFFER_NUM) * sizeof(WeightT),
                        l1Layout.bl1ElemCount / DOUBLE_BUFFER_NUM);
                    if (b == 0) {
                        WaitFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(wHalf == 0 ? EVT_GP_W0 : EVT_GP_W1));
                        LoadL0BFull(blockCtx, bl1Cur);
                    }
                    ProcessChunks(blockCtx, tiling, l1Layout, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm,
                                  kTotalCur, y, y1, x, filter, groupPlan.groupCoutOff, needLoadBias, al1Cur, bl1Cur,
                                  ctx, l0pp, blockWindow, groupIter, &plan, dbPingpong);
                    dbPingpong++;
                }
            } else if (blockCtx.singleCoreBatch <= 1) {
                scheme_.LoadFmapWindow(tiling, fmapGm, al1, blockWindow.curHi, blockWindow.hiStart, blockWindow.curWi,
                                       blockWindow.wiStart, 0, curGroupCin);
                loadWeight_(blockCtx, tiling, filterGm, bl1);
                SetFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
                WaitFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
                LoadL0BFull(blockCtx, bl1);
                LoadBiasScaleL1Deferred(blockCtx, tiling, biasGm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm,
                                        l1Layout);
                ProcessChunks(blockCtx, tiling, l1Layout, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, kTotalCur,
                              y, y1, x, filter, groupPlan.groupCoutOff, needLoadBias, al1, bl1, ctx, l0pp, blockWindow,
                              groupIter);
            } else if (!enableBatchDoubleBuffer) {
                loadWeight_(blockCtx, tiling, filterGm, bl1);
                SetFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
                WaitFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
                LoadL0BFull(blockCtx, bl1);
                for (uint32_t batchIdx = 0; batchIdx < blockCtx.singleCoreBatch; batchIdx++) {
                    blockCtx.curBatchIdx = blockCtx.batchStart + batchIdx;
                    GlobalTensor<FmapT> fmapGmB;
                    setupFmapGmBatch_(tiling, x, blockCtx.batchStart + batchIdx, groupPlan.groupChanOff, fmapGmB);
                    scheme_.LoadFmapWindow(tiling, fmapGmB, al1, blockWindow.curHi, blockWindow.hiStart,
                                           blockWindow.curWi, blockWindow.wiStart, 0, curGroupCin);
                    SetFlag<HardEvent::MTE2_MTE1>(EVT_BATCH_BUF0);
                    WaitFlag<HardEvent::MTE2_MTE1>(EVT_BATCH_BUF0);
                    if (batchIdx == 0) {
                        LoadBiasScaleL1Deferred(blockCtx, tiling, biasGm, scale0Gm, scale1Gm, reluWeight0Gm,
                                                reluWeight1Gm, l1Layout);
                    }
                    ProcessChunks(blockCtx, tiling, l1Layout, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm,
                                  kTotalCur, y, y1, x, filter, groupPlan.groupCoutOff, needLoadBias, al1, bl1, ctx,
                                  l0pp, blockWindow, groupIter);
                    if (batchIdx + 1 < blockCtx.singleCoreBatch) {
                        SetFlag<HardEvent::MTE1_MTE2>(EVT_BATCH_BUF0);
                        WaitFlag<HardEvent::MTE1_MTE2>(EVT_BATCH_BUF0);
                    }
                }
            } else {
                loadWeight_(blockCtx, tiling, filterGm, bl1);
                SetFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
                WaitFlag<HardEvent::MTE2_MTE1>(EVT_MTE2_DONE);
                LoadL0BFull(blockCtx, bl1);
                uint32_t al1ElemPerBuf = l1Layout.al1ElemCount / DOUBLE_BUFFER_NUM;
                // batch-DB: the next batch's fmap streams into the alternate
                // half while the current one computes.
                {
                    GlobalTensor<FmapT> fmapGm0;
                    setupFmapGmBatch_(tiling, x, blockCtx.batchStart, groupPlan.groupChanOff, fmapGm0);
                    LocalTensor<FmapT> al1Buf0(TPosition::A1, 0, al1ElemPerBuf);
                    scheme_.LoadFmapWindow(tiling, fmapGm0, al1Buf0, blockWindow.curHi, blockWindow.hiStart,
                                           blockWindow.curWi, blockWindow.wiStart, 0, curGroupCin);
                }
                SetFlag<HardEvent::MTE2_MTE1>(EVT_BATCH_BUF0);
                // Before the loop: the MTE2_FIX arm must not cover the next batch's fmap prefetch issued inside.
                LoadBiasScaleL1Deferred(blockCtx, tiling, biasGm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm,
                                        l1Layout);
                for (uint32_t batchIdx = 0; batchIdx < blockCtx.singleCoreBatch; batchIdx++) {
                    blockCtx.curBatchIdx = blockCtx.batchStart + batchIdx;
                    uint32_t curBuf = batchIdx & 1;
                    uint32_t nextBuf = 1 - curBuf;
                    if (batchIdx + 1 < blockCtx.singleCoreBatch) {
                        GlobalTensor<FmapT> fmapGmN;
                        setupFmapGmBatch_(tiling, x, blockCtx.batchStart + batchIdx + 1, groupPlan.groupChanOff,
                                          fmapGmN);
                        if (batchIdx > 0) {
                            WaitFlag<HardEvent::MTE1_MTE2>(nextBuf ? EVT_BATCH_BUF1 : EVT_BATCH_BUF0);
                        }
                        LocalTensor<FmapT> al1Next(TPosition::A1, nextBuf * l1Layout.al1BufBytes, al1ElemPerBuf);
                        scheme_.LoadFmapWindow(tiling, fmapGmN, al1Next, blockWindow.curHi, blockWindow.hiStart,
                                               blockWindow.curWi, blockWindow.wiStart, 0, curGroupCin);
                        SetFlag<HardEvent::MTE2_MTE1>(nextBuf ? EVT_BATCH_BUF1 : EVT_BATCH_BUF0);
                    }
                    WaitFlag<HardEvent::MTE2_MTE1>(curBuf ? EVT_BATCH_BUF1 : EVT_BATCH_BUF0);
                    LocalTensor<FmapT> al1Cur(TPosition::A1, curBuf * l1Layout.al1BufBytes, al1ElemPerBuf);
                    ProcessChunks(blockCtx, tiling, l1Layout, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm,
                                  kTotalCur, y, y1, x, filter, groupPlan.groupCoutOff, needLoadBias, al1Cur, bl1, ctx,
                                  l0pp, blockWindow, groupIter);
                    if (batchIdx + DOUBLE_BUFFER_NUM < blockCtx.singleCoreBatch) {
                        SetFlag<HardEvent::MTE1_MTE2>(curBuf ? EVT_BATCH_BUF1 : EVT_BATCH_BUF0);
                    }
                }
            }
            if (tiling.hasBias && tiling.nL0 < tiling.nBL1) {
                SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
            }
            needLoadBias = true;
            if (!preload) {
                SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_L1_DONE);
            }
            SetFlag<HardEvent::FIX_MTE2>(EVT_GROUP_SCALE_DONE);
        }
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
        if (!preload) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_L1_DONE);
        }
        WaitFlag<HardEvent::FIX_MTE2>(EVT_GROUP_SCALE_DONE);
    }

    // Runs after the group's fmap/weight DMAs; FIX_MTE2 guards the single-buffered scale/relu L1 (read by Fixpipe).
    __aicore__ inline void LoadBiasScaleL1Deferred(const BlockCtx& blockCtx, const TilingData& tiling,
                                                   const GlobalTensor<BiasT>& biasGm,
                                                   const GlobalTensor<uint64_t>& scale0Gm,
                                                   const GlobalTensor<uint64_t>& scale1Gm,
                                                   const GlobalTensor<float>& reluWeight0Gm,
                                                   const GlobalTensor<float>& reluWeight1Gm,
                                                   const L1Layout& l1Layout) const
    {
        if (tiling.hasBias) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
        }
        WaitFlag<HardEvent::FIX_MTE2>(EVT_GROUP_SCALE_DONE);
        loadBiasScale_(blockCtx, tiling, biasGm, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm, l1Layout);
        SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
        WaitFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
    }

    // The copy overwrites both L0B ping-pong halves: drain and re-arm the two M_MTE1 tokens.
    // SetFlag/WaitFlag kept: the K-loop-spanning token protocol is not expressible as section-scoped Lock/Unlock.
    __aicore__ inline void LoadL0BFull(const BlockCtx& blockCtx, LocalTensor<WeightT>& bl1) const
    {
        if constexpr (isL0BFullLoad) {
            WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
            WaitFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
            LocalTensor<WeightT> bl0Full(TPosition::B2, 0, BlockCtx::BL0_FULL_ELEMS);
            loadBl0Full_(blockCtx, bl0Full, bl1);
            SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(0));
            SetFlag<HardEvent::M_MTE1>(static_cast<event_t>(1));
        }
    }

    // K-loop: accumulates one output chunk over all K0 blocks.
    __aicore__ inline void MmadAccumulateTile(const BlockCtx& blockCtx, const TilingData& tiling,
                                              LocalTensor<FmapT>& al1, LocalTensor<WeightT>& bl1,
                                              LocalTensor<L0cT>& cl0, uint32_t curM, uint32_t curMAlign, uint32_t mmadN,
                                              uint32_t kTotalCur, const Load3DCtx& ctx, const L1Layout& l1Layout,
                                              bool& needLoadBias, uint32_t nOff, uint32_t curN, uint32_t& l0pp) const
    {
        const uint32_t kL0Chunk = tiling.kL0;
        uint32_t kL0MaxIter = static_cast<uint32_t>(CeilDiv(kTotalCur, kL0Chunk));
        MmadParams mmadParams;
        const uint32_t innerBatch = isInnerBatchFlag ? blockCtx.curInnerBatch : 1;
        initMmadParams_(tiling, mmadParams, isKernel1x1InnerBatch ? curM : curMAlign, mmadN, innerBatch,
                        isKernel1x1InnerBatch);
        if (isInnerBatchFlag) {
            // Legacy parity: the folded flow disables the L0C unit-flag state
            // machine; the M<->FIX handshake in ProcessChunks serializes L0C.
            mmadParams.unitFlag = UNIT_FLAG_DISABLE;
            if (!isKernel1x1InnerBatch) {
                mmadParams.m = curMAlign; // MULTI: per-map m, Mmad loops per map
            }
        }
        const bool isNSplit = tiling.nL0 < tiling.nBL1;
        for (uint32_t kl0 = 0; kl0 < kL0MaxIter; kl0++) {
            uint32_t kOff = kl0 * kL0Chunk;
            uint32_t curK = kL0Chunk;
            uint32_t curKAL0 = kL0Chunk;
            if (kl0 == kL0MaxIter - 1) {
                curKAL0 = kTotalCur % kL0Chunk;
                curKAL0 = (curKAL0 == 0) ? kL0Chunk : curKAL0;
                curK = static_cast<uint32_t>(AlignB(curKAL0, GK0));
            }
            uint32_t buf = l0pp & 1;
            event_t ev = static_cast<event_t>(buf);
            LocalTensor<FmapT> al0(TPosition::A2, buf * AL0_BUF_BYTES, BlockCtx::AL0_BUF_ELEMS);
            uint32_t bl0OffBytes;
            uint32_t bl0Elems;
            if constexpr (isL0BFullLoad) {
                uint32_t bl0Off = L0BFullChunkOffset(blockCtx, kOff);
                bl0OffBytes = bl0Off * sizeof(WeightT);
                bl0Elems = BlockCtx::BL0_FULL_ELEMS - bl0Off;
            } else {
                bl0OffBytes = buf * BL0_BUF_BYTES;
                bl0Elems = BlockCtx::BL0_BUF_ELEMS;
            }
            LocalTensor<WeightT> bl0(TPosition::B2, bl0OffBytes, bl0Elems);

            WaitFlag<HardEvent::M_MTE1>(ev);
            if (isInnerBatchFlag && !isKernel1x1InnerBatch) {
                // MULTI: load each map's chunk into its own L0A slice (the
                // host's L0A budget sized the buffer for innerBatch*mL0*kL0).
                uint32_t srcBatchStride = curMAlign * tiling.kL0;
                uint32_t mapAl1Elems = l1Layout.al1ElemCount / static_cast<uint32_t>(tiling.innerBatch);
                for (uint32_t b = 0; b < innerBatch; b++) {
                    loadAl0_(al1[b * mapAl1Elems], al0[b * srcBatchStride], kOff, curKAL0, ctx);
                }
            } else {
                loadAl0_(al1, al0, kOff, curKAL0, ctx);
            }
            if constexpr (!isL0BFullLoad) {
                loadBl0_(blockCtx, bl0, bl1, kOff, curK, nOff, mmadN);
            }
            if (tiling.hasBias) {
                if (needLoadBias) {
                    WaitFlag<HardEvent::MTE2_MTE1>(EVT_BIAS_DONE);
                }
                if (kl0 == 0 && (needLoadBias || isNSplit)) {
                    loadBiasToBt_(tiling, l1Layout, nOff, curN);
                    if (needLoadBias && !isNSplit) {
                        SetFlag<HardEvent::MTE1_MTE2>(EVT_GROUP_BIAS_DONE);
                    }
                }
            }
            needLoadBias = false;
            SetFlag<HardEvent::MTE1_M>(ev);
            WaitFlag<HardEvent::MTE1_M>(ev);

            mmadParams.k = curKAL0;
            if (isInnerBatchFlag) {
                if constexpr (isKernel1x1InnerBatch) {
                    Mmad(cl0, al0, bl0, mmadParams); // one Mmad on the merged matrix
                } else {
                    uint32_t srcBatchStride = curMAlign * tiling.kL0;
                    uint32_t dstBatchStride = curMAlign * mmadParams.n;
                    for (uint32_t b = 0; b < innerBatch; b++) {
                        Mmad(cl0[b * dstBatchStride], al0[b * srcBatchStride], bl0, mmadParams);
                    }
                }
            } else {
                mmadParams.unitFlag = (kl0 == kL0MaxIter - 1) ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
                Mmad(cl0, al0, bl0, mmadParams);
            }
            mmadParams.cmatrixInitVal = false;
            mmadParams.cmatrixSource = false;
            SetFlag<HardEvent::M_MTE1>(ev);
            l0pp++;
        }
    }

    // The shared chunk engine: serial passes plan = nullptr; the preload mode
    // passes the per-unit plan (first-kIter prefetch / last-kIter release
    // hooks). The fold branches and bias/scale gates run in both modes.
    __aicore__ inline void ProcessChunks(const BlockCtx& blockCtx, const TilingData& tiling, const L1Layout& l1Layout,
                                         GlobalTensor<uint64_t>& scale0Gm, GlobalTensor<uint64_t>& scale1Gm,
                                         GlobalTensor<float>& reluWeight0Gm, GlobalTensor<float>& reluWeight1Gm,
                                         uint32_t kTotalCur, GM_ADDR y, GM_ADDR y1, GM_ADDR x, GM_ADDR filter,
                                         uint32_t groupCoutOff, bool& needLoadBias, LocalTensor<FmapT>& al1,
                                         LocalTensor<WeightT>& bl1, Load3DCtx& ctx, uint32_t& l0pp,
                                         const FmapRange& blockWindow, uint32_t groupIter,
                                         const GroupPfPlan* plan = nullptr, uint32_t dbPingpong = 0) const
    {
        const uint32_t al1ElemPerBuf = l1Layout.al1ElemCount / DOUBLE_BUFFER_NUM;
        const uint32_t bl1HalfElems = l1Layout.bl1ElemCount / DOUBLE_BUFFER_NUM;
        const uint32_t bl1HalfBytes = bl1HalfElems * sizeof(WeightT);
        typename Scheme::ChunkIter chunkIter;
        SpatialChunk chunk;
        bool firstChunk = true;
        for (bool more = scheme_.ChunkFirst(blockCtx, tiling, chunkIter, chunk); more;
             more = scheme_.ChunkNext(blockCtx, tiling, chunkIter, chunk)) {
            // The block window stays resident in L1; the chunk selects its
            // output range via the block-window-relative POSM. The 1x1 fold
            // mode spans all maps in M with one window.
            if (isKernel1x1InnerBatch) {
                uint32_t mExtension = blockCtx.curInnerBatch * chunk.curM;
                ctx.xmTmp = ((static_cast<uint64_t>(AlignB(mExtension, GM0)) & MASK_16) << MSTEP_OFFSET) |
                            ((static_cast<uint64_t>(chunk.blockWinPosM) & MASK_16) << POSM_OFFSET);
                SetLoadDataRepeatWithStride(
                    LoadDataRepeatParamWithStride(0, 1, 0, static_cast<uint16_t>(AlignB(mExtension, GM0) / GM0)));
            } else {
                ctx.xmTmp = ((static_cast<uint64_t>(chunk.curMAlign) & MASK_16) << MSTEP_OFFSET) |
                            ((static_cast<uint64_t>(chunk.blockWinPosM) & MASK_16) << POSM_OFFSET);
                SetLoadDataRepeatWithStride(
                    LoadDataRepeatParamWithStride(0, 1, 0, static_cast<uint16_t>(chunk.curMAlign / GM0)));
            }

            // One fixpipe writes all maps of the fold group; fpDstDnStride:
            // NCHW = hwOut * effectiveCout, NHWC = hwOut.
            uint32_t fpDnNum = chunk.fpDnNum;
            uint32_t fpDstDnStride = chunk.fpDstDnStride;
            if (isInnerBatchFlag) {
                uint64_t hwOut = static_cast<uint64_t>(tiling.hout) * tiling.wout;
                uint64_t effectiveCout = (tiling.strideWriteDstStride != 0) ? tiling.total_shape_cout : tiling.cout;
                fpDnNum = blockCtx.curInnerBatch;
                fpDstDnStride = BlockCtx::isNHWCout ? static_cast<uint32_t>(hwOut) :
                                                      static_cast<uint32_t>(hwOut * effectiveCout);
            }

            typename Scheme::ChunkIter peekIter = chunkIter;
            ChunkPeek peek;
            const bool lastChunk = !scheme_.PeekNextWindow(blockCtx, tiling, peekIter, peek);
            bool firstN = true;
            if (needLoadBias) {
                SetFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
                WaitFlag<HardEvent::MTE2_FIX>(static_cast<event_t>(0));
            }
            for (uint32_t nOff = 0; nOff < blockCtx.actualCo; nOff += tiling.nL0) {
                uint32_t curN = tiling.nL0;
                if (nOff + curN > blockCtx.actualCo)
                    curN = blockCtx.actualCo - nOff;
                uint32_t curMmadN = static_cast<uint32_t>(AlignB(curN, GN0));
                LocalTensor<L0cT> cl0(TPosition::CO1, 0, BlockCtx::L0C_ELEMS);

                // (1) The block's FIRST kIter (preload): prefetch the next
                // blocks into the (pointer+1)&1 halves -- targeted half-free
                // Waits only, so the copies hide behind this block's compute.
                if (plan != nullptr && firstChunk && firstN) {
                    if (plan->hasFmapNext) {
                        WaitFlag<HardEvent::MTE1_MTE2>(
                            static_cast<event_t>(plan->fmapNextHalf == 0 ? EVT_GP_FM0_FREE : EVT_GP_FM1_FREE));
                        uint64_t chanOffNext = (static_cast<uint64_t>(blockCtx.groupIdx) * blockCtx.groupBlockStride +
                                                plan->fmapNextGroup) *
                                               blockCtx.groupCinStep;
                        GlobalTensor<FmapT> fmapGmNext;
                        setupFmapGmBatch_(tiling, x, blockCtx.batchStart + plan->fmapNextBatch,
                                          static_cast<uint32_t>(chanOffNext), fmapGmNext);
                        LocalTensor<FmapT> al1Next(TPosition::A1, plan->fmapNextHalf * l1Layout.al1BufBytes,
                                                   al1ElemPerBuf);
                        scheme_.LoadFmapWindow(tiling, fmapGmNext, al1Next, blockWindow.curHi, blockWindow.hiStart,
                                               blockWindow.curWi, blockWindow.wiStart, 0, plan->fmapNextCin);
                        SetFlag<HardEvent::MTE2_MTE1>(
                            static_cast<event_t>(plan->fmapNextHalf == 0 ? EVT_GP_FMAP0 : EVT_GP_FMAP1));
                    }
                    if (plan->weightNext) {
                        const uint32_t wNextHalf = (groupIter + 1) & 1;
                        WaitFlag<HardEvent::MTE1_MTE2>(
                            static_cast<event_t>(wNextHalf == 0 ? EVT_GP_W0_FREE : EVT_GP_W1_FREE));
                        GlobalTensor<WeightT> filterGmNext;
                        setupWeightGmNext_(blockCtx, tiling, filter, groupIter + 1, filterGmNext);
                        LocalTensor<WeightT> bl1Next(TPosition::B1, l1Layout.bl1OffBytes + wNextHalf * bl1HalfBytes,
                                                     bl1HalfElems);
                        loadWeight_(blockCtx, tiling, filterGmNext, bl1Next);
                        SetFlag<HardEvent::MTE2_MTE1>(static_cast<event_t>(wNextHalf == 0 ? EVT_GP_W0 : EVT_GP_W1));
                    }
                }

                // Fold mode: single L0C buffer serialized by the M<->FIX handshake.
                if (isInnerBatchFlag) {
                    WaitFlag<HardEvent::FIX_M>(EVT_CL0_DONE);
                }
                MmadAccumulateTile(blockCtx, tiling, al1, bl1, cl0, chunk.curM, chunk.curMAlign, curMmadN, kTotalCur,
                                   ctx, l1Layout, needLoadBias, nOff, curN, l0pp);

                // (3) The block's LAST kIter end (preload): release the halves
                // (the Sets post once the final L0 loads retire). The weight
                // half only at the group's last unit (readers span the group).
                const bool lastN = (nOff + tiling.nL0 >= blockCtx.actualCo);
                if (plan != nullptr && lastChunk && lastN) {
                    SetFlag<HardEvent::MTE1_MTE2>(
                        static_cast<event_t>((dbPingpong & 1) == 0 ? EVT_GP_FM0_FREE : EVT_GP_FM1_FREE));
                    if (plan->groupTail) {
                        SetFlag<HardEvent::MTE1_MTE2>(
                            static_cast<event_t>((groupIter & 1) == 0 ? EVT_GP_W0_FREE : EVT_GP_W1_FREE));
                    }
                }
                if (isInnerBatchFlag) {
                    SetFlag<HardEvent::M_FIX>(EVT_CL0_DONE);
                    WaitFlag<HardEvent::M_FIX>(EVT_CL0_DONE);
                }
                copyOut_.template DoCopyOut<OutputT, 0>(blockCtx, tiling, y, cl0, l1Layout, chunk.outOff, chunk.fpMSize,
                                                        chunk.curMAlign, curN, fpDnNum, fpDstDnStride, nOff,
                                                        groupCoutOff, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
                if (tiling.dualOutput) {
                    copyOut_.template DoCopyOut<Output1T, 1>(
                        blockCtx, tiling, y1, cl0, l1Layout, chunk.outOff, chunk.fpMSize, chunk.curMAlign, curN,
                        fpDnNum, fpDstDnStride, nOff, groupCoutOff, scale0Gm, scale1Gm, reluWeight0Gm, reluWeight1Gm);
                }
                if (isInnerBatchFlag) {
                    SetFlag<HardEvent::FIX_M>(EVT_CL0_DONE);
                }
                firstN = false;
            }
            firstChunk = false;
        }
    }
};

} // namespace small_conv

#endif // FULL_LOAD_PROCESSOR_H
