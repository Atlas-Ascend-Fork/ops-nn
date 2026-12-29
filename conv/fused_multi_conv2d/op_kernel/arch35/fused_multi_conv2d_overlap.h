/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FUSED_MULTI_CONV2D_OVERLAP_H
#define FUSED_MULTI_CONV2D_OVERLAP_H

// 跨 band 层间重叠执行器。conv1 band N+1 与 conv2 band N 并行，
// mid 区双缓冲（band 级 ping-pong）消除层间数据冒险。标量入队序：
//   [conv1_band0] [conv1_band1 + conv2_band0] [conv1_band2 + conv2_band1] ... [conv2_last]
// M 队列内 conv1 和 conv2 的 MMAD 顺序排列，FIX 队列内两者的 fixpipe 交错，
// conv1 的 fixpipe（写 mid[B]）与 conv2 的 fixpipe（写 GM）天然并行。
// 仅适用 mid 区可双缓冲（L1 预算内）的用例，host 侧 tiling 决定路由（key 256+）。
//
// 本文件与 impl.h（KernelExecutor）完全独立，不引入其任何定义；
// 仅依赖公共工具（tensorutils/common/geometry）。
//
// 第二轮修复（第一轮见 10c7ee6a38）：
// 块 0 预装：K 循环前插入 preamble（原 K 循环只预装 k+1，块 0 从未装载）
// Bias 全链路：构造函数存 GM 张量、InitLocalTensors 建 L1 视图、Bootstrap 装
//       表到 BT、首 K 块用 MMAD_BIAS（Conv1/Conv2 同理）
// int8 requant 路径：StoreIntermediate/StoreOutput 按 C::NEEDS_Q1_TABLE /
//       NEEDS_DEQ_TABLE / MID_IS_FP16 分支（VREQ8/VDEQF16/DEQF16 三路）
// fixShift 门控：按 C::CONV1_USES_FIX_SHIFT / CONV2_USES_FIX_SHIFT /
//       MID_IS_FP16 链式条件，用 FIX_SHIFT_LEN_A16W16 常量
#include "fused_multi_conv2d_tensorutils.h"
#include "fused_multi_conv2d_geometry.h"
#include "fused_multi_conv2d_common.h"

namespace FusedMultiConv2d {

namespace Geom = FusedMultiConv2dShape;
using FusedMultiConv2dShape::Align;
using FusedMultiConv2dShape::CeilDiv;
using FusedMultiConv2dShape::FIX_SHIFT_LEN_A16W16;
using FusedMultiConv2dShape::MaxI;
using FusedMultiConv2dShape::MinI;

// overlap 路径事件编号（独立于 impl.h 的 EVID，仅用各方向 3..7 避开预置区）
constexpr event_t OVL_L0A_FREE_A = (event_t)3, OVL_L0A_FREE_B = (event_t)4;
constexpr event_t OVL_L0B_FREE_A = (event_t)5, OVL_L0B_FREE_B = (event_t)6;
constexpr event_t OVL_L0A_RDY_A = (event_t)3, OVL_L0A_RDY_B = (event_t)4;
constexpr event_t OVL_L0B_RDY_A = (event_t)5, OVL_L0B_RDY_B = (event_t)6;
constexpr event_t OVL_MID_RDY_A = (event_t)0, OVL_MID_RDY_B = (event_t)1;
constexpr event_t OVL_MID_FREE_A = (event_t)0, OVL_MID_FREE_B = (event_t)1;
// fm 双缓冲 A/B 许可与就绪。
constexpr event_t OVL_INPUT_FREE_A = (event_t)0, OVL_INPUT_FREE_B = (event_t)1;
constexpr event_t OVL_INPUT_RDY_A = (event_t)1, OVL_INPUT_RDY_B = (event_t)2;
constexpr event_t OVL_W_LANDED = (event_t)0;
constexpr event_t OVL_BT_RDY = (event_t)7;
// 小权重 resident-both 整权 L0NZ2NZ 一次同步（Bootstrap 消费 BT_RDY 后复用 7）。
constexpr event_t OVL_WHOLE_RDY = (event_t)7;
// ring 权重流事件（就绪 / 空闲）。
constexpr event_t OVL_W1_RDY_A = (event_t)3, OVL_W1_RDY_B = (event_t)4;
constexpr event_t OVL_W2_RDY_A = (event_t)5, OVL_W2_RDY_B = (event_t)6;
constexpr event_t OVL_W1_FREE_A = (event_t)2, OVL_W1_FREE_B = (event_t)3;
constexpr event_t OVL_W2_FREE_A = (event_t)4, OVL_W2_FREE_B = (event_t)5;

// overlap 执行器：模板参选择权重整套落位或环形逐段补装。
template <typename C, bool W1_RING = false, bool W2_RING = false, typename TilingT = FusedMultiConv2dTilingData,
          bool REUSE = false>
class OverlapExecutor {
    using FmT = typename C::FmT;
    using WtT = typename C::WtT;
    using MidT = typename C::MidT;
    using OutT = typename C::OutT;
    using AccT = typename C::AccT;
    using BiasT = typename C::BiasT;
    static constexpr int WEIGHT_BYTES = C::WEIGHT_ELEM_BYTES;
    static constexpr int MMAD_M0 = 16;

    const TilingT& tiling;
    GlobalTensor<FmT> inputGlobal;
    GlobalTensor<WtT> weight1Global;
    GlobalTensor<BiasT> bias1Global;
    GlobalTensor<WtT> weight2Global;
    GlobalTensor<BiasT> bias2Global;
    GlobalTensor<uint64_t> dequant2Global;
    GlobalTensor<uint64_t> quant1Global;
    GlobalTensor<uint64_t> quant2Global;
    GlobalTensor<OutT> outputGlobal;
    LocalTensor<FmT> inputL1[2];
    int fmDouble = 0;
    LocalTensor<MidT> midL1[2];
    LocalTensor<WtT> weight1L1;
    LocalTensor<WtT> weight2L1;
    LocalTensor<BiasT> bias1L1;
    LocalTensor<BiasT> bias2L1;
    LocalTensor<uint64_t> dequant2L1;
    LocalTensor<uint64_t> quant1L1;
    LocalTensor<uint64_t> quant2L1;
    LocalTensor<WtT> weightL0B;
    LocalTensor<AccT> accumulatorL0C;
    DBuff<FmT, TPosition::A2> inputL0A;
    DBuff<MidT, TPosition::A2> midL0A;
    DBuff<int32_t, TPosition::C2> biasTable; // BT恒为int32定标表
    Load3DCtx<FmT> load3dCtx1;
    Load3DCtx<MidT> load3dCtx2;
    int alignedCout1;
    int alignedCout2;
    // 逐块权重 L1→L0B 参数按层恒定，InitGeometry 预算一次，热循环复用免除/取整。
    LoadData2DParamsV2 w1TileNz_;
    LoadData2DParamsV2 w2TileNz_;
    int fixShiftIn1;
    int fixShiftIn2;
    int fixShiftOut1;
    int fixShiftOut2;
    int biasShift1;
    int biasShift2;
    int midStride;
    // op 不变列几何（InitGeometry 一次算好，MakeBand 每 band 仅赋值）。
    int colWSub_ = 0;
    int colWIn_ = 0;
    int colPadL1_ = 0;
    int colPadR1_ = 0;
    int colPadL2_ = 0;
    int colPadR2_ = 0;
    // interior band 不变量：新行所需输入行数（stride1*(midRows-1)+kh1）。
    int intReqRows_ = 0;
    // L0B 槽位常量化，避免热循环每块重判 l0bSlotElems。
    bool hasSlot1_ = false;
    bool hasSlot2_ = false;
    int fixPingpong = 0;
    int taskBegin;
    int taskEnd;
    int l0SlotParity = 0;
    // ring 权重流记账（已发射 / 已释放 / 总段数）。
    int w1StreamSent = 0;
    int w1SegCursor = 0;
    int w1StreamTotal = 0;
    int w2StreamSent = 0;
    int w2SegCursor = 0;
    int w2StreamTotal = 0;
    // 当前 band 首段的全局序号（环槽奇偶按全局段序推进）。
    int w1SegBase = 0;
    int w2SegBase = 0;
    // landed（整权 L1、非 ring、非 resWeight_）：首装不一次灌满整 L1，改先搬 0/1 段、首 band 起逐段
    // 预取补齐、装一次即整层常驻复用。w*LandNext=下一个待搬段，w*CurSeg=已就绪到的段，w*FirstPass 仅在首 tile 生效。
    int w1LandNext = 0;
    int w1CurSeg = -1;
    int w2LandNext = 0;
    int w2CurSeg = -1;
    bool w1FirstPass = true;
    bool w2FirstPass = true;

    // b.batch 仅 REUSE 实例存在（复用路径把 taskIdx/nchunk 在 MakeBand 算一次、下游复用）。
    // 非复用用空基类（EBO 零字节），令 BandCtx 布局与库上完全一致，确保 256 逐字节不变。
    template <bool B, typename T, typename F>
    struct Fc2dBatchPick {
        using type = T;
    };
    template <typename T, typename F>
    struct Fc2dBatchPick<false, T, F> {
        using type = F;
    };
    struct Fc2dBatchOn {
        int batch;
    };
    struct Fc2dBatchOff {};

    struct BandCtx : Fc2dBatchPick<REUSE, Fc2dBatchOn, Fc2dBatchOff>::type {
        int outRow0, aMid, midReal, padT2, padB2;
        int xRow0, padT1, xRows, padB1;
        int padL1, padR1, padL2, padR2;
        int wSub, wIn, xCol0, conv1MPerBand;
        int conv1TileN, conv1TileBase, conv1TileExtra;
        int conv2TileN, conv2TileBase, conv2TileExtra;
    } bandCtx[2];
    // L0B 统一槽跨距：两层取较大者，避免层间覆写。
    int l0bSlotStride = 0;
    // resident-both：两层整套权重同时常驻 L0B（chunks 均为 1），K 循环按偏移 MMAD、不重搬。
    bool resWeight_ = false;
    // resident-both 小权重/小空间：整权一次 GM2L1 + 一次 L0NZ2NZ，不做切块流式首装。
    bool w1WholeLoad_ = false;
    bool w2WholeLoad_ = false;

public:
    __aicore__ inline OverlapExecutor(GM_ADDR x, GM_ADDR w1, GM_ADDR b1, GM_ADDR w2, GM_ADDR b2, GM_ADDR dq2,
                                      GM_ADDR q1, GM_ADDR q2, GM_ADDR y, const TilingT& tilingData)
        : tiling(tilingData)
    {
        inputGlobal.SetGlobalBuffer((__gm__ FmT*)x);
        weight1Global.SetGlobalBuffer((__gm__ WtT*)w1);
        bias1Global.SetGlobalBuffer((__gm__ BiasT*)b1);
        weight2Global.SetGlobalBuffer((__gm__ WtT*)w2);
        bias2Global.SetGlobalBuffer((__gm__ BiasT*)b2);
        dequant2Global.SetGlobalBuffer((__gm__ uint64_t*)dq2);
        quant1Global.SetGlobalBuffer((__gm__ uint64_t*)q1);
        quant2Global.SetGlobalBuffer((__gm__ uint64_t*)q2);
        outputGlobal.SetGlobalBuffer((__gm__ OutT*)y);
        InitGeometry();
        InitLocalTensors();
        SeedEventLicenses();
    }

    __aicore__ inline void Run()
    {
        InitTaskRange();
        if (taskBegin >= taskEnd) {
            return;
        }
        if constexpr (REUSE) {
            // ring 权重须在 Bootstrap 预装前备好段数（增量 band 的 M 块更少）。
            ComputeReuseStreamTotals();
        }
        Bootstrap();
        if constexpr (REUSE) {
            RunReuse();
            return;
        }
        // ring 层总段数 = 每 band 全部 M 块 × 每块 K 段。
        // conv2 的 M 块数按 band 恒定（host 预计算 conv2TileN），直接乘任务数，免逐 band MakeBand；
        //    conv1 因首/尾边界 band 的 tileN 与 interior 不同仍须扫一遍（MakeBand 已精简）。
        if constexpr (W1_RING || W2_RING) {
            if constexpr (W1_RING) {
                BandCtx probe;
                for (int task = taskBegin; task < taskEnd; ++task) {
                    MakeBand(task, probe);
                    w1StreamTotal += probe.conv1TileN * (int)tiling.l0bChunks1;
                }
            }
            if constexpr (W2_RING) {
                if ((int)tiling.conv2TileN > 0) {
                    w2StreamTotal = (taskEnd - taskBegin) * (int)tiling.conv2TileN * (int)tiling.l0bChunks2;
                } else {
                    BandCtx probe;
                    for (int task = taskBegin; task < taskEnd; ++task) {
                        MakeBand(task, probe);
                        w2StreamTotal += probe.conv2TileN * (int)tiling.l0bChunks2;
                    }
                }
            }
        }

        MakeBand(taskBegin, bandCtx[0]);
        LoadFmap(taskBegin, bandCtx[0], 0);
        Conv1Band(taskBegin, bandCtx[0], 0, 0);
        fixPingpong++;

        for (int task = taskBegin + 1; task < taskEnd; ++task) {
            const int slot = fixPingpong & 1;
            // fm 双缓冲：band 粒度窗口带 fmSlot 轮换；单缓冲恒 0。
            const int fmSlot = fmDouble != 0 ? slot : 0;
            MakeBand(task, bandCtx[slot]);
            LoadFmap(task, bandCtx[slot], fmSlot);
            Conv1Band(task, bandCtx[slot], slot, fmSlot);
            Conv2Band(task - 1, bandCtx[slot ^ 1], slot ^ 1);
            fixPingpong++;
        }

        const int lastSlot = (fixPingpong - 1) & 1;
        Conv2Band(taskEnd - 1, bandCtx[lastSlot], lastSlot);
    }

    // ---- mid halo 复用：单 band 布局描述 ----
    struct ReuseDesc {
        BandCtx b;
        int mStartBase;
        int mTotal;
        int storeStride;
        int dstShift;
        int mOffset;
        int l1H;
        int ringStart; // 本 band conv2 窗口在 mid 环中的起始行（整窗重算为 0，增量为 delta）
        bool usePads;
        bool interior;
    };

    // 复用路径按 band 轮换 fm 槽（fm 双缓冲时），使下一 band 的 fm 装载与本 band conv1 的 MMAD 重叠。
    __aicore__ inline int FmSlotFor(int task) { return (fmDouble != 0) ? ((task - taskBegin) & 1) : 0; }

    __aicore__ inline bool IsInteriorBand(int task)
    {
        // 仅用 rowBand 判定，免整跑 MakeBand；与原定义（padT2==padB2==0 且 midReal==midRows）逐位等价：
        // padT2==0 ⟺ rawMidRow>=0；midReal==midRows ⟺ ho1-rawMidRow>=midRows（此时 padB2 自动为 0）。
        const int rowBand = task % (int)tiling.nchunk;
        const int rawMidRow = (int)tiling.stride2 * (int)tiling.hb * rowBand - (int)tiling.padH2;
        return rawMidRow >= 0 && (int)tiling.ho1 - rawMidRow >= (int)tiling.midRows;
    }

    // 依据 groupStart/needFull/groupBatch 顺序推进，计算一个 band 的复用布局。
    // groupBatch 跟踪上一 band 所属 batch：跨 batch 时 mid 行号从 0 重新开始，必须强制整窗重算，
    // 否则 delta 可能非负而被误判为增量（沿用上一 batch 的残留 mid 行，结果随 L1 残留变化）。
    __aicore__ inline void ComputeReuseDesc(int task, ReuseDesc& reuseDesc, int& groupStart, bool& needFull,
                                            int& groupBatch)
    {
        const int advance = (int)tiling.stride2 * (int)tiling.hb;
        const int capRows = (int)tiling.midRows * (int)tiling.midBufferCount;
        const int batch = task / (int)tiling.nchunk;
        const bool newBatch = (batch != groupBatch);
        groupBatch = batch;
        MakeBand(task, reuseDesc.b);
        reuseDesc.mStartBase = 0;
        reuseDesc.mTotal = 0;
        reuseDesc.storeStride = 0;
        reuseDesc.dstShift = 0;
        reuseDesc.mOffset = 0;
        reuseDesc.l1H = 0;
        reuseDesc.ringStart = 0;
        reuseDesc.usePads = false;
        reuseDesc.interior = (reuseDesc.b.padT2 == 0) && (reuseDesc.b.padB2 == 0) &&
                             (reuseDesc.b.midReal == (int)tiling.midRows);
        if (!reuseDesc.interior) {
            // 边界 band：band 相对布局（pitch=midReal）并保留垂直 pad，随后强制整窗重算。
            groupStart = reuseDesc.b.aMid;
            needFull = true;
            reuseDesc.usePads = true;
            return;
        }
        const int delta = reuseDesc.b.aMid - groupStart;
        if (newBatch || advance <= 0 || advance >= (int)tiling.midRows || needFull || delta < 0 ||
            delta + (int)tiling.midRows > capRows) {
            // 整窗重算：把 CAP 行缓冲的行 [0, midRows) 填满，后续按 advance 滑动。
            groupStart = reuseDesc.b.aMid;
            needFull = false;
            reuseDesc.storeStride = capRows * reuseDesc.b.wSub;
            reuseDesc.l1H = capRows;
        } else {
            // 增量：只算本 band 末尾 advance 行，写到窗口尾部（环形行 delta+midRows-advance）。
            reuseDesc.mStartBase = (reuseDesc.b.midReal - advance) * reuseDesc.b.wSub;
            reuseDesc.mTotal = advance * reuseDesc.b.wSub;
            reuseDesc.storeStride = capRows * reuseDesc.b.wSub;
            reuseDesc.dstShift = delta * reuseDesc.b.wSub + reuseDesc.mStartBase;
            // conv2 的 mStartPt 以“输出位置”为基址（对输出宽取模），而非 source 行宽：
            // delta 恒为 stride2 的整数倍（aMid/groupStart 同为 stride2*hb*rowBand - padH2），
            // 窗口起点 = delta/stride2 个输出行 × wo2；不能假设 wSub==wo2（如 3x3 s1 p0 时 wSub=wo1≠wo2）。
            reuseDesc.mOffset = (delta / (int)tiling.stride2) * (int)tiling.wo2;
            reuseDesc.ringStart = delta;
            reuseDesc.l1H = capRows;
        }
    }

    // 复用路径的 ring 权重记账：按与运行时一致的复用布局预统计每层段数。
    // 增量 band 的 conv1 M 块更少，须用 ComputeReuseDesc 得到的 mTotal 计算 tileN，
    // 否则环槽总段数与实际消费不符（过小会死等、过大则浪费预装）。须在 Bootstrap 预装前调用。
    __aicore__ inline void ComputeReuseStreamTotals()
    {
        if constexpr (W1_RING || W2_RING) {
            // conv2 每 band M 块数恒定（host 预计算 conv2TileN），直接乘任务数，免整趟预扫。
            if constexpr (W2_RING) {
                if ((int)tiling.conv2TileN > 0) {
                    w2StreamTotal = (taskEnd - taskBegin) * (int)tiling.conv2TileN * (int)tiling.l0bChunks2;
                }
            }
            // conv1 增量 band 的 tileN 随 mTotal 变化，须按复用布局预扫一遍。
            if constexpr (W1_RING) {
                int groupStart = 0;
                bool needFull = true;
                int groupBatch = -1;
                ReuseDesc reuseDesc;
                for (int task = taskBegin; task < taskEnd; ++task) {
                    ComputeReuseDesc(task, reuseDesc, groupStart, needFull, groupBatch);
                    const int mt = (reuseDesc.mTotal != 0) ? reuseDesc.mTotal : reuseDesc.b.conv1MPerBand;
                    const int tn1 = (mt + (int)tiling.mMax1 - 1) / (int)tiling.mMax1;
                    w1StreamTotal += tn1 * (int)tiling.l0bChunks1;
                    if constexpr (W2_RING) {
                        if ((int)tiling.conv2TileN <= 0) {
                            w2StreamTotal += reuseDesc.b.conv2TileN * (int)tiling.l0bChunks2;
                        }
                    }
                }
            } else if constexpr (W2_RING) {
                if ((int)tiling.conv2TileN <= 0) {
                    int groupStart = 0;
                    bool needFull = true;
                    int groupBatch = -1;
                    ReuseDesc reuseDesc;
                    for (int task = taskBegin; task < taskEnd; ++task) {
                        ComputeReuseDesc(task, reuseDesc, groupStart, needFull, groupBatch);
                        w2StreamTotal += reuseDesc.b.conv2TileN * (int)tiling.l0bChunks2;
                    }
                }
            }
        }
    }

    // 连续 interior band 的 2-back 软流水：conv1(b) 与 conv2(b-1) 并行，
    // 因增量新行与 conv2(b-2) 窗口不相交、且奇偶事件保证 conv2(b-2) 已完成，故安全。
    __aicore__ inline void RunReuseInterior(int lo, int hi, int& groupStart, bool& needFull, int& groupBatch)
    {
        const int advance = (int)tiling.stride2 * (int)tiling.hb;
        // resync 整窗重算（mTotal==0 且非首个 band）写到环头 [0,midRows)，与最近增量窗口
        // [prevDelta,prevDelta+midRows)（prevDelta=delta-advance）是否相交决定能否与 conv2(t-1) 重叠：
        // midBufferCount>=3 时 prevDelta >= midRows*(slots-1)-advance >= midRows（因 advance<midRows），
        // 与环头不相交，整窗写可直接与 conv2(t-1) 的 MTE1 读并行，无需 drain；仅 slots==2 时窗口可能
        // 压到环头，保留 drain。非整除 reuse 本就只在 slots>=3 进入（reuseRingAdequate），故走流水。
        const bool drainResync = ((int)tiling.midRows % advance) != 0 && (int)tiling.midBufferCount < 3;
        ReuseDesc prev, cur;
        ComputeReuseDesc(lo, prev, groupStart, needFull, groupBatch);
        LoadFmap(lo, prev.b, FmSlotFor(lo));
        Conv1Band(lo, prev.b, 0, FmSlotFor(lo), prev.mStartBase, prev.mTotal, prev.storeStride, prev.dstShift);
        int prevTask = lo;
        int prevSlot = 0;
        int slot = 1;
        for (int t = lo + 1; t < hi; ++t) {
            ComputeReuseDesc(t, cur, groupStart, needFull, groupBatch);
            const int fmSlot = FmSlotFor(t);
            // 整窗重写 [0,midRows) 与上一 band conv2 窗口 [prev.ringStart, prev.ringStart+midRows)
            // 相交时（跨 batch/边界 band 强制重算，或 slots==2 非 slide-safe resync）必须先 drain
            // conv2(t-1)，否则 conv1 覆写与 conv2 读取竞争、结果随流水时序变化。
            // 边界 band（usePads）走紧凑布局（pitch=midReal×wSub），与环布局（pitch=capRows×wSub）
            // 不同，也可能与 conv2(t-1) 的环读窗口重叠，必须同样先 drain 再写。
            const bool resyncOverlap = (cur.mTotal == 0) && (prev.ringStart < (int)tiling.midRows);
            if (cur.mTotal == 0 && (drainResync || resyncOverlap || cur.usePads)) {
                // 先跑完 conv2(t-1) 并 drain（Wait+Set 净零，不改变事件计数），再整窗重算。
                Conv2Band(prevTask, prev.b, prevSlot, prev.mOffset, prev.l1H, prev.usePads);
                WaitFlag<HardEvent::MTE1_FIX>(prevSlot ? OVL_MID_FREE_B : OVL_MID_FREE_A);
                SetFlag<HardEvent::MTE1_FIX>(prevSlot ? OVL_MID_FREE_B : OVL_MID_FREE_A);
                LoadFmap(t, cur.b, fmSlot);
                Conv1Band(t, cur.b, slot, fmSlot, cur.mStartBase, cur.mTotal, cur.storeStride, cur.dstShift);
            } else {
                // interior 增量 band 只搬新算 advance 行所需的 fm 子窗（stride1*(advance-1)+kh1 行），
                // 降 MTE2；resync(整窗 mTotal==0) 或带上下 pad 的边界仍整窗搬，保持原语义。
                const bool incFm = (cur.mTotal != 0) && (cur.b.midReal == (int)tiling.midRows) && cur.b.padT1 == 0 &&
                                   cur.b.padB1 == 0;
                if (incFm) {
                    const int incRows = (int)tiling.stride1 * (advance - 1) + (int)tiling.kh1;
                    LoadFmapIncremental(t, cur.b, fmSlot, incRows);
                    Conv1Band(t, cur.b, slot, fmSlot, 0, cur.mTotal, cur.storeStride, cur.dstShift, incRows, 0);
                } else {
                    LoadFmap(t, cur.b, fmSlot);
                    Conv1Band(t, cur.b, slot, fmSlot, cur.mStartBase, cur.mTotal, cur.storeStride, cur.dstShift);
                }
                Conv2Band(prevTask, prev.b, prevSlot, prev.mOffset, prev.l1H, prev.usePads);
            }
            prev = cur;
            prevTask = t;
            prevSlot = slot;
            slot ^= 1;
        }
        Conv2Band(prevTask, prev.b, prevSlot, prev.mOffset, prev.l1H, prev.usePads);
    }

    // 单个边界 band（chunk 首/尾）：严格串行并 drain，避免布局切换（pitch 变化）竞争。
    __aicore__ inline void RunReuseBoundaryStep(int task, int& groupStart, bool& needFull, int& groupBatch)
    {
        ReuseDesc reuseDesc;
        ComputeReuseDesc(task, reuseDesc, groupStart, needFull, groupBatch);
        const int fmSlot = FmSlotFor(task);
        LoadFmap(task, reuseDesc.b, fmSlot);
        Conv1Band(task, reuseDesc.b, 0, fmSlot, reuseDesc.mStartBase, reuseDesc.mTotal, reuseDesc.storeStride,
                  reuseDesc.dstShift);
        Conv2Band(task, reuseDesc.b, 0, reuseDesc.mOffset, reuseDesc.l1H, reuseDesc.usePads);
        // 等本 band conv2 的 MTE1 读完，再放行下个 band 的 conv1 覆写。
        WaitFlag<HardEvent::MTE1_FIX>(OVL_MID_FREE_A);
        SetFlag<HardEvent::MTE1_FIX>(OVL_MID_FREE_A);
    }

    // 保守串行路径（advance 非法或非双槽时）：原已验证实现。
    __aicore__ inline void RunReuseSerial()
    {
        int groupStart = 0;
        bool needFull = true;
        int groupBatch = -1;
        for (int task = taskBegin; task < taskEnd; ++task) {
            ReuseDesc reuseDesc;
            ComputeReuseDesc(task, reuseDesc, groupStart, needFull, groupBatch);
            const int fmSlot = FmSlotFor(task);
            LoadFmap(task, reuseDesc.b, fmSlot);
            Conv1Band(task, reuseDesc.b, 0, fmSlot, reuseDesc.mStartBase, reuseDesc.mTotal, reuseDesc.storeStride,
                      reuseDesc.dstShift);
            Conv2Band(task, reuseDesc.b, 0, reuseDesc.mOffset, reuseDesc.l1H, reuseDesc.usePads);
        }
    }

    // mid halo 复用入口：interior 段走 2-back 流水，边界段串行 drain。
    __aicore__ inline void RunReuse()
    {
        const int advance = (int)tiling.stride2 * (int)tiling.hb;
        // 流水前提：midBufferCount>=2 的环、advance 落在 (0, midRows)。kh2>stride2 时 advance<midRows 恒成立。
        // hb==1 时 resync 不重叠；hb>1 不整除时由 RunReuseInterior 的 resync drain 兜底。
        // stride2>1：行区间重叠证明与 stride2 无关（conv1(t) 新行恒在 conv2(t-1)/conv2(t-2) 窗口之后），
        // conv2 的下采样由 LOAD3D(stride2) 处理，mOffset 已在 ComputeReuseDesc 按输出宽 wo2 换算；
        // 串行路径数值已验证，此处放开 2-back 软流水以恢复跨 band 重叠。
        if (tiling.midBufferCount < 2 || advance <= 0 || advance >= (int)tiling.midRows) {
            RunReuseSerial();
            return;
        }
        int lo = taskBegin;
        while (lo < taskEnd && !IsInteriorBand(lo)) {
            ++lo;
        }
        int hi = taskEnd;
        while (hi > lo && !IsInteriorBand(hi - 1)) {
            --hi;
        }
        int groupStart = 0;
        bool needFull = true;
        int groupBatch = -1;
        // 前缀边界：串行，退出时 FREE_A 已 re-arm、FREE_B 仍为 seed。
        for (int t = taskBegin; t < lo; ++t) {
            RunReuseBoundaryStep(t, groupStart, needFull, groupBatch);
        }
        if (lo < hi) {
            RunReuseInterior(lo, hi, groupStart, needFull, groupBatch);
            // 流水结束时每槽恰遗留 1 个许可（2 seed + L conv2 set = L conv1 wait + 2）。
            WaitFlag<HardEvent::MTE1_FIX>(OVL_MID_FREE_A);
            WaitFlag<HardEvent::MTE1_FIX>(OVL_MID_FREE_B);
            SetFlag<HardEvent::MTE1_FIX>(OVL_MID_FREE_A);
        }
        // 后缀边界：串行。
        for (int t = hi; t < taskEnd; ++t) {
            RunReuseBoundaryStep(t, groupStart, needFull, groupBatch);
        }
    }

private:
    __aicore__ inline void InitGeometry()
    {
        alignedCout1 = Geom::Align(tiling.cout1, MMAD_M0);
        alignedCout2 = Geom::Align(tiling.cout2, MMAD_M0);
        // 逐块权重 L1→L0B 参数（通道/tileK 按层恒定，热循环复用）。
        w1TileNz_ = MakeL0NZ2NZParams<WtT>(alignedCout1, (int)tiling.tileK1, alignedCout1);
        w2TileNz_ = MakeL0NZ2NZParams<WtT>(alignedCout2, (int)tiling.tileK2, alignedCout2);
        // resident-both：两层权重段数均为 1（整套常驻 L0B），仅此配置下启用按偏移取权重。
        resWeight_ = (tiling.l0bChunks1 == 1 && tiling.l0bChunks2 == 1);
        // 小权重（K 块数 <= 2）或小空间小通道（输出面积 <= 1024 且两层通道 <= 128）时，
        // 切块开销（多次 GM2L1/L0NZ2NZ + 事件/scalar）大于重叠收益，整权一次装入更划算。
        constexpr int wholeLoadMaxSpatial = 1024;
        constexpr int wholeLoadMaxChannels = 128;
        const bool smallWork = (long long)tiling.ho2 * (long long)tiling.wo2 <= wholeLoadMaxSpatial &&
                               (int)tiling.cin <= wholeLoadMaxChannels && (int)tiling.cout1 <= wholeLoadMaxChannels &&
                               (int)tiling.cout2 <= wholeLoadMaxChannels;
        w1WholeLoad_ = resWeight_ && (((int)tiling.l0bChunks1 * (int)tiling.tilesPerChunk1 <= 2) || smallWork);
        w2WholeLoad_ = resWeight_ && (((int)tiling.l0bChunks2 * (int)tiling.tilesPerChunk2 <= 2) || smallWork);
        // mid 单槽字节跨度。
        midStride = tiling.midElems * (int)sizeof(MidT);
        // 按 dtype-path 链式门控（同 impl.h InitGeometry 逻辑）
        fixShiftIn1 = C::CONV1_USES_FIX_SHIFT ? (int)tiling.fixedShift1 : 0;
        fixShiftIn2 = C::CONV2_USES_FIX_SHIFT ? (int)tiling.fixedShift2 : 0;
        fixShiftOut1 = C::MID_IS_FP16 ? (int)(FIX_SHIFT_LEN_A16W16 - (int)tiling.fixedShift1) : 0;
        fixShiftOut2 = C::CONV2_USES_FIX_SHIFT ? (int)(FIX_SHIFT_LEN_A16W16 - (int)tiling.fixedShift2) : 0;
        biasShift1 = C::BIAS_IS_FP16 ? fixShiftOut1 : 0;
        biasShift2 = C::BIAS_IS_FP16 ? fixShiftOut2 : 0;
        // op 不变列几何（与 MakeBand 同式，仅算一次）。rawMidColB=-padW2、rawInColB=-padW1。
        const int rawMidColE = ((int)tiling.wo2 - 1) * (int)tiling.stride2 - (int)tiling.padW2 + (int)tiling.kw2;
        const int midColEnd = MinI((int)tiling.wo1, rawMidColE);
        colWSub_ = midColEnd;
        colPadL2_ = MaxI(0, (int)tiling.padW2);
        colPadR2_ = rawMidColE - midColEnd;
        const int rawInColE = (midColEnd - 1) * (int)tiling.stride1 - (int)tiling.padW1 + (int)tiling.kw1;
        const int inColEnd = MinI((int)tiling.win, rawInColE);
        colWIn_ = inColEnd;
        colPadL1_ = MaxI(0, (int)tiling.padW1);
        colPadR1_ = rawInColE - inColEnd;
        // interior band 的输入行需求（常量）。
        intReqRows_ = (int)tiling.stride1 * ((int)tiling.midRows - 1) + (int)tiling.kh1;
        // L0B 槽位常量化，避免热循环每块重判 l0bSlotElems。
        hasSlot1_ = (tiling.l0bSlot1Elems != 0);
        hasSlot2_ = (tiling.l0bSlot2Elems != 0);
    }

    __aicore__ inline void InitLocalTensors()
    {
        // fm 单槽视图；双缓冲时 slot 1 基址按字节偏移。
        inputL1[0] = TensorAt<TPosition::A1, FmT>(tiling.fmAddr, tiling.fmElems);
        fmDouble = (tiling.fmBufferCount == 2) ? 1 : 0;
        // L0B 统一槽跨距。
        l0bSlotStride = MaxI(tiling.l0bSlot1Elems, tiling.l0bSlot2Elems);
        if (fmDouble != 0) {
            // 精度修复：TensorAt 首参是字节地址，slot 1 基址须乘 sizeof(FmT)。
            inputL1[1] = TensorAt<TPosition::A1, FmT>(tiling.fmAddr + tiling.fmElems * (int)sizeof(FmT),
                                                      tiling.fmElems);
        }
        // mid 双槽视图：tiling.midElems 已是单槽元素数，槽 1 基址 = midAddr + 单槽字节数。
        if constexpr (REUSE) {
            // 复用模式把 midBufferCount 个槽合成一块 CAP=midRows*midBufferCount 的环形缓冲，
            // 覆盖 midBufferCount*midElems；奇偶 A/B 仅用于流水事件配对，两个 slot 视图都指向同一环（别名）。
            LocalTensor<MidT> ring = TensorAt<TPosition::A1, MidT>(tiling.midAddr,
                                                                   tiling.midElems * (int)tiling.midBufferCount);
            midL1[0] = ring;
            midL1[1] = ring;
        } else {
            midL1[0] = TensorAt<TPosition::A1, MidT>(tiling.midAddr, tiling.midElems);
            midL1[1] = TensorAt<TPosition::A1, MidT>(tiling.midAddr + midStride, tiling.midElems);
        }
        weight1L1 = TensorAt<TPosition::A1, WtT>(tiling.w1Addr, tiling.w1Elems);
        weight2L1 = TensorAt<TPosition::A1, WtT>(tiling.w2Addr, tiling.w2Elems);
        // bias/quant L1 视图
        constexpr int SEG_TENSOR_ALIGN = 64;
        bias1L1 = TensorAt<TPosition::A1, BiasT>(
            tiling.b1Addr, Geom::Align(tiling.cout1 * (int)sizeof(BiasT), SEG_TENSOR_ALIGN) / (int)sizeof(BiasT));
        bias2L1 = TensorAt<TPosition::A1, BiasT>(
            tiling.b2Addr, Geom::Align(tiling.cout2 * (int)sizeof(BiasT), SEG_TENSOR_ALIGN) / (int)sizeof(BiasT));
        dequant2L1 = TensorAt<TPosition::A1, uint64_t>(tiling.dq2Addr,
                                                       Geom::Align(tiling.cout2 * 8, SEG_TENSOR_ALIGN) / 8);
        quant1L1 = TensorAt<TPosition::A1, uint64_t>(tiling.q1Addr,
                                                     Geom::Align(tiling.cout1 * 8, SEG_TENSOR_ALIGN) / 8);
        quant2L1 = TensorAt<TPosition::A1, uint64_t>(tiling.q2Addr,
                                                     Geom::Align(tiling.cout2 * 8, SEG_TENSOR_ALIGN) / 8);
        weightL0B = TensorAt<TPosition::B2, WtT>(L0B_ADDR, tiling.l0bElems);
        accumulatorL0C = TensorAt<TPosition::CO1, AccT>(L0C_ADDR, tiling.l0cElems);
        inputL0A.InitAt(L0A_S0_ADDR, C::L0A1_SLOT_ELEMS);
        midL0A.InitAt(L0A_S0_ADDR, C::L0A2_SLOT_ELEMS);
        biasTable.InitAt(BT_S0_ADDR, BT_SLOT_ELEMS);
    }

    __aicore__ inline void SeedEventLicenses()
    {
        SetFlag<HardEvent::M_MTE1>(OVL_L0A_FREE_A);
        SetFlag<HardEvent::M_MTE1>(OVL_L0A_FREE_B);
        if (!resWeight_) {
            SetFlag<HardEvent::M_MTE1>(OVL_L0B_FREE_A);
            SetFlag<HardEvent::M_MTE1>(OVL_L0B_FREE_B);
        }
        SetFlag<HardEvent::MTE1_FIX>(OVL_MID_FREE_A);
        SetFlag<HardEvent::MTE1_FIX>(OVL_MID_FREE_B);
        // fm 双缓冲：两槽各预置一个空闲许可；单缓冲只消费槽 A。
        SetFlag<HardEvent::MTE1_MTE2>(OVL_INPUT_FREE_A);
        if (fmDouble != 0) {
            SetFlag<HardEvent::MTE1_MTE2>(OVL_INPUT_FREE_B);
        }
        // ring 层两槽各预置一个空闲许可。
        if constexpr (W1_RING) {
            SetFlag<HardEvent::MTE1_MTE2>(OVL_W1_FREE_A);
            SetFlag<HardEvent::MTE1_MTE2>(OVL_W1_FREE_B);
        }
        if constexpr (W2_RING) {
            SetFlag<HardEvent::MTE1_MTE2>(OVL_W2_FREE_A);
            SetFlag<HardEvent::MTE1_MTE2>(OVL_W2_FREE_B);
        }
    }

    // 补装一段第一层权重到环槽：等空闲 → GM2L1 → 发布就绪。
    __aicore__ inline void RefillW1Ring()
    {
        if (w1StreamSent < w1StreamTotal) {
            const int slot = w1StreamSent & 1;
            WaitFlag<HardEvent::MTE1_MTE2>(slot ? OVL_W1_FREE_B : OVL_W1_FREE_A);
            const int segment = w1StreamSent % tiling.l0bChunks1;
            GM2L1(weight1L1[slot * tiling.w1SegElems], weight1Global[segment * tiling.w1SegElems], 1,
                  tiling.w1SegElems * WEIGHT_BYTES / 32, 0, 0);
            SetFlag<HardEvent::MTE2_MTE1>(slot ? OVL_W1_RDY_B : OVL_W1_RDY_A);
            ++w1StreamSent;
        }
    }

    // 补装一段第二层权重到环槽；语义同第一层。
    __aicore__ inline void RefillW2Ring()
    {
        if (w2StreamSent < w2StreamTotal) {
            const int slot = w2StreamSent & 1;
            WaitFlag<HardEvent::MTE1_MTE2>(slot ? OVL_W2_FREE_B : OVL_W2_FREE_A);
            const int segment = w2StreamSent % tiling.l0bChunks2;
            GM2L1(weight2L1[slot * tiling.w2SegElems], weight2Global[segment * tiling.w2SegElems], 1,
                  tiling.w2SegElems * WEIGHT_BYTES / 32, 0, 0);
            SetFlag<HardEvent::MTE2_MTE1>(slot ? OVL_W2_RDY_B : OVL_W2_RDY_A);
            ++w2StreamSent;
        }
    }

    // 段末钩子（第一层）：段末 L0NZ2NZ 入队后释放环槽并补装，保持发射领先消费 2 段。
    __aicore__ inline void ReleaseW1Segment()
    {
        SetFlag<HardEvent::MTE1_MTE2>((w1SegCursor & 1) ? OVL_W1_FREE_B : OVL_W1_FREE_A);
        ++w1SegCursor;
        RefillW1Ring();
    }

    // 段末钩子（第二层）；语义同第一层。
    __aicore__ inline void ReleaseW2Segment()
    {
        SetFlag<HardEvent::MTE1_MTE2>((w2SegCursor & 1) ? OVL_W2_FREE_B : OVL_W2_FREE_A);
        ++w2SegCursor;
        RefillW2Ring();
    }

    // landed 首装（第一层）：只先搬第 0 段到整 L1（避免一次预取多段抢 MTE2、阻塞 fm 装载）；
    // 其余段在首个 conv1 band 的 K 循环里逐段预取补齐（领先 1 段），装一次即整层常驻复用。
    __aicore__ inline void PrimeW1Landed()
    {
        const int segBytes = tiling.w1SegElems * WEIGHT_BYTES / 32;
        GM2L1(weight1L1[0], weight1Global[0], 1, segBytes, 0, 0);
        SetFlag<HardEvent::MTE2_MTE1>(OVL_W1_RDY_A);
        w1LandNext = 1;
    }

    // 消费第一层第 seg 段前确保其已落 L1（仅首个 band 的 tile0 生效）：等就绪 + 保持领先 1 段预取。
    __aicore__ inline void EnsureW1SegReady(int seg)
    {
        if (seg == w1CurSeg) {
            return;
        }
        WaitFlag<HardEvent::MTE2_MTE1>((seg & 1) ? OVL_W1_RDY_B : OVL_W1_RDY_A);
        w1CurSeg = seg;
        if (w1LandNext < tiling.l0bChunks1) {
            const int nextSegment = w1LandNext;
            GM2L1(weight1L1[nextSegment * tiling.w1SegElems], weight1Global[nextSegment * tiling.w1SegElems], 1,
                  tiling.w1SegElems * WEIGHT_BYTES / 32, 0, 0);
            SetFlag<HardEvent::MTE2_MTE1>((nextSegment & 1) ? OVL_W1_RDY_B : OVL_W1_RDY_A);
            ++w1LandNext;
        }
    }

    // landed 首装（第二层）；语义同第一层（只先搬第 0 段，其余逐段补齐）。
    __aicore__ inline void PrimeW2Landed()
    {
        const int segBytes = tiling.w2SegElems * WEIGHT_BYTES / 32;
        GM2L1(weight2L1[0], weight2Global[0], 1, segBytes, 0, 0);
        SetFlag<HardEvent::MTE2_MTE1>(OVL_W2_RDY_A);
        w2LandNext = 1;
    }

    // 消费第二层第 seg 段前确保其已落 L1；语义同第一层。
    __aicore__ inline void EnsureW2SegReady(int seg)
    {
        if (seg == w2CurSeg) {
            return;
        }
        WaitFlag<HardEvent::MTE2_MTE1>((seg & 1) ? OVL_W2_RDY_B : OVL_W2_RDY_A);
        w2CurSeg = seg;
        if (w2LandNext < tiling.l0bChunks2) {
            const int nextSegment = w2LandNext;
            GM2L1(weight2L1[nextSegment * tiling.w2SegElems], weight2Global[nextSegment * tiling.w2SegElems], 1,
                  tiling.w2SegElems * WEIGHT_BYTES / 32, 0, 0);
            SetFlag<HardEvent::MTE2_MTE1>((nextSegment & 1) ? OVL_W2_RDY_B : OVL_W2_RDY_A);
            ++w2LandNext;
        }
    }

    // resident-both 小权重：整权一次 GM2L1 落 L1（不做切块）。
    __aicore__ inline void PrimeResidentWhole(int layer)
    {
        if (layer == 1) {
            GM2L1(weight1L1, weight1Global, 1, tiling.w1Elems * WEIGHT_BYTES / 32, 0, 0);
            SetFlag<HardEvent::MTE2_MTE1>(OVL_W1_RDY_A);
        } else {
            GM2L1(weight2L1, weight2Global, 1, tiling.w2Elems * WEIGHT_BYTES / 32, 0, 0);
            SetFlag<HardEvent::MTE2_MTE1>(OVL_W2_RDY_A);
        }
    }

    // resident-both（常驻+切块）：整权常驻 L0B 区按 tileK 分块流式首装。
    // 只先发第 0 块 GM2L1（避免 Bootstrap/首 band 的屏障多等第 1 块、拖慢首条 MMAD）；
    // 之后每 Ensure(k) 等第 k 块就绪时只补发第 k+1 块（保持领先 1 块，避免多块 GM2L1 抢 MTE2
    // 阻塞后续 fm/feature 装载）。
    __aicore__ inline void PrimeResidentChunks(int layer)
    {
        if (layer == 1) {
            const int chunkElems = (int)tiling.tileK1 * alignedCout1;
            const int chunkBlocks = chunkElems * WEIGHT_BYTES / 32;
            GM2L1(weight1L1[0], weight1Global[0], 1, chunkBlocks, 0, 0);
            SetFlag<HardEvent::MTE2_MTE1>(OVL_W1_RDY_A);
        } else {
            const int chunkElems = (int)tiling.tileK2 * alignedCout2;
            const int chunkBlocks = chunkElems * WEIGHT_BYTES / 32;
            GM2L1(weight2L1[0], weight2Global[0], 1, chunkBlocks, 0, 0);
            SetFlag<HardEvent::MTE2_MTE1>(OVL_W2_RDY_A);
        }
    }

    // resident-both：等第 chunkIdx 块权重落 L1，并补发第 chunkIdx+1 块（只领先 1 块）。
    __aicore__ inline void EnsureResidentChunkReady(int layer, int chunkIdx)
    {
        if (layer == 1) {
            const int totalK = (int)tiling.l0bChunks1 * (int)tiling.tilesPerChunk1;
            const int chunkElems = (int)tiling.tileK1 * alignedCout1;
            const int chunkBlocks = chunkElems * WEIGHT_BYTES / 32;
            WaitFlag<HardEvent::MTE2_MTE1>((chunkIdx & 1) ? OVL_W1_RDY_B : OVL_W1_RDY_A);
            const int next = chunkIdx + 1;
            if (next < totalK) {
                GM2L1(weight1L1[next * chunkElems], weight1Global[next * chunkElems], 1, chunkBlocks, 0, 0);
                SetFlag<HardEvent::MTE2_MTE1>((next & 1) ? OVL_W1_RDY_B : OVL_W1_RDY_A);
            }
        } else {
            const int totalK = (int)tiling.l0bChunks2 * (int)tiling.tilesPerChunk2;
            const int chunkElems = (int)tiling.tileK2 * alignedCout2;
            const int chunkBlocks = chunkElems * WEIGHT_BYTES / 32;
            WaitFlag<HardEvent::MTE2_MTE1>((chunkIdx & 1) ? OVL_W2_RDY_B : OVL_W2_RDY_A);
            const int next = chunkIdx + 1;
            if (next < totalK) {
                GM2L1(weight2L1[next * chunkElems], weight2Global[next * chunkElems], 1, chunkBlocks, 0, 0);
                SetFlag<HardEvent::MTE2_MTE1>((next & 1) ? OVL_W2_RDY_B : OVL_W2_RDY_A);
            }
        }
    }

    __aicore__ inline void Bootstrap()
    {
        // 所有 GM2L1 先入队（权重 + bias + quant 表，MTE2 队列）；ring 层不整套落位。
        // 非 ring：resWeight_ 走「常驻+切块」——先发层1第 0 块 GM2L1（其余在首个 Conv1Band 首 pass
        // 流式补发，层2延后到首个 Conv2Band）；否则 landed 只先搬 0/1 段（逐段补齐）。
        if constexpr (!W1_RING) {
            if (resWeight_) {
                if (w1WholeLoad_) {
                    PrimeResidentWhole(1);
                } else {
                    PrimeResidentChunks(1);
                }
            } else {
                PrimeW1Landed();
            }
        }
        if (tiling.hasBias1 != 0) {
            GM2L1(bias1L1, bias1Global, 1, tiling.cout1 * (int)sizeof(BiasT) / 32, 0, 0);
        }
        if (tiling.hasBias2 != 0) {
            GM2L1PAD(bias2L1, bias2Global, 1, tiling.cout2 * (int)sizeof(BiasT), 0, 0);
        }
        if constexpr (C::NEEDS_DEQ_TABLE) {
            GM2L1PAD(dequant2L1, dequant2Global, 1, tiling.cout2 * (int)sizeof(uint64_t), 0, 0);
        }
        if constexpr (C::NEEDS_Q1_TABLE) {
            GM2L1PAD(quant1L1, quant1Global, 1, tiling.cout1 * (int)sizeof(uint64_t), 0, 0);
        }
        if constexpr (C::NEEDS_Q2_TABLE) {
            GM2L1PAD(quant2L1, quant2Global, 1, tiling.cout2 * (int)sizeof(uint64_t), 0, 0);
        }

        // W_LANDED 屏障：所有 MTE2 GM2L1 完成后才放行 MTE1（L1_TO_BT 读 bias 需等 bias 落 L1）
        SetFlag<HardEvent::MTE2_MTE1>(OVL_W_LANDED);
        WaitFlag<HardEvent::MTE2_MTE1>(OVL_W_LANDED);

        // BT 写入（MTE1 队列，此时 L1 数据已就绪）
        if (tiling.hasBias1 != 0) {
            L1_TO_BT(biasTable.get(0), bias1L1, tiling.cout1, (uint8_t)biasShift1);
        }
        if (tiling.hasBias2 != 0) {
            L1_TO_BT(biasTable.get(1), bias2L1, tiling.cout2, (uint8_t)biasShift2);
        }

        // BT_RDY：BT 写入完成（MTE1），M 队列首条 MMAD_BIAS 等 BT 就绪
        SetFlag<HardEvent::MTE1_M>(OVL_BT_RDY);
        WaitFlag<HardEvent::MTE1_M>(OVL_BT_RDY);
        // ring 层预装两段
        if constexpr (W1_RING) {
            RefillW1Ring();
            RefillW1Ring();
        }
        if constexpr (W2_RING) {
            RefillW2Ring();
            RefillW2Ring();
        }
        // 全同步
        PipeBarrier<PIPE_ALL>();
    }

    __aicore__ inline void InitTaskRange()
    {
        taskBegin = tiling.chunksPerCore * (int)GetBlockIdx();
        taskEnd = Min(tiling.chunkTotal, tiling.chunksPerCore * ((int)GetBlockIdx() + 1));
    }

    __aicore__ inline void MakeBand(int taskIdx, BandCtx& b)
    {
        // 批次与行带：除法/取模用同一对操作数，编译器融合成一次 divmod；商(batch) 仅 REUSE 存下供下游复用。
        int rowBand;
        if constexpr (REUSE) {
            b.batch = taskIdx / (int)tiling.nchunk;
            rowBand = taskIdx % (int)tiling.nchunk;
        } else {
            rowBand = taskIdx % (int)tiling.nchunk;
        }
        b.outRow0 = rowBand * (int)tiling.hb;
        // 列几何为 op 不变量，InitGeometry 已预算，这里仅赋值。
        b.wSub = colWSub_;
        b.wIn = colWIn_;
        b.padL1 = colPadL1_;
        b.padR1 = colPadR1_;
        b.padL2 = colPadL2_;
        b.padR2 = colPadR2_;
        b.xCol0 = 0;
        const int rawMidRow = (int)tiling.stride2 * (int)tiling.hb * rowBand - (int)tiling.padH2;
        const int rawInputRow0 = (int)tiling.stride1 * rawMidRow - (int)tiling.padH1;
        // interior band：全部字段为 rowBand 的仿射值或常量，免 clamp / 最小最大（与通用式逐位等价）。
        if (rawMidRow >= 0 && (int)tiling.ho1 - rawMidRow >= (int)tiling.midRows && rawInputRow0 >= 0 &&
            rawInputRow0 + intReqRows_ <= (int)tiling.hin) {
            b.aMid = rawMidRow;
            b.padT2 = 0;
            b.midReal = (int)tiling.midRows;
            b.padB2 = 0;
            b.xRow0 = rawInputRow0;
            b.padT1 = 0;
            b.xRows = intReqRows_;
            b.padB1 = 0;
        } else {
            b.aMid = MaxI(0, rawMidRow);
            b.padT2 = b.aMid - rawMidRow;
            b.midReal = MinI((int)tiling.midRows - b.padT2, (int)tiling.ho1 - b.aMid);
            b.padB2 = (int)tiling.midRows - b.padT2 - b.midReal;
            const int rawInputRow = (int)tiling.stride1 * b.aMid - (int)tiling.padH1;
            b.xRow0 = MaxI(0, rawInputRow);
            b.padT1 = b.xRow0 - rawInputRow;
            // 边界 band 的 midReal 可能 < midRows，输入行需求须按 midReal 现算（非 intReqRows_）。
            const int reqRows = (int)tiling.stride1 * (b.midReal - 1) + (int)tiling.kh1;
            const int rowEnd = MinI((int)tiling.hin, rawInputRow + reqRows);
            b.xRows = rowEnd - b.xRow0;
            b.padB1 = rawInputRow + reqRows - rowEnd;
        }
        b.conv1MPerBand = b.midReal * b.wSub;
        // interior band 的 conv1 M 块划分恒定（conv1MPerBand=midRows×wSub），host 预计算直接读；
        // 仅当 kernel 现算的 conv1MPerBand 与之逐位相等才采用，否则回退现算，保证与旧路径等价。
        const bool conv1Interior = (b.padT2 == 0) && (b.padB2 == 0) && (b.midReal == (int)tiling.midRows) &&
                                   (b.conv1MPerBand == (int)tiling.conv1MPerBandInt) && ((int)tiling.conv1TileNInt > 0);
        if (conv1Interior) {
            b.conv1TileN = (int)tiling.conv1TileNInt;
            b.conv1TileBase = (int)tiling.conv1TileBaseInt;
            b.conv1TileExtra = (int)tiling.conv1TileExtraInt;
        } else {
            b.conv1TileN = Geom::CeilDiv(b.conv1MPerBand, tiling.mMax1);
            b.conv1TileBase = (b.conv1TileN > 0) ? b.conv1MPerBand / b.conv1TileN : 0;
            b.conv1TileExtra = (b.conv1TileN > 0) ? b.conv1MPerBand % b.conv1TileN : 0;
        }
        // conv2 的 M 块划分只由 hb×wo2 决定（每 band 恒定），host 预计算（MakeTileSpec 同式）。
        const int mRun2 = tiling.hb * tiling.wo2;
        if ((int)tiling.conv2TileN > 0) {
            b.conv2TileN = (int)tiling.conv2TileN;
            b.conv2TileBase = (int)tiling.conv2TileBase;
            b.conv2TileExtra = (int)tiling.conv2TileExtra;
        } else {
            b.conv2TileN = Geom::CeilDiv(mRun2, tiling.mMax2);
            b.conv2TileBase = (b.conv2TileN > 0) ? mRun2 / b.conv2TileN : 0;
            b.conv2TileExtra = (b.conv2TileN > 0) ? mRun2 % b.conv2TileN : 0;
        }
    }

    // 搬入 fm 窗口（srcRow 起 rows 行）到 fmSlot 起始处：L1 行宽必须等于 conv1 LOAD3D Fmatrix 的
    // l1W=b.wIn。列裁剪（wIn<win，stride2>1 时末尾若干 mid/输入列不被 conv2 使用）时逐行搬入，
    // 否则按 tiling.win 连续搬入会使 L1 行宽与 LOAD3D 解释不一致（第 1 行起错位）。
    __aicore__ inline void LoadFmWindow(int64_t batchOffset, const BandCtx& b, int fmSlot, int srcRow, int rows)
    {
        const int windowPositions = rows * b.wIn;
        if (b.wIn == (int)tiling.win) {
            GM2L1_DN2NZ(inputL1[fmSlot], inputGlobal[batchOffset + static_cast<int64_t>(srcRow) * tiling.win],
                        tiling.cin, rows * tiling.win, tiling.hin * tiling.win, windowPositions);
            return;
        }
        for (int row = 0; row < rows; ++row) {
            GM2L1_DN2NZ(inputL1[fmSlot][row * b.wIn * (int)tiling.c0],
                        inputGlobal[batchOffset + static_cast<int64_t>(srcRow + row) * tiling.win], tiling.cin, b.wIn,
                        tiling.hin * tiling.win, windowPositions);
        }
    }

    // 装载一个 band 的 fm 窗口到 fmSlot（fm 双缓冲时按 band 轮换槽位）；无预取副本。
    __aicore__ inline void LoadFmap(int taskIdx, const BandCtx& b, int fmSlot)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(fmSlot ? OVL_INPUT_FREE_B : OVL_INPUT_FREE_A);
        int batch;
        if constexpr (REUSE) {
            batch = b.batch;
        } else {
            batch = taskIdx / tiling.nchunk;
        }
        LoadFmWindow(static_cast<int64_t>(batch) * tiling.xPlane, b, fmSlot, b.xRow0, b.xRows);
        SetFlag<HardEvent::MTE2_MTE1>(fmSlot ? OVL_INPUT_RDY_B : OVL_INPUT_RDY_A);
    }

    // 复用增量 band 的 fm 增量装载：只搬 conv1 新算的 advance 个 mid 行所需的输入行
    // （stride1*(advance-1)+kh1 行），从全窗底部连续取，写入 fmSlot 起始处（无滚环、无跨尾）。
    // 依赖：interior band（padT1==padB1==0、midReal==midRows），此时全窗底部子窗即新行所需。
    __aicore__ inline void LoadFmapIncremental(int taskIdx, const BandCtx& b, int fmSlot, int rows)
    {
        const int srcRow = b.xRow0 + (b.xRows - rows);
        WaitFlag<HardEvent::MTE1_MTE2>(fmSlot ? OVL_INPUT_FREE_B : OVL_INPUT_FREE_A);
        int batch;
        if constexpr (REUSE) {
            batch = b.batch;
        } else {
            batch = taskIdx / tiling.nchunk;
        }
        LoadFmWindow(static_cast<int64_t>(batch) * tiling.xPlane, b, fmSlot, srcRow, rows);
        SetFlag<HardEvent::MTE2_MTE1>(fmSlot ? OVL_INPUT_RDY_B : OVL_INPUT_RDY_A);
    }

    // conv1：一个 band 全部 M 块（MMAD + fixpipe → mid[slot]）
    // fmSlot 为 fm 读槽，slot 为 mid 写槽。
    // mStartBase/mTotalOverride/storeStridePos/dstShiftPos 为 halo 复用服务的可选覆盖：
    // 默认值保持原 band 全量语义；增量 band 传入子区间与环形目的偏移。
    // winRows/winPadT 覆盖 LOAD3D 的源窗高度/顶 pad（默认沿用全窗 b.xRows/b.padT1，增量子窗置 (rows,0)）。
    __aicore__ inline void Conv1Band(int taskIdx, const BandCtx& b, int slot, int fmSlot, int mStartBase = 0,
                                     int mTotalOverride = 0, int storeStridePos = 0, int dstShiftPos = 0,
                                     int winRows = 0, int winPadT = -1)
    {
        WaitFlag<HardEvent::MTE1_FIX>(slot ? OVL_MID_FREE_B : OVL_MID_FREE_A);
        // W_LANDED 已在 Bootstrap 中 Set+Wait 消费（MTE2 GM2L1 → MTE1 L1_TO_BT 屏障）。

        const int loadRows = (winRows > 0) ? winRows : b.xRows;
        const int loadPadT = (winPadT >= 0) ? winPadT : b.padT1;
        LOAD3D_BEGIN<FmT>(load3dCtx1, loadRows, b.wIn, tiling.cin, tiling.kh1, tiling.kw1, b.padL1, b.padR1, loadPadT,
                          b.padB1, tiling.stride1, tiling.stride1, 1, 1, tiling.offsetX1);

        const int tileK1 = (int)tiling.tileK1;
        const int chunks1 = (int)tiling.l0bChunks1;
        const int tilesPerChunk1 = (int)tiling.tilesPerChunk1;
        const int totalK1 = chunks1 * tilesPerChunk1;
        const bool useBias1 = tiling.hasBias1 != 0;
        // ring/landed 段内推进初值（按层恒定，提出 tile 循环）。
        const int segK1 = tilesPerChunk1 * tileK1;
        const int initialSeg1 = 1 / tilesPerChunk1;
        const int initialInnerK1 = (1 % tilesPerChunk1) * tileK1;
        const int mTotal = (mTotalOverride != 0) ? mTotalOverride : b.conv1MPerBand;
        // M 块划分复用 host 预计算。mTotalOverride==0 用 b.conv1Tile*（MakeBand 已按
        // interior/boundary 填好）；增量 band（mTotalOverride==incConv1M）用 inc 常量；否则现算。
        int tileN;
        int tileBase;
        int tileExtra;
        if (mTotalOverride == 0) {
            tileN = b.conv1TileN;
            tileBase = b.conv1TileBase;
            tileExtra = b.conv1TileExtra;
        } else if (mTotalOverride == (int)tiling.incConv1M && (int)tiling.incConv1TileN > 0) {
            tileN = (int)tiling.incConv1TileN;
            tileBase = (int)tiling.incConv1TileBase;
            tileExtra = (int)tiling.incConv1TileExtra;
        } else {
            tileN = (mTotal + (int)tiling.mMax1 - 1) / (int)tiling.mMax1;
            tileBase = (tileN > 0) ? mTotal / tileN : 0;
            tileExtra = (tileN > 0) ? mTotal % tileN : 0;
        }
        const int stridePos = (storeStridePos != 0) ? storeStridePos : b.conv1MPerBand;

        int posStart = 0; // 增量推进，免每块 tileBase*tileIdx + MinI
        for (int tileIdx = 0; tileIdx < tileN; ++tileIdx) {
            const int posCount = tileBase + (tileIdx < tileExtra ? 1 : 0);
            const uint16_t alignedM1 = (uint16_t)Geom::Align(posCount, MMAD_M0); // 每块一次，K 循环复用
            LOAD3D_PREPARE<FmT>(load3dCtx1, mStartBase + posStart, tileK1, posCount);
            // tiling 预留 L0C 双槽（l0cStride>0）时按块交替，令下一块 MMAD 与当前块 fixpipe 重叠；
            // 与 impl 路径一致（异址并行、同址由 unit-flag 次序保证）；l0cStride==0 退化为单槽。
            LocalTensor<AccT> accum = (tiling.l0cStride != 0) ? accumulatorL0C[(tileIdx & 1) * tiling.l0cStride] :
                                                                accumulatorL0C;

            // 块 0 预装（段 0 首块）。
            {
                const int slot0 = l0SlotParity & 1;
                if (!resWeight_) { // resident-both 时权重已在 Bootstrap 常驻 L0B，不再分段装填
                    const int weightSlot0 = hasSlot1_ ? slot0 : 0;
                    const int serial0 = w1SegBase + tileIdx * chunks1;
                    if constexpr (W1_RING) {
                        WaitFlag<HardEvent::MTE2_MTE1>((serial0 & 1) ? OVL_W1_RDY_B : OVL_W1_RDY_A);
                    }
                    // B 先装（权重已在 L1）；A 后装（fm 可能仍在途中，装前等就绪）。
                    WaitFlag<HardEvent::M_MTE1>(weightSlot0 ? OVL_L0B_FREE_B : OVL_L0B_FREE_A);
                    if constexpr (W1_RING) {
                        L0NZ2NZWithParams(weightL0B[weightSlot0 * l0bSlotStride],
                                          weight1L1[(serial0 & 1) * tiling.w1SegElems], w1TileNz_);
                    } else {
                        if (w1FirstPass) {
                            EnsureW1SegReady(0);
                        }
                        L0NZ2NZWithParams(weightL0B[weightSlot0 * l0bSlotStride], weight1L1[0], w1TileNz_);
                    }
                    SetFlag<HardEvent::MTE1_M>(weightSlot0 ? OVL_L0B_RDY_B : OVL_L0B_RDY_A);
                    if constexpr (W1_RING) {
                        // tpc==1 时块 0 即完整段，须立即段末释放。
                        if (tilesPerChunk1 == 1) {
                            ReleaseW1Segment();
                        }
                    }
                }
                if (tileIdx == 0) {
                    // fm 就绪许可每 band 仅一次。
                    WaitFlag<HardEvent::MTE2_MTE1>(fmSlot ? OVL_INPUT_RDY_B : OVL_INPUT_RDY_A);
                }
                WaitFlag<HardEvent::M_MTE1>(slot0 ? OVL_L0A_FREE_B : OVL_L0A_FREE_A);
                LOAD3D_RUN<FmT>(load3dCtx1, inputL0A.get(slot0), inputL1[fmSlot], 0);
                SetFlag<HardEvent::MTE1_M>(slot0 ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);
                if (resWeight_ && w1FirstPass) {
                    if (w1WholeLoad_) {
                        // 小权重（K 块数 <= 2）：整权一次 L0NZ2NZ 常驻 L0B，不做切块流式首装。
                        WaitFlag<HardEvent::MTE2_MTE1>(OVL_W1_RDY_A);
                        const int reductionLength1 = (int)tiling.tilesPerChunk1 * (int)tiling.tileK1;
                        L0NZ2NZ(weightL0B[0], weight1L1[0], alignedCout1, reductionLength1, alignedCout1,
                                reductionLength1);
                        SetFlag<HardEvent::MTE1_M>(OVL_WHOLE_RDY);
                        WaitFlag<HardEvent::MTE1_M>(OVL_WHOLE_RDY);
                    } else {
                        // resident-both 首 pass：第 0 块权重装入整权区偏移 0（Ensure 顺带补发后续块），
                        // 无 L0B_FREE 事件（各块写入互不覆盖的常驻区），仅 MTE1→M 就绪同步。
                        EnsureResidentChunkReady(1, 0);
                        L0NZ2NZWithParams(weightL0B[0], weight1L1[0], w1TileNz_);
                        SetFlag<HardEvent::MTE1_M>(slot0 ? OVL_L0B_RDY_B : OVL_L0B_RDY_A);
                    }
                }
            }

            if (resWeight_) {
                if (w1FirstPass && !w1WholeLoad_) {
                    // resident-both 首 pass：逐块流式装到整权 L0B 区最终偏移（与 MMAD 重叠），
                    // 仅保留 L0B_RDY（MTE1→M），去掉 L0B_FREE buffer 事件。
                    int kOff = 0; // 增量推进
                    for (int kIdx = 0; kIdx < totalK1; ++kIdx) {
                        const int curSlot = l0SlotParity & 1;
                        if (kIdx + 1 < totalK1) {
                            const int nxtSlot = (l0SlotParity + 1) & 1;
                            WaitFlag<HardEvent::M_MTE1>(nxtSlot ? OVL_L0A_FREE_B : OVL_L0A_FREE_A);
                            LOAD3D_RUN<FmT>(load3dCtx1, inputL0A.get(nxtSlot), inputL1[fmSlot], kOff + tileK1);
                            SetFlag<HardEvent::MTE1_M>(nxtSlot ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);
                            EnsureResidentChunkReady(1, kIdx + 1);
                            L0NZ2NZWithParams(weightL0B[(kOff + tileK1) * alignedCout1],
                                              weight1L1[(kOff + tileK1) * alignedCout1], w1TileNz_);
                            SetFlag<HardEvent::MTE1_M>(nxtSlot ? OVL_L0B_RDY_B : OVL_L0B_RDY_A);
                        }
                        WaitFlag<HardEvent::MTE1_M>(curSlot ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);
                        WaitFlag<HardEvent::MTE1_M>(curSlot ? OVL_L0B_RDY_B : OVL_L0B_RDY_A);
                        const bool lastK = (kIdx + 1 == totalK1);
                        const uint8_t unitFlag = lastK ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
                        LocalTensor<WtT> weightTile = weightL0B[kOff * alignedCout1];
                        if (kIdx == 0 && useBias1) {
                            MMAD_BIAS_ALIGNED(accum, inputL0A.get(curSlot), weightTile, biasTable.get(0), alignedM1,
                                              tileK1, alignedCout1, fixShiftIn1, unitFlag);
                        } else {
                            MMAD_ALIGNED(accum, inputL0A.get(curSlot), weightTile, alignedM1, tileK1, alignedCout1,
                                         (kIdx == 0), fixShiftIn1, unitFlag);
                        }
                        SetFlag<HardEvent::M_MTE1>(curSlot ? OVL_L0A_FREE_B : OVL_L0A_FREE_A);
                        l0SlotParity++;
                        kOff += tileK1;
                    }
                } else {
                    // resident-both 稳态：权重已全部常驻 L0B，仅 L0A ping-pong + MMAD，无 L0B 事件/分支。
                    int kOff = 0; // 增量推进
                    for (int kIdx = 0; kIdx < totalK1; ++kIdx) {
                        const int curSlot = l0SlotParity & 1;
                        if (kIdx + 1 < totalK1) {
                            const int nxtSlot = (l0SlotParity + 1) & 1;
                            WaitFlag<HardEvent::M_MTE1>(nxtSlot ? OVL_L0A_FREE_B : OVL_L0A_FREE_A);
                            LOAD3D_RUN<FmT>(load3dCtx1, inputL0A.get(nxtSlot), inputL1[fmSlot], kOff + tileK1);
                            SetFlag<HardEvent::MTE1_M>(nxtSlot ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);
                        }
                        WaitFlag<HardEvent::MTE1_M>(curSlot ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);
                        const bool lastK = (kIdx + 1 == totalK1);
                        const uint8_t unitFlag = lastK ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
                        LocalTensor<WtT> weightTile = weightL0B[kOff * alignedCout1];
                        if (kIdx == 0 && useBias1) {
                            MMAD_BIAS_ALIGNED(accum, inputL0A.get(curSlot), weightTile, biasTable.get(0), alignedM1,
                                              tileK1, alignedCout1, fixShiftIn1, unitFlag);
                        } else {
                            MMAD_ALIGNED(accum, inputL0A.get(curSlot), weightTile, alignedM1, tileK1, alignedCout1,
                                         (kIdx == 0), fixShiftIn1, unitFlag);
                        }
                        SetFlag<HardEvent::M_MTE1>(curSlot ? OVL_L0A_FREE_B : OVL_L0A_FREE_A);
                        l0SlotParity++;
                        kOff += tileK1;
                    }
                }
            } else {
                // 段/段内偏移用计数器推进，热循环内不做除/取模；kOff 亦改累加。
                int kOff = 0;
                int segCounter = initialSeg1;
                int innerKCounter = initialInnerK1;
                for (int kIdx = 0; kIdx < totalK1; ++kIdx) {
                    const int curSlot = l0SlotParity & 1;

                    // 预装下一块
                    if (kIdx + 1 < totalK1) {
                        const int nxtSlot = (l0SlotParity + 1) & 1;
                        const int nxtB = hasSlot1_ ? nxtSlot : 0;
                        if constexpr (W1_RING) {
                            // 段首块（innerKCounter==0）：等该段环槽就绪。
                            if (innerKCounter == 0) {
                                const int serial = w1SegBase + tileIdx * chunks1 + segCounter;
                                WaitFlag<HardEvent::MTE2_MTE1>((serial & 1) ? OVL_W1_RDY_B : OVL_W1_RDY_A);
                            }
                        }
                        WaitFlag<HardEvent::M_MTE1>(nxtB ? OVL_L0B_FREE_B : OVL_L0B_FREE_A);
                        if constexpr (W1_RING) {
                            const int serial = w1SegBase + tileIdx * chunks1 + segCounter;
                            L0NZ2NZWithParams(
                                weightL0B[nxtB * l0bSlotStride],
                                weight1L1[(serial & 1) * (int)tiling.w1SegElems + innerKCounter * alignedCout1],
                                w1TileNz_);
                        } else {
                            if (w1FirstPass) {
                                EnsureW1SegReady(segCounter);
                            }
                            L0NZ2NZWithParams(weightL0B[nxtB * l0bSlotStride],
                                              weight1L1[(kIdx + 1) * tileK1 * alignedCout1], w1TileNz_);
                        }
                        SetFlag<HardEvent::MTE1_M>(nxtB ? OVL_L0B_RDY_B : OVL_L0B_RDY_A);
                        if constexpr (W1_RING) {
                            // 段末块（innerKCounter==segK1-tileK1）：该段末次 L0NZ2NZ 已入队，释放环槽并补装下一段。
                            if (innerKCounter == segK1 - tileK1) {
                                ReleaseW1Segment();
                            }
                        }
                        // A 后装。
                        WaitFlag<HardEvent::M_MTE1>(nxtSlot ? OVL_L0A_FREE_B : OVL_L0A_FREE_A);
                        LOAD3D_RUN<FmT>(load3dCtx1, inputL0A.get(nxtSlot), inputL1[fmSlot], kOff + tileK1);
                        SetFlag<HardEvent::MTE1_M>(nxtSlot ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);
                        innerKCounter += tileK1;
                        if (innerKCounter >= segK1) {
                            innerKCounter = 0;
                            ++segCounter;
                        }
                    }

                    // MMAD 当前块（L0B 用统一槽跨度 b 槽；L0A 用 curSlot）
                    const int curB = hasSlot1_ ? curSlot : 0;
                    WaitFlag<HardEvent::MTE1_M>(curSlot ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);
                    WaitFlag<HardEvent::MTE1_M>(curB ? OVL_L0B_RDY_B : OVL_L0B_RDY_A);
                    const bool lastK = (kIdx + 1 == totalK1);
                    const uint8_t unitFlag = lastK ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
                    // 首 K 块带 bias 用 MMAD_BIAS
                    if (kIdx == 0 && useBias1) {
                        MMAD_BIAS_ALIGNED(accum, inputL0A.get(curSlot), weightL0B[curB * l0bSlotStride],
                                          biasTable.get(0), alignedM1, tileK1, alignedCout1, fixShiftIn1, unitFlag);
                    } else {
                        MMAD_ALIGNED(accum, inputL0A.get(curSlot), weightL0B[curB * l0bSlotStride], alignedM1, tileK1,
                                     alignedCout1, (kIdx == 0), fixShiftIn1, unitFlag);
                    }

                    SetFlag<HardEvent::M_MTE1>(curSlot ? OVL_L0A_FREE_B : OVL_L0A_FREE_A);
                    SetFlag<HardEvent::M_MTE1>(curB ? OVL_L0B_FREE_B : OVL_L0B_FREE_A);
                    l0SlotParity++;
                    kOff += tileK1;
                }
            }

            // 按 dtype-path 分支
            if constexpr (C::NEEDS_Q1_TABLE) {
                L0C2L1_VREQ8(midL1[slot][(dstShiftPos + posStart) * tiling.midC0], accum, quant1L1, posCount,
                             tiling.cout1, stridePos, posCount, tiling.relu1 != 0, UNIT_FLAG_ENABLE_WITH_FLIP,
                             stridePos);
            } else {
                L0C2L1_DEQF16(midL1[slot][(dstShiftPos + posStart) * tiling.midC0], accum, posCount, tiling.cout1,
                              stridePos, posCount, (uint8_t)fixShiftOut1, tiling.relu1 != 0, UNIT_FLAG_ENABLE_WITH_FLIP,
                              stridePos);
            }
            if (tileIdx == 0) {
                w1FirstPass = false; // 首 tile 已逐段补齐整 L1，后续 band/tile 按偏移直接读、不再等段
            }
            posStart += posCount;
        }

        SetFlag<HardEvent::MTE1_MTE2>(fmSlot ? OVL_INPUT_FREE_B : OVL_INPUT_FREE_A);
        SetFlag<HardEvent::FIX_MTE1>(slot ? OVL_MID_RDY_B : OVL_MID_RDY_A);
        if constexpr (W1_RING) {
            w1SegBase += tileN * chunks1;
        }
    }

    // conv2：一个 band 全部 M 块（读 mid[slot]，MMAD + fixpipe → GM）
    // mOffsetPos/l1HOverride/usePads 为 halo 复用服务的可选覆盖：默认值保持原 band 语义。
    __aicore__ inline void Conv2Band(int taskIdx, const BandCtx& b, int slot, int mOffsetPos = 0, int l1HOverride = 0,
                                     bool usePads = true)
    {
        const int l1H = (l1HOverride != 0) ? l1HOverride : b.midReal;
        const int padT = usePads ? b.padT2 : 0;
        const int padB = usePads ? b.padB2 : 0;
        LOAD3D_BEGIN<MidT>(load3dCtx2, l1H, b.wSub, tiling.cout1, tiling.kh2, tiling.kw2, b.padL2, b.padR2, padT, padB,
                           tiling.stride2, tiling.stride2, 1, 1, tiling.offsetX2);

        int batch;
        if constexpr (REUSE) {
            batch = b.batch;
        } else {
            batch = taskIdx / tiling.nchunk;
        }
        const int64_t outBase = static_cast<int64_t>(batch) * tiling.yPlane +
                                static_cast<int64_t>(b.outRow0) * tiling.wo2;
        const int tileK2 = (int)tiling.tileK2;
        const int chunks2 = (int)tiling.l0bChunks2;
        const int tilesPerChunk2 = (int)tiling.tilesPerChunk2;
        const int totalK2 = chunks2 * tilesPerChunk2;
        const bool useBias2 = tiling.hasBias2 != 0;
        // ring/landed 段内推进初值（按层恒定，提出 tile 循环）。
        const int segK2 = tilesPerChunk2 * tileK2;
        const int initialSeg2 = 1 / tilesPerChunk2;
        const int initialInnerK2 = (1 % tilesPerChunk2) * tileK2;

        int posStart = 0; // 增量推进
        for (int tileIdx = 0; tileIdx < b.conv2TileN; ++tileIdx) {
            const int posCount = b.conv2TileBase + (tileIdx < b.conv2TileExtra ? 1 : 0);
            const uint16_t alignedM2 = (uint16_t)Geom::Align(posCount, MMAD_M0); // 每块一次，K 循环复用
            LOAD3D_PREPARE<MidT>(load3dCtx2, mOffsetPos + posStart, tileK2, posCount);
            // 同 conv1：l0cStride2>0 时按块交替 L0C 槽，隐藏 fixpipe（→GM）；否则单槽。
            LocalTensor<AccT> accum = (tiling.l0cStride2 != 0) ? accumulatorL0C[(tileIdx & 1) * tiling.l0cStride2] :
                                                                 accumulatorL0C;

            // 块 0 预装（段 0 首块）。
            {
                const int slot0 = l0SlotParity & 1;
                if constexpr (!W2_RING) {
                    if (!resWeight_ && w2FirstPass) {
                        // landed 层2 首段也延后到首个 Conv2Band，避免启动期 GM2L1 抢 MTE2 挡 conv1/fm。
                        PrimeW2Landed();
                    }
                }
                if (!resWeight_) { // resident-both 时权重已在 Bootstrap 常驻 L0B，不再分段装填
                    const int weightSlot0 = hasSlot2_ ? slot0 : 0;
                    const int serial0 = w2SegBase + tileIdx * chunks2;
                    if constexpr (W2_RING) {
                        WaitFlag<HardEvent::MTE2_MTE1>((serial0 & 1) ? OVL_W2_RDY_B : OVL_W2_RDY_A);
                    }
                    // B 先装（权重已在 L1）；A 后装（mid 装前等就绪）。
                    WaitFlag<HardEvent::M_MTE1>(weightSlot0 ? OVL_L0B_FREE_B : OVL_L0B_FREE_A);
                    if constexpr (W2_RING) {
                        L0NZ2NZWithParams(weightL0B[weightSlot0 * l0bSlotStride],
                                          weight2L1[(serial0 & 1) * tiling.w2SegElems], w2TileNz_);
                    } else {
                        if (w2FirstPass) {
                            EnsureW2SegReady(0);
                        }
                        L0NZ2NZWithParams(weightL0B[weightSlot0 * l0bSlotStride], weight2L1[0], w2TileNz_);
                    }
                    SetFlag<HardEvent::MTE1_M>(weightSlot0 ? OVL_L0B_RDY_B : OVL_L0B_RDY_A);
                    if constexpr (W2_RING) {
                        // tpc==1 时块 0 即完整段，须立即段末释放。
                        if (tilesPerChunk2 == 1) {
                            ReleaseW2Segment();
                        }
                    }
                }
                if (tileIdx == 0) {
                    // mid 就绪许可每 band 仅一次。
                    WaitFlag<HardEvent::FIX_MTE1>(slot ? OVL_MID_RDY_B : OVL_MID_RDY_A);
                }
                WaitFlag<HardEvent::M_MTE1>(slot0 ? OVL_L0A_FREE_B : OVL_L0A_FREE_A);
                LOAD3D_RUN<MidT>(load3dCtx2, midL0A.get(slot0), midL1[slot], 0);
                SetFlag<HardEvent::MTE1_M>(slot0 ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);
                if (resWeight_ && w2FirstPass) {
                    if (w2WholeLoad_) {
                        // 小权重（K 块数 <= 2）：层2整权一次 GM2L1 + 一次 L0NZ2NZ 常驻 L0B 基址 w1Elems。
                        PrimeResidentWhole(2);
                        WaitFlag<HardEvent::MTE2_MTE1>(OVL_W2_RDY_A);
                        const int reductionLength2 = (int)tiling.tilesPerChunk2 * (int)tiling.tileK2;
                        L0NZ2NZ(weightL0B[(int)tiling.w1Elems], weight2L1[0], alignedCout2, reductionLength2,
                                alignedCout2, reductionLength2);
                        SetFlag<HardEvent::MTE1_M>(OVL_WHOLE_RDY);
                        WaitFlag<HardEvent::MTE1_M>(OVL_WHOLE_RDY);
                    } else {
                        // resident-both 层2 首 pass：首个 Conv2Band 才发起第 0 块 GM2L1 并装入 L0B 基址 w1Elems，
                        // 无 L0B_FREE 事件（仅 MTE1→M 就绪同步），避免启动期挡 conv1。
                        PrimeResidentChunks(2);
                        EnsureResidentChunkReady(2, 0);
                        L0NZ2NZWithParams(weightL0B[(int)tiling.w1Elems], weight2L1[0], w2TileNz_);
                        SetFlag<HardEvent::MTE1_M>(slot0 ? OVL_L0B_RDY_B : OVL_L0B_RDY_A);
                    }
                }
            }

            if (resWeight_) {
                if (w2FirstPass && !w2WholeLoad_) {
                    // resident-both 层2 首 pass：逐块流式装到整权 L0B 区（基址 w1Elems）最终偏移，
                    // 仅保留 L0B_RDY（MTE1→M），去掉 L0B_FREE buffer 事件。
                    int kOff = 0; // 增量推进
                    for (int kIdx = 0; kIdx < totalK2; ++kIdx) {
                        const int curSlot = l0SlotParity & 1;
                        if (kIdx + 1 < totalK2) {
                            const int nxtSlot = (l0SlotParity + 1) & 1;
                            WaitFlag<HardEvent::M_MTE1>(nxtSlot ? OVL_L0A_FREE_B : OVL_L0A_FREE_A);
                            LOAD3D_RUN<MidT>(load3dCtx2, midL0A.get(nxtSlot), midL1[slot], kOff + tileK2);
                            SetFlag<HardEvent::MTE1_M>(nxtSlot ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);
                            EnsureResidentChunkReady(2, kIdx + 1);
                            L0NZ2NZWithParams(weightL0B[(int)tiling.w1Elems + (kOff + tileK2) * alignedCout2],
                                              weight2L1[(kOff + tileK2) * alignedCout2], w2TileNz_);
                            SetFlag<HardEvent::MTE1_M>(nxtSlot ? OVL_L0B_RDY_B : OVL_L0B_RDY_A);
                        }
                        WaitFlag<HardEvent::MTE1_M>(curSlot ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);
                        WaitFlag<HardEvent::MTE1_M>(curSlot ? OVL_L0B_RDY_B : OVL_L0B_RDY_A);
                        const bool lastK = (kIdx + 1 == totalK2);
                        const uint8_t unitFlag = lastK ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
                        LocalTensor<WtT> weightTile = weightL0B[(int)tiling.w1Elems + kOff * alignedCout2];
                        if (kIdx == 0 && useBias2) {
                            MMAD_BIAS_ALIGNED(accum, midL0A.get(curSlot), weightTile, biasTable.get(1), alignedM2,
                                              tileK2, alignedCout2, fixShiftIn2, unitFlag);
                        } else {
                            MMAD_ALIGNED(accum, midL0A.get(curSlot), weightTile, alignedM2, tileK2, alignedCout2,
                                         (kIdx == 0), fixShiftIn2, unitFlag);
                        }
                        SetFlag<HardEvent::M_MTE1>(curSlot ? OVL_L0A_FREE_B : OVL_L0A_FREE_A);
                        l0SlotParity++;
                        kOff += tileK2;
                    }
                } else {
                    // resident-both 层2 稳态：权重已全部常驻 L0B，仅 L0A ping-pong + MMAD，无 L0B 事件/分支。
                    int kOff = 0; // 增量推进
                    for (int kIdx = 0; kIdx < totalK2; ++kIdx) {
                        const int curSlot = l0SlotParity & 1;
                        if (kIdx + 1 < totalK2) {
                            const int nxtSlot = (l0SlotParity + 1) & 1;
                            WaitFlag<HardEvent::M_MTE1>(nxtSlot ? OVL_L0A_FREE_B : OVL_L0A_FREE_A);
                            LOAD3D_RUN<MidT>(load3dCtx2, midL0A.get(nxtSlot), midL1[slot], kOff + tileK2);
                            SetFlag<HardEvent::MTE1_M>(nxtSlot ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);
                        }
                        WaitFlag<HardEvent::MTE1_M>(curSlot ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);
                        const bool lastK = (kIdx + 1 == totalK2);
                        const uint8_t unitFlag = lastK ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
                        LocalTensor<WtT> weightTile = weightL0B[(int)tiling.w1Elems + kOff * alignedCout2];
                        if (kIdx == 0 && useBias2) {
                            MMAD_BIAS_ALIGNED(accum, midL0A.get(curSlot), weightTile, biasTable.get(1), alignedM2,
                                              tileK2, alignedCout2, fixShiftIn2, unitFlag);
                        } else {
                            MMAD_ALIGNED(accum, midL0A.get(curSlot), weightTile, alignedM2, tileK2, alignedCout2,
                                         (kIdx == 0), fixShiftIn2, unitFlag);
                        }
                        SetFlag<HardEvent::M_MTE1>(curSlot ? OVL_L0A_FREE_B : OVL_L0A_FREE_A);
                        l0SlotParity++;
                        kOff += tileK2;
                    }
                }
            } else {
                // 段/段内偏移用计数器推进，热循环内不做除/取模；kOff 亦改累加。
                int kOff = 0;
                int segCounter = initialSeg2;
                int innerKCounter = initialInnerK2;
                for (int kIdx = 0; kIdx < totalK2; ++kIdx) {
                    const int curSlot = l0SlotParity & 1;

                    if (kIdx + 1 < totalK2) {
                        const int nxtSlot = (l0SlotParity + 1) & 1;
                        const int nxtB = hasSlot2_ ? nxtSlot : 0;
                        if constexpr (W2_RING) {
                            // 段首块（innerKCounter==0）：等该段环槽就绪。
                            if (innerKCounter == 0) {
                                const int serial = w2SegBase + tileIdx * chunks2 + segCounter;
                                WaitFlag<HardEvent::MTE2_MTE1>((serial & 1) ? OVL_W2_RDY_B : OVL_W2_RDY_A);
                            }
                        }
                        WaitFlag<HardEvent::M_MTE1>(nxtB ? OVL_L0B_FREE_B : OVL_L0B_FREE_A);
                        if constexpr (W2_RING) {
                            const int serial = w2SegBase + tileIdx * chunks2 + segCounter;
                            L0NZ2NZWithParams(
                                weightL0B[nxtB * l0bSlotStride],
                                weight2L1[(serial & 1) * (int)tiling.w2SegElems + innerKCounter * alignedCout2],
                                w2TileNz_);
                        } else {
                            if (w2FirstPass) {
                                EnsureW2SegReady(segCounter);
                            }
                            L0NZ2NZWithParams(weightL0B[nxtB * l0bSlotStride],
                                              weight2L1[(kIdx + 1) * tileK2 * alignedCout2], w2TileNz_);
                        }
                        SetFlag<HardEvent::MTE1_M>(nxtB ? OVL_L0B_RDY_B : OVL_L0B_RDY_A);
                        if constexpr (W2_RING) {
                            // 段末块（innerKCounter==segK2-tileK2）：该段末次 L0NZ2NZ 已入队，释放环槽并补装下一段。
                            if (innerKCounter == segK2 - tileK2) {
                                ReleaseW2Segment();
                            }
                        }
                        // A 后装。
                        WaitFlag<HardEvent::M_MTE1>(nxtSlot ? OVL_L0A_FREE_B : OVL_L0A_FREE_A);
                        LOAD3D_RUN<MidT>(load3dCtx2, midL0A.get(nxtSlot), midL1[slot], kOff + tileK2);
                        SetFlag<HardEvent::MTE1_M>(nxtSlot ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);
                        innerKCounter += tileK2;
                        if (innerKCounter >= segK2) {
                            innerKCounter = 0;
                            ++segCounter;
                        }
                    }

                    const int curB = hasSlot2_ ? curSlot : 0;
                    WaitFlag<HardEvent::MTE1_M>(curSlot ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);
                    WaitFlag<HardEvent::MTE1_M>(curB ? OVL_L0B_RDY_B : OVL_L0B_RDY_A);
                    const bool lastK = (kIdx + 1 == totalK2);
                    const uint8_t unitFlag = lastK ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
                    // 首 K 块带 bias
                    if (kIdx == 0 && useBias2) {
                        MMAD_BIAS_ALIGNED(accum, midL0A.get(curSlot), weightL0B[curB * l0bSlotStride], biasTable.get(1),
                                          alignedM2, tileK2, alignedCout2, fixShiftIn2, unitFlag);
                    } else {
                        MMAD_ALIGNED(accum, midL0A.get(curSlot), weightL0B[curB * l0bSlotStride], alignedM2, tileK2,
                                     alignedCout2, (kIdx == 0), fixShiftIn2, unitFlag);
                    }

                    SetFlag<HardEvent::M_MTE1>(curSlot ? OVL_L0A_FREE_B : OVL_L0A_FREE_A);
                    SetFlag<HardEvent::M_MTE1>(curB ? OVL_L0B_FREE_B : OVL_L0B_FREE_A);
                    l0SlotParity++;
                    kOff += tileK2;
                }
            }

            // 按 dtype-path 三路分支
            if constexpr (C::NEEDS_DEQ_TABLE) {
                L0C2GM_NZ2DN_VDEQF16(outputGlobal[outBase + posStart], accum, dequant2L1, posCount, tiling.cout2,
                                     tiling.yPlaneM, posCount, tiling.relu2 != 0, UNIT_FLAG_ENABLE_WITH_FLIP);
            } else if constexpr (C::MID_IS_FP16) {
                L0C2GM_NZ2DN_DEQF16(outputGlobal[outBase + posStart], accum, posCount, tiling.cout2, tiling.yPlaneM,
                                    posCount, (uint8_t)fixShiftOut2, tiling.relu2 != 0, UNIT_FLAG_ENABLE_WITH_FLIP);
            } else {
                L0C2GM_NZ2DN_VREQ8(outputGlobal[outBase + posStart], accum, quant2L1, posCount, tiling.cout2,
                                   tiling.yPlaneM, posCount, tiling.relu2 != 0, UNIT_FLAG_ENABLE_WITH_FLIP);
            }
            if (tileIdx == 0) {
                w2FirstPass = false; // 首 tile 已逐段补齐整 L1，后续 band/tile 按偏移直接读、不再等段
            }
            posStart += posCount;
        }

        SetFlag<HardEvent::MTE1_FIX>(slot ? OVL_MID_FREE_B : OVL_MID_FREE_A);
        if constexpr (W2_RING) {
            w2SegBase += b.conv2TileN * chunks2;
        }
    }
};

} // namespace FusedMultiConv2d

#endif
