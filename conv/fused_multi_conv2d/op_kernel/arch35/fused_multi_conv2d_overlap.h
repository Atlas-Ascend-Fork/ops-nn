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

// ==== overlap 路径事件编号（独立于 impl.h 的 EVID，仅用各方向 3..7 避开预置区） ====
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
// ring 权重流事件（就绪 / 空闲）。
constexpr event_t OVL_W1_RDY_A = (event_t)3, OVL_W1_RDY_B = (event_t)4;
constexpr event_t OVL_W2_RDY_A = (event_t)5, OVL_W2_RDY_B = (event_t)6;
constexpr event_t OVL_W1_FREE_A = (event_t)2, OVL_W1_FREE_B = (event_t)3;
constexpr event_t OVL_W2_FREE_A = (event_t)4, OVL_W2_FREE_B = (event_t)5;

// overlap 执行器：模板参选择权重整套落位或环形逐段补装。
template <typename C, bool W1_RING = false, bool W2_RING = false, typename TilingT = FusedMultiConv2dTilingData>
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
    int alignedCout1, alignedCout2;
    int fixShiftIn1, fixShiftIn2, fixShiftOut1, fixShiftOut2;
    int biasShift1, biasShift2;
    int midStride;
    int fixPingpong = 0;
    int taskBegin, taskEnd;
    int l0SlotParity = 0;
    // ring 权重流记账（已发射 / 已释放 / 总段数）。
    int w1StreamSent = 0, w1SegCursor = 0, w1StreamTotal = 0;
    int w2StreamSent = 0, w2SegCursor = 0, w2StreamTotal = 0;
    // 当前 band 首段的全局序号（环槽奇偶按全局段序推进）。
    int w1SegBase = 0;
    int w2SegBase = 0;

    struct BandCtx {
        int outRow0, aMid, midReal, padT2, padB2;
        int xRow0, padT1, xRows, padB1;
        int padL1, padR1, padL2, padR2;
        int wSub, wIn, xCol0, conv1MPerBand;
        int conv1TileN, conv1TileBase, conv1TileExtra;
        int conv2TileN, conv2TileBase, conv2TileExtra;
    } bandCtx[2];
    // L0B 统一槽跨距：两层取较大者，避免层间覆写。
    int l0bSlotStride = 0;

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
        Bootstrap();
        // ring 层总段数 = 每 band 全部 M 块 × 每块 K 段。
        if constexpr (W1_RING || W2_RING) {
            BandCtx probe;
            for (int task = taskBegin; task < taskEnd; ++task) {
                MakeBand(task, probe);
                w1StreamTotal += probe.conv1TileN * tiling.l0bChunks1;
                w2StreamTotal += probe.conv2TileN * tiling.l0bChunks2;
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

private:
    __aicore__ inline void InitGeometry()
    {
        alignedCout1 = Geom::Align(tiling.cout1, MMAD_M0);
        alignedCout2 = Geom::Align(tiling.cout2, MMAD_M0);
        // mid 单槽字节跨度。
        midStride = tiling.midElems * (int)sizeof(MidT);
        // 按 dtype-path 链式门控（同 impl.h InitGeometry 逻辑）
        fixShiftIn1 = C::CONV1_USES_FIX_SHIFT ? (int)tiling.fixedShift1 : 0;
        fixShiftIn2 = C::CONV2_USES_FIX_SHIFT ? (int)tiling.fixedShift2 : 0;
        fixShiftOut1 = C::MID_IS_FP16 ? (int)(FIX_SHIFT_LEN_A16W16 - (int)tiling.fixedShift1) : 0;
        fixShiftOut2 = C::CONV2_USES_FIX_SHIFT ? (int)(FIX_SHIFT_LEN_A16W16 - (int)tiling.fixedShift2) : 0;
        biasShift1 = C::BIAS_IS_FP16 ? fixShiftOut1 : 0;
        biasShift2 = C::BIAS_IS_FP16 ? fixShiftOut2 : 0;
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
        midL1[0] = TensorAt<TPosition::A1, MidT>(tiling.midAddr, tiling.midElems);
        midL1[1] = TensorAt<TPosition::A1, MidT>(tiling.midAddr + midStride, tiling.midElems);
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
        SetFlag<HardEvent::M_MTE1>(OVL_L0B_FREE_A);
        SetFlag<HardEvent::M_MTE1>(OVL_L0B_FREE_B);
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

    __aicore__ inline void Bootstrap()
    {
        // 所有 GM2L1 先入队（权重 + bias + quant 表，MTE2 队列）；ring 层不整套落位。
        if constexpr (!W1_RING) {
            GM2L1(weight1L1, weight1Global, 1, tiling.w1Elems * WEIGHT_BYTES / 32, 0, 0);
        }
        if constexpr (!W2_RING) {
            GM2L1(weight2L1, weight2Global, 1, tiling.w2Elems * WEIGHT_BYTES / 32, 0, 0);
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
        const int rowBand = taskIdx % tiling.nchunk;
        b.outRow0 = rowBand * tiling.hb;
        const int rawMidRow = tiling.stride2 * tiling.hb * rowBand - tiling.padH2;
        b.aMid = MaxI(0, rawMidRow);
        b.padT2 = b.aMid - rawMidRow;
        b.midReal = MinI(tiling.midRows - b.padT2, tiling.ho1 - b.aMid);
        b.padB2 = tiling.midRows - b.padT2 - b.midReal;
        const int rawInputRow = tiling.stride1 * b.aMid - tiling.padH1;
        b.xRow0 = MaxI(0, rawInputRow);
        b.padT1 = b.xRow0 - rawInputRow;
        const int reqRows = tiling.stride1 * (b.midReal - 1) + tiling.kh1;
        const int rowEnd = MinI(tiling.hin, rawInputRow + reqRows);
        b.xRows = rowEnd - b.xRow0;
        b.padB1 = rawInputRow + reqRows - rowEnd;
        const int rawMidColB = 0 * tiling.stride2 - tiling.padW2;
        const int rawMidColE = (tiling.wo2 - 1) * tiling.stride2 - tiling.padW2 + tiling.kw2;
        const int midColEnd = MinI(tiling.wo1, rawMidColE);
        b.wSub = midColEnd;
        b.padL2 = MaxI(0, -rawMidColB);
        b.padR2 = rawMidColE - midColEnd;
        const int rawInColB = 0 * tiling.stride1 - tiling.padW1;
        const int rawInColE = (midColEnd - 1) * tiling.stride1 - tiling.padW1 + tiling.kw1;
        const int inColEnd = MinI(tiling.win, rawInColE);
        b.wIn = inColEnd;
        b.padL1 = MaxI(0, -rawInColB);
        b.padR1 = rawInColE - inColEnd;
        b.xCol0 = 0;
        b.conv1MPerBand = b.midReal * b.wSub;
        b.conv1TileN = Geom::CeilDiv(b.conv1MPerBand, tiling.mMax1);
        b.conv1TileBase = b.conv1MPerBand / b.conv1TileN;
        b.conv1TileExtra = b.conv1MPerBand % b.conv1TileN;
        const int mRun2 = tiling.hb * tiling.wo2;
        b.conv2TileN = Geom::CeilDiv(mRun2, tiling.mMax2);
        b.conv2TileBase = mRun2 / b.conv2TileN;
        b.conv2TileExtra = mRun2 % b.conv2TileN;
    }

    // 装载一个 band 的 fm 窗口到 fmSlot（fm 双缓冲时按 band 轮换槽位）；无预取副本。
    __aicore__ inline void LoadFmap(int taskIdx, BandCtx& b, int fmSlot)
    {
        WaitFlag<HardEvent::MTE1_MTE2>(fmSlot ? OVL_INPUT_FREE_B : OVL_INPUT_FREE_A);
        GM2L1_DN2NZ(inputL1[fmSlot], inputGlobal[(taskIdx / tiling.nchunk) * tiling.xPlane + b.xRow0 * tiling.win],
                    tiling.cin, b.xRows * tiling.win, tiling.hin * tiling.win, b.xRows * tiling.win);
        SetFlag<HardEvent::MTE2_MTE1>(fmSlot ? OVL_INPUT_RDY_B : OVL_INPUT_RDY_A);
    }

    // ==== conv1：一个 band 全部 M 块（MMAD + fixpipe → mid[slot]） ====
    // fmSlot 为 fm 读槽，slot 为 mid 写槽。
    __aicore__ inline void Conv1Band(int taskIdx, BandCtx& b, int slot, int fmSlot)
    {
        WaitFlag<HardEvent::MTE1_FIX>(slot ? OVL_MID_FREE_B : OVL_MID_FREE_A);
        // W_LANDED 已在 Bootstrap 中 Set+Wait 消费（MTE2 GM2L1 → MTE1 L1_TO_BT 屏障）。

        LOAD3D_BEGIN<FmT>(load3dCtx1, b.xRows, b.wIn, tiling.cin, tiling.kh1, tiling.kw1, b.padL1, b.padR1, b.padT1,
                          b.padB1, tiling.stride1, tiling.stride1, 1, 1);

        const int totalK1 = tiling.l0bChunks1 * tiling.tilesPerChunk1;

        for (int tileIdx = 0; tileIdx < b.conv1TileN; ++tileIdx) {
            const int posStart = b.conv1TileBase * tileIdx + MinI(tileIdx, b.conv1TileExtra);
            const int posCount = b.conv1TileBase + (tileIdx < b.conv1TileExtra ? 1 : 0);
            LOAD3D_PREPARE<FmT>(load3dCtx1, posStart, tiling.tileK1, posCount);
            LocalTensor<AccT> accum = accumulatorL0C;

            // 块 0 预装（段 0 首块）。
            {
                const int s0 = l0SlotParity & 1;
                const int b0 = (tiling.l0bSlot1Elems != 0) ? s0 : 0;
                const int serial0 = w1SegBase + tileIdx * tiling.l0bChunks1;
                if constexpr (W1_RING) {
                    WaitFlag<HardEvent::MTE2_MTE1>((serial0 & 1) ? OVL_W1_RDY_B : OVL_W1_RDY_A);
                }
                // B 先装（权重已在 L1）；A 后装（fm 可能仍在途中，装前等就绪）。
                WaitFlag<HardEvent::M_MTE1>(b0 ? OVL_L0B_FREE_B : OVL_L0B_FREE_A);
                if constexpr (W1_RING) {
                    L0NZ2NZ(weightL0B[b0 * l0bSlotStride], weight1L1[(serial0 & 1) * tiling.w1SegElems], alignedCout1,
                            tiling.tileK1, alignedCout1, tiling.tileK1);
                } else {
                    L0NZ2NZ(weightL0B[b0 * l0bSlotStride], weight1L1[0], alignedCout1, tiling.tileK1, alignedCout1,
                            tiling.tileK1);
                }
                SetFlag<HardEvent::MTE1_M>(b0 ? OVL_L0B_RDY_B : OVL_L0B_RDY_A);
                if constexpr (W1_RING) {
                    // tpc==1 时块 0 即完整段，须立即段末释放。
                    if (tiling.tilesPerChunk1 == 1) {
                        ReleaseW1Segment();
                    }
                }
                if (tileIdx == 0) {
                    // fm 就绪许可每 band 仅一次。
                    WaitFlag<HardEvent::MTE2_MTE1>(fmSlot ? OVL_INPUT_RDY_B : OVL_INPUT_RDY_A);
                }
                WaitFlag<HardEvent::M_MTE1>(s0 ? OVL_L0A_FREE_B : OVL_L0A_FREE_A);
                LOAD3D_RUN<FmT>(load3dCtx1, inputL0A.get(s0), inputL1[fmSlot], 0);
                SetFlag<HardEvent::MTE1_M>(s0 ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);
            }

            for (int kIdx = 0; kIdx < totalK1; ++kIdx) {
                const int segIdx = kIdx / tiling.tilesPerChunk1;
                const int kTile = kIdx % tiling.tilesPerChunk1;
                const int kOff = segIdx * tiling.l0bChunkK1 + kTile * tiling.tileK1;
                const int curSlot = l0SlotParity & 1;

                // 预装下一块
                if (kIdx + 1 < totalK1) {
                    const int nxtJ = kIdx + 1;
                    const int nxtSlot = (l0SlotParity + 1) & 1;
                    const int nxtB = (tiling.l0bSlot1Elems != 0) ? nxtSlot : 0;
                    if constexpr (W1_RING) {
                        // 段首块：等该段环槽就绪。
                        if (nxtJ % tiling.tilesPerChunk1 == 0) {
                            const int serial = w1SegBase + tileIdx * tiling.l0bChunks1 + nxtJ / tiling.tilesPerChunk1;
                            WaitFlag<HardEvent::MTE2_MTE1>((serial & 1) ? OVL_W1_RDY_B : OVL_W1_RDY_A);
                        }
                    }
                    WaitFlag<HardEvent::M_MTE1>(nxtB ? OVL_L0B_FREE_B : OVL_L0B_FREE_A);
                    if constexpr (W1_RING) {
                        const int serial = w1SegBase + tileIdx * tiling.l0bChunks1 + nxtJ / tiling.tilesPerChunk1;
                        const int segInner = (nxtJ % tiling.tilesPerChunk1) * tiling.tileK1;
                        L0NZ2NZ(weightL0B[nxtB * l0bSlotStride],
                                weight1L1[(serial & 1) * tiling.w1SegElems + segInner * alignedCout1], alignedCout1,
                                tiling.tileK1, alignedCout1, tiling.tileK1);
                    } else {
                        L0NZ2NZ(weightL0B[nxtB * l0bSlotStride], weight1L1[nxtJ * tiling.tileK1 * alignedCout1],
                                alignedCout1, tiling.tileK1, alignedCout1, tiling.tileK1);
                    }
                    SetFlag<HardEvent::MTE1_M>(nxtB ? OVL_L0B_RDY_B : OVL_L0B_RDY_A);
                    if constexpr (W1_RING) {
                        // 段末钩子：该段末次 L0NZ2NZ 已入队，释放环槽并补装下一段。
                        if (nxtJ % tiling.tilesPerChunk1 == tiling.tilesPerChunk1 - 1) {
                            ReleaseW1Segment();
                        }
                    }
                    // A 后装。
                    WaitFlag<HardEvent::M_MTE1>(nxtSlot ? OVL_L0A_FREE_B : OVL_L0A_FREE_A);
                    LOAD3D_RUN<FmT>(load3dCtx1, inputL0A.get(nxtSlot), inputL1[fmSlot], kOff + tiling.tileK1);
                    SetFlag<HardEvent::MTE1_M>(nxtSlot ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);
                }

                // MMAD 当前块（L0B 用统一槽跨度 b 槽；L0A 用 curSlot）
                const int curB = (tiling.l0bSlot1Elems != 0) ? curSlot : 0;
                WaitFlag<HardEvent::MTE1_M>(curSlot ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);
                WaitFlag<HardEvent::MTE1_M>(curB ? OVL_L0B_RDY_B : OVL_L0B_RDY_A);
                const bool lastK = (kIdx + 1 == totalK1);
                const uint8_t unitFlag = lastK ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
                // 首 K 块带 bias 用 MMAD_BIAS
                if (kIdx == 0 && tiling.hasBias1 != 0) {
                    MMAD_BIAS(accum, inputL0A.get(curSlot), weightL0B[curB * l0bSlotStride], biasTable.get(0), posCount,
                              tiling.tileK1, alignedCout1, fixShiftIn1, unitFlag);
                } else {
                    MMAD(accum, inputL0A.get(curSlot), weightL0B[curB * l0bSlotStride], posCount, tiling.tileK1,
                         alignedCout1, (kIdx == 0), fixShiftIn1, unitFlag);
                }

                SetFlag<HardEvent::M_MTE1>(curSlot ? OVL_L0A_FREE_B : OVL_L0A_FREE_A);
                SetFlag<HardEvent::M_MTE1>(curB ? OVL_L0B_FREE_B : OVL_L0B_FREE_A);
                l0SlotParity++;
            }

            // 按 dtype-path 分支
            if constexpr (C::NEEDS_Q1_TABLE) {
                L0C2L1_VREQ8(midL1[slot][posStart * tiling.midC0], accum, quant1L1, posCount, tiling.cout1,
                             b.conv1MPerBand, posCount, tiling.relu1 != 0, UNIT_FLAG_ENABLE_WITH_FLIP, b.conv1MPerBand);
            } else {
                L0C2L1_DEQF16(midL1[slot][posStart * tiling.midC0], accum, posCount, tiling.cout1, b.conv1MPerBand,
                              posCount, (uint8_t)fixShiftOut1, tiling.relu1 != 0, UNIT_FLAG_ENABLE_WITH_FLIP,
                              b.conv1MPerBand);
            }
        }

        SetFlag<HardEvent::MTE1_MTE2>(fmSlot ? OVL_INPUT_FREE_B : OVL_INPUT_FREE_A);
        SetFlag<HardEvent::FIX_MTE1>(slot ? OVL_MID_RDY_B : OVL_MID_RDY_A);
        if constexpr (W1_RING) {
            w1SegBase += b.conv1TileN * tiling.l0bChunks1;
        }
    }

    // ==== conv2：一个 band 全部 M 块（读 mid[slot]，MMAD + fixpipe → GM） ====
    __aicore__ inline void Conv2Band(int taskIdx, BandCtx& b, int slot)
    {
        LOAD3D_BEGIN<MidT>(load3dCtx2, b.midReal, b.wSub, tiling.cout1, tiling.kh2, tiling.kw2, b.padL2, b.padR2,
                           b.padT2, b.padB2, tiling.stride2, tiling.stride2, 1, 1);

        const int outBase = (taskIdx / tiling.nchunk) * tiling.yPlane + b.outRow0 * tiling.wo2;
        const int totalK2 = tiling.l0bChunks2 * tiling.tilesPerChunk2;

        for (int tileIdx = 0; tileIdx < b.conv2TileN; ++tileIdx) {
            const int posStart = b.conv2TileBase * tileIdx + MinI(tileIdx, b.conv2TileExtra);
            const int posCount = b.conv2TileBase + (tileIdx < b.conv2TileExtra ? 1 : 0);
            LOAD3D_PREPARE<MidT>(load3dCtx2, posStart, tiling.tileK2, posCount);
            LocalTensor<AccT> accum = accumulatorL0C;

            // 块 0 预装（段 0 首块）。
            {
                const int s0 = l0SlotParity & 1;
                const int b0 = (tiling.l0bSlot2Elems != 0) ? s0 : 0;
                const int serial0 = w2SegBase + tileIdx * tiling.l0bChunks2;
                if constexpr (W2_RING) {
                    WaitFlag<HardEvent::MTE2_MTE1>((serial0 & 1) ? OVL_W2_RDY_B : OVL_W2_RDY_A);
                }
                // B 先装（权重已在 L1）；A 后装（mid 装前等就绪）。
                WaitFlag<HardEvent::M_MTE1>(b0 ? OVL_L0B_FREE_B : OVL_L0B_FREE_A);
                if constexpr (W2_RING) {
                    L0NZ2NZ(weightL0B[b0 * l0bSlotStride], weight2L1[(serial0 & 1) * tiling.w2SegElems], alignedCout2,
                            tiling.tileK2, alignedCout2, tiling.tileK2);
                } else {
                    L0NZ2NZ(weightL0B[b0 * l0bSlotStride], weight2L1[0], alignedCout2, tiling.tileK2, alignedCout2,
                            tiling.tileK2);
                }
                SetFlag<HardEvent::MTE1_M>(b0 ? OVL_L0B_RDY_B : OVL_L0B_RDY_A);
                if constexpr (W2_RING) {
                    // tpc==1 时块 0 即完整段，须立即段末释放。
                    if (tiling.tilesPerChunk2 == 1) {
                        ReleaseW2Segment();
                    }
                }
                if (tileIdx == 0) {
                    // mid 就绪许可每 band 仅一次。
                    WaitFlag<HardEvent::FIX_MTE1>(slot ? OVL_MID_RDY_B : OVL_MID_RDY_A);
                }
                WaitFlag<HardEvent::M_MTE1>(s0 ? OVL_L0A_FREE_B : OVL_L0A_FREE_A);
                LOAD3D_RUN<MidT>(load3dCtx2, midL0A.get(s0), midL1[slot], 0);
                SetFlag<HardEvent::MTE1_M>(s0 ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);
            }

            for (int kIdx = 0; kIdx < totalK2; ++kIdx) {
                const int kOff = kIdx * tiling.tileK2;
                const int curSlot = l0SlotParity & 1;

                if (kIdx + 1 < totalK2) {
                    const int nxtJ = kIdx + 1;
                    const int nxtSlot = (l0SlotParity + 1) & 1;
                    const int nxtB = (tiling.l0bSlot2Elems != 0) ? nxtSlot : 0;
                    if constexpr (W2_RING) {
                        // 段首块：等该段环槽就绪。
                        if (nxtJ % tiling.tilesPerChunk2 == 0) {
                            const int serial = w2SegBase + tileIdx * tiling.l0bChunks2 + nxtJ / tiling.tilesPerChunk2;
                            WaitFlag<HardEvent::MTE2_MTE1>((serial & 1) ? OVL_W2_RDY_B : OVL_W2_RDY_A);
                        }
                    }
                    WaitFlag<HardEvent::M_MTE1>(nxtB ? OVL_L0B_FREE_B : OVL_L0B_FREE_A);
                    if constexpr (W2_RING) {
                        const int serial = w2SegBase + tileIdx * tiling.l0bChunks2 + nxtJ / tiling.tilesPerChunk2;
                        const int segInner = (nxtJ % tiling.tilesPerChunk2) * tiling.tileK2;
                        L0NZ2NZ(weightL0B[nxtB * l0bSlotStride],
                                weight2L1[(serial & 1) * tiling.w2SegElems + segInner * alignedCout2], alignedCout2,
                                tiling.tileK2, alignedCout2, tiling.tileK2);
                    } else {
                        L0NZ2NZ(weightL0B[nxtB * l0bSlotStride], weight2L1[nxtJ * tiling.tileK2 * alignedCout2],
                                alignedCout2, tiling.tileK2, alignedCout2, tiling.tileK2);
                    }
                    SetFlag<HardEvent::MTE1_M>(nxtB ? OVL_L0B_RDY_B : OVL_L0B_RDY_A);
                    if constexpr (W2_RING) {
                        // 段末钩子：该段末次 L0NZ2NZ 已入队，释放环槽并补装下一段。
                        if (nxtJ % tiling.tilesPerChunk2 == tiling.tilesPerChunk2 - 1) {
                            ReleaseW2Segment();
                        }
                    }
                    // A 后装。
                    WaitFlag<HardEvent::M_MTE1>(nxtSlot ? OVL_L0A_FREE_B : OVL_L0A_FREE_A);
                    LOAD3D_RUN<MidT>(load3dCtx2, midL0A.get(nxtSlot), midL1[slot], kOff + tiling.tileK2);
                    SetFlag<HardEvent::MTE1_M>(nxtSlot ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);
                }

                const int curB = (tiling.l0bSlot2Elems != 0) ? curSlot : 0;
                WaitFlag<HardEvent::MTE1_M>(curSlot ? OVL_L0A_RDY_B : OVL_L0A_RDY_A);
                WaitFlag<HardEvent::MTE1_M>(curB ? OVL_L0B_RDY_B : OVL_L0B_RDY_A);
                const bool lastK = (kIdx + 1 == totalK2);
                const uint8_t unitFlag = lastK ? UNIT_FLAG_ENABLE_WITH_FLIP : UNIT_FLAG_ENABLE_ONLY;
                // 首 K 块带 bias
                if (kIdx == 0 && tiling.hasBias2 != 0) {
                    MMAD_BIAS(accum, midL0A.get(curSlot), weightL0B[curB * l0bSlotStride], biasTable.get(1), posCount,
                              tiling.tileK2, alignedCout2, fixShiftIn2, unitFlag);
                } else {
                    MMAD(accum, midL0A.get(curSlot), weightL0B[curB * l0bSlotStride], posCount, tiling.tileK2,
                         alignedCout2, (kIdx == 0), fixShiftIn2, unitFlag);
                }

                SetFlag<HardEvent::M_MTE1>(curSlot ? OVL_L0A_FREE_B : OVL_L0A_FREE_A);
                SetFlag<HardEvent::M_MTE1>(curB ? OVL_L0B_FREE_B : OVL_L0B_FREE_A);
                l0SlotParity++;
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
        }

        SetFlag<HardEvent::MTE1_FIX>(slot ? OVL_MID_FREE_B : OVL_MID_FREE_A);
        if constexpr (W2_RING) {
            w2SegBase += b.conv2TileN * tiling.l0bChunks2;
        }
    }
};

} // namespace FusedMultiConv2d

#endif
