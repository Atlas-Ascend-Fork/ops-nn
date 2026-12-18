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
 * \file thnn_fused_lstm_cell_multirow.h
 * \brief DAV_3510 multi-row whole-tile implementation of ThnnFusedLstmCell (copied from
 *        op_kernel/thnn_fused_lstm_cell.h and re-structured).
 * One task covers tileRows consecutive whole rows (tileRows x H) instead of a single row:
 *  - inputGates / hiddenGates / cx are copied in and storage / hy / cy are copied out with ONE DataCopyPad
 *    block per tensor per tile;
 *  - the four gate planes [i, f, g, o] are de-interleaved from the raw row-major tile in UB by vector Gather
 *    (byte offsets), the storage interleave [i, f, g, o] is done by vector Scatter with the same index;
 *  - the per-element arithmetic (sum order ((ig + hg) + bIh) + bHh, Sigmoid on gates 0/1/3, Tanh +
 *    TanhPartialHighPrecision on gate 2 and cy, CAST_NONE in / CAST_RINT out for fp16 / bf16) is the one of
 *    the original per-row kernel, so the outputs are bit-identical.
 * The Gather / Scatter index tensors are rebuilt for every tile. The original per-row kernel keeps serving the
 * other SoCs, the rows that do not fit into one UB plane and the rows of which fewer than
 * MR_MIN_ROWS_PER_TILE fit into one tile (tilingData.multiRowMode == 0).
 */

#ifndef _THNN_FUSED_LSTM_CELL_MULTIROW_H_
#define _THNN_FUSED_LSTM_CELL_MULTIROW_H_

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)

#include "kernel_operator.h"

namespace ThnnFusedLstmCellNS {
namespace MultiRowNameSpace {

constexpr uint32_t cnt256B = 256 / sizeof(float);
// UB model shared with op_host/arch35/thnn_fused_lstm_cell_tiling_multirow.h (units: fp32 elements per
// plane element of the tile pitch): data queue sRaw 4 + bPlanes 4 + idx 1 + aPlanes 4 = 13, plus 9 half
// elements for fp16 / bf16; bias queue bIh planes 4 + bHh planes 4 = 8.
constexpr uint32_t MR_ALIGN_ELEMS = 8; // 32 B / sizeof(float)
constexpr uint32_t MR_DATA_F32_EQ = 13;
constexpr uint32_t MR_DATA_HALF_EQ = 9;
constexpr uint32_t MR_BIAS_F32_EQ = 8;
constexpr uint32_t MR_DMA_SLACK_BYTES = 32; // DataCopyPad 的 UB 侧按 32B 块落盘
constexpr uint32_t
    MR_VEC_READ_SLACK_BYTES = 256; // 向量按整 repeat(64 个 fp32 / 128 个 half) 读取, 末尾不足部分会越界读
constexpr uint32_t MR_ALIGN_BYTES = 32; // InitBuffer 字节数的对齐单位

constexpr uint32_t GATE_COUNT = 4;                      // 门数 [i, f, g, o]
constexpr uint32_t SIGMOID_GATE_COUNT = GATE_COUNT - 1; // Sigmoid 门数(i, f, o; g 为 Tanh 门)
constexpr float TANH_POLY_RANGE = 0.55f;                // |x| 不超过该值时 Tanh 走多项式高精度路径
constexpr uint32_t BYTES_PER_ELEM = sizeof(float); // 单个 fp32 元素的字节数, 也是 Gather / Scatter 字节索引的步长
constexpr uint32_t ROW_STRIDE_BYTES = GATE_COUNT * BYTES_PER_ELEM; // 原始 tile 一行(4 个门)的字节数
constexpr uint32_t HALF_PER_F32 = 2; // 一个 fp32 元素位置可容纳的 fp16 / bf16 元素数
// 数据队列的平面偏移(单位: pitch 个 fp32 元素)
constexpr uint32_t PLANE_SRAW = 0;
constexpr uint32_t PLANE_B0 = 4;
constexpr uint32_t PLANE_IDX = 8;
constexpr uint32_t PLANE_A = 9;
// fp16 / bf16 的 half 元素区偏移(单位: pitch 个 half 元素)
constexpr uint32_t HALF_SRAW_PLANE = HALF_PER_F32 * MR_DATA_F32_EQ;
constexpr uint32_t HALF_HRAW_PLANE = HALF_SRAW_PLANE + GATE_COUNT;
constexpr uint32_t HALF_CXHALF_PLANE = HALF_HRAW_PLANE + GATE_COUNT;
// bias 队列的平面偏移(单位: pitch 个 fp32 元素)
constexpr uint32_t PLANE_BIH = 0;
constexpr uint32_t PLANE_BHH = 4;
constexpr uint32_t PLANE_BIAS_COMPACT = 8;
constexpr uint32_t HALF_BIAS_RAW_PLANE = HALF_PER_F32 * MR_BIAS_F32_EQ;

__aicore__ inline int Ceil(int a, int b)
{
    if (b == 0) {
        return a;
    }
    return (a + b - 1) / b;
}

__aicore__ inline void TanhPartialHighPrecision(LocalTensor<float>& inputTensor, LocalTensor<float>& tanhLowTensor,
                                                LocalTensor<float>& temp1Tensor, LocalTensor<float>& temp2Tensor,
                                                uint32_t calcSizeAlign)
{
    // 新结构(参考 CUDA tanhf 小参数路径的数值特性): tanh(x) = x + x^3 * r(x^2)
    // 旧结构 x*q(x^2) 的 q 在 1 量级求值(ulp 6e-8), 舍入噪声经 *x 传到小值结果上(~1ulp 中位);
    // 新结构修正项 x^3*r(x^2) 全程在 x 量级收尾, r 在 0.33 量级求值,
    // |x|<=0.55 全域 <=1ulp(vs 旧 ~1ulp 中位/42%>1ulp@小值), 小值域达正确舍入级(0%>1ulp)
    // temp1Tensor: x^2, temp2Tensor: 多项式结果
    Mul(temp1Tensor, inputTensor, inputTensor, calcSizeAlign); // x^2
    PipeBarrier<PIPE_V>();
    Muls(temp2Tensor, temp1Tensor, -0.00661274015811f, calcSizeAlign); // r 系数 c5
    PipeBarrier<PIPE_V>();
    Adds(temp2Tensor, temp2Tensor, 0.0213028867879f, calcSizeAlign); // c4
    PipeBarrier<PIPE_V>();
    Mul(temp2Tensor, temp2Tensor, temp1Tensor, calcSizeAlign);
    PipeBarrier<PIPE_V>();
    Adds(temp2Tensor, temp2Tensor, -0.0539060619477f, calcSizeAlign); // c3
    PipeBarrier<PIPE_V>();
    Mul(temp2Tensor, temp2Tensor, temp1Tensor, calcSizeAlign);
    PipeBarrier<PIPE_V>();
    Adds(temp2Tensor, temp2Tensor, 0.133330698055f, calcSizeAlign); // c2
    PipeBarrier<PIPE_V>();
    Mul(temp2Tensor, temp2Tensor, temp1Tensor, calcSizeAlign);
    PipeBarrier<PIPE_V>();
    Adds(temp2Tensor, temp2Tensor, -0.333333307106f, calcSizeAlign); // c1, r(x^2) 完成
    PipeBarrier<PIPE_V>();
    Mul(temp2Tensor, temp2Tensor, temp1Tensor, calcSizeAlign); // x^2 * r
    PipeBarrier<PIPE_V>();
    Mul(temp2Tensor, temp2Tensor, inputTensor, calcSizeAlign); // x^3 * r
    PipeBarrier<PIPE_V>();
    Add(temp2Tensor, temp2Tensor, inputTensor, calcSizeAlign); // x + x^3*r
    PipeBarrier<PIPE_V>();
    // temp1Tensor: abs(x)
    Abs(temp1Tensor, inputTensor, calcSizeAlign);
    PipeBarrier<PIPE_V>();
    // tanhMaskTensor: mask for abs(x) <= 0.55, inplace
    auto tanhMaskTensor = temp1Tensor.template ReinterpretCast<uint8_t>();
    CompareScalar(tanhMaskTensor, temp1Tensor, TANH_POLY_RANGE, CMPMODE::LE,
                  Ceil(calcSizeAlign, cnt256B) * cnt256B); // Tanh多项式实现范围
    PipeBarrier<PIPE_V>();
    // pick higher result into tanhLowTensor
    Select(tanhLowTensor, tanhMaskTensor, temp2Tensor, tanhLowTensor, SELMODE::VSEL_TENSOR_TENSOR_MODE, calcSizeAlign);
}

template <typename dtype>
class ThnnFusedLstmCellMultiRow {
    static constexpr bool IS_HALF = Std::is_same<dtype, half>::value || Std::is_same<dtype, bfloat16_t>::value;
    // 门平面在 UB 中的存放顺序为 [g, i, f, o](tanh 门放最前, 三个 Sigmoid 门连续可融合), GATE_OF_PLANE[k] 为
    // 平面 k 对应的门序号(原始布局 [i, f, g, o] 中的下标)
    static constexpr uint32_t GATE_OF_PLANE[GATE_COUNT] = {2, 0, 1, 3};

public:
    explicit __aicore__ inline ThnnFusedLstmCellMultiRow(const ThnnFusedLstmCellTilingData& tilingData)
        : tilingData(tilingData)
    {}

    __aicore__ inline void Init(GM_ADDR inputGates, GM_ADDR hiddenGates, GM_ADDR cx, GM_ADDR inputBias,
                                GM_ADDR hiddenBias, GM_ADDR hy, GM_ADDR cy, GM_ADDR storage)
    {
        igatesGM.SetGlobalBuffer((__gm__ dtype*)inputGates, tilingData.BH * GATE_COUNT);
        hgatesGM.SetGlobalBuffer((__gm__ dtype*)hiddenGates, tilingData.BH * GATE_COUNT);
        c0GM.SetGlobalBuffer((__gm__ dtype*)cx, tilingData.BH);
        bIhGM.SetGlobalBuffer((__gm__ dtype*)inputBias, tilingData.H * GATE_COUNT);
        bHhGM.SetGlobalBuffer((__gm__ dtype*)hiddenBias, tilingData.H * GATE_COUNT);
        hyGM.SetGlobalBuffer((__gm__ dtype*)hy, tilingData.BH);
        cyGM.SetGlobalBuffer((__gm__ dtype*)cy, tilingData.BH);
        storageGM.SetGlobalBuffer((__gm__ dtype*)storage, tilingData.BH * GATE_COUNT);
        cols = static_cast<uint32_t>(tilingData.H);
        rhFull = static_cast<uint32_t>(tilingData.tileRows * tilingData.H);
        pitch = (rhFull + MR_ALIGN_ELEMS - 1U) / MR_ALIGN_ELEMS * MR_ALIGN_ELEMS;
        uint32_t dataBytes = pitch * MR_DATA_F32_EQ * sizeof(float) +
                             (IS_HALF ? pitch * MR_DATA_HALF_EQ * sizeof(dtype) : 0U);
        // 紧凑 bias 落地区: bIh[4H] + bHh[4H] 的 fp32, fp16/bf16 再加各自的原始 dtype 副本(各区 32B 对齐)
        biasCpF = (cols * GATE_COUNT + MR_ALIGN_ELEMS - 1U) / MR_ALIGN_ELEMS * MR_ALIGN_ELEMS;
        biasCpH = (cols * GATE_COUNT + 2U * MR_ALIGN_ELEMS - 1U) / (2U * MR_ALIGN_ELEMS) * (2U * MR_ALIGN_ELEMS);
        uint32_t biasBytes = pitch * MR_BIAS_F32_EQ * sizeof(float) + biasCpF * 2U * sizeof(float) +
                             (IS_HALF ? biasCpH * 2U * sizeof(dtype) : 0U);
        // InitBuffer 的字节数按 32B 向上取整(fp16/bf16 的数据队列在 pitch/8 为奇数时不是 32B 的整数倍);
        // 至多 31B 的填充由 host 侧预留的 MR_UB_RSV_SIZE 覆盖, 不计入 UB 模型
        dataBytes = (dataBytes + MR_ALIGN_BYTES - 1U) / MR_ALIGN_BYTES * MR_ALIGN_BYTES;
        biasBytes = (biasBytes + MR_ALIGN_BYTES - 1U) / MR_ALIGN_BYTES * MR_ALIGN_BYTES;
        pipe.InitBuffer(biasQue, 1, biasBytes + MR_DMA_SLACK_BYTES + MR_VEC_READ_SLACK_BYTES);
        pipe.InitBuffer(que, 1, dataBytes + MR_DMA_SLACK_BYTES + MR_VEC_READ_SLACK_BYTES);
    }

    __aicore__ inline void Process()
    {
        if (tilingData.B == 0ULL || tilingData.tileRows == 0U || tilingData.usedCores == 0U) {
            return;
        }
        // 每核处理一段连续的行, 行数至多相差 1
        uint64_t rowsPerCore = (tilingData.B + tilingData.usedCores - 1ULL) / tilingData.usedCores;
        uint64_t rowStart = static_cast<uint64_t>(GetBlockIdx()) * rowsPerCore;
        if (rowStart >= tilingData.B) {
            return;
        }
        uint64_t rowEnd = rowStart + rowsPerCore;
        if (rowEnd > tilingData.B) {
            rowEnd = tilingData.B;
        }
        bool biasReady = false;
        for (uint64_t row0 = rowStart; row0 < rowEnd; row0 += tilingData.tileRows) {
            uint64_t left = rowEnd - row0;
            uint32_t rows = static_cast<uint32_t>(left < tilingData.tileRows ? left : tilingData.tileRows);
            ProcessOneTile(row0, rows, biasReady);
        }
        if (biasReady) {
            biasQue.FreeTensor(biasTensor);
        }
    }

    __aicore__ inline void ProcessOneTile(uint64_t row0, uint32_t rows, bool& biasReady)
    {
        uint32_t rh = rows * cols;     // 单个门平面的元素数
        uint32_t n4 = rh * GATE_COUNT; // 原始 gates tile 的元素数
        ubTotal = que.AllocTensor<float>();
        SetPlanes();
        if (!biasReady) {
            LoadBias();
            biasReady = true;
        }
        CopyIn(row0, rh, n4);
        Compute(rh, n4);
        CopyOut(row0, rh, n4);
    }

    // ---- 数据队列 UB 布局(fp32 元素偏移, 单位 pitch) ---------------------------------------------------
    //   [0,4·pitch) sRaw: inputGates 原始 tile -> + hiddenGates(原始行主序门和) -> Gather 源;
    //                Gather 之后复用为 TanhPartialHighPrecision 的 temp1[2·pitch], 最后复用为 storage 原始 tile
    //   [4·pitch,8·pitch) b0 cx | b1 g | b2 i*g / tanh(cy) | b3 hy
    //   [8·pitch,9·pitch) idx: Gather / Scatter 索引(int32, 字节偏移), 每 tile 重建
    //   [9·pitch,13·pitch) aPlane[0..3] = [g, i, f, o] 四个门平面; 搬入时该区先作为 hiddenGates 原始 tile 的落地缓冲
    //   fp16/bf16(half 元素偏移, 相对 ubTotal 转 half 后): [26·pitch,30·pitch) sHalf -> storage | [30·pitch,34·pitch)
    //   hHalf -> hy | [34·pitch,35·pitch) cxHalf -> cy(各 32B 对齐)
    __aicore__ inline void SetPlanes()
    {
        sRaw = ubTotal[PLANE_SRAW * pitch];
        b0 = ubTotal[(PLANE_B0 + 0) * pitch];
        b1 = ubTotal[(PLANE_B0 + 1) * pitch];
        b2 = ubTotal[(PLANE_B0 + 2) * pitch];
        b3 = ubTotal[(PLANE_B0 + 3) * pitch];
        idx = ubTotal[PLANE_IDX * pitch].template ReinterpretCast<int32_t>();
        idxU = ubTotal[PLANE_IDX * pitch].template ReinterpretCast<uint32_t>();
        aAll = ubTotal[PLANE_A * pitch];
        for (uint32_t g = 0; g < GATE_COUNT; g++) {
            aPlane[g] = ubTotal[(PLANE_A + g) * pitch];
        }
        if constexpr (IS_HALF) {
            auto halfAll = ubTotal.template ReinterpretCast<dtype>();
            sHalf = halfAll[HALF_SRAW_PLANE * pitch];
            hHalf = halfAll[HALF_HRAW_PLANE * pitch];
            cxHalf = halfAll[HALF_CXHALF_PLANE * pitch];
            hyHalf = hHalf[0];
            cyHalf = cxHalf; // cx 已 Cast 到 b0, 该区随后复用为 cy
        }
    }

    // ---- bias 队列 UB 布局(fp32 元素偏移, 单位 pitch) --------------------------------------------------
    //   [0,4·pitch) bIh 四个门平面 | [4·pitch,8·pitch) bHh 四个门平面(核内常驻, 平面顺序同 aPlane, 按平面元素
    //   j = r*H + h 展开)
    //   [8·pitch,8·pitch+cpF) bIh 紧凑 fp32 | [8·pitch+cpF,8·pitch+2·cpF) bHh 紧凑 fp32(cpF = 4H 向上取整到 8 个元素)
    //   fp16/bf16(half 元素偏移): [16·pitch+2·cpF,16·pitch+2·cpF+cpH) bIh 原始 | 其后 cpH 个元素为 bHh 原始
    //   (cpH = 4H 取整到 16)
    __aicore__ inline void SetBiasPlanes()
    {
        LocalTensor<float> f32 = biasTensor.template ReinterpretCast<float>();
        bIhAll = f32[PLANE_BIH * pitch];
        bHhAll = f32[PLANE_BHH * pitch];
        bIhCompact = f32[PLANE_BIAS_COMPACT * pitch];
        bHhCompact = f32[PLANE_BIAS_COMPACT * pitch + biasCpF];
        for (uint32_t g = 0; g < GATE_COUNT; g++) {
            bIhPlane[g] = bIhAll[g * pitch];
            bHhPlane[g] = bHhAll[g * pitch];
        }
        if constexpr (IS_HALF) {
            auto halfAll = biasTensor.template ReinterpretCast<dtype>();
            bIhHalf = halfAll[HALF_BIAS_RAW_PLANE * pitch + HALF_PER_F32 * biasCpF];
            bHhHalf = halfAll[HALF_BIAS_RAW_PLANE * pitch + HALF_PER_F32 * biasCpF + biasCpH];
        }
    }

    // idx = j, tmpI = j / cols(tmpF 为 int32 -> fp32 的中转)
    // DAV_3510 的 Divs 不支持 int32, 行号 r = j / cols 用 fp32 除法加 CAST_TRUNC 求得. 一致性依据: j 与 cols 均远小于
    // 2^24(cnt = rows * cols <= tileRows * cols <= planeElems), int32 -> fp32 无舍入, fp32 除法为正确舍入;
    // 商 r + h / cols(h < cols)被舍入到 r + 1 需要 1 / cols 不大于 fp32 在 r + 1 处的半 ulp, 即 (r + 1) * cols 不小于
    // 2^24, 而这里 (r + 1) * cols 不超过 2 * planeElems, 因此截断结果与整数除法一致.
    __aicore__ inline void BuildRowIndex(const LocalTensor<float>& tmpF, const LocalTensor<int32_t>& tmpI, uint32_t cnt)
    {
        CreateVecIndex(idx, static_cast<int32_t>(0), cnt); // j
        PipeBarrier<PIPE_V>();
        Cast(tmpF, idx, RoundMode::CAST_NONE, cnt);
        PipeBarrier<PIPE_V>();
        Divs(tmpF, tmpF, static_cast<float>(cols), cnt);
        PipeBarrier<PIPE_V>();
        Cast(tmpI, tmpF, RoundMode::CAST_TRUNC, cnt); // r, float -> int32 在 DAV_3510 上必须显式舍入模式
        PipeBarrier<PIPE_V>();
    }

    // 去交织索引(字节): 门 g 平面的第 j 个元素(j = r*cols + h)取自原始 tile 的第 (4r + g)*cols + h 个元素,
    // 门偏移 g*cols 由 Gather / Scatter 的 base offset 提供。
    __aicore__ inline void BuildDeintIndex(const LocalTensor<float>& tmpF, const LocalTensor<int32_t>& tmpI,
                                           uint32_t cnt)
    {
        BuildRowIndex(tmpF, tmpI, cnt);
        // 字节偏移 = ROW_STRIDE_BYTES * cols * r + BYTES_PER_ELEM * h = BYTES_PER_ELEM * j +
        // (ROW_STRIDE_BYTES - BYTES_PER_ELEM) * cols * r
        Muls(tmpI, tmpI, static_cast<int32_t>((ROW_STRIDE_BYTES - BYTES_PER_ELEM) * cols), cnt);
        PipeBarrier<PIPE_V>();
        Muls(idx, idx, static_cast<int32_t>(BYTES_PER_ELEM), cnt);
        PipeBarrier<PIPE_V>();
        Add(idx, idx, tmpI, cnt);
        PipeBarrier<PIPE_V>();
    }

    // bias 展开索引(字节): 门 g 平面的第 j 个元素取 bias 的第 g*cols + h 个值
    __aicore__ inline void BuildBiasIndex(const LocalTensor<float>& tmpF, const LocalTensor<int32_t>& tmpI,
                                          uint32_t cnt)
    {
        BuildRowIndex(tmpF, tmpI, cnt);
        Muls(tmpI, tmpI, static_cast<int32_t>(cols), cnt); // cols*r
        PipeBarrier<PIPE_V>();
        Sub(idx, idx, tmpI, cnt); // h
        PipeBarrier<PIPE_V>();
        Muls(idx, idx, static_cast<int32_t>(BYTES_PER_ELEM), cnt); // 字节偏移 BYTES_PER_ELEM * h
        PipeBarrier<PIPE_V>();
    }

    // 每核一次: 两个 bias 各一条 DataCopyPad 搬入紧凑缓冲, 再 Gather 展开为常驻的门平面
    __aicore__ inline void LoadBias()
    {
        biasTensor = biasQue.AllocTensor<dtype>();
        SetBiasPlanes();
        uint32_t biasLen = cols * GATE_COUNT;
        DataCopyExtParams one{1, biasLen * static_cast<uint32_t>(sizeof(dtype)), 0, 0, 0};
        DataCopyPadExtParams<dtype> pad{false, 0, 0, 0};
        if constexpr (IS_HALF) {
            DataCopyPad(bIhHalf, bIhGM[0], one, pad);
            DataCopyPad(bHhHalf, bHhGM[0], one, pad);
        } else {
            DataCopyPad(bIhCompact.template ReinterpretCast<dtype>()[0], bIhGM[0], one, pad);
            DataCopyPad(bHhCompact.template ReinterpretCast<dtype>()[0], bHhGM[0], one, pad);
        }
        biasQue.EnQue(biasTensor);
        biasTensor = biasQue.DeQue<dtype>();
        SetBiasPlanes();
        if constexpr (IS_HALF) {
            Cast(bIhCompact, bIhHalf, RoundMode::CAST_NONE, biasLen);
            Cast(bHhCompact, bHhHalf, RoundMode::CAST_NONE, biasLen);
            PipeBarrier<PIPE_V>();
        }
        // 索引构建的临时缓冲只用 b1 / b2(非搬运落地区, 且此后才写入), 避免与随后的 MTE2 搬入抢占 sRaw
        BuildBiasIndex(b1, b2.template ReinterpretCast<int32_t>(), rhFull);
        for (uint32_t k = 0; k < GATE_COUNT; k++) {
            Gather(bIhPlane[k], bIhCompact, idxU, GATE_OF_PLANE[k] * cols * BYTES_PER_ELEM, rhFull);
            Gather(bHhPlane[k], bHhCompact, idxU, GATE_OF_PLANE[k] * cols * BYTES_PER_ELEM, rhFull);
        }
        PipeBarrier<PIPE_V>();
    }

    // 整 tile 每 tensor 至多一条 DataCopyPad 块; 搬入后经队列 EnQue/DeQue 完成 MTE2 -> V 同步
    __aicore__ inline void CopyIn(uint64_t row0, uint32_t rh, uint32_t n4)
    {
        uint32_t elemBytes = static_cast<uint32_t>(sizeof(dtype));
        DataCopyExtParams one{1, n4 * elemBytes, 0, 0, 0};
        DataCopyExtParams oneC{1, rh * elemBytes, 0, 0, 0};
        DataCopyPadExtParams<dtype> pad{false, 0, 0, 0};
        uint64_t gateOffset = row0 * cols * GATE_COUNT;
        if constexpr (IS_HALF) {
            DataCopyPad(sHalf, igatesGM[gateOffset], one, pad);
            DataCopyPad(hHalf, hgatesGM[gateOffset], one, pad);
            DataCopyPad(cxHalf, c0GM[row0 * cols], oneC, pad);
        } else {
            DataCopyPad(sRaw.template ReinterpretCast<dtype>()[0], igatesGM[gateOffset], one, pad);
            DataCopyPad(aAll.template ReinterpretCast<dtype>()[0], hgatesGM[gateOffset], one, pad);
            DataCopyPad(b0.template ReinterpretCast<dtype>()[0], c0GM[row0 * cols], oneC, pad);
        }

        que.EnQue<TPosition::GM, TPosition::VECIN, float>(ubTotal);
        ubTotal = que.DeQue<TPosition::GM, TPosition::VECIN, float>();
    }

    // 计算结束后经队列 EnQue/DeQue 完成 V -> MTE3 同步
    __aicore__ inline void Compute(uint32_t rh, uint32_t n4)
    {
        LocalTensor<float> hRaw = aAll; // hiddenGates 原始 tile(fp32)
        if constexpr (IS_HALF) {
            Cast(sRaw, sHalf, RoundMode::CAST_NONE, n4);
            Cast(hRaw, hHalf, RoundMode::CAST_NONE, n4);
            Cast(b0, cxHalf, RoundMode::CAST_NONE, rh);
            PipeBarrier<PIPE_V>();
        }
        // ig + hg, 保持原始行主序布局
        Add(sRaw, sRaw, hRaw, n4);
        PipeBarrier<PIPE_V>();
        // 门平面由 UB 内向量 Gather 生成(索引每 tile 重建); b1/b2 此时空闲, 作为索引构建的临时缓冲
        BuildDeintIndex(b1, b2.template ReinterpretCast<int32_t>(), rh);
        for (uint32_t k = 0; k < GATE_COUNT; k++) {
            Gather(aPlane[k], sRaw, idxU, GATE_OF_PLANE[k] * cols * BYTES_PER_ELEM, rh);
        }
        PipeBarrier<PIPE_V>();
        // ((ig + hg) + bIh) + bHh
        if (rh == rhFull) {
            // 整 tile: 四个门平面连续, 按 pitch 融合计算(至多 7 个填充 lane 不参与输出)
            Add(aAll, aAll, bIhAll, GATE_COUNT * pitch);
            PipeBarrier<PIPE_V>();
            Add(aAll, aAll, bHhAll, GATE_COUNT * pitch);
            PipeBarrier<PIPE_V>();
            Sigmoid(aAll[pitch], aAll[pitch], SIGMOID_GATE_COUNT * pitch); // i f o
            PipeBarrier<PIPE_V>();
        } else {
            for (uint32_t k = 0; k < GATE_COUNT; k++) {
                Add(aPlane[k], aPlane[k], bIhPlane[k], rh);
            }
            PipeBarrier<PIPE_V>();
            for (uint32_t k = 0; k < GATE_COUNT; k++) {
                Add(aPlane[k], aPlane[k], bHhPlane[k], rh);
            }
            PipeBarrier<PIPE_V>();
            Sigmoid(aPlane[1], aPlane[1], rh); // i
            PipeBarrier<PIPE_V>();
            Sigmoid(aPlane[2], aPlane[2], rh); // f
            PipeBarrier<PIPE_V>();
            Sigmoid(aPlane[3], aPlane[3], rh); // o
            PipeBarrier<PIPE_V>();
        }
        // temp 复用已空闲的 sRaw 区
        LocalTensor<float> temp1 = sRaw[0];
        LocalTensor<float> temp2 = sRaw[pitch];
        // g = tanh(gate2): aPlane[0] 为输入, b1 为 Tanh 结果并被高精度修正
        Tanh(b1, aPlane[0], rh);
        PipeBarrier<PIPE_V>();
        TanhPartialHighPrecision(aPlane[0], b1, temp1, temp2, rh);
        PipeBarrier<PIPE_V>();
        // cy = f*cx + i*g
        Mul(b0, aPlane[2], b0, rh);
        PipeBarrier<PIPE_V>();
        Mul(b2, aPlane[1], b1, rh);
        PipeBarrier<PIPE_V>();
        Add(b0, b0, b2, rh);
        PipeBarrier<PIPE_V>();
        Tanh(b2, b0, rh);
        PipeBarrier<PIPE_V>();
        TanhPartialHighPrecision(b0, b2, temp1, temp2, rh);
        PipeBarrier<PIPE_V>();
        // hy = o * tanh(cy)
        Mul(b3, aPlane[3], b2, rh);
        PipeBarrier<PIPE_V>();
        // storage 按行交织 [i, f, g, o], 写回一条连续块
        Scatter(sRaw, aPlane[1], idxU, 0U * cols * BYTES_PER_ELEM, rh);
        PipeBarrier<PIPE_V>();
        Scatter(sRaw, aPlane[2], idxU, 1U * cols * BYTES_PER_ELEM, rh);
        PipeBarrier<PIPE_V>();
        Scatter(sRaw, b1, idxU, 2U * cols * BYTES_PER_ELEM, rh);
        PipeBarrier<PIPE_V>();
        Scatter(sRaw, aPlane[3], idxU, 3U * cols * BYTES_PER_ELEM, rh);
        PipeBarrier<PIPE_V>();
        if constexpr (IS_HALF) {
            Cast(sHalf, sRaw, RoundMode::CAST_RINT, n4);
            Cast(hyHalf, b3, RoundMode::CAST_RINT, rh);
            Cast(cyHalf, b0, RoundMode::CAST_RINT, rh);
            PipeBarrier<PIPE_V>();
        }

        que.EnQue<TPosition::VECOUT, TPosition::GM, float>(ubTotal);
        ubTotal = que.DeQue<TPosition::VECOUT, TPosition::GM, float>();
    }

    __aicore__ inline void CopyOut(uint64_t row0, uint32_t rh, uint32_t n4)
    {
        uint32_t elemBytes = static_cast<uint32_t>(sizeof(dtype));
        DataCopyExtParams one{1, n4 * elemBytes, 0, 0, 0};
        DataCopyExtParams oneC{1, rh * elemBytes, 0, 0, 0};
        LocalTensor<dtype> stLocal = sRaw.template ReinterpretCast<dtype>()[0];
        LocalTensor<dtype> hyLocal = b3.template ReinterpretCast<dtype>()[0];
        LocalTensor<dtype> cyLocal = b0.template ReinterpretCast<dtype>()[0];
        if constexpr (IS_HALF) {
            stLocal = sHalf;
            hyLocal = hyHalf;
            cyLocal = cyHalf;
        }
        DataCopyPad(storageGM[row0 * cols * GATE_COUNT], stLocal, one);
        DataCopyPad(hyGM[row0 * cols], hyLocal, oneC);
        DataCopyPad(cyGM[row0 * cols], cyLocal, oneC);

        que.FreeTensor(ubTotal);
    }

public:
    const ThnnFusedLstmCellTilingData& tilingData;
    TPipe pipe;
    // input
    GlobalTensor<dtype> igatesGM; // [B, 4H]
    GlobalTensor<dtype> hgatesGM; // [B, 4H]
    GlobalTensor<dtype> c0GM;     // [B, H]
    GlobalTensor<dtype> bIhGM;    // (4H,)
    GlobalTensor<dtype> bHhGM;    // (4H,)
    // output
    GlobalTensor<dtype> hyGM;      // [B, H]
    GlobalTensor<dtype> cyGM;      // [B, H]
    GlobalTensor<dtype> storageGM; // [B, 4H]
    // Local Mem
    TQueBind<TPosition::VECIN, TPosition::VECOUT, 1> que;
    TQue<TPosition::VECIN, 1> biasQue;
    LocalTensor<float> ubTotal;
    LocalTensor<dtype> biasTensor;
    // data queue
    LocalTensor<float> sRaw;
    LocalTensor<float> b0;
    LocalTensor<float> b1;
    LocalTensor<float> b2;
    LocalTensor<float> b3;
    LocalTensor<int32_t> idx;
    LocalTensor<uint32_t> idxU;
    LocalTensor<float> aAll;
    LocalTensor<float> aPlane[GATE_COUNT];
    LocalTensor<dtype> sHalf;
    LocalTensor<dtype> hHalf;
    LocalTensor<dtype> cxHalf;
    LocalTensor<dtype> hyHalf;
    LocalTensor<dtype> cyHalf;
    // bias queue
    LocalTensor<float> bIhAll;
    LocalTensor<float> bHhAll;
    LocalTensor<float> bIhPlane[GATE_COUNT];
    LocalTensor<float> bHhPlane[GATE_COUNT];
    LocalTensor<float> bIhCompact;
    LocalTensor<float> bHhCompact;
    LocalTensor<dtype> bIhHalf;
    LocalTensor<dtype> bHhHalf;
    // info
    uint32_t cols = 0;    // H
    uint32_t rhFull = 0;  // 整 tile 的单平面元素数 tileRows * H
    uint32_t pitch = 0;   // 平面 pitch(32B 对齐)
    uint32_t biasCpF = 0; // 紧凑 bias fp32 区 pitch(float 元素, 8 对齐)
    uint32_t biasCpH = 0; // 紧凑 bias 原始 dtype 区 pitch(half 元素, 16 对齐)
};

} // namespace MultiRowNameSpace
} // namespace ThnnFusedLstmCellNS

#endif

#endif // _THNN_FUSED_LSTM_CELL_MULTIROW_H_
