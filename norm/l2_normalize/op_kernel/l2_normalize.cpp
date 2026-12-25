/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// =============================================================================
// norm/l2_normalize/op_kernel/l2_normalize.cpp
// =============================================================================
//
// ROLE: Ascend C kernel entry point for L2Normalize (Ascend 950 / Ascend 960 / arch35 only).
//   核函数签名：
//     template <bool isGroup, bool isEmptyTensor>
//     __global__ __aicore__ void l2_normalize(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling);
//   - 形参顺序 = 算子原型 tensor 定义顺序（x, y）+ 末尾固定 workspace + tiling；
//     axis / eps 均为 attr，非 tensor 输入，无对应 GM 形参。
//   - 模板参数为 TilingKey 双 bool 轴（isGroup / isEmptyTensor）；
//     dtype 走编译期 DTYPE_X 实例化（每 dtype 组合一个 binary），不走 TilingKey 运行时分支。
//   - base 模板处理通用非空输入；empty 模板对空 tensor 全核早退；group 模板以
//     A×R 二维分核执行三阶段计算：partial 写 workspace → SyncAll → RA 二次归约
//     得 denom → keepdims 广播除法。
// =============================================================================

#include "kernel_operator.h"                   // Ascend C kernel framework (AscendC:: namespace)
#include "arch35/l2_normalize_tiling_struct.h" // L2NormalizeTilingData / L2NormalizeEmptyTilingData
#include "arch35/l2_normalize_struct.h"        // TPL 声明（isGroup / isEmptyTensor 双 bool 轴）
#include "arch35/l2_normalize_base.h"          // Base 模板 kernel 类（TPL_SEL_0）
#include "arch35/l2_normalize_empty.h"         // Empty 模板 kernel 类（TPL_SEL_1）
#include "arch35/l2_normalize_group.h"         // Group 模板 kernel 类（TPL_SEL_2）
#include "simt_api/asc_simt.h"

namespace NsL2Normalize {
constexpr uint32_t LAYOUT_THREADS = 512;

template <typename DType, bool Restore>
__simt_vf__ __aicore__ LAUNCH_BOUND(LAYOUT_THREADS) inline void PackRows(__gm__ DType* original, __gm__ DType* dense,
                                                                         uint32_t count, uint32_t reduceOuter,
                                                                         uint32_t keepMiddle, uint32_t reduceInner,
                                                                         uint32_t keepInner)
{
    const uint32_t reduction = reduceOuter * reduceInner;
    for (uint32_t pos = blockIdx.x * blockDim.x + threadIdx.x; pos < count; pos += gridDim.x * blockDim.x) {
        const uint32_t row = pos / reduction;
        const uint32_t col = pos % reduction;
        const uint32_t middle = row / keepInner;
        uint32_t offset = (middle / keepMiddle * reduceOuter + col / reduceInner) * keepMiddle + middle % keepMiddle;
        offset = (offset * reduceInner + col % reduceInner) * keepInner + row % keepInner;
        if constexpr (Restore) {
            original[offset] = dense[pos];
        } else {
            dense[pos] = original[offset];
        }
    }
}

template <typename DType, bool Restore>
__simd_vf__ inline void TransposeTile(__ubuf__ DType* source, __ubuf__ DType* dest, uint32_t rows, uint16_t cols,
                                      uint32_t pitch, uint16_t repeats)
{
    using Index = typename std::conditional<sizeof(DType) == 4, uint32_t, uint16_t>::type;
    using Signed = typename std::conditional<sizeof(DType) == 4, int32_t, int16_t>::type;
    Reg::RegTensor<Index> lanes, stride, index;
    Reg::RegTensor<DType> data;
    auto all = Reg::CreateMask<DType, Reg::MaskPattern::ALL>();
    Reg::Arange(reinterpret_cast<Reg::RegTensor<Signed>&>(lanes), 0);
    Reg::Muls(stride, lanes, static_cast<Index>(cols), all);
    for (uint16_t rep = 0; rep < repeats; ++rep) {
        const uint32_t offset = rep * (256 / sizeof(DType));
        auto mask = Reg::UpdateMask<DType>(rows);
        for (uint16_t col = 0; col < cols; ++col) {
            Reg::Adds(index, stride, static_cast<Index>(col), mask);
            if constexpr (Restore) {
                Reg::LoadAlign(data, source + col * pitch + offset);
                Reg::Scatter(dest + offset * cols, data, index, mask);
            } else {
                Reg::Gather(data, source + offset * cols, index, mask);
                Reg::StoreAlign(dest + col * pitch + offset, data, mask);
            }
        }
    }
}

template <typename DType, bool Restore>
__aicore__ inline void CopyLayout(GM_ADDR original, GM_ADDR dense, const L2NormalizeTilingData& td, TPipe& pipe)
{
    uint32_t reduceOuter = td.layoutDims[1], keepMiddle = td.layoutDims[2];
    uint32_t height = td.layoutDims[3], width = td.layoutDims[4];
    if (height == 1 && width == 1) {
        height = reduceOuter;
        width = keepMiddle;
        reduceOuter = 1;
        keepMiddle = 1;
    }
    if (width <= 32 && height >= 256) {
        constexpr uint32_t lanes = 256 / sizeof(DType);
        uint32_t tileRows = 8192 / width / lanes * lanes;
        const uint32_t chunks = CeilDivU32(height, tileRows);
        const uint32_t tiles = td.layoutDims[0] * reduceOuter * keepMiddle * chunks;
        const uint32_t stride = reduceOuter * height;
        TQue<QuePosition::VECIN, 1> in;
        TQue<QuePosition::VECOUT, 1> out;
        const uint32_t bufBytes = tileRows * width * sizeof(DType) + 256;
        pipe.InitBuffer(in, 1, bufBytes);
        pipe.InitBuffer(out, 1, bufBytes);
        GlobalTensor<DType> src, dst;
        src.SetGlobalBuffer(reinterpret_cast<__gm__ DType*>(Restore ? dense : original));
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ DType*>(Restore ? original : dense));
        for (uint32_t tile = GetBlockIdx(); tile < tiles; tile += GetBlockNum()) {
            const uint32_t plane = tile / chunks;
            const uint32_t start = tile % chunks * tileRows;
            const uint32_t rows = height - start < tileRows ? height - start : tileRows;
            const uint32_t base = (plane * height + start) * width;
            const uint32_t batch = plane / keepMiddle;
            const uint32_t packed = ((batch / reduceOuter * keepMiddle + plane % keepMiddle) * width) * stride +
                                    batch % reduceOuter * height + start;
            const uint32_t pitch = CeilAlignU32(rows, 32 / sizeof(DType));
            DataCopyExtParams linear{1, static_cast<uint32_t>(rows * width * sizeof(DType)), 0, 0, 0};
            DataCopyExtParams stripes{static_cast<uint16_t>(width), static_cast<uint32_t>(rows * sizeof(DType)), 0, 0,
                                      0};
            uint32_t gap = (stride - rows) * sizeof(DType);
            if constexpr (Restore) {
                stripes.srcStride = gap;
            } else {
                stripes.dstStride = gap;
            }
            auto input = in.template AllocTensor<DType>();
            DataCopyPad(input, src[Restore ? packed : base], Restore ? stripes : linear,
                        DataCopyPadExtParams<DType>{false, 0, 0, 0});
            in.EnQue(input);
            input = in.template DeQue<DType>();
            auto output = out.template AllocTensor<DType>();
            asc_vf_call<TransposeTile<DType, Restore>>(reinterpret_cast<__ubuf__ DType*>(input.GetPhyAddr()),
                                                       reinterpret_cast<__ubuf__ DType*>(output.GetPhyAddr()), rows,
                                                       static_cast<uint16_t>(width), pitch,
                                                       static_cast<uint16_t>(CeilDivU32(rows, lanes)));
            in.FreeTensor(input);
            out.EnQue(output);
            output = out.template DeQue<DType>();
            DataCopyPad(dst[Restore ? base : packed], output, Restore ? linear : stripes);
            out.FreeTensor(output);
        }
        PipeBarrier<PIPE_ALL>();
        pipe.Reset();
        return;
    }
    asc_vf_call<PackRows<DType, Restore>>(dim3(LAYOUT_THREADS), reinterpret_cast<__gm__ DType*>(original),
                                          reinterpret_cast<__gm__ DType*>(dense), td.layoutElements, td.layoutDims[1],
                                          td.layoutDims[2], td.layoutDims[3], td.layoutDims[4]);
}

template <typename DType>
__simt_vf__ __aicore__ LAUNCH_BOUND(LAYOUT_THREADS) inline void ShortRows(__gm__ DType* src, __gm__ DType* dst,
                                                                          uint32_t slices, uint32_t width,
                                                                          uint32_t tail, float eps)
{
    for (uint32_t slice = blockIdx.x * blockDim.x + threadIdx.x; slice < slices; slice += gridDim.x * blockDim.x) {
        uint32_t start = (slice / tail) * tail * width + slice % tail;
        float sum = 0.0f, correction = 0.0f;
        for (uint32_t idx = 0; idx < width; ++idx) {
            float value = static_cast<float>(src[start + idx * tail]);
            float square = value * value;
            float next = sum + square;
            float error = square > sum ? (square - next) + sum : (sum - next) + square;
            correction += error == error ? error : 0.0f;
            sum = next;
        }
        sum += correction;
        float norm = sqrtf(sum < eps ? eps : sum);
        for (uint32_t idx = 0; idx < width; ++idx) {
            dst[start + idx * tail] = static_cast<DType>(static_cast<float>(src[start + idx * tail]) / norm);
        }
    }
}

template <typename DType>
__simd_vf__ inline void PointwiseNorm(__ubuf__ DType* input, __ubuf__ DType* output, uint32_t count, float floor,
                                      uint16_t repeats)
{
    using namespace AscendC;
    Reg::RegTensor<float> value, denom;
    Reg::RegTensor<DType> packed;
    for (uint16_t iter = 0; iter < repeats; ++iter) {
        auto mask = Reg::UpdateMask<float>(count);
        const uint32_t offset = iter * REP_F32;
        if constexpr (IsSameType<DType, float>::value) {
            Reg::LoadAlign(value, input + offset);
        } else {
            Reg::LoadAlign<DType, Reg::LoadDist::DIST_UNPACK_B16>(packed, input + offset);
            Reg::Cast<float, DType, CAST_TRAIT_TO_FP32>(value, packed, mask);
        }
        Reg::Abs(denom, value, mask);
        Reg::Maxs(denom, denom, floor, mask);
        if constexpr (IsSameType<DType, float>::value) {
            Reg::Div<float, &SCALE_DIV_MODE>(value, value, denom, mask);
            Reg::StoreAlign(output + offset, value, mask);
        } else {
            Reg::Div<float, &DIV_MODE_FP16_0ULP>(value, value, denom, mask);
            Reg::Cast<DType, float, CAST_TRAIT_FROM_FP32_FP16>(packed, value, mask);
            Reg::StoreAlign<DType, Reg::StoreDist::DIST_PACK_B32>(output + offset, packed, mask);
        }
    }
}

template <typename DType>
__aicore__ inline void RunPointwise(GM_ADDR x, GM_ADDR y, const L2NormalizeTilingData& td, AscendC::TPipe& pipe)
{
    using namespace AscendC;
    constexpr uint32_t tile = 8192;
    TQue<QuePosition::VECIN, 1> in;
    TQue<QuePosition::VECOUT, 1> out;
    GlobalTensor<DType> src, dst;
    src.SetGlobalBuffer(reinterpret_cast<__gm__ DType*>(x));
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ DType*>(y));
    const uint32_t length = td.pointwiseElements;
    const uint32_t span = CeilDivU32(CeilDivU32(length, GetBlockNum()), REP_F32) * REP_F32;
    const uint32_t limit = (GetBlockIdx() + 1U) * span;
    const uint32_t end = length < limit ? length : limit;
    pipe.InitBuffer(in, 1, tile * sizeof(DType));
    pipe.InitBuffer(out, 1, tile * sizeof(DType));
    for (uint32_t offset = GetBlockIdx() * span; offset < end; offset += tile) {
        const uint32_t size = tile < end - offset ? tile : end - offset;
        DataCopyExtParams copy{1, static_cast<uint32_t>(size * sizeof(DType)), 0, 0, 0};
        auto input = in.template AllocTensor<DType>();
        DataCopyPad(input, src[offset], copy, DataCopyPadExtParams<DType>{false, 0, 0, 0});
        in.EnQue(input);
        input = in.template DeQue<DType>();
        auto output = out.template AllocTensor<DType>();
        asc_vf_call<PointwiseNorm<DType>>(reinterpret_cast<__ubuf__ DType*>(input.GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ DType*>(output.GetPhyAddr()), size, td.normFloor,
                                          static_cast<uint16_t>(CeilDivU32(size, REP_F32)));
        in.FreeTensor(input);
        out.EnQue(output);
        output = out.template DeQue<DType>();
        DataCopyPad(dst[offset], output, copy);
        out.FreeTensor(output);
    }
}
} // namespace NsL2Normalize

// ===========================================================================
// __global__ __aicore__ void l2_normalize(x, y, workspace, tiling)
//
// This is the main NPU kernel function. Each AIV core executes this once.
//
// Template parameters (TilingKey 双 bool 轴):
//   isGroup       — group 模板（A 用不满核且 R 有并行度 → A×R 2D 分核 + workspace 二次归约）
//   isEmptyTensor — 空 tensor 模板（某维为 0 → 全核早退，零计算零 IO）
//
// Parameters (all GM_ADDR = global memory pointers on device):
//   x         — input data tensor
//   y         — output tensor（shape/dtype 与 x 一致）
//   workspace — workspace buffer（base R 切分两遍 denom 中转 / group 二次归约用）
//   tiling    — tiling data buffer（empty → L2NormalizeEmptyTilingData；其余 → L2NormalizeTilingData）
// ===========================================================================
template <bool isGroup, bool isEmptyTensor>
__global__ __aicore__ void l2_normalize(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    // REGISTER_NONE_TILING: Registers the kernel with the AICore runtime.
    // The tiling data is read manually via GET_TILING_DATA_WITH_STRUCT.
    REGISTER_NONE_TILING;

    // Layout conversion and group reduction use hardware SyncAll between vector cores.
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);

    // TPipe 统一在入口申请，经 Init 指针传入各模板。
    AscendC::TPipe pipe;

    if constexpr (isEmptyTensor) {
        // 空 tensor 模板（TPL_SEL_1）：EMPTY_A / EMPTY_R 合一全核早退——
        // 零计算零 IO（不绑 x/y GM）、零 TBuf、零同步。
        GET_TILING_DATA_WITH_STRUCT(L2NormalizeEmptyTilingData, tilingData, tiling);
        NsL2Normalize::L2NormalizeEmptyKernel<DTYPE_X> op;
        op.Init(&tilingData, &pipe); // 仅缓存 TilingData/TPipe（零 IO：不传 GM 形参）
        op.Process();                // usedCoreNum=0 → 进入即 return（全核早退）
    } else {
        // group 模板（TPL_SEL_2）：A×R 2D 分核三阶段——
        // Phase 1 各核 [1 A chunk × 1 段 R 分组] 局部平方和写 ws partial 区
        // [rGroupCnt, aTotal] → SyncAll 全核同步（SetScheduleMode(1) 配套）→
        // Phase 2 RA mini-kernel 二次归约 + eps 钳制 + sqrt 得 denom 写 ws
        // denom 区本核槽位 → Phase 3 keepdims 广播除法（A 切分沿用 Phase 2
        // 槽位自产自销，无第二次 SyncAll；tail-R / tail-A 运行时子路径）。
        GET_TILING_DATA_WITH_STRUCT(L2NormalizeTilingData, tilingData, tiling);
        if (tilingData.shortSlices != 0) {
            asc_vf_call<NsL2Normalize::ShortRows<DTYPE_X>>(
                dim3(NsL2Normalize::LAYOUT_THREADS), reinterpret_cast<__gm__ DTYPE_X*>(x),
                reinterpret_cast<__gm__ DTYPE_X*>(y), tilingData.shortSlices,
                static_cast<uint32_t>(tilingData.axisShape[1]),
                static_cast<uint32_t>(tilingData.axisNum == 2 ? 1 : tilingData.axisShape[2]), tilingData.eps);
            return;
        }
        if (tilingData.pointwiseElements != 0) {
            NsL2Normalize::RunPointwise<DTYPE_X>(x, y, tilingData, pipe);
            return;
        }
        GM_ADDR destination = y;
        if (tilingData.layoutElements != 0) {
            const uint64_t bytes = (static_cast<uint64_t>(tilingData.layoutElements) * sizeof(DTYPE_X) + 511) / 512 *
                                   512;
            NsL2Normalize::CopyLayout<DTYPE_X, false>(x, workspace, tilingData, pipe);
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::SyncAll();
            x = workspace;
            y = workspace + bytes;
            workspace += bytes * 2;
        }
        if constexpr (isGroup) {
            NsL2Normalize::L2NormalizeGroupKernel<DTYPE_X> op;
            op.InitGroup(x, y, workspace, &tilingData, &pipe);
            op.ProcessGroup();
        } else {
            NsL2Normalize::L2NormalizeBaseKernel<DTYPE_X> op;
            op.Init(x, y, workspace, &tilingData, &pipe);
            op.Process();
        }
        if (tilingData.layoutElements != 0) {
            AscendC::PipeBarrier<PIPE_ALL>();
            AscendC::SyncAll();
            pipe.Reset();
            NsL2Normalize::CopyLayout<DTYPE_X, true>(destination, y, tilingData, pipe);
        }
    }
}
