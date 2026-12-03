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
 * \file normalize_bbox.cpp
 * \brief normalize_bbox kernel entry (layout, short-batch path and DTYPE_BOXES dispatch)
 *        Ascend950 / arch35 only. Kept at op_kernel top level so the binary compile
 *        kernel-source resolver (get_kernel_source) locates it at ascendc/<op>/<op>.cpp.
 */

#include "arch35/normalize_bbox.h"
#include "arch35/normalize_bbox_tiling_data.h"
#include "arch35/normalize_bbox_tiling_key.h"

#include "simt_api/asc_simt.h"

namespace NormalizeBBox {
constexpr uint32_t THREADS_PER_BLOCK = 512;

template <typename T, bool reversedBox>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREADS_PER_BLOCK) inline void DivideShortBatches(__gm__ const T* boxes,
                                                                                      __gm__ const int32_t* shape,
                                                                                      __gm__ T* output, uint32_t count,
                                                                                      uint32_t magic, uint32_t shift)
{
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
        // One quotient identifies the batch in both layouts and the coordinate row in reversed layout.
        const uint32_t row = AscendC::Simt::UintDiv(i, magic, shift);
        const uint32_t batch = row / 4;
        const uint32_t axis = (reversedBox ? row : i) % 2;
        const float divisor = static_cast<float>(shape[batch * 3 + axis]);
        output[i] = static_cast<T>(static_cast<float>(boxes[i]) / divisor);
    }
}
} // namespace NormalizeBBox

template <bool reversedBox, bool shortBatch>
__global__ __aicore__ void normalize_bbox(GM_ADDR boxes, GM_ADDR shape_hw, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(NormalizeBBoxTilingData);
    GET_TILING_DATA_WITH_STRUCT(NormalizeBBoxTilingData, tilingData, tiling);
#if defined(DTYPE_BOXES)
    if constexpr (shortBatch) {
        uint32_t magic = 0;
        uint32_t shift = 0;
        AscendC::GetUintDivMagicAndShift(magic, shift, static_cast<uint32_t>(tilingData.num));
        asc_vf_call<NormalizeBBox::DivideShortBatches<DTYPE_BOXES, reversedBox>>(
            dim3{NormalizeBBox::THREADS_PER_BLOCK}, (__gm__ DTYPE_BOXES*)boxes, (__gm__ int32_t*)shape_hw,
            (__gm__ DTYPE_BOXES*)y, static_cast<uint32_t>(tilingData.totalElements), magic, shift);
        return;
    }
    AscendC::TPipe tpipe;
    NormalizeBBox::NormalizeBBoxKernel<DTYPE_BOXES, reversedBox> op(tpipe, tilingData);
    op.Init(boxes, shape_hw, y);
    op.Process();
#endif
}
