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
 * Traits, buffer sizes and event ids of the smallkernel for this chip. The buffer sizes must agree with the
 * host tiling.
 */
#ifndef CONV2D_SMALL_KERNEL_TRAITS_5162_H
#define CONV2D_SMALL_KERNEL_TRAITS_5162_H

#include "kernel_operator.h"
#include "../../arch35/small_case_opt/conv2d_small_kernel_common.h"
#include "../../arch35/small_case_opt/conv2d_small_kernel_block_ctx.h"
#include "../../arch35/small_case_opt/spatial/spatial_scheme.h"
#include "../../arch35/small_case_opt/spatial/hw_scheme.h"
#include "../../arch35/small_case_opt/conv2d_small_kernel_tile_ops.h"

namespace small_conv_5162 {

using namespace AscendC;
using namespace conv;

constexpr uint32_t L1C_SIZE_5162 = 262144;
constexpr uint32_t L1C_HALF_SIZE_5162 = 131072;
constexpr uint32_t L1B_SIZE_5162 = 16384;
// L0C and L1 share one pool
constexpr uint32_t L1_SIZE_5162 = 524288;
constexpr uint32_t L1C_HALF_ELEMS = L1C_HALF_SIZE_5162 / sizeof(int32_t);
constexpr uint32_t BT_ALIGN_5162 = 64;

// Events are addressed by pipe pair and id (0-7). Both directions of a pair share the flags: a Wait consumes
// the Set of its id from either direction. M and MTE1 are fast pipes: on a pair between them, a Set issued
// right after a Wait can overtake the Wait, so such pairs need alternating ids. PipeBarrier drains one pipe
// only and cannot order two pipes.
// M -> FIX
constexpr event_t EVT5162_M_FIX = static_cast<event_t>(3);
// FIX -> M, one id per L0C half
constexpr event_t EVT5162_FIX_M_RING0 = static_cast<event_t>(4);
constexpr event_t EVT5162_FIX_M_RING1 = static_cast<event_t>(6);

// FIX -> MTE1, one id per slot of the channel-wise data. Other ids than the ones of MTE1 -> FIX in this pair.
constexpr event_t EVT5162_FIX_MTE1_PPB0 = static_cast<event_t>(7);
constexpr event_t EVT5162_FIX_MTE1_PPB1 = static_cast<event_t>(5);

// MTE1 -> M
constexpr event_t EVT5162_BL0_DONE = static_cast<event_t>(2);
// MTE2 -> MTE1
constexpr event_t EVT5162_L1_LOAD_DONE = static_cast<event_t>(5);
// MTE1 -> MTE2, weight_partload
constexpr event_t EVT5162_BL1_SLICE_FREE = static_cast<event_t>(6);
// MTE2 -> MTE1, weight_partload
constexpr event_t EVT5162_BL1_SLICE_READY = static_cast<event_t>(7);

template <typename FmapT_, typename WeightT_, typename BiasT_, typename OutputT_, typename Output1T_>
struct SmallTraits5162 {
    using FmapType = FmapT_;
    using WeightType = WeightT_;
    using BiasType = BiasT_;
    using OutputType = OutputT_;
    using Output1Type = Output1T_;
    using ScaleType = uint64_t;
    using ReluWeightType = float;
    using L0cT = typename conv::GetDstType<FmapT_>::Type;

    static constexpr uint32_t GK0 = static_cast<uint32_t>(C0_SIZE) / sizeof(WeightT_);
    static constexpr uint32_t GK0Fmap = static_cast<uint32_t>(C0_SIZE) / sizeof(FmapT_);
    static constexpr uint32_t L0C_ELEMS = L1C_SIZE_5162 / sizeof(L0cT);
    // No L0A on this chip. The next two values are required by the BlockCtx interface and are not used.
    static constexpr uint32_t AL0_BUF_ELEMS = L1C_HALF_ELEMS;
    static constexpr uint32_t BL0_BUF_ELEMS = L1B_SIZE_5162 / sizeof(WeightT_);
    static constexpr uint32_t BL0_FULL_ELEMS = L1B_SIZE_5162 / sizeof(WeightT_);
};

} // namespace small_conv_5162

#endif // CONV2D_SMALL_KERNEL_TRAITS_5162_H
