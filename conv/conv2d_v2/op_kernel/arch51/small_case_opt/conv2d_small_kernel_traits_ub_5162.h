/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// UB fusion (FusedExtendConv2D) additions of the smallkernel traits of this chip.
#ifndef CONV2D_SMALL_KERNEL_TRAITS_UB_5162_H
#define CONV2D_SMALL_KERNEL_TRAITS_UB_5162_H

#include "conv2d_small_kernel_traits_5162.h"

namespace small_conv_5162_ub {
using namespace small_conv_5162;

// Bank alignment of the manual L1 address layout of the templates
constexpr uint32_t L1_BANK_ALIGN_5162 = 32 * 1024;
constexpr uint32_t L1_BANK_STAGGER_5162 = 64;

// Physical capacities of the post-processing buffers, shared by fm_partload and the cut kernel
constexpr uint32_t BT_BYTES_5162 = 1024;       // BT
constexpr uint32_t PPB_BYTES_5162 = 2048;      // ppbuf(FB)
constexpr uint32_t PPB_HALF_BYTES_5162 = 1024; // scale(PRE_QUANT) / relu(PRE_RELU), one half each
constexpr uint32_t L1_POOL_BYTES_5162 = L1C_SIZE_5162 + L1_SIZE_5162;

constexpr event_t EVT5162_FIX_M = static_cast<event_t>(4);
constexpr event_t EVT5162_L0B_FREE = static_cast<event_t>(0);
// Dual output: both paths share the PPB, the writes must follow the reads of the previous path
constexpr event_t EVT5162_PPB_PATH1_READY = static_cast<event_t>(5);
constexpr event_t EVT5162_PPB_PATH1_DONE = static_cast<event_t>(4);
constexpr event_t EVT5162_PPB_PATH0_READY = static_cast<event_t>(7);
constexpr event_t EVT5162_PPB_READY_FIX = static_cast<event_t>(4);
constexpr event_t EVT5162_PPB_READ_DONE = static_cast<event_t>(5);
// UB flow: FIX <-> V / MTE3
constexpr event_t EVT5162_UB_EVT = static_cast<event_t>(0);
constexpr event_t EVT5162_UB_EVT2 = static_cast<event_t>(1);
constexpr event_t EVT5162_UB_EVT3 = static_cast<event_t>(2);
constexpr event_t EVT5162_UB_EVT4 = static_cast<event_t>(3);
constexpr event_t EVT5162_UB_EVT5 = static_cast<event_t>(4);
constexpr event_t EVT5162_UB_EVT6 = static_cast<event_t>(5);
constexpr event_t EVT5162_UB_EVT7 = static_cast<event_t>(6);
constexpr event_t EVT5162_UB_EVT8 = static_cast<event_t>(7);

// full_load and the full-load processor of the cut kernel: ring of the two L0B slots, L1 load-done events
constexpr event_t FL_L0B_RING0 = static_cast<event_t>(0);
constexpr event_t FL_L0B_RING1 = static_cast<event_t>(1);
constexpr event_t FL_BL1_L1_DONE = static_cast<event_t>(2);
constexpr event_t FL_BIAS_L1_DONE = static_cast<event_t>(3);
constexpr event_t FL_SCALE_L1_DONE = static_cast<event_t>(6);
constexpr event_t FL_RELU_L1_DONE = static_cast<event_t>(7);
// weight_partload: ring of the two L0C halves and of the two L0B slots
constexpr event_t WP_L0C_RING0 = static_cast<event_t>(4);
constexpr event_t WP_L0C_RING1 = static_cast<event_t>(0);
constexpr event_t WP_L0B_RING0 = static_cast<event_t>(5);
constexpr event_t WP_L0B_RING1 = static_cast<event_t>(6);
constexpr event_t EVT5162_L1_LOAD_DONE_V2 = static_cast<event_t>(5);
constexpr event_t WP_PPB_READ_DONE = static_cast<event_t>(7);
// fm_partload and the cut kernel
constexpr event_t EVT5162_BT_REUSE = static_cast<event_t>(2);
constexpr event_t EVT5162_BL1_DONE = static_cast<event_t>(5);
constexpr event_t EVT5162_BIAS_L1_DONE = static_cast<event_t>(6);
constexpr event_t EVT5162_AL1_DONE = static_cast<event_t>(7);
constexpr event_t EVT5162_BL1_SLICE_DONE = static_cast<event_t>(3);
constexpr event_t EVT5162_FM_A1_FREE0 = static_cast<event_t>(0);
constexpr event_t EVT5162_FM_A1_FREE1 = static_cast<event_t>(1);
constexpr event_t EVT5162_FM_A1_READY0 = static_cast<event_t>(0);
constexpr event_t EVT5162_FM_A1_READY1 = static_cast<event_t>(1);
constexpr event_t EVT_CUTK_BL1_FREE = static_cast<event_t>(6);
constexpr event_t EVT_CUTK_BL1_READY = static_cast<event_t>(7);
// M -> MTE2: every ConvFix of a batch has read A1; waited before the next batch reloads A1 (single A1 buffer)
constexpr event_t EVT5162_A1_BATCH_FREE = static_cast<event_t>(0);

// Source path and support of the UB post-processing of the dual output
template <typename OutputT, typename Output1T, bool EnableUbPost>
struct UbFlowTraits5162 {
    static constexpr bool dualUbSrcIsPath1 = AscendC::IsSameType<Output1T, half>::value;
    static constexpr bool dualUbSupported = EnableUbPost &&
                                            (dualUbSrcIsPath1 ? AscendC::IsSameType<OutputT, int8_t>::value :
                                                                (AscendC::IsSameType<OutputT, half>::value &&
                                                                 AscendC::IsSameType<Output1T, int8_t>::value));
};
} // namespace small_conv_5162_ub

#endif // CONV2D_SMALL_KERNEL_TRAITS_UB_5162_H
