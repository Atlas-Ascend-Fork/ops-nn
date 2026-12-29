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
 * \file cut_k_common_5162.h
 * \brief Shared kernel-row split plan of the cut-k full and partial processors.
 */

#ifndef CUT_K_COMMON_5162_H
#define CUT_K_COMMON_5162_H

#include "../conv2d_small_kernel_tile_ops_ub_5162.h"

namespace small_conv_5162_ub {
using namespace small_conv_5162;

using small_conv::FmapRange;
using small_conv::GroupPlan;
using small_conv::LoadChannelWiseL1FullLoad;
using small_conv::LoadWeightL1Tool;
using small_conv::SetupFmapGmBatchTool;
using small_conv::SetupGmTool;
using small_conv::SpatialChunk;

// The cut-k steps of one kernel: the kernel rows are cut into chunks of khConv rows, the last one may be shorter.
template <typename TilingData>
struct KernelSplitPlan5162 {
    bool enabled = false;
    uint32_t khConv = 0;
    uint32_t chunkCount = 1;
    uint32_t tailKh = 0;
    uint32_t kH = 0;
    uint32_t kW = 0;
    uint32_t khkw = 0;

    __aicore__ inline explicit KernelSplitPlan5162(const TilingData& tiling)
    {
        kH = static_cast<uint32_t>(tiling.kernelH);
        kW = static_cast<uint32_t>(tiling.kernelW);
        khkw = static_cast<uint32_t>(tiling.kernelHxkernelW);
        khConv = static_cast<uint32_t>(tiling.khConv);
        enabled = (khConv > 0 && khConv < kH);
        if (enabled) {
            chunkCount = static_cast<uint32_t>(CeilDiv(kH, khConv));
            tailKh = kH - khConv * (chunkCount - 1);
        } else {
            khConv = kH;
            chunkCount = 1;
            tailKh = kH;
        }
    }

    __aicore__ inline uint32_t RowStart(uint32_t khIdx) const { return khIdx * khConv; }

    __aicore__ inline uint32_t ChunkKh(uint32_t khIdx) const { return (khIdx + 1 == chunkCount) ? tailKh : khConv; }

    __aicore__ inline uint32_t WeightKOff(uint32_t khIdx, uint32_t gk0) const { return RowStart(khIdx) * kW * gk0; }

    __aicore__ inline uint32_t WeightKElems(uint32_t khIdx, uint32_t gk0) const { return ChunkKh(khIdx) * kW * gk0; }
};

} // namespace small_conv_5162_ub

#endif // CUT_K_COMMON_5162_H
