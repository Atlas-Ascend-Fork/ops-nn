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
 * \file fused_extend_conv2d_tiling_state.h
 * \brief FusedExtendConv2D-specific tiling state kept inside the Fused arch51 directory. Shared arch35
 *        FixpipeInfo/ShapeInfo/cache structures must not carry these fields.
 */
#ifndef FUSED_EXTEND_CONV2D_TILING_STATE_H
#define FUSED_EXTEND_CONV2D_TILING_STATE_H

#include <cstdint>

namespace optiling {
namespace conv_ops_tiling {
struct FusedExtendConv2dTilingState {
    uint8_t fuseType = 0;       // Fused fuse mode: 0=none, 2=add, 4=add_relu
    uint8_t hasRequant = 0;     // derived from scale_req / offset_req input presence, not from fuse_type
    int32_t yDtype = -1;        // y_dtype attribute (index 10)
    int32_t yReqDtype = -1;     // y_req_dtype attribute (index 11)
    uint8_t hasScaleDeq = 0;    // scale_deq input (index 6) present
    int32_t scaleDeqDtype = -1; // actual scale_deq dtype
    uint8_t hasScaleReq = 0;    // scale_req input (index 7) present
    uint8_t scaleReqMode = 0;   // 0=none, 1=float per-tensor [1], 2=int64/uint64 packed
    int32_t scaleReqDtype = -1; // actual scale_req dtype
    uint8_t hasOffsetReq = 0;   // offset_req input (index 8) present
    uint8_t hasX2 = 0;          // x2 input (index 3) present
    uint8_t hasReluWeight = 0;  // relu_weight input (index 4) present
    uint8_t hasReluValue = 0;   // relu_value input (index 5) present
};
} // namespace conv_ops_tiling
} // namespace optiling

#endif // FUSED_EXTEND_CONV2D_TILING_STATE_H
