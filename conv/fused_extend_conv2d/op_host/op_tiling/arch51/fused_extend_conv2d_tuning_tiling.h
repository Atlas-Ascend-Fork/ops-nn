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
 * \file fused_extend_conv2d_tuning_tiling.h
 * \brief FusedExtendConv2D new-semantics KB schema.
 */

#ifndef FUSED_EXTEND_CONV2D_TUNING_TILING_H_
#define FUSED_EXTEND_CONV2D_TUNING_TILING_H_

#include <cstddef>
#include <cstdint>
#include "conv/conv2d_v2/op_host/op_tiling/arch35/conv2d_v2_tuning_tiling.h"

namespace tuningtiling {
constexpr char FUSED_EXTENDCONV2D_KB_BANK[] = "FusedExtendConv2D";
// FusedExtendConv2D new-semantics KB schema=3. fuseType only stores add(2)/add_relu(4); requantization is
// keyed by scale_req/offset_req presence and role/dtype fields instead of old fuse_type quant variants.
constexpr uint32_t FUSED_EXTENDCONV2D_KB_SCHEMA_VERSION = 3;

inline const char* GetConv2DKBQueryName(bool fusedExtendConvFlag)
{
    return fusedExtendConvFlag ? FUSED_EXTENDCONV2D_KB_BANK : "Conv2DV2";
}

#pragma pack(push, 1)
struct FusedExtendConv2DInputArgs {
    ge::DataType aDtype;
    ge::DataType bDtype;
    ge::DataType cDtype;
    ge::DataType biasDtype;
    int64_t aShapeN;
    int64_t aShapeH;
    int64_t aShapeW;
    int64_t bShapeN;
    int64_t bShapeC;
    int64_t bShapeH;
    int64_t bShapeW;
    int64_t cShapeH;
    int64_t cShapeW;
    ge::Format aFormat;
    ge::Format bFormat;
    ge::Format cFormat;
    int64_t groups;
    int64_t strideH;
    int64_t strideW;
    int64_t dilationH;
    int64_t dilationW;
    int64_t padTop;
    int64_t padBottom;
    int64_t padLeft;
    int64_t padRight;
    bool biasFlag;
    bool hf32Flag;
    uint32_t schemaVersion; // 3
    uint32_t actType;       // 0=none, 1=silu
    uint32_t fuseType;      // FusedFuseType: 2=add, 4=add_relu
    uint32_t hasRequant;    // 1 iff scale_req/offset_req present
    uint32_t dualOutput;    // dual_output attr (index 9): 0/1, must match hasRequant/output dtype
    int32_t yDtype;         // y_dtype attr: -1 / fp16(1) / int8(2)
    int32_t yReqDtype;      // y_req_dtype attr: -1 / fp16(1) / int8(2)
    uint32_t hasScaleDeq;   // scale_deq(input 6) present
    uint32_t scaleDeqMode;  // 0=none, 1=Conv per-tensor scalar quant (scale_deq[1]), 2=Conv per-channel vector quant
    uint32_t scaleDeqDtypeCode; // 0=none, 1=int64, 2=uint64
    uint32_t hasScaleReq;       // scale_req(input 7) present
    uint32_t scaleReqMode;      // 0=none, 1=float per-tensor [1], 2=int64/uint64 packed
    uint32_t scaleReqDtypeCode; // 0=none, 1=int64, 2=uint64, 3=float
    uint32_t hasOffsetReq;      // offset_req(input 8) present
    uint32_t hasX2;             // x2(input 3) present
    uint32_t hasReluWeight;     // relu_weight(input 4) present
    uint32_t hasReluValue;      // relu_value(input 5) present
};
#pragma pack(pop)
} // namespace tuningtiling

#endif
