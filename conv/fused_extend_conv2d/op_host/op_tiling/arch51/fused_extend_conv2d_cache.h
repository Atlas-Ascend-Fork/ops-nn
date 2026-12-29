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
 * \file fused_extend_conv2d_cache.h
 * \brief FusedExtendConv2D-specific cache key, hasher and cache singleton. Shared arch35 cache header keeps only
 *        the generic ConvInputArgs / ConvInputArgsHash and ConvTilingCache template.
 */
#ifndef FUSED_EXTEND_CONV2D_CACHE_H
#define FUSED_EXTEND_CONV2D_CACHE_H

#include <cstddef>
#include <cstdint>
#include "conv/common/op_host/op_tiling/arch35/conv_cache_tiling.h"

namespace optiling {
namespace conv_ops_tiling {
struct FusedConvInputArgs : public ConvInputArgs {
    uint8_t fusedSchemaVersion = 0;
    uint8_t fuseType = 0;
    uint8_t hasRequant = 0;
    int32_t yDtype = -1;
    int32_t yReqDtype = -1;
    uint8_t hasScaleDeq = 0;
    int32_t scaleDeqDtype = -1;
    uint8_t hasScaleReq = 0;
    uint8_t scaleReqMode = 0;
    int32_t scaleReqDtype = -1;
    uint8_t hasOffsetReq = 0;
    uint8_t hasX2 = 0;
    uint8_t hasReluWeight = 0;
    uint8_t hasReluValue = 0;

    bool operator==(const FusedConvInputArgs& other) const
    {
        return ConvInputArgs::operator==(other) && fusedSchemaVersion == other.fusedSchemaVersion &&
               fuseType == other.fuseType && hasRequant == other.hasRequant && yDtype == other.yDtype &&
               yReqDtype == other.yReqDtype && hasScaleDeq == other.hasScaleDeq &&
               scaleDeqDtype == other.scaleDeqDtype && hasScaleReq == other.hasScaleReq &&
               scaleReqMode == other.scaleReqMode && scaleReqDtype == other.scaleReqDtype &&
               hasOffsetReq == other.hasOffsetReq && hasX2 == other.hasX2 && hasReluWeight == other.hasReluWeight &&
               hasReluValue == other.hasReluValue;
    }
};

struct FusedConvInputArgsHash {
    size_t operator()(const FusedConvInputArgs& args) const
    {
        size_t hash_value = ConvInputArgsHash{}(args);
        HashCombine(hash_value, args.fusedSchemaVersion);
        HashCombine(hash_value, args.fuseType);
        HashCombine(hash_value, args.hasRequant);
        HashCombine(hash_value, args.yDtype);
        HashCombine(hash_value, args.yReqDtype);
        HashCombine(hash_value, args.hasScaleDeq);
        HashCombine(hash_value, args.scaleDeqDtype);
        HashCombine(hash_value, args.hasScaleReq);
        HashCombine(hash_value, args.scaleReqMode);
        HashCombine(hash_value, args.scaleReqDtype);
        HashCombine(hash_value, args.hasOffsetReq);
        HashCombine(hash_value, args.hasX2);
        HashCombine(hash_value, args.hasReluWeight);
        HashCombine(hash_value, args.hasReluValue);
        return hash_value;
    }
};

class FusedConv2dTilingCache
    : public ConvTilingCache<Conv2dCacheTilingData, FusedConvInputArgs, FusedConvInputArgsHash> {
public:
    static FusedConv2dTilingCache& GetInstance()
    {
        static FusedConv2dTilingCache instance;
        return instance;
    }
};
} // namespace conv_ops_tiling
} // namespace optiling

#endif // FUSED_EXTEND_CONV2D_CACHE_H
