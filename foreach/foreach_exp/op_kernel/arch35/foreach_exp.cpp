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
 * \file foreach_exp.cpp
 * \brief kernel entry for foreach_exp
 */

#include "foreach_exp_simt.h"

enum class ForeachExpTilingKey : uint32_t {
    TILING_KEY_FLOAT = 0,
    TILING_KEY_FLOAT16 = 1,
    TILING_KEY_BF16 = 2,
    TILING_KEY_INT16 = 3,
    TILING_KEY_INT8 = 4,
    TILING_KEY_UINT8 = 5,
};

// Tensor-owned variant (tiling key route = TENSOR_OWNED): only the header is copied, the VF
// reads the prefix from GM.
template <uint32_t schMode>
__aicore__ inline void ForeachExpDispatchTensorOwned(GM_ADDR x, GM_ADDR y, const ForeachExpTilingHeader* tilingHeader,
                                                     GM_ADDR tilingRaw)
{
    if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_FLOAT)) {
        NsForeachExp::ProcessTensorOwned<float, float>(x, y, tilingHeader, tilingRaw);
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_FLOAT16)) {
        NsForeachExp::ProcessTensorOwned<half, half>(x, y, tilingHeader, tilingRaw);
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_BF16)) {
        NsForeachExp::ProcessTensorOwned<bfloat16_t, bfloat16_t>(x, y, tilingHeader, tilingRaw);
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_INT16)) {
        NsForeachExp::ProcessTensorOwned<int16_t, float>(x, y, tilingHeader, tilingRaw);
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_INT8)) {
        NsForeachExp::ProcessTensorOwned<int8_t, float>(x, y, tilingHeader, tilingRaw);
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_UINT8)) {
        NsForeachExp::ProcessTensorOwned<uint8_t, float>(x, y, tilingHeader, tilingRaw);
    }
}

// Legacy / flat variant (tiling key route = FULL): the whole tiling struct is copied.
template <uint32_t schMode>
__aicore__ inline void ForeachExpDispatchFullTiling(GM_ADDR x, GM_ADDR y, GM_ADDR tilingRaw,
                                                    const ForeachExpTilingData* fullTiling)
{
    if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_FLOAT)) {
        NsForeachExp::ProcessFullTiling<float, float>(x, y, tilingRaw, fullTiling);
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_FLOAT16)) {
        NsForeachExp::ProcessFullTiling<half, half>(x, y, tilingRaw, fullTiling);
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_BF16)) {
        NsForeachExp::ProcessFullTiling<bfloat16_t, bfloat16_t>(x, y, tilingRaw, fullTiling);
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_INT16)) {
        NsForeachExp::ProcessFullTiling<int16_t, float>(x, y, tilingRaw, fullTiling);
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_INT8)) {
        NsForeachExp::ProcessFullTiling<int8_t, float>(x, y, tilingRaw, fullTiling);
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_UINT8)) {
        NsForeachExp::ProcessFullTiling<uint8_t, float>(x, y, tilingRaw, fullTiling);
    }
}

// The route is a tiling-key template argument, so each kernel variant copies the tiling data
// exactly once and only contains the code of its own path.
template <uint32_t schMode, uint32_t route>
__global__ __aicore__ void foreach_exp(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ForeachExpTilingData);
    if constexpr (route == FOREACH_EXP_TPL_ROUTE_TENSOR_OWNED) {
        GET_TILING_DATA_WITH_STRUCT(ForeachExpTilingHeader, tilingHeader, tiling);
        ForeachExpDispatchTensorOwned<schMode>(x, y, &tilingHeader, tiling);
    } else {
        GET_TILING_DATA_WITH_STRUCT(ForeachExpTilingData, fullTiling, tiling);
        ForeachExpDispatchFullTiling<schMode>(x, y, tiling, &fullTiling);
    }
}
