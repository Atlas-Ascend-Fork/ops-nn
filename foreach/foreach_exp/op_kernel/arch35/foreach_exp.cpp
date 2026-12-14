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

// Tensor-owned variant: use the scalar header and the original GM / stack tiling pointer.
template <uint32_t schMode, typename TilingPtr>
__aicore__ inline void ForeachExpDispatchTensorOwned(GM_ADDR x, GM_ADDR y, const ForeachExpTilingHeader* tilingHeader,
                                                     TilingPtr tilingPtr)
{
    if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_FLOAT)) {
        NsForeachExp::ProcessTensorOwned<float, float>(x, y, tilingHeader, tilingPtr);
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_FLOAT16)) {
        NsForeachExp::ProcessTensorOwned<half, half>(x, y, tilingHeader, tilingPtr);
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_BF16)) {
        NsForeachExp::ProcessTensorOwned<bfloat16_t, bfloat16_t>(x, y, tilingHeader, tilingPtr);
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_INT16)) {
        NsForeachExp::ProcessTensorOwned<int16_t, float>(x, y, tilingHeader, tilingPtr);
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_INT8)) {
        NsForeachExp::ProcessTensorOwned<int8_t, float>(x, y, tilingHeader, tilingPtr);
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_UINT8)) {
        NsForeachExp::ProcessTensorOwned<uint8_t, float>(x, y, tilingHeader, tilingPtr);
    }
}

// Legacy / flat variant: use the scalar full tiling and the original GM / stack tiling pointer.
template <uint32_t schMode, typename TilingPtr>
__aicore__ inline void ForeachExpDispatchFullTiling(GM_ADDR x, GM_ADDR y, TilingPtr tilingPtr,
                                                    const ForeachExpTilingData* fullTiling)
{
    if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_FLOAT)) {
        NsForeachExp::ProcessFullTiling<float, float>(x, y, tilingPtr, fullTiling);
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_FLOAT16)) {
        NsForeachExp::ProcessFullTiling<half, half>(x, y, tilingPtr, fullTiling);
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_BF16)) {
        NsForeachExp::ProcessFullTiling<bfloat16_t, bfloat16_t>(x, y, tilingPtr, fullTiling);
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_INT16)) {
        NsForeachExp::ProcessFullTiling<int16_t, float>(x, y, tilingPtr, fullTiling);
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_INT8)) {
        NsForeachExp::ProcessFullTiling<int8_t, float>(x, y, tilingPtr, fullTiling);
    } else if constexpr (schMode == static_cast<uint32_t>(ForeachExpTilingKey::TILING_KEY_UINT8)) {
        NsForeachExp::ProcessFullTiling<uint8_t, float>(x, y, tilingPtr, fullTiling);
    }
}

// Preserve the GM copy strategy; constant tiling shares one full scalar object.
template <uint32_t schMode, uint32_t route>
__global__ __aicore__ void foreach_exp(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ForeachExpTilingData);
    GET_TILING_DATA_PTR_WITH_STRUCT(ForeachExpTilingData, tilingPtr, tiling);
    if constexpr (std::is_same_v<decltype(tilingPtr), __gm__ const ForeachExpTilingData*>) {
        if constexpr (route == FOREACH_EXP_TPL_ROUTE_TENSOR_OWNED) {
            GET_TILING_DATA_WITH_STRUCT(ForeachExpTilingHeader, tilingHeader, tiling);
            ForeachExpDispatchTensorOwned<schMode>(x, y, &tilingHeader, tilingPtr);
        } else {
            GET_TILING_DATA_WITH_STRUCT(ForeachExpTilingData, fullTiling, tiling);
            ForeachExpDispatchFullTiling<schMode>(x, y, tilingPtr, &fullTiling);
        }
    } else if constexpr (route == FOREACH_EXP_TPL_ROUTE_TENSOR_OWNED) {
        ForeachExpDispatchTensorOwned<schMode>(x, y, &tilingPtr->header, tilingPtr);
    } else {
        ForeachExpDispatchFullTiling<schMode>(x, y, tilingPtr, tilingPtr);
    }
}
