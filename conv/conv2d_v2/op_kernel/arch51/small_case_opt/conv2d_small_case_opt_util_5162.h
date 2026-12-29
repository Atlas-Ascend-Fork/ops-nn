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
 * \file conv2d_small_case_opt_util_5162.h
 */

#ifndef CONV2D_SMALL_CASE_OPT_UTIL_5162_H
#define CONV2D_SMALL_CASE_OPT_UTIL_5162_H

#include <cstdint>

namespace small_conv_5162 {

enum class FuseType : std::uint8_t {
    NONE = 0,
    ADD = 2,
    ADD_RELU = 4,
};

__aicore__ inline bool FuseTypeHasAdd(std::uint8_t fuseType)
{
    return fuseType == static_cast<std::uint8_t>(FuseType::ADD) ||
           fuseType == static_cast<std::uint8_t>(FuseType::ADD_RELU);
}

__aicore__ inline bool FuseTypeHasRelu(std::uint8_t fuseType)
{
    return fuseType == static_cast<std::uint8_t>(FuseType::ADD_RELU);
}

template <typename TilingData>
__aicore__ inline auto GetFuseTypeImpl(const TilingData& tiling, int) -> decltype(tiling.fuseType)
{
    return tiling.fuseType;
}

template <typename TilingData>
__aicore__ inline std::uint8_t GetFuseTypeImpl(const TilingData&, long)
{
    return 0;
}

template <typename TilingData>
__aicore__ inline auto GetFuseType(const TilingData& tiling)
{
    return GetFuseTypeImpl(tiling, 0);
}

} // namespace small_conv_5162

#endif // CONV2D_SMALL_CASE_OPT_UTIL_5162_H
