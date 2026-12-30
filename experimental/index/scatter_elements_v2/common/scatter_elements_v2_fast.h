/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef SCATTER_ELEMENTS_V2_FAST_H
#define SCATTER_ELEMENTS_V2_FAST_H

#include <cstdint>

namespace ScatterElementsFast {
// Equal non-axis dimensions let both layers flatten the tensors to
// [outer, width, inner] and [outer, k, inner] without a transpose.
template <typename Shape>
bool CanFlatten(const Shape& data, const Shape& index, int64_t axis)
{
    const int64_t rank = data.GetDimNum();
    if (rank < 1 || rank > 8 || index.GetDimNum() != data.GetDimNum() || axis < -rank || axis >= rank) {
        return false;
    }
    axis = axis < 0 ? axis + rank : axis;
    int64_t elements = 1;
    int64_t indices = 1;
    for (int64_t d = 0; d < rank; ++d) {
        const int64_t size = data.GetDim(d);
        const int64_t k = index.GetDim(d);
        if (size <= 0 || k <= 0 || (d != axis && k != size) || size > INT32_MAX / elements || k > INT32_MAX / indices) {
            return false;
        }
        elements *= size;
        indices *= k;
    }
    return true;
}
} // namespace ScatterElementsFast
#endif
