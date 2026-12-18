/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef TRANS_QUANT_PARAM_V2_SHAPE_UTILS_H
#define TRANS_QUANT_PARAM_V2_SHAPE_UTILS_H

#include <cstddef>
#include <cstdint>
#include <limits>

namespace Ops::NN::TransQuantParamV2 {
// Validate before multiplying: both the kernel and tiling data use uint32_t lengths.
template <typename Shape>
bool GetCheckedElementCount(const Shape& shape, uint32_t& length)
{
    uint64_t count = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        if (dim <= 0 || static_cast<uint64_t>(dim) > std::numeric_limits<uint32_t>::max() / count) {
            return false;
        }
        count *= static_cast<uint64_t>(dim);
    }
    length = static_cast<uint32_t>(count);
    return true;
}
} // namespace Ops::NN::TransQuantParamV2

#endif // TRANS_QUANT_PARAM_V2_SHAPE_UTILS_H
