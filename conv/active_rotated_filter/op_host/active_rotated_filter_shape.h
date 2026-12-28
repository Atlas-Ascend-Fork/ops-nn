/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_ACTIVE_ROTATED_FILTER_SHAPE_H
#define OPS_ACTIVE_ROTATED_FILTER_SHAPE_H

#include <string>
#include "register/op_impl_registry.h"
#include "log/log.h"
#include "util/shape_util.h"

namespace ops {
namespace rotated_filter {
constexpr size_t FILTER_RANK = 5;
constexpr size_t ROTATED_RANK = 4;
constexpr size_t INDICES_RANK = 4;

inline bool ValidateInput(const char* node, const char* name, const gert::Shape& shape, size_t rank)
{
    if (Ops::Base::IsUnknownRank(shape)) {
        return true;
    }
    if (shape.GetDimNum() != rank) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(node, name, std::to_string(shape.GetDimNum()),
                                                 "Expected rank " + std::to_string(rank));
        return false;
    }
    for (size_t i = 0; i < rank; ++i) {
        const int64_t value = shape.GetDim(i);
        if (value != ge::UNKNOWN_DIM && value <= 0) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(node, name, Ops::Base::ToString(shape),
                                                  "Dimension " + std::to_string(i) + " must be positive.");
            return false;
        }
    }
    return true;
}

inline bool Match(int64_t lhs, int64_t rhs) { return lhs == ge::UNKNOWN_DIM || rhs == ge::UNKNOWN_DIM || lhs == rhs; }
} // namespace rotated_filter
} // namespace ops

#endif // OPS_ACTIVE_ROTATED_FILTER_SHAPE_H
