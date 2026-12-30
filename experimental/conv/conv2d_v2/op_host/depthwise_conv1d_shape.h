/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_NN_DEPTHWISE_CONV1D_SHAPE_H
#define OPS_NN_DEPTHWISE_CONV1D_SHAPE_H

#include <cstddef>
#include <cstdint>
#include "exe_graph/runtime/runtime_attrs.h"
#include "exe_graph/runtime/shape.h"
#include "graph/types.h"

namespace depthwise_conv1d {
struct Attributes {
    int64_t pad;
    int64_t hasBias;
    int64_t isNlc;
    int64_t dilation;
    int64_t hf32;
};

inline Attributes ReadAttributes(const gert::RuntimeAttrs* attrs)
{
    auto read = [attrs](size_t index, int64_t fallback = 0) {
        const auto* value = attrs && index < attrs->GetAttrNum() ? attrs->GetAttrPointer<int64_t>(index) : nullptr;
        return value ? *value : fallback;
    };
    return {read(0), read(1), read(2), read(3, 1), read(4)};
}

inline bool UnknownRank(const gert::Shape& shape)
{
    return shape.GetDimNum() == 1 && shape.GetDim(0) == ge::UNKNOWN_DIM_NUM;
}

inline bool ValidShape(const gert::Shape& shape, size_t rank, bool dynamic)
{
    if (dynamic && UnknownRank(shape)) {
        return true;
    }
    if (shape.GetDimNum() != rank) {
        return false;
    }
    for (size_t i = 0; i < rank; ++i) {
        const auto dim = shape.GetDim(i);
        if ((dim <= 0 || dim > INT32_MAX) && !(dynamic && dim == ge::UNKNOWN_DIM)) {
            return false;
        }
    }
    return true;
}

inline bool Compatible(int64_t lhs, int64_t rhs)
{
    return lhs == ge::UNKNOWN_DIM || rhs == ge::UNKNOWN_DIM || lhs == rhs;
}

inline bool ValidateInputs(const gert::Shape& x, const gert::Shape& w, const gert::Shape* bias, const Attributes& attrs,
                           ge::DataType dtype, bool dynamic, int64_t& outLength)
{
    if (attrs.pad < 0 || attrs.pad >= (dtype == ge::DT_FLOAT ? 8 : 16) || attrs.dilation < 1 || attrs.dilation > 16 ||
        attrs.hasBias < 0 || attrs.hasBias > 1 || attrs.isNlc < 0 || attrs.isNlc > 1 || attrs.hf32 < 0 ||
        attrs.hf32 > 1) {
        return false;
    }
    if (!ValidShape(x, 3, dynamic) || !ValidShape(w, 3, dynamic) ||
        (attrs.hasBias && (!bias || !ValidShape(*bias, 1, dynamic)))) {
        return false;
    }
    const int64_t channels = UnknownRank(x) ? ge::UNKNOWN_DIM : x.GetDim(1);
    const int64_t filters = UnknownRank(w) ? ge::UNKNOWN_DIM : w.GetDim(0);
    const int64_t length = UnknownRank(x) ? ge::UNKNOWN_DIM : x.GetDim(2);
    const int64_t taps = UnknownRank(w) ? ge::UNKNOWN_DIM : w.GetDim(2);
    if ((!UnknownRank(x) && !Compatible(x.GetDim(0), 1)) || (!UnknownRank(w) && !Compatible(w.GetDim(1), 1)) ||
        !Compatible(channels, filters) || taps > 16) {
        return false;
    }
    if (attrs.hasBias && !UnknownRank(*bias) &&
        (!Compatible(channels, bias->GetDim(0)) || !Compatible(filters, bias->GetDim(0)))) {
        return false;
    }
    if (attrs.isNlc && (dtype != ge::DT_BF16 || (channels != ge::UNKNOWN_DIM && channels % 128) ||
                        !Compatible(taps, 4) || attrs.pad > 3 || attrs.dilation != 1)) {
        return false;
    }

    outLength = ge::UNKNOWN_DIM;
    // The kernel indexes with 32-bit offsets. Bound the padded extent before adding,
    // and multiply only concrete taps and dilation (both at most 16).
    if (length != ge::UNKNOWN_DIM && length > INT32_MAX - 2 * attrs.pad) {
        return false;
    }
    if (length == ge::UNKNOWN_DIM || taps == ge::UNKNOWN_DIM) {
        return true;
    }
    outLength = length + 2 * attrs.pad - (taps - 1) * attrs.dilation;
    return length >= taps && outLength > 0 &&
           (channels == ge::UNKNOWN_DIM || (channels <= INT32_MAX / length && channels <= INT32_MAX / outLength));
}
} // namespace depthwise_conv1d

#endif // OPS_NN_DEPTHWISE_CONV1D_SHAPE_H
