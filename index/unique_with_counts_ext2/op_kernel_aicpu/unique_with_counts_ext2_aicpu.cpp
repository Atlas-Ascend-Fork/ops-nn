/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "unique_with_counts_ext2_aicpu.h"
#include "aicpu/nn_aicpu_register.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <vector>
#include "cpu_kernel_utils.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace aicpu {
namespace {
constexpr size_t kInputNum = 2;
constexpr size_t kOutputNum = 4;
constexpr size_t kAxis = 1;
constexpr size_t kIdx = 1;
constexpr size_t kCount = 2;
constexpr size_t kInverse = 3;
const char* const kUniqueWithCountsExt2 = "UniqueWithCountsExt2";

// A slice at position i consists of outer blocks of inner contiguous values.
struct Layout {
    int64_t outer = 1;
    int64_t length = 0;
    int64_t inner = 1;
    size_t axis = 0;
    bool inverse = false;
};

bool ReadLayout(const CpuKernelContext& ctx, Layout& layout)
{
    auto* axisTensor = ctx.Input(kAxis);
    if (axisTensor->NumElements() != 1) {
        return false;
    }
    int64_t axis;
    if (axisTensor->GetDataType() == DT_INT32) {
        axis = *static_cast<const int32_t*>(axisTensor->GetData());
    } else if (axisTensor->GetDataType() == DT_INT64) {
        axis = *static_cast<const int64_t*>(axisTensor->GetData());
    } else {
        return false;
    }
    const auto shape = ctx.Input(0)->GetTensorShape()->GetDimSizes();
    const int64_t rank = static_cast<int64_t>(shape.size());
    if (axis < -rank || axis >= rank) {
        return false;
    }
    layout.axis = static_cast<size_t>(axis < 0 ? axis + rank : axis);
    layout.length = shape[layout.axis];
    auto* inverse = ctx.GetAttr("return_inverse");
    layout.inverse = inverse != nullptr && inverse->GetBool();
    int64_t elements = 1;
    for (size_t i = 0; i < shape.size(); ++i) {
        if (shape[i] == 0) {
            if (i != layout.axis) {
                layout.inner = 0;
            }
            continue;
        }
        if (shape[i] < 0 || elements > std::numeric_limits<int64_t>::max() / shape[i]) {
            return false;
        }
        elements *= shape[i];
        if (i < layout.axis) {
            layout.outer *= shape[i];
        } else if (i > layout.axis) {
            layout.inner *= shape[i];
        }
    }
    return true;
}

template <typename T>
bool SliceLess(const T* x, const Layout& layout, int64_t a, int64_t b)
{
    for (int64_t block = 0; block < layout.outer; ++block) {
        const T* row = x + block * layout.length * layout.inner;
        for (int64_t j = 0; j < layout.inner; ++j) {
            const T lhs = row[a * layout.inner + j];
            const T rhs = row[b * layout.inner + j];
            if (lhs == rhs) {
                continue;
            }
            // Place NaNs last while preserving strict weak ordering for sort.
            if (lhs != lhs && rhs != rhs) {
                continue;
            }
            return rhs != rhs || lhs < rhs;
        }
    }
    return a < b;
}

template <typename T>
bool SameSlice(const T* x, const Layout& layout, int64_t a, int64_t b)
{
    for (int64_t block = 0; block < layout.outer; ++block) {
        const T* row = x + block * layout.length * layout.inner;
        const T* first = row + a * layout.inner;
        if (!std::equal(first, first + layout.inner, row + b * layout.inner)) {
            return false;
        }
    }
    return true;
}

void SetOutputShapes(const CpuKernelContext& ctx, const Layout& layout, int64_t unique)
{
    auto shape = ctx.Input(0)->GetTensorShape()->GetDimSizes();
    shape[layout.axis] = unique;
    ctx.Output(0)->GetTensorShape()->SetDimSizes(shape);
    ctx.Output(kIdx)->GetTensorShape()->SetDimSizes({unique});
    ctx.Output(kCount)->GetTensorShape()->SetDimSizes({unique});
    ctx.Output(kInverse)->GetTensorShape()->SetDimSizes({layout.inverse ? layout.length : 0});
}

template <typename T, typename Index>
uint32_t UniqueSlices(const CpuKernelContext& ctx, const Layout& layout)
{
    const auto* x = static_cast<const T*>(ctx.Input(0)->GetData());
    auto* y = static_cast<T*>(ctx.Output(0)->GetData());
    auto* indices = static_cast<Index*>(ctx.Output(kIdx)->GetData());
    auto* counts = static_cast<Index*>(ctx.Output(kCount)->GetData());
    auto* inverse = static_cast<Index*>(ctx.Output(kInverse)->GetData());
    if (layout.inner == 0) {
        // The original axis-zero fast path emits no groups. Other axes coalesce empty slices.
        const int64_t groups = layout.axis != 0 && layout.length != 0 ? 1 : 0;
        if (groups != 0) {
            indices[0] = 0;
            counts[0] = static_cast<Index>(layout.length);
        }
        if (layout.inverse && layout.length != 0) {
            std::fill_n(inverse, layout.length, Index{0});
        }
        SetOutputShapes(ctx, layout, groups);
        return KERNEL_STATUS_OK;
    }
    std::vector<int64_t> order(layout.length);
    std::iota(order.begin(), order.end(), int64_t{0});
    // Like canndev, both values of "sorted" use lexicographic order.
    std::sort(order.begin(), order.end(), [&](int64_t a, int64_t b) { return SliceLess(x, layout, a, b); });
    int64_t unique = 0;
    for (auto i : order) {
        if (unique == 0 || !SameSlice(x, layout, indices[unique - 1], i)) {
            indices[unique] = static_cast<Index>(i);
            counts[unique] = 0;
            ++unique;
        }
        ++counts[unique - 1];
        if (layout.inverse) {
            inverse[i] = static_cast<Index>(unique - 1);
        }
    }
    // The output stride is known only after all slices have been grouped.
    for (int64_t block = 0; block < layout.outer && unique != 0; ++block) {
        for (int64_t i = 0; i < unique; ++i) {
            const T* src = x + (block * layout.length + indices[i]) * layout.inner;
            std::copy_n(src, layout.inner, y + (block * unique + i) * layout.inner);
        }
    }
    SetOutputShapes(ctx, layout, unique);
    return KERNEL_STATUS_OK;
}

template <typename Index>
uint32_t Dispatch(const CpuKernelContext& ctx, const Layout& layout)
{
    switch (ctx.Input(0)->GetDataType()) {
        case DT_BOOL:
            return UniqueSlices<bool, Index>(ctx, layout);
        case DT_DOUBLE:
            return UniqueSlices<double, Index>(ctx, layout);
        case DT_FLOAT:
            return UniqueSlices<float, Index>(ctx, layout);
        case DT_FLOAT16:
            return UniqueSlices<Eigen::half, Index>(ctx, layout);
        case DT_BFLOAT16:
            return UniqueSlices<Eigen::bfloat16, Index>(ctx, layout);
        case DT_INT8:
            return UniqueSlices<int8_t, Index>(ctx, layout);
        case DT_INT16:
            return UniqueSlices<int16_t, Index>(ctx, layout);
        case DT_INT32:
            return UniqueSlices<int32_t, Index>(ctx, layout);
        case DT_INT64:
            return UniqueSlices<int64_t, Index>(ctx, layout);
        case DT_UINT8:
            return UniqueSlices<uint8_t, Index>(ctx, layout);
        case DT_UINT16:
            return UniqueSlices<uint16_t, Index>(ctx, layout);
        case DT_UINT32:
            return UniqueSlices<uint32_t, Index>(ctx, layout);
        case DT_UINT64:
            return UniqueSlices<uint64_t, Index>(ctx, layout);
        default:
            return KERNEL_STATUS_PARAM_INVALID;
    }
}
} // namespace

uint32_t UniqueWithCountsExt2CpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum), "Invalid UniqueWithCountsExt2 inputs or outputs.");
    Layout layout;
    KERNEL_CHECK_FALSE(ReadLayout(ctx, layout), KERNEL_STATUS_PARAM_INVALID, "Invalid axis or input shape.");
    auto* attr = ctx.GetAttr("out_idx");
    const auto type = attr == nullptr ? DT_INT64 : static_cast<DataType>(attr->GetInt());
    KERNEL_CHECK_FALSE(ctx.Output(0)->GetDataType() == ctx.Input(0)->GetDataType() &&
                           ctx.Output(kIdx)->GetDataType() == type && ctx.Output(kCount)->GetDataType() == type &&
                           ctx.Output(kInverse)->GetDataType() == type,
                       KERNEL_STATUS_PARAM_INVALID, "Invalid output types.");
    if (type == DT_INT32 && layout.length <= std::numeric_limits<int32_t>::max()) {
        return Dispatch<int32_t>(ctx, layout);
    }
    if (type == DT_INT64) {
        return Dispatch<int64_t>(ctx, layout);
    }
    return KERNEL_STATUS_PARAM_INVALID;
}

OPS_NN_REGISTER_CPU_KERNELV2(kUniqueWithCountsExt2, UniqueWithCountsExt2CpuKernel);
} // namespace aicpu
