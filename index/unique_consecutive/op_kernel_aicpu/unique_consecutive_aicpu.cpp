/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "unique_consecutive_aicpu.h"
#include "aicpu/nn_aicpu_register.h"
#include <algorithm>
#include <complex>
#include <limits>
#include <vector>
#include "Eigen/Core"
#include "cpu_kernel_utils.h"
#include "log.h"
#include "utils/kernel_util.h"

namespace aicpu {
namespace {
constexpr uint32_t kInputNum = 1;
constexpr uint32_t kOutputNum = 3;
constexpr size_t kIndices = 1;
constexpr size_t kCounts = 2;
constexpr int64_t kFlatten = 1000;
const char* const kUniqueConsecutive = "UniqueConsecutive";

// Treat the input as [outer, axisLength, inner]. Flattening is the special case [1, numel, 1].
struct Layout {
    int64_t outer = 1;
    int64_t length = 0;
    int64_t inner = 1;
    size_t axis = 0;
    std::vector<int64_t> valuesShape;
    std::vector<int64_t> indicesShape;
    bool indices = false;
    bool counts = false;
};

bool Product(const std::vector<int64_t>& dims, size_t begin, size_t end, int64_t& result)
{
    for (size_t i = begin; i < end; ++i) {
        if (dims[i] < 0) {
            return false;
        }
        if (dims[i] == 0) {
            return false;
        }
        if (result > std::numeric_limits<int64_t>::max() / dims[i]) {
            return false;
        }
        result *= dims[i];
    }
    return true;
}

bool MakeLayout(const CpuKernelContext& ctx, Layout& layout)
{
    auto input = ctx.Input(0);
    const auto dims = input->GetTensorShape()->GetDimSizes();
    const int64_t rank = static_cast<int64_t>(dims.size());
    const auto attr = ctx.GetAttr("axis");
    const int64_t axis = attr == nullptr ? kFlatten : attr->GetInt();
    const int64_t size = input->NumElements();
    if (size < 0) {
        return false;
    }
    if (axis == kFlatten) {
        layout.length = size;
        layout.valuesShape = {size};
        layout.indicesShape = dims;
        return true;
    }
    if (axis < -rank || axis >= rank) {
        return false;
    }
    layout.axis = static_cast<size_t>(axis < 0 ? axis + rank : axis);
    layout.length = dims[layout.axis];
    layout.valuesShape = dims;
    layout.indicesShape = {layout.length};
    int64_t total = 1;
    return layout.length >= 0 && Product(dims, 0, layout.axis, layout.outer) &&
           Product(dims, layout.axis + 1, dims.size(), layout.inner) &&
           (layout.length == 0 || (Product(dims, 0, dims.size(), total) && total == size));
}

bool CheckOutputs(const CpuKernelContext& ctx, Layout& layout)
{
    if (ctx.GetOutputsSize() != kOutputNum) {
        return false;
    }
    auto idx = ctx.Output(kIndices);
    auto count = ctx.Output(kCounts);
    auto idxAttr = ctx.GetAttr("return_idx");
    auto countAttr = ctx.GetAttr("return_counts");
    // The source kernel returns an empty inverse tensor for a scalar input.
    layout.indices = !layout.indicesShape.empty() && idxAttr != nullptr && idxAttr->GetBool();
    layout.counts = countAttr != nullptr && countAttr->GetBool();
    if (idx == nullptr || count == nullptr || idx->GetTensorShape() == nullptr || count->GetTensorShape() == nullptr ||
        ctx.Output(0) == nullptr || ctx.Output(0)->GetTensorShape() == nullptr ||
        ctx.Input(0)->GetDataType() != ctx.Output(0)->GetDataType()) {
        return false;
    }
    const auto dtype = idx->GetDataType();
    if (dtype != count->GetDataType() || (dtype != DT_INT32 && dtype != DT_INT64) ||
        (dtype == DT_INT32 && layout.length > std::numeric_limits<int32_t>::max())) {
        return false;
    }
    return layout.length == 0 ||
           (ctx.Input(0)->GetData() != nullptr && ctx.Output(0)->GetData() != nullptr &&
            (!layout.indices || idx->GetData() != nullptr) && (!layout.counts || count->GetData() != nullptr));
}

template <typename T>
bool EqualSlices(const T* input, const Layout& layout, int64_t position)
{
    for (int64_t row = 0; row < layout.outer; ++row) {
        const T* current = input + (row * layout.length + position) * layout.inner;
        if (!std::equal(current, current + layout.inner, current - layout.inner)) {
            return false;
        }
    }
    return true;
}

template <typename Index>
void WriteIndices(const CpuKernelContext& ctx, const Layout& layout, const std::vector<int64_t>& starts)
{
    auto indices = static_cast<Index*>(ctx.Output(kIndices)->GetData());
    auto counts = static_cast<Index*>(ctx.Output(kCounts)->GetData());
    for (size_t group = 0; group < starts.size(); ++group) {
        const int64_t end = group + 1 < starts.size() ? starts[group + 1] : layout.length;
        if (layout.indices) {
            std::fill(indices + starts[group], indices + end, static_cast<Index>(group));
        }
        if (layout.counts) {
            counts[group] = static_cast<Index>(end - starts[group]);
        }
    }
}

template <typename T>
uint32_t Compact(const CpuKernelContext& ctx, Layout& layout)
{
    const auto input = static_cast<const T*>(ctx.Input(0)->GetData());
    std::vector<int64_t> starts;
    for (int64_t i = 0; i < layout.length; ++i) {
        if (i == 0 || !EqualSlices(input, layout, i)) {
            starts.push_back(i);
        }
    }
    const auto groups = static_cast<int64_t>(starts.size());
    layout.valuesShape[layout.axis] = groups;
    const std::vector<int64_t> empty{0};
    ctx.Output(0)->GetTensorShape()->SetDimSizes(groups == 0 ? empty : layout.valuesShape);
    ctx.Output(kIndices)->GetTensorShape()->SetDimSizes(layout.indices && groups != 0 ? layout.indicesShape : empty);
    ctx.Output(kCounts)->GetTensorShape()->SetDimSizes({layout.counts ? groups : 0});
    if (groups == 0) {
        return KERNEL_STATUS_OK;
    }
    auto output = static_cast<T*>(ctx.Output(0)->GetData());
    for (int64_t row = 0; row < layout.outer; ++row) {
        for (int64_t group = 0; group < groups; ++group) {
            const auto offset = (row * layout.length + starts[group]) * layout.inner;
            std::copy_n(input + offset, layout.inner, output + (row * groups + group) * layout.inner);
        }
    }
    if (ctx.Output(kIndices)->GetDataType() == DT_INT32) {
        WriteIndices<int32_t>(ctx, layout, starts);
    } else {
        WriteIndices<int64_t>(ctx, layout, starts);
    }
    return KERNEL_STATUS_OK;
}
} // namespace

uint32_t UniqueConsecutiveCpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kDynamicOutput), "Invalid UniqueConsecutive tensors.")
    Layout layout;
    if (!MakeLayout(ctx, layout) || !CheckOutputs(ctx, layout)) {
        KERNEL_LOG_ERROR("Invalid UniqueConsecutive axis, shape or output types.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    const auto dtype = ctx.Input(0)->GetDataType();
    switch (dtype) {
        case DT_BOOL:
            return Compact<bool>(ctx, layout);
        case DT_COMPLEX128:
            return Compact<std::complex<double>>(ctx, layout);
        case DT_COMPLEX64:
            return Compact<std::complex<float>>(ctx, layout);
        case DT_DOUBLE:
            return Compact<double>(ctx, layout);
        case DT_FLOAT:
            return Compact<float>(ctx, layout);
        case DT_FLOAT16:
            return Compact<Eigen::half>(ctx, layout);
        case DT_INT8:
            return Compact<int8_t>(ctx, layout);
        case DT_INT16:
            return Compact<int16_t>(ctx, layout);
        case DT_INT32:
            return Compact<int32_t>(ctx, layout);
        case DT_INT64:
            return Compact<int64_t>(ctx, layout);
        case DT_UINT8:
            return Compact<uint8_t>(ctx, layout);
        case DT_UINT16:
            return Compact<uint16_t>(ctx, layout);
        case DT_UINT32:
            return Compact<uint32_t>(ctx, layout);
        case DT_UINT64:
            return Compact<uint64_t>(ctx, layout);
        case DT_BFLOAT16:
            return Compact<Eigen::bfloat16>(ctx, layout);
        default:
            KERNEL_LOG_ERROR("[UniqueConsecutive]: Input data type [%s] not support.", DTypeStr(dtype).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

OPS_NN_REGISTER_CPU_KERNELV2(kUniqueConsecutive, UniqueConsecutiveCpuKernel);
} // namespace aicpu
