/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "scatter_add_with_axis_aicpu.h"
#include <algorithm>
#include <complex>
#include <limits>
#include <type_traits>
#include <vector>
#include "aicpu/nn_aicpu_register.h"
#include "securec.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace aicpu {
namespace {
constexpr uint32_t kInputNum = 3;
constexpr uint32_t kOutputNum = 1;
constexpr uint32_t kIndicesInput = 1;
constexpr uint32_t kUpdatesInput = 2;
const char* const kScatterAddWithAxis = "ScatterAddWithAxis";

struct ScatterLayout {
    int64_t axis;
    int64_t axisSize;
    std::vector<int64_t> varStrides;
    std::vector<int64_t> indexStrides;
    std::vector<int64_t> updateStrides;
};

bool MakeStrides(const std::vector<int64_t>& shape, std::vector<int64_t>& strides)
{
    strides.resize(shape.size());
    int64_t stride = 1;
    for (size_t i = shape.size(); i > 0; --i) {
        const int64_t dim = shape[i - 1];
        if (dim < 0 || (dim > 0 && stride > std::numeric_limits<int64_t>::max() / dim)) {
            return false;
        }
        strides[i - 1] = stride;
        stride *= dim;
    }
    return true;
}

uint32_t GetInputAndCheck(const CpuKernelContext& ctx, ScatterLayout& layout)
{
    const auto var = ctx.Input(0)->GetTensorShape()->GetDimSizes();
    const auto indices = ctx.Input(kIndicesInput)->GetTensorShape()->GetDimSizes();
    const auto updates = ctx.Input(kUpdatesInput)->GetTensorShape()->GetDimSizes();
    KERNEL_CHECK_FALSE(ctx.Output(0)->GetTensorShape()->GetDimSizes() == var, KERNEL_STATUS_PARAM_INVALID,
                       "Output shape must match var.");
    const int64_t rank = static_cast<int64_t>(var.size());
    const int64_t axis = ctx.GetAttr("axis")->GetInt();
    KERNEL_CHECK_FALSE(axis >= -rank && axis < rank, KERNEL_STATUS_PARAM_INVALID,
                       "Axis %ld is out of range for rank %ld.", axis, rank);
    KERNEL_CHECK_FALSE(indices.size() == var.size() && indices.size() == updates.size(), KERNEL_STATUS_PARAM_INVALID,
                       "var, indices and updates must have the same rank.");
    layout.axis = axis < 0 ? axis + rank : axis;
    layout.axisSize = var[layout.axis];
    for (int64_t d = 0; d < rank; ++d) {
        KERNEL_CHECK_FALSE(d == layout.axis || indices[d] <= var[d], KERNEL_STATUS_PARAM_INVALID,
                           "indices exceeds var at dimension %ld.", d);
        KERNEL_CHECK_FALSE(indices[d] <= updates[d], KERNEL_STATUS_PARAM_INVALID,
                           "indices exceeds updates at dimension %ld.", d);
    }
    KERNEL_CHECK_FALSE(MakeStrides(var, layout.varStrides) && MakeStrides(indices, layout.indexStrides) &&
                           MakeStrides(updates, layout.updateStrides),
                       KERNEL_STATUS_PARAM_INVALID, "Invalid dimension or stride overflow.");
    return KERNEL_STATUS_OK;
}

uint32_t InitOutput(const CpuKernelContext& ctx, size_t elementSize)
{
    const auto* input = static_cast<const uint8_t*>(ctx.Input(0)->GetData());
    auto* output = static_cast<uint8_t*>(ctx.Output(0)->GetData());
    const uint64_t elements = static_cast<uint64_t>(ctx.Input(0)->NumElements());
    KERNEL_CHECK_FALSE(
        elements <= ctx.Input(0)->GetDataSize() / elementSize && elements <= ctx.Output(0)->GetDataSize() / elementSize,
        KERNEL_STATUS_PARAM_INVALID, "Input or output buffer is too small for var.");
    if (input == output || elements == 0) {
        return KERNEL_STATUS_OK;
    }
    const uint64_t bytes = elements * elementSize;
    for (uint64_t offset = 0; offset < bytes;) {
        const size_t chunk = std::min<uint64_t>(bytes - offset, SECUREC_MEM_MAX_LEN);
        KERNEL_CHECK_FALSE(memcpy_s(output + offset, chunk, input + offset, chunk) == EOK, KERNEL_STATUS_INNER_ERROR,
                           "Failed to copy var to output.");
        offset += chunk;
    }
    return KERNEL_STATUS_OK;
}

template <typename T>
void Accumulate(T& value, const T& update)
{
    if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) {
        // Keep the low bits of the sum at the destination width even on signed overflow.
        static_cast<void>(__builtin_add_overflow(value, update, &value));
    } else {
        value += update;
    }
}

template <typename T, typename TI>
uint32_t DoCompute(const CpuKernelContext& ctx, const ScatterLayout& layout)
{
    const auto* indices = static_cast<const TI*>(ctx.Input(kIndicesInput)->GetData());
    const auto* updates = static_cast<const T*>(ctx.Input(kUpdatesInput)->GetData());
    const int64_t count = ctx.Input(kIndicesInput)->NumElements();
    // Validate every index before writing to either a shared or a separate output buffer.
    for (int64_t i = 0; i < count; ++i) {
        const int64_t index = indices[i];
        KERNEL_CHECK_FALSE(index >= -layout.axisSize && index < layout.axisSize, KERNEL_STATUS_PARAM_INVALID,
                           "Index %ld out of bounds for axis size %ld.", index, layout.axisSize);
    }
    KERNEL_HANDLE_ERROR(InitOutput(ctx, sizeof(T)), "Failed to initialize ScatterAddWithAxis output.");
    auto* output = static_cast<T*>(ctx.Output(0)->GetData());
    const int64_t rank = static_cast<int64_t>(layout.indexStrides.size());
    for (int64_t i = 0; i < count; ++i) {
        int64_t index = indices[i];
        if (index < 0) {
            index += layout.axisSize;
        }
        int64_t remaining = i;
        int64_t varOffset = 0;
        int64_t updateOffset = 0;
        for (int64_t d = 0; d < rank; ++d) {
            const int64_t stride = layout.indexStrides[d];
            KERNEL_CHECK_FALSE(stride > 0, KERNEL_STATUS_PARAM_INVALID, "Invalid indices stride.");
            const int64_t coord = remaining / stride;
            remaining %= stride;
            varOffset += (d == layout.axis ? index : coord) * layout.varStrides[d];
            updateOffset += coord * layout.updateStrides[d];
        }
        Accumulate(output[varOffset], updates[updateOffset]);
    }
    return KERNEL_STATUS_OK;
}

template <typename TI>
uint32_t DispatchByDataType(const CpuKernelContext& ctx, const ScatterLayout& layout)
{
    switch (ctx.Input(0)->GetDataType()) {
        case DT_FLOAT16:
            return DoCompute<Eigen::half, TI>(ctx, layout);
        case DT_BFLOAT16:
            return DoCompute<Eigen::bfloat16, TI>(ctx, layout);
        case DT_FLOAT:
            return DoCompute<float, TI>(ctx, layout);
        case DT_DOUBLE:
            return DoCompute<double, TI>(ctx, layout);
        case DT_INT8:
            return DoCompute<int8_t, TI>(ctx, layout);
        case DT_INT16:
            return DoCompute<int16_t, TI>(ctx, layout);
        case DT_INT32:
            return DoCompute<int32_t, TI>(ctx, layout);
        case DT_INT64:
            return DoCompute<int64_t, TI>(ctx, layout);
        case DT_UINT8:
            return DoCompute<uint8_t, TI>(ctx, layout);
        case DT_UINT16:
            return DoCompute<uint16_t, TI>(ctx, layout);
        case DT_UINT32:
            return DoCompute<uint32_t, TI>(ctx, layout);
        case DT_UINT64:
            return DoCompute<uint64_t, TI>(ctx, layout);
        case DT_BOOL:
            return DoCompute<bool, TI>(ctx, layout);
        case DT_COMPLEX64:
            return DoCompute<std::complex<float>, TI>(ctx, layout);
        case DT_COMPLEX128:
            return DoCompute<std::complex<double>, TI>(ctx, layout);
        default:
            KERNEL_LOG_ERROR("Input[0] data type[%s] is unsupported", DTypeStr(ctx.Input(0)->GetDataType()).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
}
} // namespace

uint32_t ScatterAddWithAxisCpuKernel::Compute(CpuKernelContext& ctx)
{
    std::vector<std::string> attrs = {"axis"};
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum, attrs), "ScatterAddWithAxis check failed.");
    const auto indexType = ctx.Input(kIndicesInput)->GetDataType();
    KERNEL_CHECK_FALSE(indexType == DT_INT32 || indexType == DT_INT64, KERNEL_STATUS_PARAM_INVALID,
                       "indices must be int32 or int64.");
    const auto varType = ctx.Input(0)->GetDataType();
    KERNEL_CHECK_FALSE(varType == ctx.Input(kUpdatesInput)->GetDataType() && varType == ctx.Output(0)->GetDataType(),
                       KERNEL_STATUS_PARAM_INVALID, "var, updates and output must have the same type.");
    ScatterLayout layout;
    KERNEL_HANDLE_ERROR(GetInputAndCheck(ctx, layout), "Invalid ScatterAddWithAxis inputs.");
    return indexType == DT_INT32 ? DispatchByDataType<int32_t>(ctx, layout) : DispatchByDataType<int64_t>(ctx, layout);
}

OPS_NN_REGISTER_CPU_KERNELV2(kScatterAddWithAxis, ScatterAddWithAxisCpuKernel);
} // namespace aicpu
