/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "masked_scatter_aicpu.h"
#include <vector>
#include "Eigen/Core"
#include "aicpu/nn_aicpu_register.h"
#include "utils/kernel_util.h"
#include "log.h"

namespace aicpu {
namespace {
constexpr uint32_t kInputNum = 3;
constexpr uint32_t kOutputNum = 1;
constexpr uint32_t kMaskIndex = 1;
constexpr uint32_t kUpdatesIndex = 2;
const char* const kMaskedScatter = "MaskedScatter";

uint32_t CheckInputs(CpuKernelContext& ctx)
{
    const auto type = ctx.Input(0)->GetDataType();
    const auto mask = ctx.Input(kMaskIndex);
    if (mask->GetDataType() != DT_BOOL || ctx.Input(kUpdatesIndex)->GetDataType() != type ||
        ctx.Output(0)->GetDataType() != type) {
        KERNEL_LOG_ERROR("MaskedScatter requires a bool mask and matching x, updates and y types.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    const auto xDims = ctx.Input(0)->GetTensorShape()->GetDimSizes();
    const auto maskDims = mask->GetTensorShape()->GetDimSizes();
    if (ctx.Output(0)->GetTensorShape()->GetDimSizes() != xDims) {
        KERNEL_LOG_ERROR("Output y must have the same shape as x.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (mask->GetTensorShape()->NumElements() <= 0 || maskDims.size() > xDims.size()) {
        KERNEL_LOG_ERROR("Mask must be nonempty and have rank at most that of x.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    const size_t offset = xDims.size() - maskDims.size();
    for (size_t i = 0; i < maskDims.size(); ++i) {
        if (maskDims[i] != 1 && maskDims[i] != xDims[offset + i]) {
            KERNEL_LOG_ERROR("Cannot broadcast mask size %ld to x size %ld at dimension %zu.", maskDims[i],
                             xDims[offset + i], offset + i);
            return KERNEL_STATUS_PARAM_INVALID;
        }
    }
    return KERNEL_STATUS_OK;
}

// Walk x in row-major order. Missing and singleton mask axes have zero stride.
class MaskCursor {
public:
    MaskCursor(const std::vector<int64_t>& dims, const std::vector<int64_t>& maskDims)
        : dims_(dims), coords_(dims.size()), strides_(dims.size())
    {
        int64_t stride = 1;
        for (size_t i = maskDims.size(); i > 0; --i) {
            if (maskDims[i - 1] != 1) {
                strides_[dims.size() - maskDims.size() + i - 1] = stride;
                stride *= maskDims[i - 1];
            }
        }
    }

    int64_t Next()
    {
        const int64_t current = pos_;
        for (size_t i = dims_.size(); i > 0; --i) {
            const size_t axis = i - 1;
            if (++coords_[axis] < dims_[axis]) {
                pos_ += strides_[axis];
                break;
            }
            coords_[axis] = 0;
            pos_ -= (dims_[axis] - 1) * strides_[axis];
        }
        return current;
    }

private:
    const std::vector<int64_t>& dims_;
    std::vector<int64_t> coords_;
    std::vector<int64_t> strides_;
    int64_t pos_ = 0;
};

template <typename T>
uint32_t Scatter(CpuKernelContext& ctx)
{
    const auto* x = static_cast<const T*>(ctx.Input(0)->GetData());
    const auto* mask = static_cast<const bool*>(ctx.Input(kMaskIndex)->GetData());
    const auto* updates = static_cast<const T*>(ctx.Input(kUpdatesIndex)->GetData());
    auto* y = static_cast<T*>(ctx.Output(0)->GetData());
    const auto xShape = ctx.Input(0)->GetTensorShape();
    const auto xDims = xShape->GetDimSizes();
    const auto maskDims = ctx.Input(kMaskIndex)->GetTensorShape()->GetDimSizes();
    const int64_t count = xShape->NumElements();
    const int64_t updateCount = ctx.Input(kUpdatesIndex)->GetTensorShape()->NumElements();
    const bool sameShape = xDims == maskDims;
    MaskCursor cursor(xDims, maskDims);
    int64_t nextUpdate = 0;
    for (int64_t i = 0; i < count; ++i) {
        if (!mask[sameShape ? i : cursor.Next()]) {
            y[i] = x[i];
            continue;
        }
        if (nextUpdate >= updateCount) {
            KERNEL_LOG_ERROR("Fewer updates than true elements in the expanded mask.");
            return KERNEL_STATUS_PARAM_INVALID;
        }
        y[i] = updates[nextUpdate++];
    }
    return KERNEL_STATUS_OK;
}
} // namespace

uint32_t MaskedScatterCpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum), "Invalid MaskedScatter tensors.")
    KERNEL_HANDLE_ERROR(CheckInputs(ctx), "Invalid MaskedScatter inputs.")
    switch (ctx.Input(0)->GetDataType()) {
        case DT_FLOAT16:
            return Scatter<Eigen::half>(ctx);
        case DT_FLOAT:
            return Scatter<float>(ctx);
        case DT_BFLOAT16:
            return Scatter<Eigen::bfloat16>(ctx);
        case DT_DOUBLE:
            return Scatter<double>(ctx);
        case DT_INT8:
            return Scatter<int8_t>(ctx);
        case DT_INT16:
            return Scatter<int16_t>(ctx);
        case DT_INT32:
            return Scatter<int32_t>(ctx);
        case DT_INT64:
            return Scatter<int64_t>(ctx);
        case DT_UINT8:
            return Scatter<uint8_t>(ctx);
        case DT_BOOL:
            return Scatter<bool>(ctx);
        default:
            KERNEL_LOG_ERROR("Unsupported MaskedScatter input type.");
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

OPS_NN_REGISTER_CPU_KERNELV2(kMaskedScatter, MaskedScatterCpuKernel);
} // namespace aicpu
