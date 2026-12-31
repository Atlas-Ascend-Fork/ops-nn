/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "gather_elements_aicpu.h"
#include "aicpu/nn_aicpu_register.h"

#include <cstdint>
#include <vector>

#include "cpu_kernel_utils.h"
#include "cpu_types.h"
#include "log.h"
#include "status.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace aicpu {
namespace {
constexpr uint32_t kInputNum = 2;
constexpr uint32_t kOutputNum = 1;
constexpr uint32_t kIndicesInputIndex = 1;
const char* const kGatherElements = "GatherElements";

std::vector<int64_t> CalculateTensorPitches(const std::vector<int64_t>& input_dims)
{
    const auto dims_size = static_cast<int64_t>(input_dims.size());
    std::vector<int64_t> pitches(dims_size, 1);
    for (int64_t i = dims_size - 2; i >= 0; --i) {
        pitches[i] = pitches[i + 1] * input_dims[i + 1];
    }
    return pitches;
}

int64_t ComputeBaseOffset(const std::vector<int64_t>& coords, const std::vector<int64_t>& pitches, int64_t skip_axis)
{
    const int64_t loop_size = static_cast<int64_t>(coords.size()) - 1;
    int64_t base_offset = 0;
    for (int64_t i = 0; i < loop_size; ++i) {
        if (i != skip_axis) {
            base_offset += coords[i] * pitches[i];
        }
    }
    return base_offset;
}

void IncrementOverInnerDim(std::vector<int64_t>& current_dims, const std::vector<int64_t>& tensor_dims)
{
    const int64_t rank = static_cast<int64_t>(current_dims.size());
    current_dims[rank - 1] = 0;
    if (rank == 1) {
        return;
    }
    for (int64_t axis = rank - 2; axis >= 0; --axis) {
        if (++current_dims[axis] != tensor_dims[axis]) {
            return;
        }
        current_dims[axis] = 0;
    }
}

template <typename S>
uint32_t ValidateIndices(const S* indices_data, int64_t num_elements, int64_t axis_dim_size)
{
    const int64_t lower_limit = -axis_dim_size;
    const int64_t upper_limit = axis_dim_size - 1;
    for (int64_t i = 0; i < num_elements; ++i) {
        const auto val = static_cast<int64_t>(indices_data[i]);
        if (val < lower_limit || val > upper_limit) {
            KERNEL_LOG_ERROR(
                "GatherElements op: Value in indices must be within bounds [%ld, %ld]. Actual value is %ld",
                lower_limit, upper_limit, val);
            return KERNEL_STATUS_PARAM_INVALID;
        }
    }
    return KERNEL_STATUS_OK;
}

template <typename T, typename S>
void GatherAlongNonInnerAxis(const T* input_data, const S* indices_data, T* output_data,
                             const std::vector<int64_t>& input_dims, const std::vector<int64_t>& indices_dims,
                             const std::vector<int64_t>& pitches, int64_t axis, int64_t num_inner_dim)
{
    const int64_t inner_dim_size = indices_dims.back();
    const int64_t axis_dim_size = input_dims[axis];
    const int64_t axis_pitch = pitches[axis];
    std::vector<int64_t> process_dims(indices_dims.size(), 0);
    int64_t idx_offset = 0;

    for (int64_t outer = 0; outer < num_inner_dim; ++outer) {
        const int64_t base_offset = ComputeBaseOffset(process_dims, pitches, axis);
        for (int64_t i = 0; i < inner_dim_size; ++i) {
            int64_t indices_val = static_cast<int64_t>(indices_data[idx_offset++]);
            if (indices_val < 0) {
                indices_val += axis_dim_size;
            }
            *output_data++ = input_data[base_offset + indices_val * axis_pitch + i];
        }
        IncrementOverInnerDim(process_dims, indices_dims);
    }
}

template <typename T, typename S>
void GatherAlongInnerAxis(const T* input_data, const S* indices_data, T* output_data,
                          const std::vector<int64_t>& input_dims, const std::vector<int64_t>& indices_dims,
                          const std::vector<int64_t>& pitches, int64_t axis, int64_t num_inner_dim)
{
    const int64_t inner_dim_size = indices_dims.back();
    const int64_t axis_dim_size = input_dims[axis];
    std::vector<int64_t> process_dims(indices_dims.size(), 0);
    int64_t idx_offset = 0;

    for (int64_t outer = 0; outer < num_inner_dim; ++outer) {
        const int64_t base_offset = ComputeBaseOffset(process_dims, pitches, axis);
        for (int64_t i = 0; i < inner_dim_size; ++i) {
            int64_t indices_val = static_cast<int64_t>(indices_data[idx_offset++]);
            if (indices_val < 0) {
                indices_val += axis_dim_size;
            }
            *output_data++ = input_data[base_offset + indices_val];
        }
        IncrementOverInnerDim(process_dims, indices_dims);
    }
}
} // namespace

template <typename IndexType>
uint32_t GatherElementsCpuKernel::DispatchByInputType(DataType input_data_type, CpuKernelContext& ctx,
                                                      int64_t axis) const
{
    switch (input_data_type) {
        case DT_INT8:
            return CoreImpl<int8_t, IndexType>(ctx, axis);
        case DT_INT16:
            return CoreImpl<int16_t, IndexType>(ctx, axis);
        case DT_INT32:
            return CoreImpl<int32_t, IndexType>(ctx, axis);
        case DT_INT64:
            return CoreImpl<int64_t, IndexType>(ctx, axis);
        case DT_UINT8:
            return CoreImpl<uint8_t, IndexType>(ctx, axis);
        case DT_UINT16:
            return CoreImpl<uint16_t, IndexType>(ctx, axis);
        case DT_UINT32:
            return CoreImpl<uint32_t, IndexType>(ctx, axis);
        case DT_UINT64:
            return CoreImpl<uint64_t, IndexType>(ctx, axis);
        case DT_BFLOAT16:
            return CoreImpl<Eigen::bfloat16, IndexType>(ctx, axis);
        case DT_FLOAT16:
            return CoreImpl<Eigen::half, IndexType>(ctx, axis);
        case DT_FLOAT:
            return CoreImpl<float, IndexType>(ctx, axis);
        case DT_DOUBLE:
            return CoreImpl<double, IndexType>(ctx, axis);
        case DT_BOOL:
            return CoreImpl<bool, IndexType>(ctx, axis);
        default:
            KERNEL_LOG_ERROR("GatherElements kernel data type [%s] not support.", DTypeStr(input_data_type).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

uint32_t GatherElementsCpuKernel::CoreProcess(DataType indices_data_type, DataType input_data_type,
                                              DataType output_data_type, CpuKernelContext& ctx, int64_t axis) const
{
    if (indices_data_type != DT_INT32 && indices_data_type != DT_INT64) {
        KERNEL_LOG_ERROR("GatherElements op: Data type for indices tensor must be int32 or int64.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (input_data_type != output_data_type) {
        KERNEL_LOG_ERROR("GatherElements op: Data type of input data should match the data type of output.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (indices_data_type == DT_INT32) {
        return DispatchByInputType<int32_t>(input_data_type, ctx, axis);
    }
    return DispatchByInputType<int64_t>(input_data_type, ctx, axis);
}

uint32_t GatherElementsCpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum), "[%s] check input and output number failed.",
                        kGatherElements);
    Tensor* input_tensor = ctx.Input(0);
    Tensor* indices_tensor = ctx.Input(kIndicesInputIndex);
    Tensor* output_tensor = ctx.Output(0);
    auto input_shape = input_tensor->GetTensorShape();
    auto indices_shape = indices_tensor->GetTensorShape();
    KERNEL_CHECK_NULLPTR(input_shape, KERNEL_STATUS_PARAM_INVALID, "Get input tensor shape failed.");
    KERNEL_CHECK_NULLPTR(indices_shape, KERNEL_STATUS_PARAM_INVALID, "Get indices tensor shape failed.");

    int64_t input_dims = input_shape->GetDims();
    const std::vector<int64_t> scalar_dims = {1};
    if (input_dims == 0) {
        input_shape->SetDimSizes(scalar_dims);
        input_tensor->SetTensorShape(input_shape.get());
        input_dims = 1;
    }
    if (indices_shape->GetDims() == 0) {
        indices_shape->SetDimSizes(scalar_dims);
        indices_tensor->SetTensorShape(indices_shape.get());
    }

    AttrValue* axis_attr = ctx.GetAttr("dim");
    const int64_t raw_axis = (axis_attr == nullptr) ? 0 : axis_attr->GetInt();
    if (raw_axis < -input_dims || raw_axis >= input_dims) {
        KERNEL_LOG_ERROR("axis %ld is not in valid range [-%ld, %ld].", raw_axis, input_dims, input_dims - 1);
        return KERNEL_STATUS_PARAM_INVALID;
    }
    const int64_t axis = (raw_axis < 0) ? (raw_axis + input_dims) : raw_axis;
    KERNEL_HANDLE_ERROR(ValidateInputShapes(ctx, axis), "GatherElements check params failed.");

    const auto input_data_type = static_cast<DataType>(input_tensor->GetDataType());
    const auto indices_data_type = static_cast<DataType>(indices_tensor->GetDataType());
    const auto output_data_type = static_cast<DataType>(output_tensor->GetDataType());
    return CoreProcess(indices_data_type, input_data_type, output_data_type, ctx, axis);
}

template <typename T, typename S>
uint32_t GatherElementsCpuKernel::CoreImpl(CpuKernelContext& ctx, int64_t axis) const
{
    Tensor* input_tensor = ctx.Input(0);
    Tensor* indices_tensor = ctx.Input(kIndicesInputIndex);
    Tensor* output_tensor = ctx.Output(0);
    auto input_shape = input_tensor->GetTensorShape();
    auto indices_shape = indices_tensor->GetTensorShape();
    const std::vector<int64_t> input_dims = input_shape->GetDimSizes();
    const std::vector<int64_t> indices_dims = indices_shape->GetDimSizes();
    const int64_t input_rank = static_cast<int64_t>(input_shape->GetDims());
    const int64_t num_elements = indices_shape->NumElements();
    if (num_elements == 0) {
        return KERNEL_STATUS_OK;
    }

    const int64_t inner_dim_size = indices_dims[input_rank - 1];
    if (inner_dim_size == 0) {
        KERNEL_LOG_ERROR("inner_dim_size could not be 0.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    const int64_t num_inner_dim = num_elements / inner_dim_size;

    const auto* input_data = reinterpret_cast<const T*>(input_tensor->GetData());
    const auto* indices_data = reinterpret_cast<const S*>(indices_tensor->GetData());
    auto* output_data = reinterpret_cast<T*>(output_tensor->GetData());
    KERNEL_CHECK_NULLPTR(input_data, KERNEL_STATUS_PARAM_INVALID, "Get input data failed.");
    KERNEL_CHECK_NULLPTR(indices_data, KERNEL_STATUS_PARAM_INVALID, "Get indices data failed.");
    KERNEL_CHECK_NULLPTR(output_data, KERNEL_STATUS_PARAM_INVALID, "Get output data failed.");

    const uint32_t check_ret = ValidateIndices(indices_data, num_elements, input_dims[axis]);
    if (check_ret != KERNEL_STATUS_OK) {
        return check_ret;
    }

    const std::vector<int64_t> pitches = CalculateTensorPitches(input_dims);
    if (axis == input_rank - 1) {
        GatherAlongInnerAxis(input_data, indices_data, output_data, input_dims, indices_dims, pitches, axis,
                             num_inner_dim);
    } else {
        GatherAlongNonInnerAxis(input_data, indices_data, output_data, input_dims, indices_dims, pitches, axis,
                                num_inner_dim);
    }
    return KERNEL_STATUS_OK;
}

uint32_t GatherElementsCpuKernel::ValidateInputShapes(const CpuKernelContext& ctx, int64_t axis) const
{
    Tensor* input_tensor = ctx.Input(0);
    Tensor* indices_tensor = ctx.Input(kIndicesInputIndex);
    auto input_shape = input_tensor->GetTensorShape();
    auto indices_shape = indices_tensor->GetTensorShape();
    const std::vector<int64_t> input_dims = input_shape->GetDimSizes();
    const std::vector<int64_t> indices_dims = indices_shape->GetDimSizes();
    const int64_t input_rank = static_cast<int64_t>(input_shape->GetDims());
    const int64_t indices_rank = static_cast<int64_t>(indices_shape->GetDims());

    if (input_rank < 1) {
        KERNEL_LOG_ERROR("GatherElements op: Cannot operate on scalar input.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (input_rank != indices_rank) {
        KERNEL_LOG_ERROR("GatherElements op: Rank of input data needs to be equal to rank of input indices.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    for (int64_t i = 0; i < indices_rank; ++i) {
        if (i != axis && (indices_dims[i] < 0 || indices_dims[i] > input_dims[i])) {
            KERNEL_LOG_ERROR("GatherElements op: indices shape should be within bounds of data shape. "
                             "Invalid value in indices shape is: %ld",
                             indices_dims[i]);
            return KERNEL_STATUS_PARAM_INVALID;
        }
    }
    return KERNEL_STATUS_OK;
}

OPS_NN_REGISTER_CPU_KERNELV2(kGatherElements, GatherElementsCpuKernel);
} // namespace aicpu
