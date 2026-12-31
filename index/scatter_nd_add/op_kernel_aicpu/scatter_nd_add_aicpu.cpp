/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "scatter_nd_add_aicpu.h"

#include <complex>
#include <new>
#include <string>
#include <type_traits>
#include <vector>

#include "Eigen/Dense"
#include "cpu_kernel_utils.h"
#include "utils/kernel_util.h"

namespace {
const char* const kScatterNdAdd = "ScatterNdAdd";
const uint32_t kInputNum = 3;
const uint32_t kOutputNum = 1;
const int32_t kIndicesInputIndex = 1;
const int32_t kUpdatesInputIndex = 2;
const int32_t kVarMinRank = 1;
const int32_t kIndicesMinRank = 1;
// A 1D indices tensor with K equal to var rank has a 0D (scalar) updates tensor.
const int32_t kUpdatesMinRank = 0;
const int64_t kIndicesLastDimMin = 1;

#define DO_SCATTER_ND_ADD_COMPUTE_CASE(DTYPE, TYPE, ITYPE, CTX) \
    case (DTYPE):                                               \
        do {                                                    \
            if ((ITYPE) == DT_INT32) {                          \
                return DoCompute<TYPE, int32_t>(CTX);           \
            } else {                                            \
                return DoCompute<TYPE, int64_t>(CTX);           \
            }                                                   \
        } while (0)

std::string ShapeToString(const std::vector<int64_t>& shape)
{
    std::string result = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) {
            result += ", ";
        }
        result += std::to_string(shape[i]);
    }
    result += "]";
    return result;
}

bool HasNegativeDim(const aicpu::TensorShape& shape)
{
    for (int32_t i = 0; i < shape.GetDims(); ++i) {
        if (shape.GetDimSize(i) < 0) {
            return true;
        }
    }
    return false;
}
} // namespace

namespace aicpu {
uint32_t ScatterNdAddCpuKernel::ParamsCheck(const CpuKernelContext& ctx, const TensorShape& shape_var,
                                            const TensorShape& shape_indices, const TensorShape& shape_updates)
{
    if (shape_var.GetDims() < kVarMinRank) {
        KERNEL_LOG_ERROR("[%s] Tensor input_var's rank %d less than %d.", ctx.GetOpType().c_str(), shape_var.GetDims(),
                         kVarMinRank);
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (shape_indices.GetDims() < kIndicesMinRank) {
        KERNEL_LOG_ERROR("[%s] Tensor input_indices's rank %d less than %d.", ctx.GetOpType().c_str(),
                         shape_indices.GetDims(), kIndicesMinRank);
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (shape_updates.GetDims() < kUpdatesMinRank) {
        KERNEL_LOG_ERROR("[%s] Tensor input_updates's rank %d less than %d.", ctx.GetOpType().c_str(),
                         shape_updates.GetDims(), kUpdatesMinRank);
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (HasNegativeDim(shape_var) || HasNegativeDim(shape_indices) || HasNegativeDim(shape_updates)) {
        KERNEL_LOG_ERROR("[%s] input tensor has negative dimension.", ctx.GetOpType().c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    Tensor* output = ctx.Output(0);
    if (output == nullptr) {
        KERNEL_LOG_ERROR("[%s] output tensor is null.", ctx.GetOpType().c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    auto output_shape = output->GetTensorShape();
    if (output_shape == nullptr || HasNegativeDim(*output_shape) ||
        output_shape->GetDimSizes() != shape_var.GetDimSizes()) {
        KERNEL_LOG_ERROR("[%s] output shape must match var shape %s.", ctx.GetOpType().c_str(),
                         ShapeToString(shape_var.GetDimSizes()).c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }

    const int64_t index_size = shape_indices.GetDims() - 1;
    // Last dim of indices: number of coordinate components carried by each index.
    const int64_t indicesNd = shape_indices.GetDimSize(index_size);
    if (indicesNd < kIndicesLastDimMin) {
        KERNEL_LOG_ERROR("[%s] indices' last dim %ld less than %ld.", ctx.GetOpType().c_str(), indicesNd,
                         kIndicesLastDimMin);
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (indicesNd > shape_var.GetDims()) {
        KERNEL_LOG_ERROR("[%s] indices' last dim %ld exceeds var rank %d.", ctx.GetOpType().c_str(), indicesNd,
                         shape_var.GetDims());
        return KERNEL_STATUS_PARAM_INVALID;
    }

    std::vector<int64_t> batch_shape;
    for (int64_t i = 0; i < index_size; ++i) {
        batch_shape.push_back(shape_indices.GetDimSize(i));
    }
    for (int64_t i = indicesNd; i <= shape_var.GetDims() - 1; ++i) {
        batch_shape.push_back(shape_var.GetDimSize(i));
    }
    if (batch_shape != shape_updates.GetDimSizes()) {
        KERNEL_LOG_ERROR("[%s] updates shape %s mismatches expected %s.", ctx.GetOpType().c_str(),
                         ShapeToString(shape_updates.GetDimSizes()).c_str(), ShapeToString(batch_shape).c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    return KERNEL_STATUS_OK;
}

uint32_t ScatterNdAddCpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum), "Check %s Input and Output failed.",
                        ctx.GetOpType().c_str());

    Tensor* input_var = ctx.Input(0);
    Tensor* input_indices = ctx.Input(kIndicesInputIndex);
    Tensor* input_updates = ctx.Input(kUpdatesInputIndex);
    auto shape_var = input_var->GetTensorShape();
    auto shape_indices = input_indices->GetTensorShape();
    auto shape_updates = input_updates->GetTensorShape();
    KERNEL_HANDLE_ERROR(ParamsCheck(ctx, *shape_var, *shape_indices, *shape_updates), "%s Params shape check failed.",
                        ctx.GetOpType().c_str());

    auto data_type_var = input_var->GetDataType();
    auto data_type_indices = input_indices->GetDataType();
    if (data_type_indices != DT_INT32 && data_type_indices != DT_INT64) {
        KERNEL_LOG_ERROR("[%s] input 'indices' data type [%s] not supported, should be int32|int64.",
                         ctx.GetOpType().c_str(), DTypeStr(data_type_indices).c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }
    const auto data_type_updates = input_updates->GetDataType();
    const auto data_type_output = ctx.Output(0)->GetDataType();
    if (data_type_updates != data_type_var || data_type_output != data_type_var) {
        KERNEL_LOG_ERROR("[%s] dtype mismatch: var[%s], updates[%s], output[%s].", ctx.GetOpType().c_str(),
                         DTypeStr(data_type_var).c_str(), DTypeStr(data_type_updates).c_str(),
                         DTypeStr(data_type_output).c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }

    switch (data_type_var) {
        DO_SCATTER_ND_ADD_COMPUTE_CASE(DT_INT8, int8_t, data_type_indices, ctx);
        DO_SCATTER_ND_ADD_COMPUTE_CASE(DT_INT16, int16_t, data_type_indices, ctx);
        DO_SCATTER_ND_ADD_COMPUTE_CASE(DT_INT32, int32_t, data_type_indices, ctx);
        DO_SCATTER_ND_ADD_COMPUTE_CASE(DT_INT64, int64_t, data_type_indices, ctx);
        DO_SCATTER_ND_ADD_COMPUTE_CASE(DT_UINT8, uint8_t, data_type_indices, ctx);
        DO_SCATTER_ND_ADD_COMPUTE_CASE(DT_UINT16, uint16_t, data_type_indices, ctx);
        DO_SCATTER_ND_ADD_COMPUTE_CASE(DT_UINT32, uint32_t, data_type_indices, ctx);
        DO_SCATTER_ND_ADD_COMPUTE_CASE(DT_UINT64, uint64_t, data_type_indices, ctx);
        DO_SCATTER_ND_ADD_COMPUTE_CASE(DT_FLOAT16, Eigen::half, data_type_indices, ctx);
        DO_SCATTER_ND_ADD_COMPUTE_CASE(DT_FLOAT, float, data_type_indices, ctx);
        DO_SCATTER_ND_ADD_COMPUTE_CASE(DT_DOUBLE, double, data_type_indices, ctx);
        DO_SCATTER_ND_ADD_COMPUTE_CASE(DT_COMPLEX64, std::complex<float>, data_type_indices, ctx);
        DO_SCATTER_ND_ADD_COMPUTE_CASE(DT_COMPLEX128, std::complex<double>, data_type_indices, ctx);
        DO_SCATTER_ND_ADD_COMPUTE_CASE(DT_BOOL, bool, data_type_indices, ctx);
        default: {
            std::string err_msg = ConcatString(
                "[", ctx.GetOpType(), "] kernel data type [", DTypeStr(data_type_var), "] is unsupported.",
                "It should be "
                "bool|complex128|complex64|double|float|float16|int8|uint8|int16|uint16|int32|uint32|int64|uint64");
            KERNEL_LOG_ERROR("%s", err_msg.c_str());
            return KERNEL_STATUS_PARAM_INVALID;
        }
    }
}

template <typename T, typename TI>
uint32_t ScatterNdAddCpuKernel::DoCompute(const CpuKernelContext& ctx)
{
    Tensor* input_var = ctx.Input(0);
    Tensor* input_indices = ctx.Input(kIndicesInputIndex);
    Tensor* input_updates = ctx.Input(kUpdatesInputIndex);

    auto var_shape = input_var->GetTensorShape();
    auto indices_shape = input_indices->GetTensorShape();
    auto updates_shape = input_updates->GetTensorShape();

    const int64_t indices_dims = indices_shape->GetDims() - 1;
    const int64_t indicesNd = indices_shape->GetDimSize(indices_dims);
    const int64_t updates_dims = updates_shape->GetDims();

    int64_t n_slices = 1;
    for (int64_t i = 0; i < indices_dims; ++i) {
        n_slices *= indices_shape->GetDimSize(i);
    }
    int64_t slice_size = 1;
    for (int64_t i = indices_dims; i < updates_dims; ++i) {
        slice_size *= updates_shape->GetDimSize(i);
    }

    const int64_t var_flat_size = var_shape->NumElements();
    const std::vector<int64_t> output_shape = var_shape->GetDimSizes();
    if (var_flat_size < 0) {
        KERNEL_LOG_ERROR("[%s] var element count is negative: %ld.", ctx.GetOpType().c_str(), var_flat_size);
        return KERNEL_STATUS_PARAM_INVALID;
    }

    auto indices_data = PtrToPtr<void, TI>(input_indices->GetData());
    auto updates_data = PtrToPtr<void, T>(input_updates->GetData());
    auto input_data = PtrToPtr<void, T>(input_var->GetData());
    auto output_data = PtrToPtr<void, T>(ctx.Output(0)->GetData());

    const uint64_t var_elements = static_cast<uint64_t>(var_flat_size);
    if (var_elements > ctx.Input(0)->GetDataSize() / sizeof(T) ||
        var_elements > ctx.Output(0)->GetDataSize() / sizeof(T)) {
        KERNEL_LOG_ERROR("[%s] var/output buffer is too small for %ld elements.", ctx.GetOpType().c_str(),
                         var_flat_size);
        return KERNEL_STATUS_PARAM_INVALID;
    }
    const int64_t indices_num = input_indices->NumElements();
    const int64_t updates_num = input_updates->NumElements();
    if (indices_num < 0 || updates_num < 0 ||
        static_cast<uint64_t>(indices_num) > input_indices->GetDataSize() / sizeof(TI) ||
        static_cast<uint64_t>(updates_num) > input_updates->GetDataSize() / sizeof(T)) {
        KERNEL_LOG_ERROR("[%s] indices/updates buffer is too small.", ctx.GetOpType().c_str());
        return KERNEL_STATUS_PARAM_INVALID;
    }

    constexpr bool kIsFloat16 = std::is_same_v<T, Eigen::half>;
    if (n_slices == 0) {
        if (var_flat_size > 0 && input_data != output_data) {
            for (int64_t i = 0; i < var_flat_size; ++i) {
                output_data[i] = input_data[i];
            }
        }
        return KERNEL_STATUS_OK;
    }

    for (int64_t i = 0; i < indicesNd; ++i) {
        if (output_shape[i] == 0) {
            KERNEL_LOG_ERROR("[%s] Expected 0 index tuples for zero-sized indexed dim %ld, got %ld.",
                             ctx.GetOpType().c_str(), i, n_slices);
            return KERNEL_STATUS_PARAM_INVALID;
        }
    }

    int64_t remain_flat_size = var_flat_size;
    // Per-dimension stride used to fold a multi-dim index into a flat offset.
    std::vector<int64_t> dims_to_count(indicesNd, 0);
    for (int64_t i = 0; i < indicesNd; ++i) {
        dims_to_count[i] = remain_flat_size / output_shape[i];
        remain_flat_size = dims_to_count[i];
    }

    // Validate all indices before writing output so that a bad index cannot leave partial updates.
    for (int64_t i = 0; i < n_slices; ++i) {
        int64_t to_pos = 0;
        const int64_t new_indicesNd = i * indicesNd;
        for (int64_t j = 0; j < indicesNd; ++j) {
            const int64_t idx = static_cast<int64_t>(indices_data[new_indicesNd + j]);
            if (idx < 0 || idx >= output_shape[j]) {
                KERNEL_LOG_ERROR("[%s] indices[%ld] = %ld out of range for var dim %ld (size %ld).",
                                 ctx.GetOpType().c_str(), new_indicesNd + j, idx, j, output_shape[j]);
                return KERNEL_STATUS_PARAM_INVALID;
            }
            to_pos += idx * dims_to_count[j];
        }
        if (to_pos < 0 || to_pos + slice_size > var_flat_size) {
            KERNEL_LOG_ERROR("[%s] index slice %ld maps outside var.", ctx.GetOpType().c_str(), i);
            return KERNEL_STATUS_PARAM_INVALID;
        }
    }

    std::vector<float> float16_accum;
    if constexpr (kIsFloat16) {
        // Accumulate float16 in float32 to match the golden and AI Core kernels' precision.
        try {
            float16_accum.resize(static_cast<size_t>(var_flat_size));
        } catch (const std::bad_alloc&) {
            KERNEL_LOG_ERROR("[%s] failed to allocate float16 accumulation buffer for %ld elements.",
                             ctx.GetOpType().c_str(), var_flat_size);
            return KERNEL_STATUS_INNER_ERROR;
        }
        for (int64_t i = 0; i < var_flat_size; ++i) {
            float16_accum[i] = static_cast<float>(input_data[i]);
        }
    } else if (var_flat_size > 0 && input_data != output_data) {
        for (int64_t i = 0; i < var_flat_size; ++i) {
            output_data[i] = input_data[i];
        }
    }

    for (int64_t i = 0; i < n_slices; ++i) {
        int64_t to_pos = 0;
        const int64_t new_indicesNd = i * indicesNd;
        for (int64_t j = 0; j < indicesNd; ++j) {
            const int64_t idx = static_cast<int64_t>(indices_data[new_indicesNd + j]);
            to_pos += idx * dims_to_count[j];
        }
        for (int64_t j = 0; j < slice_size; j++) {
            const int64_t dst = to_pos + j;
            if constexpr (kIsFloat16) {
                float16_accum[dst] += static_cast<float>(updates_data[i * slice_size + j]);
            } else if constexpr (std::is_same_v<T, bool>) {
                output_data[dst] = output_data[dst] || updates_data[i * slice_size + j];
            } else if constexpr (std::is_integral_v<T> && std::is_signed_v<T>) {
                // Match golden's wrap-around semantics instead of relying on signed integer overflow UB.
                using UnsignedT = std::make_unsigned_t<T>;
                output_data[dst] = static_cast<T>(static_cast<UnsignedT>(output_data[dst]) +
                                                  static_cast<UnsignedT>(updates_data[i * slice_size + j]));
            } else {
                output_data[dst] += updates_data[i * slice_size + j];
            }
        }
    }

    if constexpr (kIsFloat16) {
        // Round back to float16 once after all updates have been accumulated.
        for (int64_t i = 0; i < var_flat_size; ++i) {
            output_data[i] = Eigen::half(float16_accum[i]);
        }
    }
    return KERNEL_STATUS_OK;
}

REGISTER_CPU_KERNEL(kScatterNdAdd, ScatterNdAddCpuKernel);
} // namespace aicpu
