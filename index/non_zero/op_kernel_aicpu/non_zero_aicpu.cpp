/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file non_zero_aicpu.cpp
 * \brief
 */
#include "non_zero_aicpu.h"

#include <algorithm>
#include <numeric>
#include <vector>

#include "cpu_kernel_utils.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace {
const char* kNonZero = "NonZero";
constexpr int kInitStep = 2;
constexpr int kRankNum = 2;
const bool ATTRRDEFAULT = false;

#define NONZERO_COMPUTE_CASE(DTYPE, TYPE, YTYPE)                                            \
    case (DTYPE): {                                                                         \
        uint32_t result = KERNEL_STATUS_OK;                                                 \
        if ((YTYPE) == DT_INT32) {                                                          \
            result = NonZeroCompute<TYPE, int32_t>((ctx));                                  \
        } else if ((YTYPE) == DT_INT64) {                                                   \
            result = NonZeroCompute<TYPE, int64_t>((ctx));                                  \
        } else {                                                                            \
            KERNEL_LOG_WARN("Nonzero kernel indices data type [%u] not support.", (YTYPE)); \
            return KERNEL_STATUS_PARAM_INVALID;                                             \
        }                                                                                   \
        if (result != KERNEL_STATUS_OK) {                                                   \
            KERNEL_LOG_ERROR("Nonzero kernel compute failed.");                             \
            return result;                                                                  \
        }                                                                                   \
        break;                                                                              \
    }

#define NONZERO_CALCULATE_CASE(RANK)                                                                               \
    case (RANK): {                                                                                                 \
        auto cal_status = NonZero<T, RANK, YTYPE>::DoCompute(flat_input, eigen_output, input_dims, ctx, num_true); \
        if (cal_status != KERNEL_STATUS_OK) {                                                                      \
            return KERNEL_STATUS_INNER_ERROR;                                                                      \
        }                                                                                                          \
        break;                                                                                                     \
    }
} // namespace

namespace aicpu {
template <typename T, int DIMS, typename TIndex>
class NonZero {
public:
    static void CalIndexRowMajor(typename TTypes<TIndex>::Matrix output,
                                 const typename Eigen::DSizes<int64_t, DIMS>& dim_strides, int64_t true_n,
                                 int64_t index)
    {
        for (int i = 0; i < DIMS; ++i) {
            auto tmp = static_cast<TIndex>(index / dim_strides[i]);
            output(true_n, i) = tmp;
            index %= dim_strides[i];
        }
    }

    static void CalIndexRowMajorTranspose(typename TTypes<TIndex>::Matrix output,
                                          const typename Eigen::DSizes<int64_t, DIMS>& dim_strides, int64_t true_n,
                                          int64_t index)
    {
        for (int i = 0; i < DIMS; ++i) {
            auto tmp = static_cast<TIndex>(index / dim_strides[i]);
            output(i, true_n) = tmp;
            index %= dim_strides[i];
        }
    }

    static uint32_t DoCompute(typename TTypes<T>::ConstTensor flat_input, typename TTypes<TIndex>::Matrix output,
                              std::vector<int64_t> input_dims, CpuKernelContext& ctx, int64_t true_nums)
    {
        // every dim's stride in memory
        KERNEL_LOG_DEBUG("NonZeroe kernel DoCompute start.");
        Eigen::DSizes<Eigen::DenseIndex, DIMS> dim_strides;
        std::vector<int64_t> nonzero_ele;
        try {
            nonzero_ele.resize(true_nums, 0);
        } catch (std::bad_alloc& e) {
            KERNEL_LOG_ERROR("NonZero DoCompute construct nonzero_ele fail with true_nums: %ld.", true_nums);
            return KERNEL_STATUS_INNER_ERROR;
        }
        static_assert((static_cast<int>(decltype(flat_input)::Layout) == static_cast<int>(Eigen::RowMajor)),
                      "NonZero kernel input should be RowMajor");
        if (input_dims.size() != DIMS) {
            KERNEL_LOG_ERROR("Input dims error");
            return KERNEL_STATUS_INNER_ERROR;
        }
        // count error dim's number
        int error_dim_count = std::count_if(input_dims.begin(), input_dims.end(), [](int i) { return i <= 0; });
        if (error_dim_count > 0) {
            KERNEL_LOG_ERROR("Input dim can not less than or equal to 0");
            return KERNEL_STATUS_INNER_ERROR;
        }

        // strides only for row major order
        dim_strides[DIMS - 1] = 1;
        for (int i = DIMS - kInitStep; i >= 0; --i) {
            dim_strides[i] = dim_strides[i + 1] * input_dims[i + 1];
        }

        int64_t data_size = flat_input.size();
        auto input_data = flat_input.data();
        int64_t nonzero_ele_index = 0;
        for (int64_t i = 0; i < data_size; ++i) {
            if (input_data[i] != T(0)) {
                nonzero_ele.at(nonzero_ele_index) = i;
                nonzero_ele_index++;
            }
        }
        int64_t max_core_num = std::max(1, static_cast<int>(aicpu::CpuKernelUtils::GetCPUNum(ctx) - 2));
        if (max_core_num > true_nums) {
            max_core_num = true_nums;
        }
        if (max_core_num == 0) {
            KERNEL_LOG_ERROR("max_core_num could not be 0.");
            return KERNEL_STATUS_INNER_ERROR;
        }
        std::function<void(typename TTypes<TIndex>::Matrix, const typename Eigen::DSizes<int64_t, DIMS>&, int64_t,
                           int64_t)>
            parallelKernel;
        AttrValue* ptranspose = ctx.GetAttr("transpose");
        bool is_transpose = ptranspose != nullptr ? ptranspose->GetBool() : false;
        if (is_transpose) {
            parallelKernel = CalIndexRowMajorTranspose;
        } else {
            parallelKernel = CalIndexRowMajor;
        }
        auto index_compute = [&](int64_t start, int64_t end) {
            for (int64_t n = start; n < end; ++n) {
                parallelKernel(output, dim_strides, n, nonzero_ele[n]);
            }
        };
        const auto ParallelFor = aicpu::CpuKernelUtils::ParallelFor;
        int64_t num = 1024;
        uint32_t cores = aicpu::CpuKernelUtils::GetCPUNum(ctx);
        KERNEL_LOG_DEBUG("NonZeroe kernel before ParallelFor with true_nums: %ld, "
                         "max_core_num: %ld, transpose: %d.",
                         true_nums, max_core_num, is_transpose);
        if (true_nums > num) {
            return ParallelFor(ctx, true_nums, true_nums / max_core_num, index_compute);
        } else if (cores != 0) {
            for (int64_t n = 0; n < true_nums; ++n) {
                parallelKernel(output, dim_strides, n, nonzero_ele[n]);
            }
        } else {
            return KERNEL_STATUS_INNER_ERROR;
        }
        KERNEL_LOG_DEBUG("NonZero kernel DoCompute end.");
        return KERNEL_STATUS_OK;
    }
};

template <typename T, typename YTYPE>
uint32_t NonZeroCpuKernel::NonZeroCompute(CpuKernelContext& ctx)
{
    KERNEL_LOG_DEBUG("NonZero kernel NonZeroCompute start.");
    Tensor* input = ctx.Input(0);
    Tensor* output = ctx.Output(0);
    typename TTypes<T>::ConstFlat flat_input(reinterpret_cast<const T*>(input->GetData()), input->NumElements());
    int64_t num_true = std::accumulate(
        flat_input.data(), flat_input.data() + flat_input.size(), 0UL,
        [](int64_t accum, const T& val) { return accum + static_cast<int64_t>(val != T(0)); });
    auto input_shape = input->GetTensorShape();
    int64_t rank = input_shape->GetDims();
    auto input_dims = input_shape->GetDimSizes();
    std::shared_ptr<TensorShape> output_shape = output->GetTensorShape();

    Eigen::DSizes<Eigen::DenseIndex, kRankNum> output_size{rank, num_true};
    AttrValue* ptranspose = ctx.GetAttr("transpose");
    m_transpose = ptranspose != nullptr ? ptranspose->GetBool() : false;
    if (m_transpose) {
        output_shape->SetDimSizes({rank, num_true});
        output_size[0] = rank;
        output_size[1] = num_true;
        KERNEL_LOG_DEBUG("NonZero kernel Set OutputTensor Shape: {%ld, %ld}.", rank, num_true);
    } else {
        output_shape->SetDimSizes({num_true, rank});
        output_size[0] = num_true;
        output_size[1] = rank;
        KERNEL_LOG_DEBUG("NonZero kernel Set OutputTensor Shape: {%ld, %ld}.", num_true, rank);
    }

    if (!output->SetTensorShape(output_shape.get())) {
        KERNEL_LOG_ERROR("Set output shape failed");
        return KERNEL_STATUS_INNER_ERROR;
    }
    if (num_true == 0) {
        return KERNEL_STATUS_OK;
    }
    typename TTypes<YTYPE>::Matrix eigen_output(reinterpret_cast<YTYPE*>(output->GetData()), output_size);
    // only 8 dimensions are supported
    switch (rank) {
        NONZERO_CALCULATE_CASE(1)
        NONZERO_CALCULATE_CASE(2)
        NONZERO_CALCULATE_CASE(3)
        NONZERO_CALCULATE_CASE(4)
        NONZERO_CALCULATE_CASE(5)
        NONZERO_CALCULATE_CASE(6)
        NONZERO_CALCULATE_CASE(7)
        NONZERO_CALCULATE_CASE(8)
        default:
            KERNEL_LOG_ERROR("Unsupport input dimensions: [%ld]-dim.", rank);
            return KERNEL_STATUS_INNER_ERROR;
    }
    KERNEL_LOG_DEBUG("NonZero kernel NonZeroCompute end.");
    return KERNEL_STATUS_OK;
}

uint32_t NonZeroCpuKernel::Compute(CpuKernelContext& ctx)
{
    // check input and output number
    KERNEL_LOG_DEBUG("NonZero kernel Compute start.");
    if (NormalCheck(ctx, 1, 1) != KERNEL_STATUS_OK) {
        return KERNEL_STATUS_PARAM_INVALID;
    }
    // if input empty tensor, return a empty output
    if (IsEmptyTensor(ctx.Input(0))) {
        KERNEL_LOG_WARN("NonZeroe kernel input tensor is empty.");
        return KERNEL_STATUS_OK;
    }
    auto data_type = static_cast<DataType>(ctx.Input(0)->GetDataType());
    KERNEL_LOG_DEBUG("NonZero kernel Input[0] with data_type: %d.", data_type);
    AttrValue* dtype_ = ctx.GetAttr("dtype");
    auto dtype = (dtype_ == nullptr) ? DT_INT64 : (dtype_->GetDataType());
    KERNEL_LOG_DEBUG("%s Attr[dtype] value[%d]", "nonzero", dtype);
    switch (data_type) {
        NONZERO_COMPUTE_CASE(DT_BOOL, bool, dtype)
        NONZERO_COMPUTE_CASE(DT_INT8, int8_t, dtype)
        NONZERO_COMPUTE_CASE(DT_INT16, int16_t, dtype)
        NONZERO_COMPUTE_CASE(DT_INT32, int32_t, dtype)
        NONZERO_COMPUTE_CASE(DT_INT64, int64_t, dtype)
        NONZERO_COMPUTE_CASE(DT_UINT8, uint8_t, dtype)
        NONZERO_COMPUTE_CASE(DT_UINT16, uint16_t, dtype)
        NONZERO_COMPUTE_CASE(DT_UINT32, uint32_t, dtype)
        NONZERO_COMPUTE_CASE(DT_UINT64, uint64_t, dtype)
        NONZERO_COMPUTE_CASE(DT_FLOAT16, Eigen::half, dtype)
        NONZERO_COMPUTE_CASE(DT_FLOAT, float, dtype)
        NONZERO_COMPUTE_CASE(DT_DOUBLE, double, dtype)
        default:
            KERNEL_LOG_ERROR("NonZero kernel data type [%ld] not support.", static_cast<int64_t>(data_type));
            return KERNEL_STATUS_INNER_ERROR;
    }
    KERNEL_LOG_DEBUG("NonZero kernel Compute end.");
    return KERNEL_STATUS_OK;
}

REGISTER_CPU_KERNEL(kNonZero, NonZeroCpuKernel);
} // namespace aicpu
