/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_ACTIVE_ROTATED_FILTER_COMMON_H
#define OPS_ACTIVE_ROTATED_FILTER_COMMON_H

#include <algorithm>
#include <atomic>
#include <limits>
#include <type_traits>
#include <vector>
#include "cpu_kernel_utils.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace aicpu {
namespace rotated_filter {
constexpr uint32_t INPUT_COUNT = 2;
constexpr uint32_t OUTPUT_COUNT = 1;
constexpr uint32_t INDICES_INPUT = 1;
constexpr size_t FILTER_RANK = 5;
constexpr size_t ROTATED_RANK = 4;
constexpr size_t INDICES_RANK = 4;
constexpr size_t FILTER_ORIENTATION_DIM = 2;
constexpr size_t FILTER_HEIGHT_DIM = 3;
constexpr size_t FILTER_WIDTH_DIM = 4;
constexpr size_t ROTATED_HEIGHT_DIM = 2;
constexpr size_t ROTATED_WIDTH_DIM = 3;
constexpr size_t INDICES_ORIENTATION_DIM = 0;
constexpr size_t INDICES_HEIGHT_DIM = 1;
constexpr size_t INDICES_WIDTH_DIM = 2;
constexpr size_t INDICES_ROTATION_DIM = 3;
constexpr int64_t PARALLEL_THRESHOLD = 36864;

// Each column of the index table is a one-based permutation of [orientation, height, width].
template <typename Index>
bool CheckIndices(const Index* indices, int64_t entries, int64_t rotations)
{
    std::vector<int64_t> lastRotation(entries, -1);
    for (int64_t k = 0; k < rotations; ++k) {
        for (int64_t i = 0; i < entries; ++i) {
            const int64_t pos = indices[i * rotations + k];
            if (pos < 1 || pos > entries || lastRotation[pos - 1] == k) {
                return false;
            }
            lastRotation[pos - 1] = k;
        }
    }
    return true;
}

inline bool Accumulate(float& sum, float value)
{
    sum += value;
    return true;
}

inline bool Accumulate(int64_t& sum, int64_t value) { return !__builtin_add_overflow(sum, value, &sum); }

template <bool Grad, typename T, typename Index>
uint32_t Rotate(CpuKernelContext& ctx, int64_t channels, int64_t entries, int64_t rotations)
{
    const auto* indices = static_cast<const Index*>(ctx.Input(INDICES_INPUT)->GetData());
    KERNEL_CHECK_FALSE(CheckIndices(indices, entries, rotations), KERNEL_STATUS_PARAM_INVALID,
                       "Each rotation must be a permutation of the filter entries.");
    const auto* input = static_cast<const T*>(ctx.Input(0)->GetData());
    auto* output = static_cast<T*>(ctx.Output(0)->GetData());
    const auto count = Grad ? ctx.Output(0)->NumElements() : ctx.Input(0)->NumElements();
    const int64_t planeSize = channels * entries;
    using Accumulator = std::conditional_t<std::is_same<T, int32_t>::value, int64_t, float>;
    std::atomic<bool> overflow{false};
    auto compute = [input, output, indices, planeSize, entries, rotations, &overflow](int64_t start, int64_t end) {
        for (int64_t i = start; i < end; ++i) {
            const int64_t plane = i / planeSize;
            const int64_t channel = (i % planeSize) / entries;
            const int64_t row = (i % entries) * rotations;
            Accumulator sum = 0;
            for (int64_t k = 0; k < rotations; ++k) {
                const int64_t offset = (plane * rotations + k) * planeSize + channel * entries + (indices[row + k] - 1);
                if (Grad) {
                    const auto value = static_cast<Accumulator>(input[offset]);
                    if (!Accumulate(sum, value)) {
                        overflow.store(true, std::memory_order_relaxed);
                        return;
                    }
                } else {
                    output[offset] = input[i];
                }
            }
            if (Grad) {
                if (std::is_same<T, int32_t>::value &&
                    (sum < std::numeric_limits<int32_t>::min() || sum > std::numeric_limits<int32_t>::max())) {
                    overflow.store(true, std::memory_order_relaxed);
                    return;
                }
                output[i] = static_cast<T>(sum);
            }
        }
    };
    if (count <= PARALLEL_THRESHOLD) {
        compute(0, count);
    } else {
        // Each validated rotation is a permutation, so distinct filter entries never share a destination.
        const int64_t cores = std::max<int64_t>(1, static_cast<int64_t>(CpuKernelUtils::GetCPUNum(ctx)) - kResvCpuNum);
        const auto status = CpuKernelUtils::ParallelFor(ctx, count, std::max<int64_t>(1, count / cores), compute);
        if (status != KERNEL_STATUS_OK) {
            return status;
        }
    }
    KERNEL_CHECK_FALSE(!overflow.load(std::memory_order_relaxed), KERNEL_STATUS_PARAM_INVALID,
                       "ActiveRotatedFilterGrad sum is outside the INT32 range.");
    return KERNEL_STATUS_OK;
}

template <bool Grad, typename Index>
uint32_t Dispatch(CpuKernelContext& ctx)
{
    const auto filter = (Grad ? ctx.Output(0) : ctx.Input(0))->GetTensorShape()->GetDimSizes();
    const auto rotated = (Grad ? ctx.Input(0) : ctx.Output(0))->GetTensorShape()->GetDimSizes();
    const auto table = ctx.Input(INDICES_INPUT)->GetTensorShape()->GetDimSizes();
    KERNEL_CHECK_FALSE(filter.size() == FILTER_RANK && rotated.size() == ROTATED_RANK && table.size() == INDICES_RANK,
                       KERNEL_STATUS_PARAM_INVALID,
                       "Expected ranks %zu, %zu and %zu for filter, rotated filter and indices, got %zu, %zu and %zu.",
                       FILTER_RANK, ROTATED_RANK, INDICES_RANK, filter.size(), rotated.size(), table.size());
    const int64_t orientations = table[INDICES_ORIENTATION_DIM];
    const int64_t height = table[INDICES_HEIGHT_DIM];
    const int64_t width = table[INDICES_WIDTH_DIM];
    const int64_t rotations = table[INDICES_ROTATION_DIM];
    KERNEL_CHECK_FALSE(rotations > 0 && orientations > 0 && filter[0] > 0 && filter[1] > 0 && height > 0 && width > 0 &&
                           filter[FILTER_ORIENTATION_DIM] == orientations && filter[FILTER_HEIGHT_DIM] == height &&
                           filter[FILTER_WIDTH_DIM] == width && rotated[ROTATED_HEIGHT_DIM] == height &&
                           rotated[ROTATED_WIDTH_DIM] == width && rotated[0] % rotations == 0 &&
                           rotated[0] / rotations == filter[0] && rotated[1] % orientations == 0 &&
                           rotated[1] / orientations == filter[1],
                       KERNEL_STATUS_PARAM_INVALID, "Incompatible filter and indices dimensions.");
    const int64_t entries = ctx.Input(INDICES_INPUT)->NumElements() / rotations;
    KERNEL_CHECK_FALSE(entries > 0 && ctx.Input(0)->NumElements() > 0 && ctx.Output(0)->NumElements() > 0 &&
                           ctx.Input(0)->GetDataType() == ctx.Output(0)->GetDataType(),
                       KERNEL_STATUS_PARAM_INVALID, "Invalid tensor size or output type.");
    switch (ctx.Input(0)->GetDataType()) {
        case DT_FLOAT16:
            return Rotate<Grad, Eigen::half, Index>(ctx, filter[1], entries, rotations);
        case DT_FLOAT:
            return Rotate<Grad, float, Index>(ctx, filter[1], entries, rotations);
        case DT_INT32:
            return Rotate<Grad, int32_t, Index>(ctx, filter[1], entries, rotations);
        default:
            KERNEL_LOG_ERROR("Unsupported rotated filter data type %d.", static_cast<int>(ctx.Input(0)->GetDataType()));
            return KERNEL_STATUS_PARAM_INVALID;
    }
}
} // namespace rotated_filter
} // namespace aicpu

#endif // OPS_ACTIVE_ROTATED_FILTER_COMMON_H
