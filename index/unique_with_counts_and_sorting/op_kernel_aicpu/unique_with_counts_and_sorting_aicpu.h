/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_NN_UNIQUE_WITH_COUNTS_AND_SORTING_AICPU_H_
#define OPS_NN_UNIQUE_WITH_COUNTS_AND_SORTING_AICPU_H_

#include <cstdint>
#include <memory>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cpu_kernel.h"

namespace aicpu {
class UniqueWithCountsAndSortingCpuKernel : public CpuKernel {
public:
    UniqueWithCountsAndSortingCpuKernel() = default;
    ~UniqueWithCountsAndSortingCpuKernel() override = default;

protected:
    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    template <typename T>
    uint32_t DoComputeParallel(const CpuKernelContext& ctx);

    template <typename T>
    uint32_t ComputeSortedValues(const CpuKernelContext& ctx, int64_t inputDataNum, const T* inputDataPtr,
                                 T* outputDataPtr, int64_t& totalSize);

    template <typename T>
    uint32_t RemoveDupElemsParallel(const CpuKernelContext& ctx, const int64_t inputDataNum, const uint32_t bucketNums,
                                    T const* inputDataPtr, std::vector<std::unordered_set<T>>& ctable);

    template <typename T>
    void ComputeInverseAndCounts(const CpuKernelContext& ctx, std::pair<const int64_t, const int64_t> sizePair,
                                 const std::shared_ptr<TensorShape>& inputShape, T const* inputDataPtr,
                                 T const* outputDataPtr);

    uint32_t ExtraParamCheck(const CpuKernelContext& ctx);

    DataType input_type_ = DT_INT32;
    bool return_inverse_ = false;
    bool return_counts_ = false;
    bool sorted_ = true;

    static constexpr uint32_t MAX_BUCKET_NUM = 8;
};
} // namespace aicpu
#endif
