/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "unique_with_counts_and_sorting_aicpu.h"

#include "aicpu/nn_aicpu_register.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <functional>
#include <type_traits>
#include <unordered_map>

#include "Eigen/Core"
#include "cpu_kernel_utils.h"
#include "log.h"
#include "utils/kernel_util.h"

namespace {
const char* const kUniqueWithCountsAndSorting = "UniqueWithCountsAndSorting";
constexpr uint32_t kInputNum = 1;
constexpr uint32_t kOutputNum = 3;
constexpr size_t kIndicesOutput = 1;
constexpr size_t kCountsOutput = 2;

template <typename T>
bool LessWithNaNsLast(T a, T b)
{
    if (std::isnan(a)) {
        return false;
    }
    if (std::isnan(b)) {
        return true;
    }
    return a < b;
}

template <typename T>
int64_t SortAndCompact(const T* input, int64_t size, T* output)
{
    std::copy_n(input, size, output);
    std::sort(output, output + size, LessWithNaNsLast<T>);
    // Numeric equality merges signed zeros, while every NaN stays distinct.
    return static_cast<int64_t>(std::unique(output, output + size) - output);
}

template <typename T>
int64_t RemoveDupElemsInOrder(const T* input, int64_t size, T* output)
{
    std::unordered_set<T> values;
    int64_t totalSize = 0;
    for (int64_t i = 0; i < size; i++) {
        if (std::isnan(input[i]) || values.insert(input[i]).second) {
            output[totalSize++] = input[i];
        }
    }
    return totalSize;
}

template <typename T, typename Index>
void ComputeInverse(const T* inputDataPtr, int64_t inputDataNum, const T* outputDataPtr, int64_t totalSize,
                    Index* outputDataPtr1)
{
    std::unordered_map<T, int64_t> inverseMap;
    inverseMap.reserve(totalSize);
    std::vector<int64_t> indexList;
    for (int64_t i = 0; i < totalSize; i++) {
        if (std::isnan(*(outputDataPtr + i))) {
            indexList.push_back(i);
        } else {
            inverseMap[*(outputDataPtr + i)] = i;
        }
    }
    int64_t num = 0;
    for (int64_t i = 0; i < inputDataNum; i++) {
        if (std::isnan(*(inputDataPtr + i)) && num < static_cast<int64_t>(indexList.size())) {
            outputDataPtr1[i] = static_cast<Index>(indexList[num++]);
        } else {
            outputDataPtr1[i] = static_cast<Index>(inverseMap[inputDataPtr[i]]);
        }
    }
}

template <typename T, typename Index>
void ComputeCounts(const T* inputDataPtr, int64_t inputDataNum, const T* outputDataPtr, int64_t totalSize,
                   Index* outputDataPtr2)
{
    std::unordered_map<T, int64_t> countsMap;
    countsMap.reserve(totalSize);
    for (int64_t i = 0; i < totalSize; i++) {
        if (!std::isnan(outputDataPtr[i])) {
            countsMap[outputDataPtr[i]] = 0;
        }
    }
    for (int64_t i = 0; i < inputDataNum; i++) {
        if (!std::isnan(inputDataPtr[i])) {
            countsMap[inputDataPtr[i]]++;
        }
    }

    for (int64_t i = 0; i < totalSize; ++i) {
        outputDataPtr2[i] = std::isnan(outputDataPtr[i]) ? 1 : static_cast<Index>(countsMap[outputDataPtr[i]]);
    }
}

} // namespace

namespace aicpu {
template <typename T>
uint32_t UniqueWithCountsAndSortingCpuKernel::DoComputeParallel(const CpuKernelContext& ctx)
{
    auto input = ctx.Input(0);
    auto output = ctx.Output(0);
    const T* inputDataPtr = reinterpret_cast<const T*>(input->GetData());
    T* outputDataPtr = reinterpret_cast<T*>(output->GetData());
    int64_t inputDataNum = input->NumElements();
    if (inputDataNum < 0 ||
        (ctx.Output(kIndicesOutput)->GetDataType() == DT_INT32 && inputDataNum > std::numeric_limits<int32_t>::max())) {
        return KERNEL_STATUS_PARAM_INVALID;
    }

    // Avoid a hash node per value for large-cardinality values-only doubles.
    if constexpr (std::is_same<T, double>::value) {
        if (sorted_ && !return_inverse_ && !return_counts_ && output->NumElements() >= inputDataNum) {
            output->GetTensorShape()->SetDimSizes({SortAndCompact(inputDataPtr, inputDataNum, outputDataPtr)});
            return KERNEL_STATUS_OK;
        }
    }

    int64_t totalSize = 0;
    if (sorted_) {
        uint32_t status = ComputeSortedValues(ctx, inputDataNum, inputDataPtr, outputDataPtr, totalSize);
        if (status != KERNEL_STATUS_OK) {
            return status;
        }
    } else {
        totalSize = RemoveDupElemsInOrder(inputDataPtr, inputDataNum, outputDataPtr);
    }
    output->GetTensorShape()->SetDimSizes({totalSize});
    std::pair<const int64_t, const int64_t> sizePair{inputDataNum, totalSize};
    ComputeInverseAndCounts(ctx, sizePair, input->GetTensorShape(), inputDataPtr, outputDataPtr);
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t UniqueWithCountsAndSortingCpuKernel::ComputeSortedValues(const CpuKernelContext& ctx, int64_t inputDataNum,
                                                                  const T* inputDataPtr, T* outputDataPtr,
                                                                  int64_t& totalSize)
{
    uint32_t bucketNums = std::min(CpuKernelUtils::GetCPUNum(ctx), MAX_BUCKET_NUM);
    if (bucketNums == 0) {
        return KERNEL_STATUS_PARAM_INVALID;
    }
    std::vector<std::unordered_set<T>> ctable(bucketNums);
    uint32_t status = RemoveDupElemsParallel(ctx, inputDataNum, bucketNums, inputDataPtr, ctable);
    if (status != KERNEL_STATUS_OK) {
        return status;
    }
    for (const auto& bucket : ctable) {
        if (!bucket.empty()) {
            std::copy(bucket.begin(), bucket.end(), outputDataPtr + totalSize);
            totalSize += static_cast<int64_t>(bucket.size());
        }
    }
    // Every NaN remains distinct. Hashing NaNs would make insertion quadratic.
    for (int64_t i = 0; i < inputDataNum; i++) {
        if (std::isnan(inputDataPtr[i])) {
            outputDataPtr[totalSize++] = inputDataPtr[i];
        }
    }
    if (std::is_same<T, Eigen::half>::value || std::is_same<T, Eigen::bfloat16>::value ||
        std::is_same<T, float>::value || std::is_same<T, double>::value) {
        std::sort(outputDataPtr, outputDataPtr + totalSize, LessWithNaNsLast<T>);
    } else {
        std::sort(outputDataPtr, outputDataPtr + totalSize);
    }
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t UniqueWithCountsAndSortingCpuKernel::RemoveDupElemsParallel(const CpuKernelContext& ctx,
                                                                     const int64_t inputDataNum,
                                                                     const uint32_t bucketNums, T const* inputDataPtr,
                                                                     std::vector<std::unordered_set<T>>& ctable)
{
    if (bucketNums == 0) {
        return KERNEL_STATUS_PARAM_INVALID;
    }
    auto shard = [&inputDataNum, &bucketNums, &inputDataPtr, &ctable](const int64_t begin, const int64_t end) {
        // parallel compute
        for (int64_t bucket = begin; bucket < end; bucket++) {
            for (int64_t i = 0; i < inputDataNum; i++) {
                T dataValue = inputDataPtr[i];
                if (std::isnan(dataValue)) {
                    continue;
                }
                // Equal values have equal hashes, including +/-0. Avoid converting
                // NaN, Inf or out-of-range floating values to an integer bucket.
                const size_t bucketNum = std::hash<T>{}(dataValue) % bucketNums;
                if (bucketNum == static_cast<size_t>(bucket)) {
                    (void)ctable[bucket].insert(dataValue);
                }
            }
        }
    };
    return CpuKernelUtils::ParallelFor(ctx, bucketNums, 1, shard);
}

template <typename T>
void UniqueWithCountsAndSortingCpuKernel::ComputeInverseAndCounts(const CpuKernelContext& ctx,
                                                                  std::pair<const int64_t, const int64_t> sizePair,
                                                                  const std::shared_ptr<TensorShape>& inputShape,
                                                                  T const* inputDataPtr, T const* outputDataPtr)
{
    auto inverse = ctx.Output(kIndicesOutput);
    if (!return_inverse_ && !return_counts_) {
        return;
    }
    inverse->GetTensorShape()->SetDimSizes(inputShape->GetDimSizes());
    auto writeOutputs = [&](auto index) {
        using Index = decltype(index);
        ComputeInverse(inputDataPtr, sizePair.first, outputDataPtr, sizePair.second,
                       static_cast<Index*>(inverse->GetData()));
        if (return_counts_) {
            auto counts = ctx.Output(kCountsOutput);
            counts->GetTensorShape()->SetDimSizes({sizePair.second});
            ComputeCounts(inputDataPtr, sizePair.first, outputDataPtr, sizePair.second,
                          static_cast<Index*>(counts->GetData()));
        }
    };
    if (inverse->GetDataType() == DT_INT32) {
        writeOutputs(int32_t{});
    } else {
        writeOutputs(int64_t{});
    }
}

uint32_t UniqueWithCountsAndSortingCpuKernel::ExtraParamCheck(const CpuKernelContext& ctx)
{
    // aclnnUnique supplies only y and indices. GE may also supply a disabled counts tensor.
    if (ctx.GetOutputsSize() != kIndicesOutput + 1 && ctx.GetOutputsSize() != kOutputNum) {
        return KERNEL_STATUS_PARAM_INVALID;
    }
    auto indices = ctx.Output(kIndicesOutput);
    if (indices == nullptr || indices->GetTensorShape() == nullptr ||
        (indices->GetDataType() != DT_INT32 && indices->GetDataType() != DT_INT64)) {
        KERNEL_LOG_ERROR("Expected INT32 or INT64 indices.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    const auto values = ctx.Output(0);
    input_type_ = ctx.Input(0)->GetDataType();
    if (values == nullptr || values->GetData() == nullptr || values->GetTensorShape() == nullptr ||
        values->GetDataType() != input_type_) {
        KERNEL_LOG_ERROR("Missing y buffer or mismatched input and output types.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    const auto inverseAttr = ctx.GetAttr("return_inverse");
    const auto countsAttr = ctx.GetAttr("return_counts");
    const auto sortedAttr = ctx.GetAttr("sorted");
    return_inverse_ = inverseAttr != nullptr && inverseAttr->GetBool();
    return_counts_ = countsAttr != nullptr && countsAttr->GetBool();
    sorted_ = sortedAttr == nullptr || sortedAttr->GetBool();
    // The RT2 shape contract also materializes indices when only counts are requested.
    if ((return_inverse_ || return_counts_) && indices->GetData() == nullptr) {
        KERNEL_LOG_ERROR("Missing indices buffer.");
        return KERNEL_STATUS_PARAM_INVALID;
    }
    if (return_counts_) {
        auto counts = ctx.GetOutputsSize() == kOutputNum ? ctx.Output(kCountsOutput) : nullptr;
        if (counts == nullptr || counts->GetTensorShape() == nullptr || counts->GetData() == nullptr ||
            counts->GetDataType() != indices->GetDataType()) {
            KERNEL_LOG_ERROR("Expected a counts buffer with the same type as indices.");
            return KERNEL_STATUS_PARAM_INVALID;
        }
    }
    return KERNEL_STATUS_OK;
}

uint32_t UniqueWithCountsAndSortingCpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kDynamicOutput), "UniqueWithCountsAndSorting input check failed.")
    KERNEL_HANDLE_ERROR(ExtraParamCheck(ctx), "UniqueWithCountsAndSorting check params failed.")

    switch (input_type_) {
        case DT_INT8:
            return DoComputeParallel<int8_t>(ctx);
        case DT_INT16:
            return DoComputeParallel<int16_t>(ctx);
        case DT_INT32:
            return DoComputeParallel<int32_t>(ctx);
        case DT_INT64:
            return DoComputeParallel<int64_t>(ctx);
        case DT_UINT8:
            return DoComputeParallel<uint8_t>(ctx);
        case DT_UINT16:
            return DoComputeParallel<uint16_t>(ctx);
        case DT_UINT32:
            return DoComputeParallel<uint32_t>(ctx);
        case DT_UINT64:
            return DoComputeParallel<uint64_t>(ctx);
        case DT_FLOAT16:
            return DoComputeParallel<Eigen::half>(ctx);
        case DT_FLOAT:
            return DoComputeParallel<float>(ctx);
        case DT_DOUBLE:
            return DoComputeParallel<double>(ctx);
        case DT_BOOL:
            return DoComputeParallel<bool>(ctx);
        case DT_BFLOAT16:
            return DoComputeParallel<Eigen::bfloat16>(ctx);
        default:
            KERNEL_LOG_ERROR("UniqueWithCountsAndSorting kernel data type [%s] not support.",
                             DTypeStr(input_type_).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

OPS_NN_REGISTER_CPU_KERNELV2(kUniqueWithCountsAndSorting, UniqueWithCountsAndSortingCpuKernel);
} // namespace aicpu
