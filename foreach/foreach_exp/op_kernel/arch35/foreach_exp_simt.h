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
 * \file foreach_exp_simt.h
 * \brief flat-slice SIMT kernel implementation for foreach_exp
 */

#ifndef FOREACH_EXP_SIMT_H
#define FOREACH_EXP_SIMT_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "simt_api/asc_simt.h"
#include "simt_api/math_functions.h"
#include "simt_api/device_functions.h"
#include "simt_api/asc_fp16.h"
#include "simt_api/asc_bf16.h"
#include "foreach_exp_tiling_data.h"
#include "foreach_exp_tiling_key.h"

namespace NsForeachExp {

constexpr int TENSOR_PTR_SHIFT = 3;

using namespace AscendC;

constexpr uint32_t THREAD_NUM = FOREACH_EXP_SIMT_THREAD_NUM;

/**
 * \brief Get the GM address of the idx-th tensor in a TensorList
 */
template <typename T>
__simt_callee__ inline __gm__ T* SimtGetTensorAddr(GM_ADDR tensorListPtr, int64_t idx)
{
    __gm__ uint64_t* dataAddr = reinterpret_cast<__gm__ uint64_t*>(tensorListPtr);
    uint64_t tensorPtrOffset = *dataAddr;
    __gm__ uint64_t* tensorPtr = dataAddr + (tensorPtrOffset >> TENSOR_PTR_SHIFT);
    return reinterpret_cast<__gm__ T*>(*(tensorPtr + idx));
}

/**
 * \brief Promote half/bf16 to float32 for precision
 */
template <typename T>
__simt_callee__ inline float PromoteToFloat(T val)
{
    return static_cast<float>(val);
}

template <>
__simt_callee__ inline float PromoteToFloat<half>(half val)
{
    return static_cast<float>(val);
}

template <>
__simt_callee__ inline float PromoteToFloat<bfloat16_t>(bfloat16_t val)
{
    return static_cast<float>(val);
}

template <>
__simt_callee__ inline float PromoteToFloat<float>(float val)
{
    return val;
}

template <typename X_T, typename Y_T>
__simt_callee__ inline void ComputeExp(__gm__ X_T* xData, __gm__ Y_T* yData, int64_t idx)
{
    X_T xVal = xData[idx];
    float xFloat = PromoteToFloat<X_T>(xVal);
    float yFloat = expf(xFloat);
    yData[idx] = static_cast<Y_T>(yFloat);
}

template <typename X_T, typename Y_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void OpForeachExpSingleTensor(int32_t tensorId, int64_t offset,
                                                                                     int64_t len, GM_ADDR xList,
                                                                                     GM_ADDR yList)
{
    __gm__ X_T* xData = SimtGetTensorAddr<X_T>(xList, tensorId);
    __gm__ Y_T* yData = SimtGetTensorAddr<Y_T>(yList, tensorId);
    const int64_t tid = static_cast<int64_t>(threadIdx.x);
    const int64_t threadStride = static_cast<int64_t>(THREAD_NUM);
    for (int64_t i = tid; i < len; i += threadStride) {
        ComputeExp<X_T, Y_T>(xData, yData, offset + i);
    }
}

template <typename X_T, typename Y_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void OpForeachExpMultiTensor(int32_t firstTensor,
                                                                                    int32_t lastTensor,
                                                                                    int64_t sliceBegin, int64_t len,
                                                                                    GM_ADDR xList, GM_ADDR yList,
                                                                                    GM_ADDR prefixAddr)
{
    __gm__ int64_t* prefix = reinterpret_cast<__gm__ int64_t*>(prefixAddr);
    const int64_t sliceEnd = sliceBegin + len;
    const int64_t tid = static_cast<int64_t>(threadIdx.x);
    const int64_t threadStride = static_cast<int64_t>(THREAD_NUM);
    int64_t off = sliceBegin + tid;
    if (off >= sliceEnd) {
        return;
    }
    int32_t lo = firstTensor;
    int32_t hi = lastTensor;
    while (lo < hi) {
        int32_t mid = (lo + hi + 1) >> 1;
        if (prefix[mid] <= off) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    int32_t tensorId = lo;
    int64_t tensorBegin = prefix[tensorId];
    int64_t tensorEnd = prefix[tensorId + 1];
    __gm__ X_T* xData = SimtGetTensorAddr<X_T>(xList, tensorId);
    __gm__ Y_T* yData = SimtGetTensorAddr<Y_T>(yList, tensorId);
    while (off < sliceEnd) {
        while (off >= tensorEnd) {
            ++tensorId;
            tensorBegin = tensorEnd;
            tensorEnd = prefix[tensorId + 1];
            xData = SimtGetTensorAddr<X_T>(xList, tensorId);
            yData = SimtGetTensorAddr<Y_T>(yList, tensorId);
        }
        ComputeExp<X_T, Y_T>(xData, yData, off - tensorBegin);
        off += threadStride;
    }
}

template <typename X_T, typename Y_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void OpForeachExpPerTensor(int32_t tensorId, int64_t count,
                                                                                  GM_ADDR xList, GM_ADDR yList)
{
    __gm__ X_T* xData = SimtGetTensorAddr<X_T>(xList, tensorId);
    __gm__ Y_T* yData = SimtGetTensorAddr<Y_T>(yList, tensorId);
    const int64_t gid = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(THREAD_NUM) +
                        static_cast<int64_t>(threadIdx.x);
    const int64_t stride = static_cast<int64_t>(THREAD_NUM) * static_cast<int64_t>(gridDim.x);
    for (int64_t idx = gid; idx < count; idx += stride) {
        ComputeExp<X_T, Y_T>(xData, yData, idx);
    }
}

/**
 * \brief Tensor-dense list path: each block claims tensorsPerBlock tensors and assigns
 *        threadsPerTensor threads (2D launch: x = lane in tensor, y = tensor in block) to each
 *        one. Thread -> tensor is a direct index, no prefix scan and no binary search.
 */
template <typename X_T, typename Y_T>
__simt_vf__ __aicore__ LAUNCH_BOUND(THREAD_NUM) inline void OpForeachExpTensorOwned(
    uint32_t blockId, uint32_t tensorCount, uint32_t tensorsPerBlock, uint32_t threadsPerTensor, GM_ADDR xList,
    GM_ADDR yList, GM_ADDR prefixAddr)
{
    const uint32_t tensorId = blockId * tensorsPerBlock + threadIdx.y;
    if (tensorId >= tensorCount) {
        return;
    }
    __gm__ int64_t* prefix = reinterpret_cast<__gm__ int64_t*>(prefixAddr);
    const uint32_t count = static_cast<uint32_t>(prefix[tensorId + 1] - prefix[tensorId]);
    if (count == 0) {
        return;
    }
    __gm__ X_T* xData = SimtGetTensorAddr<X_T>(xList, tensorId);
    __gm__ Y_T* yData = SimtGetTensorAddr<Y_T>(yList, tensorId);
    const uint32_t lane = threadIdx.x;
    for (uint32_t i = lane; i < count; i += threadsPerTensor) {
        X_T xVal = xData[i];
        float xFloat = PromoteToFloat<X_T>(xVal);
        float yFloat = expf(xFloat);
        yData[i] = static_cast<Y_T>(yFloat);
    }
}

/**
 * \brief Tensor-dense list path (tiling key route = TENSOR_OWNED, only the header was copied):
 *        each block claims ceil(N / blockDim) tensors and assigns 1024 / T threads to each one.
 *        The VF reads the per-tensor prefix from GM.
 */
template <typename X_T, typename Y_T>
__aicore__ inline void ProcessTensorOwned(GM_ADDR x, GM_ADDR y, const ForeachExpTilingHeader* tilingGm,
                                          GM_ADDR tilingRaw)
{
    if (tilingGm->totalElements <= 0) {
        return;
    }
    const int64_t blockNum = static_cast<int64_t>(AscendC::GetBlockNum());
    const int64_t blockId = static_cast<int64_t>(AscendC::GetBlockIdx());
    const uint32_t tensorsPerBlock = static_cast<uint32_t>(
        (static_cast<int64_t>(tilingGm->tensorCount) + blockNum - 1) / blockNum);
    if (blockId * tensorsPerBlock >= tilingGm->tensorCount) {
        return;
    }
    asc_vf_call<OpForeachExpTensorOwned<X_T, Y_T>>(
        dim3{static_cast<uint32_t>(THREAD_NUM) / tensorsPerBlock, tensorsPerBlock, 1}, static_cast<uint32_t>(blockId),
        static_cast<uint32_t>(tilingGm->tensorCount), tensorsPerBlock,
        static_cast<uint32_t>(THREAD_NUM) / tensorsPerBlock, x, y, tilingRaw + sizeof(ForeachExpTilingHeader));
}

/**
 * \brief Legacy / flat paths (tiling key route = FULL, the whole tiling struct was copied):
 *        large lists / large tensors use the legacy per-tensor path, the rest the contiguous
 *        flat slice.
 */
template <typename X_T, typename Y_T>
__aicore__ inline void ProcessFullTiling(GM_ADDR x, GM_ADDR y, GM_ADDR tilingRaw, const ForeachExpTilingData* tiling)
{
    const int64_t totalElements = tiling->header.totalElements;
    if (totalElements <= 0) {
        return;
    }
    const int64_t blockNum = static_cast<int64_t>(AscendC::GetBlockNum());
    const int64_t blockId = static_cast<int64_t>(AscendC::GetBlockIdx());
    if (tiling->header.useLegacy != 0) {
        for (int32_t tensorId = 0; tensorId < tiling->header.tensorCount; ++tensorId) {
            const int64_t count = tiling->prefix[tensorId + 1] - tiling->prefix[tensorId];
            if (count <= 0) {
                continue;
            }
            asc_vf_call<OpForeachExpPerTensor<X_T, Y_T>>(dim3{THREAD_NUM, 1, 1}, tensorId, count, x, y);
        }
        return;
    }
    const int64_t sliceLen = (totalElements + blockNum - 1) / blockNum;
    const int64_t sliceBegin = blockId * sliceLen;
    if (sliceBegin >= totalElements) {
        return;
    }
    const int64_t sliceEnd = (sliceBegin + sliceLen < totalElements) ? (sliceBegin + sliceLen) : totalElements;

    const int32_t tensorCount = tiling->header.tensorCount;
    int32_t firstTensor = 0;
    int32_t lastTensor = 0;
    const int64_t lastElement = sliceEnd - 1;
    for (int32_t i = 0; i < tensorCount; ++i) {
        if (tiling->prefix[i] <= sliceBegin && sliceBegin < tiling->prefix[i + 1]) {
            firstTensor = i;
        }
        if (tiling->prefix[i] <= lastElement && lastElement < tiling->prefix[i + 1]) {
            lastTensor = i;
        }
    }

    if (firstTensor == lastTensor) {
        asc_vf_call<OpForeachExpSingleTensor<X_T, Y_T>>(
            dim3{THREAD_NUM, 1, 1}, firstTensor, sliceBegin - tiling->prefix[firstTensor], sliceEnd - sliceBegin, x, y);
    } else {
        asc_vf_call<OpForeachExpMultiTensor<X_T, Y_T>>(dim3{THREAD_NUM, 1, 1}, firstTensor, lastTensor, sliceBegin,
                                                       sliceEnd - sliceBegin, x, y,
                                                       tilingRaw + sizeof(ForeachExpTilingHeader));
    }
}

} // namespace NsForeachExp

#endif // FOREACH_EXP_SIMT_H
