/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INDEX_FAST_ARCH35_H
#define INDEX_FAST_ARCH35_H

#include "kernel_operator.h"
#include "simt_api/asc_simt.h"
#include "index_fast_tiling.h"
#include "index_perf.h"

namespace IndexFastArch35 {

#ifdef __CCE_AICORE__
using namespace AscendC;

template <typename T, typename IndexT>
__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void GatherPoints(__gm__ T* input, __gm__ T* output,
                                                                  __gm__ IndexT* first, __gm__ IndexT* second,
                                                                  int64_t extent, int64_t width, uint32_t count)
{
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += gridDim.x * blockDim.x) {
        int64_t index = first[i];
        int64_t col = width ? second[i] : 0;
        index = index < 0 ? index + extent : index;
        if (index < 0 || index >= extent) {
            continue;
        }
        if (width != 0) {
            col = col < 0 ? col + width : col;
            if (col < 0 || col >= width) {
                continue;
            }
            index = index * width + col;
        }
        output[i] = input[index];
    }
}

template <typename T, typename IndexT>
__aicore__ inline void RunPointGather(GM_ADDR input, GM_ADDR indicesList, GM_ADDR result,
                                      const Index::IndexFastTilingData& data)
{
    auto first = Index::GetInputTensorAddr<IndexT>(indicesList, 0);
    auto second = data.width != 0 ? Index::GetInputTensorAddr<IndexT>(indicesList, 1) : nullptr;
    asc_vf_call<GatherPoints<T, IndexT>>(dim3{Index::kPointThreads}, reinterpret_cast<__gm__ T*>(input),
                                         reinterpret_cast<__gm__ T*>(result), first, second, data.extent, data.width,
                                         data.rows);
}

struct Range {
    int64_t begin;
    int64_t count;
};

__aicore__ inline Range Partition(int64_t total)
{
    const int64_t core = GetBlockIdx();
    const int64_t cores = GetBlockNum();
    const int64_t base = total / cores;
    const int64_t extra = total % cores;
    return {core * base + (core < extra ? core : extra), base + (core < extra)};
}

class PayloadPipe {
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 2> queue;
    GlobalTensor<uint8_t> source;
    GlobalTensor<uint8_t> output;
    int64_t previousOffset = 0;
    uint32_t previousBytes = 0;
    bool aligned = false;

public:
    __aicore__ inline void Init(TPipe& pipe, GM_ADDR input, GM_ADDR result, uint32_t capacity, bool stream = false)
    {
        pipe.InitBuffer(queue, 2, capacity);
        source.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(input));
        output.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(result));
        if (stream) {
            output.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        aligned = (((reinterpret_cast<uint64_t>(input) | reinterpret_cast<uint64_t>(result)) & 31ULL) == 0ULL);
    }

    __aicore__ inline void Drain()
    {
        if (previousBytes == 0) {
            return;
        }
        auto ready = queue.DeQue<uint8_t>();
        if (aligned && (((previousOffset | previousBytes) & 31U) == 0U)) {
            DataCopy(output[previousOffset], ready, previousBytes);
        } else {
            DataCopyExtParams params{1, previousBytes, 0, 0, 0};
            DataCopyPad(output[previousOffset], ready, params);
        }
        queue.FreeTensor(ready);
        previousBytes = 0;
    }

    // Pack independent row loads into one contiguous write.
    template <typename IndexT>
    __aicore__ inline void PushRows(__gm__ IndexT* ids, int64_t extent, int64_t row, uint32_t count, uint32_t bytes)
    {
        auto buffer = queue.AllocTensor<uint8_t>();
        for (uint32_t i = 0; i < count; ++i) {
            int64_t index = ids[row + i];
            index = index < 0 ? index + extent : index;
            if (index < 0 || index >= extent) {
                continue;
            }
            DataCopyExtParams params{1, bytes, 0, 0, 0};
            DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
            DataCopyPad(buffer[i * bytes], source[index * bytes], params, pad);
        }
        queue.EnQue(buffer);
        Drain();
        previousOffset = row * bytes;
        previousBytes = count * bytes;
    }

    __aicore__ inline void Push(int64_t from, int64_t to, uint32_t bytes)
    {
        auto buffer = queue.AllocTensor<uint8_t>();
        if (aligned && (((from | bytes) & 31U) == 0U)) {
            DataCopy(buffer, source[from], bytes);
        } else {
            DataCopyExtParams params{1, bytes, 0, 0, 0};
            DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
            DataCopyPad(buffer, source[from], params, pad);
        }
        queue.EnQue(buffer);
        Drain();
        previousOffset = to;
        previousBytes = bytes;
    }
};

template <typename IndexT>
__aicore__ inline void RunWideGather(TPipe& pipe, GM_ADDR input, GM_ADDR indicesList, GM_ADDR result,
                                     const Index::IndexFastTilingData& data)
{
    const int64_t extent = data.extent;
    const int64_t rowBytes = data.rowBytes;
    const int64_t rows = data.rows;
    const int64_t tileBytes = data.tileBytes;
    const int64_t perRow = data.tilesPerRow;
    const Range range = Partition(rows * perRow);
    if (range.count <= 0) {
        return;
    }
    int64_t row = range.begin / perRow;
    int64_t offset = (range.begin - row * perRow) * tileBytes;
    int64_t destination = row * rowBytes + offset;

    GlobalTensor<IndexT> ids;
    ids.SetGlobalBuffer(Index::GetInputTensorAddr<IndexT>(indicesList, 0));

    PayloadPipe payload;
    // Streaming large writes through L2 can evict the gathered input rows.
    payload.Init(pipe, input, result, data.tileBytes, rows * rowBytes >= 128 * 1024 * 1024);

    int64_t remaining = range.count;
    while (remaining > 0) {
        int64_t index = static_cast<int64_t>(ids.GetValue(row));
        if (index < 0) {
            index += extent;
        }
        if (index < 0 || index >= extent) {
            const int64_t rowTilesLeft = (rowBytes - offset + tileBytes - 1) / tileBytes;
            const int64_t skip = rowTilesLeft < remaining ? rowTilesLeft : remaining;
            destination += rowBytes - offset;
            remaining -= skip;
            ++row;
            offset = 0;
            continue;
        }
        const int64_t source = index * rowBytes;
        do {
            const int64_t left = rowBytes - offset;
            const uint32_t bytes = left < tileBytes ? static_cast<uint32_t>(left) : data.tileBytes;
            payload.Push(source + offset, destination, bytes);
            destination += bytes;
            offset += bytes;
            --remaining;
        } while (offset < rowBytes && remaining > 0);
        ++row;
        offset = 0;
    }
    payload.Drain();
}

template <typename IndexT>
__aicore__ inline void RunBatchGather(TPipe& pipe, GM_ADDR input, GM_ADDR indicesList, GM_ADDR result,
                                      const Index::IndexFastTilingData& data)
{
    const Range range = Partition(data.rows);
    const int64_t end = range.begin + range.count;
    const int64_t batch = data.tileBytes / data.rowBytes;
    auto first = Index::GetInputTensorAddr<IndexT>(indicesList, 0);
    PayloadPipe payload;
    payload.Init(pipe, input, result, data.tileBytes, data.rows * data.rowBytes >= 128 * 1024 * 1024);
    for (int64_t row = range.begin; row < end; row += batch) {
        payload.PushRows(first, data.extent, row, end - row < batch ? end - row : batch, data.rowBytes);
    }
    payload.Drain();
}

template <typename IndexT>
__aicore__ inline void RunRowGather(GM_ADDR input, GM_ADDR indicesList, GM_ADDR result,
                                    const Index::IndexFastTilingData& data)
{
    auto first = Index::GetInputTensorAddr<IndexT>(indicesList, 0);
    const int64_t width = data.width;
    const int64_t extent = data.extent;
    const int64_t rowBytes = data.rowBytes;
    const bool split = data.slices == 2;
    const Range range = split ? Range{static_cast<int64_t>(GetBlockIdx() / 2), 1} : Partition(data.rows);
    const uint32_t bytes = split ? rowBytes / 2 : rowBytes;
    const uint32_t offset = split ? (GetBlockIdx() & 1) * bytes : 0;
    auto second = width ? Index::GetInputTensorAddr<IndexT>(indicesList, 1) : nullptr;
    GlobalTensor<uint8_t> source;
    GlobalTensor<uint8_t> output;
    source.SetGlobalBuffer(input);
    output.SetGlobalBuffer(result);
    const uint32_t stride = (bytes + 31) & ~31U;
    LocalTensor<uint8_t> buffer(TPosition::VECIN, 0, stride * range.count);
    DataCopyExtParams params{1, bytes, 0, 0, 0};
    DataCopyPadExtParams<uint8_t> pad{false, 0, 0, 0};
    for (int64_t i = 0; i < range.count; ++i) {
        const int64_t row = range.begin + i;
        int64_t index = first[row];
        int64_t col = width ? second[row] : 0;
        index = index < 0 ? index + extent : index;
        if (index < 0 || index >= extent) {
            continue;
        }
        if (width != 0) {
            col = col < 0 ? col + width : col;
            if (col < 0 || col >= width) {
                continue;
            }
            index = index * width + col;
        }
        DataCopyPad(buffer[i * stride], source[index * rowBytes + offset], params, pad);
    }
    SetFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE3>(EVENT_ID0);
    // MTE3 skips UB padding at each row boundary for unaligned rows.
    if (stride == bytes) {
        params.blockLen *= range.count;
    } else {
        params.blockCount = range.count;
    }
    DataCopyPad(output[range.begin * rowBytes + offset], buffer, params);
}

#endif // __CCE_AICORE__
} // namespace IndexFastArch35

#endif // INDEX_FAST_ARCH35_H
