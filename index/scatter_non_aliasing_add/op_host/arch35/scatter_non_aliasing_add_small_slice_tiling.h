/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SCATTER_NAA_SMALL_SLICE_TILING_H
#define SCATTER_NAA_SMALL_SLICE_TILING_H
#include <algorithm>
#include <cstdint>
#include <cstring>
#include "securec.h"
#include "platform/platform_info.h"
#include "op_common/op_host/util/platform_util.h"
#include "scatter_non_aliasing_add_tiling_base.h"

namespace optiling {
namespace small_slice {
inline bool Product(const gert::Shape& shape, uint64_t& n)
{
    n = 1;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        int64_t d = shape.GetDim(i);
        if (d <= 0 || static_cast<uint64_t>(d) >= UINT32_MAX || n > (UINT32_MAX - 1) / static_cast<uint64_t>(d)) {
            return false;
        }
        n *= static_cast<uint64_t>(d);
    }
    return true;
}
} // namespace small_slice

inline bool TryScatterNonAliasingAddSmallSliceTiling(gert::TilingContext* context)
{
    if (context->GetPlatformInfo() == nullptr || context->GetDeterministic() != 0) {
        return false;
    }
    platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
    if (platform.GetCurNpuArch() != NpuArch::DAV_3510) {
        return false;
    }
    auto x = context->GetInputShape(0);
    auto indices = context->GetInputShape(1);
    auto updates = context->GetInputShape(2);
    auto y = context->GetOutputShape(0);
    auto xd = context->GetInputDesc(0);
    auto id = context->GetInputDesc(1);
    auto ud = context->GetInputDesc(2);
    auto yd = context->GetOutputDesc(0);
    if (!x || !indices || !updates || !y || !xd || !id || !ud || !yd) {
        return false;
    }
    auto dtype = xd->GetDataType();
    if ((dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16 && dtype != ge::DT_INT32) || ud->GetDataType() != dtype ||
        yd->GetDataType() != dtype || (id->GetDataType() != ge::DT_INT32 && id->GetDataType() != ge::DT_INT64)) {
        return false;
    }
    const auto& xs = x->GetStorageShape();
    const auto& is = indices->GetStorageShape();
    const auto& us = updates->GetStorageShape();
    const auto& ys = y->GetStorageShape();
    size_t xr = xs.GetDimNum(), ir = is.GetDimNum();
    if (xr < 1 || xr > 8 || ir < 1 || ir > 8 || ys.GetDimNum() != xr) {
        return false;
    }
    int64_t k = is.GetDim(ir - 1);
    if (k < 1 || k > 8 || static_cast<size_t>(k) > xr || us.GetDimNum() != ir - 1 + xr - k) {
        return false;
    }
    for (size_t i = 0; i < xr; ++i) {
        if (xs.GetDim(i) != ys.GetDim(i)) {
            return false;
        }
    }
    for (size_t i = 0; i + 1 < ir; ++i) {
        if (us.GetDim(i) != is.GetDim(i)) {
            return false;
        }
    }
    for (size_t i = k; i < xr; ++i) {
        if (us.GetDim(ir - 1 + i - k) != xs.GetDim(i)) {
            return false;
        }
    }
    uint64_t out, idx, upd;
    if (!small_slice::Product(xs, out) || !small_slice::Product(is, idx) || !small_slice::Product(us, upd)) {
        return false;
    }
    uint64_t rows = idx / k;
    uint64_t slice = 1;
    for (size_t i = k; i < xr; ++i) {
        slice *= xs.GetDim(i);
    }
    if (slice < 1 || slice > 16 || rows == 0 || rows * slice != upd) {
        return false;
    }
    uint64_t ub = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
    uint64_t cores = platform.GetCoreNumAiv();
    constexpr uint64_t reserved = 32 * 1024;
    if (cores == 0 || ub <= reserved + 65536) {
        return false;
    }
    uint64_t usable = ub - reserved;
    cores = std::min(cores, (std::max(out, upd) + 255) / 256);
    uint64_t chunk = (rows + cores - 1) / cores;
    uint64_t padded = (out + 7) / 8 * 8;
    uint64_t replicas = 0;
    if (out <= 16384 && padded * 4 <= usable - 65536) {
        replicas = 1;
        while (replicas < 8 && replicas * 2 * padded * 4 <= usable - 65536) {
            replicas *= 2;
        }
    }
    if (context->SetLocalMemorySize(usable) != ge::GRAPH_SUCCESS) {
        return false;
    }
    ScatterNonAliasingAddTilingData data;
    // Initialize all ABI fields; sentinel 2 assigns its own private field meanings.
    data.blockNum = 0;
    data.rankSize = 0;
    data.blockTilingSize = 0;
    data.tailBlockTilingSize = 0;
    data.ubTilingSize = 0;
    data.sliceSize = 0;
    data.indiceCastMode = 0;
    data.varInAxis = 0;
    data.indexRankSize = 0;
    data.afterAxis = 0;
    data.updateLoopSize = 0;
    data.updateTailNum = 0;
    data.indicesLoopSize = 0;
    data.indiceTailNum = 0;
    data.usedCoreNumBefore = 0;
    data.indicesFactor = 0;
    data.afterAxisFactor = 0;
    data.eachCoreAfterAxisCount = 0;
    data.tailCoreAfterAxisCount = 0;
    data.tailUpdateLoopSize = 0;
    data.tailUpdateAxisNum = 0;
    data.eachCoreIndexCount = 0;
    data.tailCoreIndexCount = 0;
    data.isSplitAfterAxis = 0;
    data.isSimdNonDeterminstic = 0;
    data.isSort = 0;
    data.singleCol = 0;
    data.smallSliceMode = 0;
    data.totalVarElements = 0;
    data.blockNum = cores;
    data.rankSize = k;
    data.indexRankSize = k;
    data.sliceSize = slice;
    data.afterAxis = slice;
    data.varInAxis = out / slice;
    data.totalVarElements = out;
    data.indicesLoopSize = rows;
    data.blockTilingSize = chunk;
    data.eachCoreIndexCount = chunk;
    data.indicesFactor = replicas;
    data.afterAxisFactor = padded;
    data.ubTilingSize = replicas * padded * 4;
    data.smallSliceMode = 1;
    uint64_t shapes[8] = {}, strides[8] = {};
    uint64_t stride = 1;
    for (int64_t i = k - 1; i >= 0; --i) {
        shapes[i] = xs.GetDim(i);
        strides[i] = stride;
        stride *= shapes[i];
    }
    std::memcpy(data.outPutShape, shapes, sizeof(data.outPutShape));
    std::memcpy(data.strideList, strides, sizeof(data.strideList));
    auto workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        return false;
    }
    workspace[0] = platform.GetLibApiWorkSpaceSize() + (dtype == ge::DT_FLOAT16 ? ((out * 4 + 31) / 32 * 32) : 0);
    context->SetTilingKey(100 + static_cast<uint64_t>(dtype));
    context->SetBlockDim(cores);
    context->SetScheduleMode(1);
    auto* rawTilingData = context->GetRawTilingData();
    if (rawTilingData == nullptr || rawTilingData->GetData() == nullptr ||
        rawTilingData->GetCapacity() < sizeof(data)) {
        return false;
    }
    if (memcpy_s(rawTilingData->GetData(), rawTilingData->GetCapacity(), &data, sizeof(data)) != EOK) {
        return false;
    }
    rawTilingData->SetDataSize(sizeof(data));
    return true;
}
} // namespace optiling
#endif
