/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file instance_norm_tiling_ara_full_reduce_arch35.cpp
 * \brief
 */

#include <vector>
#include <algorithm>
#include "instance_norm_tiling.h"

using namespace ge;

namespace {
constexpr int64_t TILINGKEY_ARA_FULL_REDUCE = 400000;

constexpr int64_t FP32_BYTE = 4;
constexpr int64_t FP16_BYTE = 2;
constexpr int64_t DOUBLE_BUFFER = 2;
constexpr int64_t BINARY_ADD_COEF = 2;
constexpr int64_t BINARY_ADD_COEF_FOUR = 4;
constexpr int64_t ARA_BINARY_ADD_THRESHOLD = 8;
constexpr int64_t UB_ALIGN_BYTES = 32;
constexpr uint32_t ULONG_BIT_LEN = 64;
} // namespace

namespace optiling {
bool InstanceNormARAFullReduceTiling::IsCapable()
{
    if (format != FORMAT_NHWC && format != FORMAT_NDHWC) {
        return false;
    }
    int64_t a0TileBase = vectorLength / sizeof(float);
    int64_t elemSize = FP32_BYTE;
    if (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) {
        elemSize = FP16_BYTE;
    }

    // 切a0, 尽量占多核 factorMax -> aInner
    // tileA0Len 会按 UB_ALIGN_BYTES 向上对齐，计算 factorMax 时需预留一个对齐粒度的元素余量
    int64_t bytesPerA0Elem = (elemSize * DOUBLE_BUFFER * 2 + // x + y
                              FP32_BYTE)                     // castbuf
                                 * (r + 1) +
                             FP32_BYTE * DOUBLE_BUFFER * 2 + // mean + variance
                             FP32_BYTE * 2 +                 // gamma + beta
                             FP32_BYTE;                      // rstdbuf
    int64_t maxTileA0Len = aicoreParams_.ubSize / bytesPerA0Elem;
    int64_t alignSlack = UB_ALIGN_BYTES / elemSize;
    int64_t factorMax = (maxTileA0Len - alignSlack) / a0TileBase;
    if (factorMax >= 1) {
        return true;
    }
    return false;
}

ge::graphStatus InstanceNormARAFullReduceTiling::BinaryAddTiling()
{
    int64_t binaryQuotient = ARA_BINARY_ADD_THRESHOLD;
    while (binaryQuotient < r) {
        binaryQuotient *= BINARY_ADD_COEF;
    }
    binaryQuotient /= BINARY_ADD_COEF;
    td_.binaryAddQuotient = binaryQuotient;
    int64_t binaryAddNum = binaryQuotient / ARA_BINARY_ADD_THRESHOLD;
    int64_t binaryAddK = 0;
    int64_t curBinaryAddNum = 1;
    while (curBinaryAddNum < binaryAddNum) {
        binaryAddK++;
        curBinaryAddNum *= BINARY_ADD_COEF_FOUR;
    }
    if (curBinaryAddNum == binaryAddNum) {
        td_.binaryAddK = binaryAddK;
        td_.binaryAddLast = 0;
    } else if (curBinaryAddNum == binaryAddNum * BINARY_ADD_COEF) {
        td_.binaryAddK = binaryAddK - 1;
        td_.binaryAddLast = 1;
    } else {
        // 合法输入下 tiling 内部计算失败：按已注册语义码 EZ1008 正式上报
        const std::string msgOpName = std::string(context_->GetNodeName());
        OP_LOGE_WITHOUT_REPORT(msgOpName.c_str(), "%s", "Binary add calculate error.");
        REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                  (std::vector<const char*>{msgOpName.c_str(), "binary add tiling calculation error"}));
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus InstanceNormARAFullReduceTiling::DoOpTiling()
{
    int64_t elemSize = FP32_BYTE;
    if (dataType == ge::DT_FLOAT16 || dataType == ge::DT_BF16) {
        elemSize = FP16_BYTE;
    }

    int64_t a0TileBase = vectorLength / sizeof(float);

    // 切a0, 尽量占多核
    // tileA0Len 会按 UB_ALIGN_BYTES 向上对齐，计算 factorMax 时需预留该对齐余量
    int64_t bytesPerA0Elem = (elemSize * DOUBLE_BUFFER * 2 + // x + y
                              FP32_BYTE)                     // castbuf
                                 * (r + 1) +
                             FP32_BYTE * DOUBLE_BUFFER * 2 + // mean + variance
                             FP32_BYTE * 2 +                 // gamma + beta
                             FP32_BYTE;                      // rstdbuf
    int64_t maxTileA0Len = aicoreParams_.ubSize / bytesPerA0Elem;
    int64_t alignSlack = UB_ALIGN_BYTES / elemSize;
    int64_t factorMax = (maxTileA0Len - alignSlack) / a0TileBase;

    int64_t a0FactorMax = Ops::Base::CeilDiv(a0, a0TileBase);
    int64_t totalTilesMax = a1 * a0FactorMax;
    int64_t a0InnerMax = Ops::Base::CeilDiv(totalTilesMax, static_cast<int64_t>(aicoreParams_.blockDim));
    int64_t a0Inner = a0InnerMax < factorMax ? a0InnerMax : factorMax;
    a0Inner = a0Inner < a0FactorMax ? a0Inner : a0FactorMax;
    int64_t tileA0Len = (a0Inner * a0TileBase * elemSize + UB_ALIGN_BYTES - 1) / UB_ALIGN_BYTES * UB_ALIGN_BYTES /
                        elemSize;
    int64_t a0Outer = Ops::Base::CeilDiv(a0, tileA0Len);
    int64_t tileA0Tail = a0 - tileA0Len * (a0Outer - 1);

    // 分核
    int64_t totalTiles = a1 * a0Outer;
    int64_t tilesPerCore = Ops::Base::CeilDiv(totalTiles, static_cast<int64_t>(aicoreParams_.blockDim));
    blockNum_ = Ops::Base::CeilDiv(totalTiles, tilesPerCore);

    td_.totalTiles = totalTiles;
    td_.tilesPerCore = tilesPerCore;
    td_.usedCoreNum = blockNum_;
    td_.totalA1Len = a1;
    td_.totalRLen = r;
    td_.totalA0Len = a0;
    td_.a0Outer = a0Outer;
    td_.tileA0Len = tileA0Len;
    td_.tileA0Tail = tileA0Tail;
    // attr
    td_.epsilon = epsilon;

    // 小于 r 的最大 2 的幂次；r<=1（合法输入，README 支持 reduce 轴为 0/1）时无该值，
    // 按消费方约定取 1（nFactor=1、nCorrectionFactor=1），避免 log(0)=-inf 经 float→uint64 UB 写入 TilingData
    uint64_t powerOfTwoForR = 1;
    if (r > 2) {
        powerOfTwoForR = 1ULL << (ULONG_BIT_LEN - 1U - __builtin_clzll(static_cast<uint64_t>(r - 1)));
    }
    td_.powerOfTwoForR = powerOfTwoForR;

    if (r <= ARA_BINARY_ADD_THRESHOLD) {
        return ge::GRAPH_SUCCESS;
    }

    return BinaryAddTiling();
}

uint64_t InstanceNormARAFullReduceTiling::GetTilingKey() const { return TILINGKEY_ARA_FULL_REDUCE; }

ge::graphStatus InstanceNormARAFullReduceTiling::PostTiling()
{
    context_->SetBlockDim(blockNum_);
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = workspaceSize_;
    auto rawTilingData = context_->GetRawTilingData();
    OP_CHECK_IF(sizeof(td_) > rawTilingData->GetCapacity(),
                OP_LOGE(context_->GetNodeName(), "actual tiling data size %zu > context tiling data size %zu",
                        sizeof(td_), rawTilingData->GetCapacity()),
                return ge::GRAPH_FAILED);
    auto capSize = rawTilingData->GetCapacity();
    void* ptrData = rawTilingData->GetData();
    OP_CHECK_NULL_WITH_CONTEXT(context_, ptrData);
    void* ptrStruct = static_cast<void*>(&td_);
    OP_CHECK_NULL_WITH_CONTEXT(context_, ptrStruct);
    OP_CHECK_IF(memcpy_s(ptrData, capSize, ptrStruct, sizeof(td_)) != 0,
                OP_LOGE(context_->GetNodeName(), "Set tiling data is failed!"), return ge::GRAPH_FAILED);
    rawTilingData->SetDataSize(sizeof(td_));
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(InstanceNorm, InstanceNormARAFullReduceTiling, IN_ARA_FULL_REDUCE_PRIORITY);
} // namespace optiling
