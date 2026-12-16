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
 * \file scatter_elements_v2_bucket_tiling.cpp
 * \brief Independent arch35 tiling template for large 1D non-deterministic none bucket scatter (500xxxx).
 */
#include "scatter_elements_v2_bucket_tiling.h"

#include <sstream>
#include <string>
#include "op_common/op_host/util/op_const_def.h"
#include "op_host/tiling_templates_registry.h"
#include "../../op_kernel/arch35/scatter_elements_v2_bucket_config.h"

namespace optiling {
namespace {
constexpr int32_t BUCKET_TILING_PRIORITY = 20;
// 950PR, 32 MiB user workspace: random FP32 scatter lost at 512 bucket spans,
// but won at 560 spans with both index widths. Do not bucket short input streams either.
constexpr uint32_t FP32_MIN_BUCKET_SPANS = 560;
} // namespace

bool ScatterElementsV2BucketTiling::PlanBucketScatter()
{
    using namespace ScatterBucketConfig;
    const bool isIdx32 = indicesDtype_ == ge::DT_INT32;
    const bool isByte = isIdx32 && (dtype_ == ge::DT_INT8 || dtype_ == ge::DT_UINT8);
    const bool isTwoByte = (isIdx32 || indicesDtype_ == ge::DT_INT64) &&
                           (dtype_ == ge::DT_BF16 || dtype_ == ge::DT_FLOAT16 || dtype_ == ge::DT_INT16);
    const bool isFp32 = (isIdx32 || indicesDtype_ == ge::DT_INT64) && dtype_ == ge::DT_FLOAT;
    if (origRank_ != 1 || rank_ != 1 || !(isByte || isTwoByte || isFp32) || reduction_ != REDUCTION_NONE ||
        isScalarUpdates_ || isDeterministicRequested_ || totalCoreNum_ <= 0) {
        return false;
    }

    const auto* opType = context_->GetNodeType();
    if (opType == nullptr) {
        return false;
    }
    const std::string opTypeStr(opType);
    if (opTypeStr != "ScatterElementsV2" && opTypeStr != "ScatterElements") {
        return false;
    }

    indexBytes_ = isIdx32 ? static_cast<uint32_t>(sizeof(int32_t)) : static_cast<uint32_t>(sizeof(int64_t));
    valueBytes_ = static_cast<uint32_t>(typeSize_);
    const BucketGeometry geometry = GetBucketGeometry(valueBytes_);
    const uint64_t minIndices = static_cast<uint64_t>(totalCoreNum_) * ATOMIC_CHUNK;
    const uint64_t minVar = static_cast<uint64_t>(totalCoreNum_) * geometry.bucketSize;
    const uint64_t maxVar = static_cast<uint64_t>(geometry.maxBuckets) * geometry.bucketSize;
    if (allAxis_ <= 0 || dataAxis_ <= 0 || updatesAxis_ <= 0 || static_cast<uint64_t>(allAxis_) < minIndices ||
        static_cast<uint64_t>(dataAxis_) < minVar || static_cast<uint64_t>(dataAxis_) > maxVar ||
        allAxis_ > MAX_INT32_NUM || updatesAxis_ > MAX_INT32_NUM) {
        return false;
    }

    const int64_t budget = platformUbSize_ - DETERM_DCACHE_SIZE - SIMT_UB_RES_SIZE;
    if (budget <= 0) {
        return false;
    }

    const uint32_t buckets = static_cast<uint32_t>((static_cast<uint64_t>(dataAxis_) + geometry.bucketSize - 1U) /
                                                   geometry.bucketSize);
    if (isFp32) {
        const uint64_t inputSpans = (static_cast<uint64_t>(allAxis_) + geometry.bucketSize - 1U) / geometry.bucketSize;
        if (buckets < FP32_MIN_BUCKET_SPANS || inputSpans < FP32_MIN_BUCKET_SPANS) {
            return false;
        }
    }
    const auto tryPlan = [&](bool sorted, uint32_t chunk) {
        const BucketUbLayout layout = PlanBucketUbLayout(indexBytes_, valueBytes_, geometry.bucketSize,
                                                         geometry.maxBuckets, buckets, chunk, sorted,
                                                         static_cast<uint64_t>(budget));
        if (!layout.valid) {
            return false;
        }
        bucketPlan_.set_count(static_cast<uint32_t>(allAxis_));
        bucketPlan_.set_varSize(static_cast<uint32_t>(dataAxis_));
        bucketPlan_.set_chunk(chunk);
        bucketPlan_.set_ubBytes(layout.ubBytes);
        bucketPlan_.set_pitch(layout.pitch);
        bucketPlan_.set_sorted(sorted ? 1U : 0U);
        bucketPlan_.set_recordOffset(layout.recordOffset);
        bucketPlan_.set_auxOffset(layout.auxOffset);
        bucketPlan_.set_tempOffset(layout.tempOffset);
        return true;
    };

    // Byte key 255 is reserved for invalid indices. Wider bucket ranges use atomic grouping.
    if (!isFp32 && buckets <= UINT8_MAX && static_cast<uint64_t>(allAxis_) > SORT_MIN_COUNT) {
        if (tryPlan(true, SORT_CHUNK) || tryPlan(true, MEDIUM_SORT_CHUNK) || tryPlan(true, SMALL_CHUNK)) {
            return true;
        }
    }
    return tryPlan(false, ATOMIC_CHUNK) || tryPlan(false, SMALL_CHUNK);
}

bool ScatterElementsV2BucketTiling::IsCapable() { return PlanBucketScatter(); }

ge::graphStatus ScatterElementsV2BucketTiling::DoOpTiling() { return ge::GRAPH_SUCCESS; }

ge::graphStatus ScatterElementsV2BucketTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t ScatterElementsV2BucketTiling::GetTilingKey() const
{
    return ScatterBucketConfig::MakeBucketTilingKey(indexBytes_, valueBytes_);
}

ge::graphStatus ScatterElementsV2BucketTiling::GetWorkspaceSize()
{
    workspaceSize_ = ASCENDC_TOOLS_WORKSPACE + ScatterBucketConfig::USER_WORKSPACE_BYTES;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ScatterElementsV2BucketTiling::PostTiling()
{
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_IF(workspaces == nullptr, OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "Missing workspace size output"),
                return ge::GRAPH_FAILED);
    workspaces[0] = workspaceSize_;

    tilingKey_ = GetTilingKey();
    context_->SetTilingKey(tilingKey_);
    context_->SetBlockDim(static_cast<uint32_t>(totalCoreNum_));
    context_->SetScheduleMode(1);

    auto* raw = context_->GetRawTilingData();
    OP_CHECK_IF(raw == nullptr, OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "Missing raw tiling data buffer"),
                return ge::GRAPH_FAILED);
    if (raw->GetCapacity() < bucketPlan_.GetDataSize()) {
        OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(),
                               "Bucket tiling buffer too small: requiredBytes=%zu, availableBytes=%zu",
                               bucketPlan_.GetDataSize(), raw->GetCapacity());
        return ge::GRAPH_FAILED;
    }
    bucketPlan_.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(bucketPlan_.GetDataSize());

    const int64_t localMemorySize = static_cast<int64_t>(bucketPlan_.get_ubBytes()) + SIMT_UB_RES_SIZE;
    auto res = context_->SetLocalMemorySize(localMemorySize);
    if (res != ge::GRAPH_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "SetLocalMemorySize failed: requestedBytes=%ld, rc=%u",
                               localMemorySize, res);
        return res;
    }
    return ge::GRAPH_SUCCESS;
}

void ScatterElementsV2BucketTiling::DumpTilingInfo()
{
    std::ostringstream info;
    info << "bucketTiling: usedCoreNum=" << totalCoreNum_;
    info << ", tilingKey=" << tilingKey_;
    info << ", count=" << bucketPlan_.get_count();
    info << ", varSize=" << bucketPlan_.get_varSize();
    info << ", sorted=" << bucketPlan_.get_sorted();
    info << ", chunk=" << bucketPlan_.get_chunk();
    info << ", pitch=" << bucketPlan_.get_pitch();
    info << ", ubBytes=" << bucketPlan_.get_ubBytes();
    info << ", recordOffset=" << bucketPlan_.get_recordOffset();
    info << ", auxOffset=" << bucketPlan_.get_auxOffset();
    info << ", tempOffset=" << bucketPlan_.get_tempOffset();
    info << ", workspaceSize=" << workspaceSize_;
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
}

REGISTER_TILING_TEMPLATE("ScatterElementsV2", ScatterElementsV2BucketTiling, BUCKET_TILING_PRIORITY);
} // namespace optiling
