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
 * \file chunk_loss_tiling_arch22.cpp
 * \brief ChunkLoss arch22 Host tiling 实现
 */
#include "chunk_loss_tiling.h"
#include "../../op_kernel/arch22/chunk_loss_l1_layout.h"

#include <cmath>
#include <cstdint>
#include <string>

#include "acl/acl_rt.h"
#include "log/log.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "util/math_util.h"

using namespace Ops::Base;

namespace optiling {
namespace {
constexpr uint32_t kTileM = 128;
constexpr uint32_t kTileH = 256;
constexpr uint32_t kTileN = 256;
constexpr uint32_t kStages = 2;
constexpr uint32_t kPartialStride = 8;
constexpr uint32_t kBatchModeSchedule = 1;
constexpr int64_t kDefaultSysWorkspace = 16 * 1024 * 1024;
constexpr uint32_t kFp16ElemBytes = 2u;
// The vector merge needs one row of maxima and one row of sums per V shard.
constexpr uint32_t kMaxNSplit = kTileN / 2u;

// When M-tiles underfill AIC, split V across sibling cores (kernel already supports nSplit).
void SelectArch22CoreSplit(uint32_t m, uint32_t v, uint32_t aicFull, uint32_t& tileM, uint32_t& nSplit,
                           uint32_t& aicUsed)
{
    tileM = kTileM;
    nSplit = 1u;
    uint32_t mTiles = (m + tileM - 1u) / tileM;
    if (mTiles == 0u) {
        mTiles = 1u;
    }
    uint32_t nTiles = (v + kTileN - 1u) / kTileN;
    if (aicFull == 0u) {
        aicUsed = 1u;
        return;
    }
    // Split V only when the shard work can amortize synchronization and reduction.
    constexpr uint32_t kNSplitMinNTiles = 32u;
    if (mTiles < aicFull && nTiles > kNSplitMinNTiles) {
        uint32_t ns = aicFull / mTiles;
        if (ns > kMaxNSplit) {
            ns = kMaxNSplit;
        }
        if (ns > nTiles) {
            ns = nTiles;
        }
        if (ns >= 2u) {
            nSplit = ns;
        }
    }
    // Balance a short row tail across the existing M groups and assign spare cores to V shards.
    // The workspace still uses the original M tile pitch.
    const uint32_t tail = m % kTileM;
    if (nSplit > 1u && nSplit < nTiles && nSplit < kMaxNSplit && mTiles >= 2u && mTiles <= 4u && tail > 0u &&
        tail <= kTileM / 4u) {
        constexpr uint32_t kRowAlignment = 16u;
        const uint32_t rows = (m + mTiles - 1u) / mTiles;
        tileM = (rows + kRowAlignment - 1u) / kRowAlignment * kRowAlignment;
        aicUsed = aicFull;
        return;
    }
    uint32_t want = (nSplit > 1u) ? (mTiles * nSplit) : mTiles;
    aicUsed = (want < aicFull) ? want : aicFull;
    if (aicUsed == 0u) {
        aicUsed = 1u;
    }
}

uint64_t UserWorkspace(uint32_t aicNum, uint32_t h, uint32_t v, uint32_t elementBytes, uint32_t m, uint32_t nSplit)
{
    // Match the arch22 kernel workspace layout, including its padded M tile pitch.
    uint32_t nTiles = (v + kTileN - 1u) / kTileN;
    uint32_t mTiles = (m + kTileM - 1u) / kTileM;
    if (mTiles == 0u) {
        mTiles = 1u;
    }
    const bool shortV = (nTiles > 0u && nTiles <= kStages);
    const bool skipZFull = shortV; // rematZ (M==1) or logitAsZ (M>1)
    uint32_t vPad = skipZFull ? 0u : (((v + kTileN - 1u) / kTileN) * kTileN);
    uint32_t zStripes = (nSplit > 1u) ? mTiles : aicNum;
    // Reserve a private dH stripe for every active core, including extra V siblings.
    uint64_t dhStripes = static_cast<uint64_t>(aicNum) * kStages;
    uint64_t logit = static_cast<uint64_t>(aicNum) * kStages * kTileM * kTileN * sizeof(float);
    uint64_t dhAcc = dhStripes * kTileM * h;
    uint64_t partial = static_cast<uint64_t>(aicNum) * kStages * kPartialStride;
    uint64_t statePartial = (nSplit > 1u) ? (static_cast<uint64_t>(aicNum) * kTileM * 2u) : 0u;
    uint64_t zFull = static_cast<uint64_t>(zStripes) * kTileM * vPad * sizeof(float);
    uint64_t dZ = static_cast<uint64_t>(aicNum) * kStages * kTileM * kTileN * elementBytes;
    return ((logit + (dhAcc + partial + statePartial) * sizeof(float) + zFull + dZ) + 511u) &
           ~static_cast<uint64_t>(511);
}
} // namespace

static ge::graphStatus TilingChunkLoss(gert::TilingContext* context)
{
    auto hidden = context->GetInputShape(0);
    auto weight = context->GetInputShape(1);
    auto labels = context->GetInputShape(2);
    auto hiddenDesc = context->GetInputDesc(0);
    auto weightDesc = context->GetInputDesc(1);
    auto labelDesc = context->GetInputDesc(2);
    auto lossDesc = context->GetOutputDesc(0);
    auto maxDesc = context->GetOutputDesc(1);
    auto sumDesc = context->GetOutputDesc(2);
    auto dhDesc = context->GetOutputDesc(3);
    auto reportMissing = [&](const char* kind, const char* name) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "%s for %s is nullptr at Tiling", kind, name);
        return ge::GRAPH_FAILED;
    };
    if (hidden == nullptr) {
        return reportMissing("input shape", "hidden");
    }
    if (weight == nullptr) {
        return reportMissing("input shape", "weight");
    }
    if (labels == nullptr) {
        return reportMissing("input shape", "labels");
    }
    if (hiddenDesc == nullptr) {
        return reportMissing("input descriptor", "hidden");
    }
    if (weightDesc == nullptr) {
        return reportMissing("input descriptor", "weight");
    }
    if (labelDesc == nullptr) {
        return reportMissing("input descriptor", "labels");
    }
    if (lossDesc == nullptr) {
        return reportMissing("output descriptor", "loss");
    }
    if (maxDesc == nullptr) {
        return reportMissing("output descriptor", "max");
    }
    if (sumDesc == nullptr) {
        return reportMissing("output descriptor", "sum");
    }
    if (dhDesc == nullptr) {
        return reportMissing("output descriptor", "dH");
    }

    auto hDtype = hiddenDesc->GetDataType();
    auto wDtype = weightDesc->GetDataType();
    if ((hDtype != ge::DT_FLOAT16 && hDtype != ge::DT_BF16) || hDtype != wDtype) {
        std::string actual = ToString(hDtype) + ", " + ToString(wDtype);
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            context->GetNodeName(), "hidden, weight", actual.c_str(),
            "hidden and weight must both be float16 or bfloat16 and have the same dtype");
        return ge::GRAPH_FAILED;
    }
    if (labelDesc->GetDataType() != ge::DT_INT64) {
        OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "labels", ToString(labelDesc->GetDataType()).c_str(),
                                  "DT_INT64");
        return ge::GRAPH_FAILED;
    }
    if (lossDesc->GetDataType() != ge::DT_FLOAT || maxDesc->GetDataType() != ge::DT_FLOAT ||
        sumDesc->GetDataType() != ge::DT_FLOAT) {
        std::string actual = ToString(lossDesc->GetDataType()) + ", " + ToString(maxDesc->GetDataType()) + ", " +
                             ToString(sumDesc->GetDataType());
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context->GetNodeName(), "loss, max, sum", actual.c_str(),
                                               "loss/max/sum must be float32");
        return ge::GRAPH_FAILED;
    }
    if (dhDesc->GetDataType() != hDtype) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "dH", ToString(dhDesc->GetDataType()).c_str(),
                                              "dH dtype must match hidden");
        return ge::GRAPH_FAILED;
    }

    const auto* attrs = context->GetAttrs();
    if (attrs == nullptr) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "attrs is nullptr at Tiling");
        return ge::GRAPH_FAILED;
    }
    const float* alphaPtr = attrs->GetAttrPointer<float>(0);
    const int64_t* ignore = attrs->GetAttrPointer<int64_t>(1);
    if (ignore == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "ignore_index");
        return ge::GRAPH_FAILED;
    }
    const float alpha = (alphaPtr == nullptr) ? 1.0f : *alphaPtr;
    if (!std::isfinite(alpha) || alpha <= 0.0f) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "alpha", std::to_string(alpha).c_str(),
                                              "alpha must be finite and greater than 0");
        return ge::GRAPH_FAILED;
    }

    const auto& hShape = hidden->GetOriginShape();
    const auto& wShape = weight->GetOriginShape();
    const auto& lShape = labels->GetOriginShape();
    if (hShape.GetDimNum() != 2 || wShape.GetDimNum() != 2 || lShape.GetDimNum() != 1) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            context->GetNodeName(), "hidden, weight, labels",
            (std::to_string(hShape.GetDimNum()) + ", " + std::to_string(wShape.GetDimNum()) + ", " +
             std::to_string(lShape.GetDimNum()))
                .c_str(),
            "hidden must be 2D, weight must be 2D, labels must be 1D");
        return ge::GRAPH_FAILED;
    }
    const int64_t m64 = hShape.GetDim(0);
    const int64_t h64 = hShape.GetDim(1);
    const int64_t v64 = wShape.GetDim(0);
    const int64_t wh64 = wShape.GetDim(1);
    const int64_t lm64 = lShape.GetDim(0);
    // Tile counts, padded dimensions and tile ends use 32-bit arithmetic on the device.
    constexpr int64_t maxM = UINT32_MAX / kTileM * kTileM;
    constexpr int64_t maxH = UINT32_MAX / kTileH * kTileH;
    constexpr int64_t maxV = UINT32_MAX / kTileN * kTileN;
    if (m64 < 1 || h64 < 1 || v64 < 1 || m64 > maxM || h64 > maxH || v64 > maxV) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "hidden, weight",
                                               (ToString(hShape) + ", " + ToString(wShape)).c_str(),
                                               "M/H/V must be positive and fit in uint32 after rounding up to "
                                               "their tile sizes (128/256/256)");
        return ge::GRAPH_FAILED;
    }
    if (h64 != wh64 || m64 != lm64) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            context->GetNodeName(), "hidden, weight, labels",
            (ToString(hShape) + ", " + ToString(wShape) + ", " + ToString(lShape)).c_str(),
            "hidden.M must equal labels.M and hidden.H must equal weight.H");
        return ge::GRAPH_FAILED;
    }
    uint32_t m = static_cast<uint32_t>(m64);
    uint32_t h = static_cast<uint32_t>(h64);
    uint32_t v = static_cast<uint32_t>(v64);

    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "platformInfo is nullptr at Tiling");
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t aic = static_cast<uint32_t>(platform.GetCoreNumAic());
    if (aic == 0) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "aicNum must be > 0, got %u", aic);
        return ge::GRAPH_FAILED;
    }
    {
        constexpr uint64_t kNeedL1 = NsChunkLoss::kArch22L1Bytes;
        uint64_t l1Size = 0;
        uint64_t ubSize = 0;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size);
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
        if (l1Size < kNeedL1) {
            OP_LOGE_WITHOUT_REPORT(context->GetNodeName(),
                                   "platform L1 too small for ChunkLoss layout, l1=%llu need >=%llu (ub=%llu)",
                                   static_cast<unsigned long long>(l1Size), static_cast<unsigned long long>(kNeedL1),
                                   static_cast<unsigned long long>(ubSize));
            return ge::GRAPH_FAILED;
        }
    }
    uint32_t tileM = kTileM;
    uint32_t nSplit = 1u;
    uint32_t aicUsed = aic;
    SelectArch22CoreSplit(m, v, aic, tileM, nSplit, aicUsed);
    aic = aicUsed;

    ChunkLossTilingData data;
    data.set_m(m);
    data.set_h(h);
    data.set_v(v);
    data.set_aicNum(aic);
    data.set_nSplit(nSplit);
    data.set_deterministic(0u);
    data.set_tileM(tileM);
    data.set_alpha(alpha);
    data.set_ignoreIndex(*ignore);
    {
        void* syncAddr = nullptr;
        // Cube and vector cores use this address for cross-core flag signaling.
        if (aclrtGetHardwareSyncAddr(&syncAddr) == ACL_SUCCESS && syncAddr != nullptr) {
            data.set_syncBaseAddr(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(syncAddr)));
        } else {
            data.set_syncBaseAddr(0ull);
        }
    }

    auto* raw = context->GetRawTilingData();
    if (raw == nullptr) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "raw tiling data is nullptr at Tiling");
        return ge::GRAPH_FAILED;
    }
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    context->SetBlockDim(aic);
    // Kernel uses SyncAll; multi-stream requires BATCH_MODE_SCHEDULE.
    context->SetScheduleMode(kBatchModeSchedule);
    // Per-dtype opc binaries already select the kernel; keep key 0 so
    // BinaryGetFunctionByEntry matches the single entry in each .o.
    context->SetTilingKey(0);

    auto compile = context->GetCompileInfo<ChunkLossCompileInfo>();
    int64_t sys = compile == nullptr ? kDefaultSysWorkspace : compile->sysWorkspaceSize;
    if (sys <= 0) {
        sys = static_cast<int64_t>(platform.GetLibApiWorkSpaceSize());
    }
    uint32_t elemBytes = kFp16ElemBytes;
    size_t* workspace = context->GetWorkspaceSizes(1);
    if (workspace == nullptr) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "workspace sizes is nullptr at Tiling");
        return ge::GRAPH_FAILED;
    }
    workspace[0] = static_cast<size_t>(sys) + static_cast<size_t>(UserWorkspace(aic, h, v, elemBytes, m, nSplit));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseChunkLoss(gert::TilingParseContext* context)
{
    auto compile = context->GetCompiledInfo<ChunkLossCompileInfo>();
    if (compile == nullptr) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "compileInfo is nullptr at TilingParse");
        return ge::GRAPH_FAILED;
    }
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "platformInfo is nullptr at TilingParse");
        return ge::GRAPH_FAILED;
    }
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    // Do not cache platform core counts in CompileInfo; only store sys workspace size.
    compile->sysWorkspaceSize = static_cast<int64_t>(platform.GetLibApiWorkSpaceSize());
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ChunkLoss).Tiling(TilingChunkLoss).TilingParse<ChunkLossCompileInfo>(TilingParseChunkLoss);
} // namespace optiling
