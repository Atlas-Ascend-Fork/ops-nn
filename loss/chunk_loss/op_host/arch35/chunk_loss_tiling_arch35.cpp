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
 * \file chunk_loss_tiling_arch35.cpp
 * \brief ChunkLoss arch35 Host tiling 实现
 *
 * 根据 shape/确定性开关选择 tileM、nSplit、workspace，并写入 TilingData。
 */
#include <algorithm>
#include "chunk_loss_tiling.h"

#include <cmath>
#include <cstdint>
#include <string>

#include "log/log.h"
#include "error_util.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "util/math_util.h"

using namespace Ops::Base;

namespace optiling {
namespace {
constexpr uint32_t kTileMDefault = 128;
constexpr uint32_t kTileN = 256;
constexpr uint32_t kBatchModeSchedule = 1;
constexpr int64_t kDefaultSysWorkspace = 16 * 1024 * 1024;
constexpr uint32_t kStages = 2;
constexpr uint32_t kDzBanks = 3; // sync with arch35 common
constexpr uint32_t kPartialStride = 8;
// Keep in sync with op_kernel/arch35/chunk_loss_common_arch35.h UseCubePass2Dh.
constexpr uint64_t kCubeOnlyMV = 1000000ull;
constexpr uint32_t kCubePreferV = 8192u;
constexpr uint64_t kWorkspaceAlignMask = 511ull; // align user workspace to 512B
constexpr uint32_t kFp16ElemBytes = 2u;
constexpr uint32_t kDhWorkspaceAlign = 16u;
constexpr uint32_t kMinSafeTileRemainder = 16u;

inline bool HostUseCubePass2Dh(uint32_t m, uint32_t h, uint32_t v, uint32_t nSplit)
{
    if (nSplit > 1u) {
        return true;
    }
    // Keep binary classification on the vector path: rounding both dZ terms
    // before their weighted difference can dominate a near-zero dH.
    if (v >= kCubePreferV || (v >= kTileN && h >= 32u) || (h >= 128u && v > 2u)) {
        return true;
    }
    return static_cast<uint64_t>(m) * static_cast<uint64_t>(v) >= kCubeOnlyMV;
}

// Host mirror of arch35 SelectTileM (keep in sync with kernel).
uint32_t SelectTileM(uint32_t m, uint32_t aicNum, uint32_t v)
{
    if (aicNum == 0) {
        aicNum = 1;
    }
    const uint32_t cands[3] = {32u, 64u, 128u};
    uint32_t nTiles = v == 0 ? 0u : (v / kTileN + (v % kTileN != 0u));
    uint32_t best = kTileMDefault;
    uint32_t bestUsed = 0;
    bool foundUnit = false;
    for (uint32_t i = 0; i < 3; ++i) {
        uint32_t tm = cands[i];
        uint32_t mTiles = (m / tm + (m % tm != 0u));
        if (mTiles == 0) {
            mTiles = 1;
        }
        uint32_t used = mTiles < aicNum ? mTiles : aicNum;
        uint32_t maxPer = (mTiles + aicNum - 1u) / aicNum;
        if (maxPer != 1u) {
            continue;
        }
        // Prefer smaller TileM when core usage ties.
        if (!foundUnit || used > bestUsed || (used == bestUsed && tm < best)) {
            best = tm;
            bestUsed = used;
            foundUnit = true;
        }
    }
    constexpr uint32_t kAllowDoubleNTiles = 32u;
    if (foundUnit && bestUsed < aicNum && nTiles > 0u && nTiles <= kAllowDoubleNTiles) {
        for (uint32_t i = 0; i < 3; ++i) {
            uint32_t tm = cands[i];
            uint32_t mTiles = (m / tm + (m % tm != 0u));
            if (mTiles == 0) {
                mTiles = 1;
            }
            uint32_t used = mTiles < aicNum ? mTiles : aicNum;
            uint32_t maxPer = (mTiles + aicNum - 1u) / aicNum;
            if (maxPer > 2u) {
                continue;
            }
            if (used > bestUsed) {
                uint32_t gain = used - bestUsed;
                if (gain * 3u >= aicNum) {
                    best = tm;
                    bestUsed = used;
                }
            } else if (used == bestUsed && tm < best) {
                best = tm;
            }
        }
        return best;
    }
    if (foundUnit) {
        return best;
    }
    uint32_t bestMaxPer = 0xffffffffu;
    best = kTileMDefault;
    bestUsed = 0;
    for (uint32_t i = 0; i < 3; ++i) {
        uint32_t tm = cands[i];
        uint32_t mTiles = (m / tm + (m % tm != 0u));
        if (mTiles == 0) {
            mTiles = 1;
        }
        uint32_t used = mTiles < aicNum ? mTiles : aicNum;
        uint32_t maxPer = (mTiles + aicNum - 1u) / aicNum;
        if (used > bestUsed || (used == bestUsed && maxPer < bestMaxPer) ||
            (used == bestUsed && maxPer == bestMaxPer && tm > best)) {
            best = tm;
            bestUsed = used;
            bestMaxPer = maxPer;
        }
    }
    return best;
}

struct ScenarioCfg {
    uint32_t tileM = kTileMDefault;
    uint32_t nSplit = 1;
    bool l0cToUb = false;
};

// Host mirror of arch35 SelectScenario.
ScenarioCfg SelectScenario(uint32_t m, uint32_t v, uint32_t aicNum)
{
    ScenarioCfg cfg;
    if (aicNum == 0) {
        aicNum = 1;
    }
    uint32_t nTiles = (v / kTileN + (v % kTileN != 0u));
    uint32_t mTiles128 = (m / kTileMDefault + (m % kTileMDefault != 0u));
    if (mTiles128 == 0) {
        mTiles128 = 1;
    }
    cfg.tileM = SelectTileM(m, aicNum, v);
    cfg.nSplit = 1;
    cfg.l0cToUb = false;
    if (mTiles128 >= aicNum) {
        cfg.tileM = kTileMDefault;
        constexpr uint32_t kL0cMinMTiles = 28u;
        cfg.l0cToUb = (mTiles128 >= kL0cMinMTiles);
    } else {
        constexpr uint32_t kNSplitMinNTiles = 32u;
        constexpr uint32_t kLatencyMaxNTiles = 32u;
        constexpr uint32_t kShortMMaxSplit = 8u;
        if (nTiles > kNSplitMinNTiles) {
            uint32_t tm = kTileMDefault;
            constexpr uint32_t kTailTileM = 112u;
            const uint32_t tail = m % tm;
            const uint32_t altTail = m % kTailTileM;
            if (m > tm && tail > 0u && tail < kMinSafeTileRemainder &&
                (m / kTailTileM + (m % kTailTileM != 0u)) == (m / tm + (m % tm != 0u)) &&
                (altTail == 0u || altTail >= kMinSafeTileRemainder)) {
                tm = kTailTileM;
            }
            uint32_t mt = (m / tm + (m % tm != 0u));
            if (mt == 0) {
                mt = 1;
            }
            if (mt < aicNum) {
                uint32_t ns = aicNum / mt;
                if (ns >= 2u && nTiles >= ns) {
                    cfg.tileM = tm;
                    cfg.nSplit = ns;
                    return cfg;
                }
            }
        } else if (mTiles128 == 1u && nTiles <= kLatencyMaxNTiles) {
            uint32_t ns = aicNum;
            if (ns > kShortMMaxSplit) {
                ns = kShortMMaxSplit;
            }
            if (ns >= 2u && nTiles >= ns) {
                cfg.tileM = kTileMDefault;
                cfg.nSplit = ns;
                return cfg;
            }
        } else {
            if (mTiles128 >= (aicNum * 2u / 3u) && nTiles <= kLatencyMaxNTiles) {
                cfg.tileM = 112u;
            }
        }
    }
    {
        uint32_t rem = m % cfg.tileM;
        if (cfg.l0cToUb && m > cfg.tileM && rem != 0u && rem < kMinSafeTileRemainder) {
            cfg.l0cToUb = false;
        }
    }
    {
        const uint32_t cands[4] = {32u, 64u, 112u, 128u};
        uint32_t rem = m % cfg.tileM;
        if (rem != 0u && rem < kMinSafeTileRemainder) {
            for (uint32_t i = 0; i < 4; ++i) {
                uint32_t tm = cands[i];
                uint32_t r = m % tm;
                if (r == 0u || r >= kMinSafeTileRemainder) {
                    cfg.tileM = tm;
                    break;
                }
            }
        }
    }
    return cfg;
}

bool ComputeWorkspace(uint32_t aicNum, uint32_t h, uint32_t v, uint32_t elementBytes, uint32_t tileM, uint32_t m,
                      uint32_t nSplit, uint64_t sys, size_t& workspace)
{
    using WideSize = __uint128_t;
    // DhAcc: always per-core private stripes. ZFull: shared per m-tile under nSplit.
    const uint32_t mTiles = 1u + (m - 1u) / tileM;
    const uint32_t zStripes = nSplit > 1u ? mTiles : aicNum;
    // Pass1 logit ping-pong is fp32 (matches Cube L0C accumulate / online LSE).
    WideSize logit = static_cast<WideSize>(aicNum) * kStages * tileM * kTileN * sizeof(float);
    // Match DhWorkspaceStride: use H tiles if the FP32 DMA byte stride would overflow.
    constexpr uint32_t dhTileH = 256u;
    const uint64_t alignedH = (static_cast<uint64_t>(h) + kDhWorkspaceAlign - 1u) / kDhWorkspaceAlign *
                              kDhWorkspaceAlign;
    const uint64_t dhStride = alignedH > UINT32_MAX / sizeof(float) ? (alignedH + dhTileH - 1u) / dhTileH * dhTileH :
                                                                      alignedH;
    WideSize dhAcc = static_cast<WideSize>(aicNum) * tileM * dhStride * sizeof(float);
    WideSize partial = static_cast<WideSize>(aicNum) * kStages * kPartialStride * sizeof(float);
    WideSize statePartial = (nSplit > 1u) ? static_cast<WideSize>(aicNum) * tileM * 2u * sizeof(float) : 0;
    // Aligned large V stores FP16 exponentials and one FP32 maximum per row and tile.
    uint64_t vPad = ((static_cast<uint64_t>(v) + kTileN - 1u) / kTileN) * kTileN;
    const bool packed = v >= 65536u && v % kTileN == 0u;
    const WideSize zElements = static_cast<WideSize>(zStripes) * tileM * vPad;
    const WideSize zFull = packed ? zElements * sizeof(uint16_t) + zElements / kTileN * sizeof(float) :
                                    zElements * sizeof(float);
    // dZ workspace banks only when Cube Pass2 is selected.
    const bool cubePass2 = HostUseCubePass2Dh(m, h, v, nSplit);
    WideSize dZ = cubePass2 ? (static_cast<WideSize>(aicNum) * kDzBanks * tileM * kTileN * elementBytes) : 0u;
    // Products of 32-bit dimensions and the sum including the runtime prefix can exceed 64 bits.
    const WideSize total = logit + dhAcc + partial + statePartial + zFull + dZ;
    const WideSize aligned = (total + kWorkspaceAlignMask) & ~static_cast<WideSize>(kWorkspaceAlignMask);
    if (aligned + sys > SIZE_MAX) {
        return false;
    }
    workspace = static_cast<size_t>(aligned + sys);
    return true;
}
} // namespace

static ge::graphStatus TilingChunkLoss(gert::TilingContext* context)
{
    // A missing node also makes GetNodeName() unavailable to the parameter error macros.
    if (context == nullptr || context->GetComputeNodeInfo() == nullptr) {
        return ReportTilingExecutionFailure("ChunkLoss", "Missing tiling context or compute node information");
    }
    auto hidden = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_INVALID_INPUT(context, hidden, "hidden");
    auto weight = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_INVALID_INPUT(context, weight, "weight");
    auto labels = context->GetInputShape(2);
    OP_CHECK_NULL_WITH_INVALID_INPUT(context, labels, "labels");

    auto hiddenDesc = context->GetInputDesc(0);
    OP_CHECK_NULL_WITH_INVALID_INPUT(context, hiddenDesc, "hidden");
    auto weightDesc = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_INVALID_INPUT(context, weightDesc, "weight");
    auto labelDesc = context->GetInputDesc(2);
    OP_CHECK_NULL_WITH_INVALID_INPUT(context, labelDesc, "labels");
    auto lossDesc = context->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_INVALID_INPUT(context, lossDesc, "loss");
    auto maxDesc = context->GetOutputDesc(1);
    OP_CHECK_NULL_WITH_INVALID_INPUT(context, maxDesc, "max");
    auto sumDesc = context->GetOutputDesc(2);
    OP_CHECK_NULL_WITH_INVALID_INPUT(context, sumDesc, "sum");
    auto dhDesc = context->GetOutputDesc(3);
    OP_CHECK_NULL_WITH_INVALID_INPUT(context, dhDesc, "dH");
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
    OP_CHECK_NULL_EXEC_FAILURE(context, attrs, "attrs is nullptr at Tiling");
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
    // Tiling stores the original dimensions. Aligned counts are computed separately.
    if (m64 < 1 || h64 < 1 || v64 < 1 || m64 > UINT32_MAX || h64 > UINT32_MAX || v64 > UINT32_MAX) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "hidden, weight",
                                               (ToString(hShape) + ", " + ToString(wShape)).c_str(),
                                               "Positive M/H/V must fit the tiling data fields");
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
    OP_CHECK_NULL_EXEC_FAILURE(context, platformInfo, "platformInfo is nullptr at Tiling");
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t aic = static_cast<uint32_t>(platform.GetCoreNumAic());
    if (aic == 0) {
        return ReportTilingExecutionFailure(context->GetNodeName(), "ChunkLoss tiling requires at least one AIC");
    }
    {
        // Validate on-chip capacity vs Kernel layout constants (DAV_3510 defaults).
        constexpr uint64_t kNeedUb = 248ull * 1024ull;
        constexpr uint64_t kNeedL1 = 512ull * 1024ull;
        uint64_t ubSize = 0;
        uint64_t l1Size = 0;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size);
        if (ubSize < kNeedUb || l1Size < kNeedL1) {
            return ReportTilingExecutionFailure(
                context->GetNodeName(), "ChunkLoss tiling needs L1 >= " + std::to_string(kNeedL1) +
                                            ", got L1=" + std::to_string(l1Size) + ", UB=" + std::to_string(ubSize) +
                                            " (required UB >= " + std::to_string(kNeedUb) + ")");
        }
    }
    // Use available Cube cores for split-V. Preserve the established large-M schedule.
    constexpr uint32_t kLargeMCoreCap = 28u;
    constexpr uint32_t kMinNTilesForSplit = 32u;
    const uint32_t nTilesV = (v / kTileN + (v % kTileN != 0u));
    // Large K makes the two matmuls dominate the cost of a split-V reduction.
    constexpr uint32_t kWideHidden = 1024u;
    const bool splitWide = (h >= kWideHidden && nTilesV >= 8u && nTilesV <= kMinNTilesForSplit) ||
                           (m < kTileMDefault && nTilesV >= kMinNTilesForSplit && nTilesV <= aic);
    if (!splitWide && aic > kLargeMCoreCap &&
        (m > (kLargeMCoreCap - 1u) * kTileMDefault || nTilesV <= kMinNTilesForSplit)) {
        aic = kLargeMCoreCap;
    }
    const uint32_t aicFull = aic;
    ScenarioCfg scen = SelectScenario(m, v, aic);
    uint32_t tileM = scen.tileM;
    uint32_t nSplit = scen.nSplit < 1u ? 1u : scen.nSplit;
    uint32_t mTiles = 1u + (m - 1u) / tileM;
    const uint32_t mTiles128 = 1u + (m - 1u) / kTileMDefault;
    // Keep the existing single-split schedule for short M and small V.
    constexpr uint32_t kShortMNsplitMinN = 8u;
    const bool remVKeepGm = (nSplit <= 1u && nTilesV > 1u && mTiles128 < aicFull &&
                             ((v % kTileN) != 0u || mTiles128 <= 1u));
    const bool shortMSmallV = (nSplit > 1u && mTiles128 <= 1u && nTilesV >= kShortMNsplitMinN &&
                               nTilesV <= kMinNTilesForSplit);
    if (remVKeepGm || shortMSmallV) {
        nSplit = 1u;
        scen.l0cToUb = false;
    }
    // VecDh requires nSplit==1; align with UseCubePass2Dh.
    if (!HostUseCubePass2Dh(m, h, v, nSplit)) {
        nSplit = 1u;
        scen.l0cToUb = false;
    }
    if (splitWide && mTiles128 <= aicFull / 2u && (m % kTileMDefault == 0u || m <= kTileMDefault)) {
        tileM = kTileMDefault;
        mTiles = mTiles128;
        nSplit = std::min(nTilesV, aicFull / mTiles);
    }
    const uint32_t want = (nSplit > 1u) ? (mTiles * nSplit) : mTiles;
    const uint32_t tailM = m % tileM;
    // Give spare cores to full M tiles when the last M tile already has less work.
    const bool splitFullTiles = nSplit > 1u && mTiles > 1u && tailM > 0u && tailM <= tileM / 2u && nTilesV > nSplit &&
                                aic > want && aic - want < mTiles;
    if (aic > want && !splitFullTiles) {
        aic = want;
    }
    if (aic == 0) {
        return ReportTilingExecutionFailure(context->GetNodeName(), "No AIC selected after tiling");
    }

    ChunkLossTilingData data;
    data.set_m(m);
    data.set_h(h);
    data.set_v(v);
    data.set_aicNum(aic);
    data.set_nSplit(nSplit);
    data.set_deterministic(context->GetDeterministic() != 0 ? 1u : 0u);
    data.set_tileM(tileM);
    data.set_alpha(alpha);
    data.set_ignoreIndex(*ignore);
    auto* raw = context->GetRawTilingData();
    OP_CHECK_NULL_EXEC_FAILURE(context, raw, "raw tiling data is nullptr at Tiling");
    if (raw->GetData() == nullptr || raw->GetCapacity() < data.GetDataSize()) {
        return ReportTilingExecutionFailure(
            context->GetNodeName(), "Invalid ChunkLoss tiling buffer, required=" + std::to_string(data.GetDataSize()) +
                                        ", capacity=" + std::to_string(raw->GetCapacity()));
    }
    data.SaveToBuffer(raw->GetData(), raw->GetCapacity());
    raw->SetDataSize(data.GetDataSize());
    context->SetBlockDim(aic);
    // SyncAll needs BATCH_MODE_SCHEDULE. FFTS base is written by runtime at launch,
    // same as other mix operators; do not query it or call SetSyncBaseAddr.
    context->SetScheduleMode(kBatchModeSchedule);
    // Per-dtype .o (fp16/bf16) each only registers tilingKey 0; dtype is selected by binary.
    context->SetTilingKey(0);

    auto compile = context->GetCompileInfo<ChunkLossCompileInfo>();
    int64_t sys = compile == nullptr ? kDefaultSysWorkspace : compile->sysWorkspaceSize;
    if (sys <= 0) {
        sys = static_cast<int64_t>(platform.GetLibApiWorkSpaceSize());
    }
    uint32_t elemBytes = kFp16ElemBytes;
    size_t* workspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_EXEC_FAILURE(context, workspace, "workspace sizes is nullptr at Tiling");
    // GetUserWorkspace skips the runtime-reserved prefix before the kernel's buffers.
    if (!ComputeWorkspace(aic, h, v, elemBytes, tileM, m, nSplit, static_cast<uint64_t>(sys), workspace[0])) {
        return ReportTilingExecutionFailure(context->GetNodeName(), "ChunkLoss workspace size overflow");
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseChunkLoss(gert::TilingParseContext* context)
{
    if (context == nullptr) {
        return ReportTilingExecutionFailure("ChunkLoss", "Missing tiling parse context");
    }
    auto compile = context->GetCompiledInfo<ChunkLossCompileInfo>();
    if (compile == nullptr) {
        return ReportTilingExecutionFailure("ChunkLoss", "Missing compile info at TilingParse");
    }
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        return ReportTilingExecutionFailure("ChunkLoss", "Missing platform info at TilingParse");
    }
    auto platform = platform_ascendc::PlatformAscendC(platformInfo);
    // Do not cache platform core counts in CompileInfo; only store sys workspace size.
    compile->sysWorkspaceSize = static_cast<int64_t>(platform.GetLibApiWorkSpaceSize());
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(ChunkLoss).Tiling(TilingChunkLoss).TilingParse<ChunkLossCompileInfo>(TilingParseChunkLoss);
} // namespace optiling
