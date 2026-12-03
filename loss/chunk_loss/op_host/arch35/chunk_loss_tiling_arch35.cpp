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
#include "chunk_loss_tiling.h"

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

inline bool HostUseCubePass2Dh(uint32_t m, uint32_t v, uint32_t nSplit)
{
    if (nSplit > 1u) {
        return true;
    }
    if (v >= kCubePreferV) {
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
    uint32_t nTiles = v == 0 ? 0u : (v + kTileN - 1u) / kTileN;
    uint32_t best = kTileMDefault;
    uint32_t bestUsed = 0;
    bool foundUnit = false;
    for (uint32_t i = 0; i < 3; ++i) {
        uint32_t tm = cands[i];
        uint32_t mTiles = (m + tm - 1u) / tm;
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
            uint32_t mTiles = (m + tm - 1u) / tm;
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
        uint32_t mTiles = (m + tm - 1u) / tm;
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
    uint32_t nTiles = (v + kTileN - 1u) / kTileN;
    uint32_t mTiles128 = (m + kTileMDefault - 1u) / kTileMDefault;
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
                (m + kTailTileM - 1u) / kTailTileM == (m + tm - 1u) / tm &&
                (altTail == 0u || altTail >= kMinSafeTileRemainder)) {
                tm = kTailTileM;
            }
            uint32_t mt = (m + tm - 1u) / tm;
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

uint64_t UserWorkspace(uint32_t aicNum, uint32_t h, uint32_t v, uint32_t elementBytes, uint32_t tileM, uint32_t m,
                       uint32_t nSplit)
{
    // DhAcc: always per-core private stripes. ZFull: shared per m-tile under nSplit.
    const uint32_t mTiles = 1u + (m - 1u) / tileM;
    const uint32_t zStripes = nSplit > 1u ? mTiles : aicNum;
    // Pass1 logit ping-pong is fp32 (matches Cube L0C accumulate / online LSE).
    uint64_t logit = static_cast<uint64_t>(aicNum) * kStages * tileM * kTileN * sizeof(float);
    const uint64_t dhStride = (static_cast<uint64_t>(h) + kDhWorkspaceAlign - 1u) / kDhWorkspaceAlign *
                              kDhWorkspaceAlign;
    uint64_t dhAcc = static_cast<uint64_t>(aicNum) * tileM * dhStride * sizeof(float);
    uint64_t partial = static_cast<uint64_t>(aicNum) * kStages * kPartialStride * sizeof(float);
    uint64_t statePartial = (nSplit > 1u) ? static_cast<uint64_t>(aicNum) * tileM * 2u * sizeof(float) : 0;
    // Aligned large V stores FP16 exponentials and one FP32 maximum per row and tile.
    uint32_t vPad = ((v + kTileN - 1u) / kTileN) * kTileN;
    const bool packed = v >= 65536u && v % kTileN == 0u;
    const uint64_t zElements = static_cast<uint64_t>(zStripes) * tileM * vPad;
    const uint64_t zFull = packed ? zElements * sizeof(uint16_t) + zElements / kTileN * sizeof(float) :
                                    zElements * sizeof(float);
    // dZ workspace banks only when Cube Pass2 is selected.
    const bool cubePass2 = HostUseCubePass2Dh(m, v, nSplit);
    uint64_t dZ = cubePass2 ? (static_cast<uint64_t>(aicNum) * kDzBanks * tileM * kTileN * elementBytes) : 0u;
    return ((logit + dhAcc + partial + statePartial + zFull + dZ) + kWorkspaceAlignMask) & ~kWorkspaceAlignMask;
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
    auto reportNull = [&](const char* name) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), name);
        return ge::GRAPH_FAILED;
    };
    if (hidden == nullptr) {
        return reportNull("hidden");
    }
    if (weight == nullptr) {
        return reportNull("weight");
    }
    if (labels == nullptr) {
        return reportNull("labels");
    }
    if (hiddenDesc == nullptr) {
        return reportNull("hidden");
    }
    if (weightDesc == nullptr) {
        return reportNull("weight");
    }
    if (labelDesc == nullptr) {
        return reportNull("labels");
    }
    if (lossDesc == nullptr) {
        return reportNull("loss");
    }
    if (maxDesc == nullptr) {
        return reportNull("max");
    }
    if (sumDesc == nullptr) {
        return reportNull("sum");
    }
    if (dhDesc == nullptr) {
        return reportNull("dH");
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
    const int64_t u32Max = static_cast<int64_t>(UINT32_MAX);
    if (m64 < 1 || h64 < 1 || v64 < 1 || m64 > u32Max || h64 > u32Max || v64 > u32Max) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), "hidden, weight",
                                               (ToString(hShape) + ", " + ToString(wShape)).c_str(),
                                               "M/H/V must satisfy 1 <= dim <= UINT32_MAX");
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
        // Validate on-chip capacity vs Kernel layout constants (DAV_3510 defaults).
        constexpr uint64_t kNeedUb = 248ull * 1024ull;
        constexpr uint64_t kNeedL1 = 512ull * 1024ull;
        uint64_t ubSize = 0;
        uint64_t l1Size = 0;
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
        platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size);
        if (ubSize < kNeedUb || l1Size < kNeedL1) {
            OP_LOGE_WITHOUT_REPORT(
                context->GetNodeName(),
                "platform UB/L1 too small for ChunkLoss layout, ub=%llu l1=%llu need ub>=%llu l1>=%llu",
                static_cast<unsigned long long>(ubSize), static_cast<unsigned long long>(l1Size),
                static_cast<unsigned long long>(kNeedUb), static_cast<unsigned long long>(kNeedL1));
            return ge::GRAPH_FAILED;
        }
    }
    // Use available Cube cores for split-V. Preserve the established large-M schedule.
    constexpr uint32_t kLargeMCoreCap = 28u;
    constexpr uint32_t kMinNTilesForSplit = 32u;
    const uint32_t nTilesV = (v + kTileN - 1u) / kTileN;
    if (aic > kLargeMCoreCap && (m > (kLargeMCoreCap - 1u) * kTileMDefault || nTilesV <= kMinNTilesForSplit)) {
        aic = kLargeMCoreCap;
    }
    const uint32_t aicFull = aic;
    ScenarioCfg scen = SelectScenario(m, v, aic);
    uint32_t tileM = scen.tileM;
    uint32_t nSplit = scen.nSplit < 1u ? 1u : scen.nSplit;
    const uint32_t mTiles = 1u + (m - 1u) / tileM;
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
    if (!HostUseCubePass2Dh(m, v, nSplit)) {
        nSplit = 1u;
        scen.l0cToUb = false;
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
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "aicNum became 0 after capping");
        return ge::GRAPH_FAILED;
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
    {
        void* syncAddr = nullptr;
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
    // Per-dtype .o (fp16/bf16) each only registers tilingKey 0; dtype is selected by binary.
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
    // GetUserWorkspace skips the runtime-reserved prefix before the kernel's buffers.
    workspace[0] = static_cast<size_t>(sys) +
                   static_cast<size_t>(UserWorkspace(aic, h, v, elemBytes, tileM, m, nSplit));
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
