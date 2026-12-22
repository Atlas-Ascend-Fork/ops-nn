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
 * \file lrn_tiling.cpp
 * \brief LRN host tiling: shape/attr validation, blockDim (pure-vector
 *        grid-stride launch = min(aivNum, total_tasks)), tiling data fill,
 *        tiling key and the system workspace sizing.
 */

#include <algorithm>
#include <cstdint>
#include <string>

#include "lrn_tiling.h"
#include "error_util.h"
#include "log/log.h"
#include "op_host/tiling_util.h"
#include "op_common/op_host/util/math_util.h"
// PyPTO 生成的头文件（顺序：tilingkey在前，tiling在后），路径由 pypto_include_tiling_gen() 注入
#include "LRNTilingKey_tilingkey.h"
#include "LRNTiling_tiling.h"

using namespace ge;

namespace optiling {

namespace {
// Shared kernel constants (must match op_kernel/lrn.py). The tile
// geometry rides the TilingKey (LRNTilingKey in op_kernel/lrn.py): the
// host mirrors the candidate sets below, picks one per launch, packs it
// with GET_TPL_TILING_KEY and the build enumerates one kernel instance
// per (key, datatype) combination with tile shapes / UB address map
// folded from c_ext = CChunk + 2*RTier. The feasibility check below and
// the baked address map are therefore same-source same-tier.
constexpr int64_t LRN_R_MAX = 48; // depth_radius contract upper bound
// hw_tile: fixed at the a5 VF register width — 256B per vector register,
// 2B per fp16 element -> 128 lanes per tile row.
constexpr int64_t LRN_HW_TILE = 128;
// c_chunk: CChunk key candidate (output-channel rows per task) — a
// scheduling choice, NOT a UB maximization: more (smaller) tasks split
// better across cores (multi-core first) instead of filling the UB per
// task.
constexpr int64_t LRN_C_CHUNK = 64;
// RTier key candidates: the smallest candidate >= the ACTUAL
// depth_radius selects the instance, so the baked x-slot reservation
// (c_chunk + 2*tier rows) shrinks with the real window instead of the
// worst case (2*LRN_R_MAX). Mirrors RTier in op_kernel/lrn.py.
constexpr int64_t LRN_R_TIERS[] = {0, 1, 2, 4, 8, 16, 32, 48};
constexpr int64_t LRN_R_TIER_COUNT = 8;
// TaskMode key candidates (op_kernel/lrn.py LRN_MODE_*): CHUNK keeps the
// per-image channel-chunk decomposition with halo rows (C > CChunk);
// BATCH batches NB whole images per task (C <= CChunk, no halo rows);
// BATCH_WHOLE additionally shares the whole-image window sum across the
// image's rows (valid iff r >= C-1 — every row's clipped window IS the
// whole image; same summands, same ascending order, so bit-exact).
constexpr int64_t LRN_MODE_CHUNK = 0;
constexpr int64_t LRN_MODE_BATCH = 1;
constexpr int64_t LRN_MODE_BATCH_WHOLE = 2;
// NHWC (op_kernel/lrn.py LRN_MODE_NHWC): the reduction window runs along the
// CONTIGUOUS channel (last) axis, one task = one (position, channel block).
constexpr int64_t LRN_MODE_NHWC = 3;
// Small-C packed NHWC (C in {8,16,32}); same literals as op_kernel/lrn.py.
constexpr int64_t LRN_MODE_NHWC_PACK = 4;
constexpr int64_t LRN_NHWC_PACK_ROWS = 16;
constexpr int64_t LRN_PACK_W = 64;
// NHWC batches up to this many positions per task; the kernel TileType reserves
// [LRN_NHWC_POS_MAX, tileW] rows (same literal in op_kernel/lrn.py). The per-
// launch nb (= positions per task) never exceeds it.
constexpr int64_t LRN_NHWC_POS_MAX = 64;
constexpr uint32_t LRN_IDX_OF_X = 0;
// Element widths of the two dtype specializations (bytes).
constexpr int64_t LRN_FP16_BYTES_PER_ELEM = 2;
constexpr int64_t LRN_FP32_BYTES_PER_ELEM = 4;
// UB span factors per dtype combo:
//   fp32 combo: x32 rotating x2 + y32 rotating x2, all 4 B/elem;
//   fp16 combo: x16 rotating x2 + y16 rotating x2 at 2 B/elem plus one
//               resident y32 staging slot at 4 B/elem.
constexpr int64_t LRN_X_TILE_SLOTS = 2;
constexpr int64_t LRN_Y_ROT_SLOTS = 2;
constexpr int64_t LRN_Y32_RESIDENT_SLOTS = 1;
constexpr int64_t LRN_HALO_SIDES = 2;  // halo rows above + below the chunk
constexpr int64_t LRN_X_RANK_NCHW = 4; // N, C, H, W
// Attr indices — fixed declaration order in lrn_def.cpp.
constexpr uint32_t LRN_ATTR_DEPTH_RADIUS = 0;
constexpr uint32_t LRN_ATTR_BIAS = 1;
constexpr uint32_t LRN_ATTR_ALPHA = 2;
constexpr uint32_t LRN_ATTR_BETA = 3;
constexpr uint32_t LRN_ATTR_NORM_REGION = 4;
constexpr uint32_t LRN_ATTR_DATA_FORMAT = 5;
constexpr int64_t LRN_DEFAULT_DEPTH_RADIUS = 5;
constexpr float LRN_DEFAULT_BIAS = 1.0f;
constexpr float LRN_DEFAULT_ALPHA = 1.0f;
constexpr float LRN_DEFAULT_BETA = 0.5f;
constexpr const char* LRN_DEFAULT_NORM_REGION = "ACROSS_CHANNELS";
constexpr const char* LRN_DEFAULT_DATA_FORMAT = "NCHW";
// int64_t 乘法溢出守卫：维度累乘之前调用，入参均为非负数。
bool LRNIsMulOverflow(int64_t lhs, int64_t rhs) { return lhs != 0 && rhs != 0 && lhs > INT64_MAX / rhs; }
// 属性容器为空时与同仓库兄弟算子一致，按“全部属性未设置”处理，逐项回退原型默认值。
template <typename T>
const T* LRNGetOptionalAttr(const gert::RuntimeAttrs* attrs, size_t attrIndex)
{
    return attrs != nullptr ? attrs->GetAttrPointer<T>(attrIndex) : nullptr;
}
} // namespace

static ge::graphStatus LRNTilingFunc(gert::TilingContext* context)
{
    auto platformInfo = context->GetPlatformInfo();
    OPS_CHECK_NULL_WITH_CONTEXT(context, platformInfo);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    uint32_t aivNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(aivNum == 0, OP_LOGE(context->GetNodeName(), "num of AIV core obtained is 0."),
                return ge::GRAPH_FAILED);

    if (!Ops::NN::OpTiling::IsRegbaseSocVersion(context)) {
        OP_LOGE(context->GetNodeName(), "SOC Version is not support.");
        return ge::GRAPH_FAILED;
    }

    // ---- tile values (same-literal mirrors of the TilingKey candidates;
    //      see the constants block for provenance) ----
    // hw_tile is fixed at LRN_HW_TILE. c_chunk is the design-frozen scheduling constant. The
    // packed-key membership validation below (GET_TPL_TILING_KEY ->
    // INVALID_TILING_KEY) doubles as the cross-side consistency guard: a
    // one-sided edit of either literal fails the launch closed instead of
    // selecting a mismatched kernel instance.
    const int64_t hwTile = LRN_HW_TILE; // fp16 lanes per tile row
    // c_chunk: its UB feasibility (per tier and dtype) is checked below.
    const int64_t cChunk = LRN_C_CHUNK;

    // Runtime UB size (for the feasibility check below; not a table).
    uint64_t ubSize = 0;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize == 0, OP_LOGE(context->GetNodeName(), "UB size obtained from platform is 0."),
                return ge::GRAPH_FAILED);

    size_t* workSpaces = context->GetWorkspaceSizes(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context, workSpaces);

    // ---- shape: x must be 4-D (NCHW or NHWC per data_format; no per-axis
    //      engineering-envelope bounds — the task decomposition is
    //      shape-agnostic) ----
    auto xShape = context->GetInputShape(LRN_IDX_OF_X);
    OPS_CHECK_NULL_WITH_CONTEXT(context, xShape);
    OP_TILING_CHECK(xShape->GetStorageShape().GetDimNum() != LRN_X_RANK_NCHW,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), "x",
                                                 std::to_string(xShape->GetStorageShape().GetDimNum()).c_str(), "4"),
                    return ge::GRAPH_FAILED);

    auto xDesc = context->GetInputDesc(LRN_IDX_OF_X);
    OPS_CHECK_NULL_WITH_CONTEXT(context, xDesc);
    const ge::DataType xDtype = xDesc->GetDataType();
    OP_TILING_CHECK(xDtype != ge::DT_FLOAT16 && xDtype != ge::DT_FLOAT,
                    OP_LOGE_FOR_INVALID_DTYPE(context->GetNodeName(), "x", Ops::Base::ToString(xDtype).c_str(),
                                              "DT_FLOAT16 or DT_FLOAT"),
                    return ge::GRAPH_FAILED);

    // ---- attrs (declaration order: depth_radius, bias, alpha, beta, norm_region, data_format) ----
    const auto attrs = context->GetAttrs();

    const char* dataFormatPtr = LRNGetOptionalAttr<char>(attrs, LRN_ATTR_DATA_FORMAT);
    const char* dataFormatRaw = dataFormatPtr;
    if (dataFormatRaw == nullptr) {
        OP_LOGD(context->GetNodeName(), "data_format attr is unset; use op-def default %s.", LRN_DEFAULT_DATA_FORMAT);
        dataFormatRaw = LRN_DEFAULT_DATA_FORMAT;
    }
    const std::string dataFormat(dataFormatRaw);
    OP_TILING_CHECK(dataFormat != "NCHW" && dataFormat != "NHWC",
                    OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "data_format", dataFormatRaw, "NCHW or NHWC"),
                    return ge::GRAPH_FAILED);
    const bool isNhwc = (dataFormat == "NHWC");

    const int64_t* depthRadiusPtr = LRNGetOptionalAttr<int64_t>(attrs, LRN_ATTR_DEPTH_RADIUS);
    const int64_t depthRadius = (depthRadiusPtr != nullptr) ? *depthRadiusPtr : LRN_DEFAULT_DEPTH_RADIUS;
    if (depthRadiusPtr == nullptr) {
        OP_LOGD(context->GetNodeName(), "depth_radius attr is unset; use op-def default %ld.",
                static_cast<long>(LRN_DEFAULT_DEPTH_RADIUS));
    }
    OP_TILING_CHECK(depthRadius < 0 || depthRadius > LRN_R_MAX,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        context->GetNodeName(), "depth_radius", std::to_string(depthRadius).c_str(),
                        ("depth_radius should be in range [0, " + std::to_string(LRN_R_MAX) + "]").c_str()),
                    return ge::GRAPH_FAILED);

    const float* biasPtr = LRNGetOptionalAttr<float>(attrs, LRN_ATTR_BIAS);
    const float bias = (biasPtr != nullptr) ? *biasPtr : LRN_DEFAULT_BIAS;
    if (biasPtr == nullptr) {
        OP_LOGD(context->GetNodeName(), "bias attr is unset; use op-def default %f.",
                static_cast<double>(LRN_DEFAULT_BIAS));
    }
    OP_TILING_CHECK(bias <= 0.0f,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "bias", std::to_string(bias).c_str(),
                                                          "bias should be greater than 0 (norm > 0)"),
                    return ge::GRAPH_FAILED);

    const float* alphaPtr = LRNGetOptionalAttr<float>(attrs, LRN_ATTR_ALPHA);
    const float alpha = (alphaPtr != nullptr) ? *alphaPtr : LRN_DEFAULT_ALPHA;
    if (alphaPtr == nullptr) {
        OP_LOGD(context->GetNodeName(), "alpha attr is unset; use op-def default %f.",
                static_cast<double>(LRN_DEFAULT_ALPHA));
    }
    OP_TILING_CHECK(
        alpha <= 0.0f,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "alpha", std::to_string(alpha).c_str(),
                                              "alpha should be greater than 0"),
        return ge::GRAPH_FAILED);

    const float* betaPtr = LRNGetOptionalAttr<float>(attrs, LRN_ATTR_BETA);
    const float beta = (betaPtr != nullptr) ? *betaPtr : LRN_DEFAULT_BETA;
    if (betaPtr == nullptr) {
        OP_LOGD(context->GetNodeName(), "beta attr is unset; use op-def default %f.",
                static_cast<double>(LRN_DEFAULT_BETA));
    }

    const char* normRegionPtr = LRNGetOptionalAttr<char>(attrs, LRN_ATTR_NORM_REGION);
    const char* normRegionRaw = normRegionPtr != nullptr ? normRegionPtr : LRN_DEFAULT_NORM_REGION;
    if (normRegionPtr == nullptr) {
        OP_LOGD(context->GetNodeName(), "norm_region attr is unset; use op-def default %s.", LRN_DEFAULT_NORM_REGION);
    }
    OP_TILING_CHECK(std::string(normRegionRaw) != "ACROSS_CHANNELS",
                    OP_LOGE_FOR_INVALID_VALUE(context->GetNodeName(), "norm_region", normRegionRaw, "ACROSS_CHANNELS"),
                    return ge::GRAPH_FAILED);

    // ---- shape dims, mapped per data_format ----
    // NCHW: x = [N, C, H, W]; NHWC: x = [N, H, W, C] (C is the reduction axis).
    // hwSize is always H*W (spatial extent); N*H*W is the NHWC position count.
    int64_t nSize = 0;
    int64_t cSize = 0;
    int64_t hSize = 0;
    int64_t wSize = 0;
    if (isNhwc) {
        nSize = xShape->GetStorageShape().GetDim(0);
        hSize = xShape->GetStorageShape().GetDim(1);
        wSize = xShape->GetStorageShape().GetDim(2);
        cSize = xShape->GetStorageShape().GetDim(3);
    } else {
        nSize = xShape->GetStorageShape().GetDim(0);
        cSize = xShape->GetStorageShape().GetDim(1);
        hSize = xShape->GetStorageShape().GetDim(2);
        wSize = xShape->GetStorageShape().GetDim(3);
    }
    OP_TILING_CHECK(nSize < 0 || cSize < 0 || hSize < 0 || wSize < 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        context->GetNodeName(), "x", Ops::Base::ToString(xShape->GetStorageShape()),
                        "dims of x must be non-negative when tiling, unknown dims are not allowed"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(LRNIsMulOverflow(hSize, wSize),
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "x",
                                                          Ops::Base::ToString(xShape->GetStorageShape()),
                                                          "H * W exceeds the int64_t range"),
                    return ge::GRAPH_FAILED);
    const int64_t hwSize = hSize * wSize;
    OP_TILING_CHECK(LRNIsMulOverflow(nSize, hwSize),
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), "x",
                                                          Ops::Base::ToString(xShape->GetStorageShape()),
                                                          "N * H * W exceeds the int64_t range"),
                    return ge::GRAPH_FAILED);
    const int64_t nhwSize = nSize * hwSize;

    // ---- TaskMode + RTier selection + per-(mode, tier, dtype) UB feasibility ----
    // NCHW mode: C <= cChunk -> BATCH (whole images per task, interior windows,
    // no halo rows); BATCH_WHOLE when additionally r >= C-1 (every row's
    // clipped window IS the whole image — the shared sum is bit-exact vs
    // the per-row loop). C > cChunk -> CHUNK (per-image chunks + halo).
    // C == 0 (empty tensor) stays CHUNK so the NB arithmetic never divides
    // by zero; empty shapes collapse to totalTasks = 0 either way.
    // NHWC mode: the window runs along the contiguous channel axis; one task
    // per (position, channel block) with a channel halo of depth_radius, so
    // the RTier ladder (smallest candidate >= the ACTUAL depth_radius) applies
    // to the channel-block width just like CHUNK.
    // tier: CHUNK/NHWC use the ladder; the BATCH modes load no halo rows, so
    // their x tile is exactly c_chunk rows -> tier 0. The selected key instance
    // bakes c_ext = cChunk + 2*tier (NCHW) or tileW = align16(cChunk + 2*tier)
    // (NHWC) into its tile shapes and UB address map, so the check below (the
    // exact span of that instance's address table for the active dtype) is
    // necessary AND sufficient — same-source same-tier as the baked map.
    //   NCHW fp32 span = (2*c_ext + 2*c_chunk) * hw_tile * 4
    //   NCHW fp16 span = (2*c_ext*2 + 1*c_chunk*4 + 2*c_chunk*2) * hw_tile
    //   NHWC fp32 span = (tileW + c_chunk) * 4
    //   NHWC fp16 span = tileW*(2+4) + c_chunk*(4+2)
    // On a5 the worst NCHW tier (48) spans 229376B (fp32) / 147456B (fp16) and
    // the worst NHWC tier is far smaller, all <= 253952B, so every tier is
    // admitted and this check never fires.
    int64_t taskMode = LRN_MODE_CHUNK;
    int64_t rTier = 0;
    if (isNhwc) {
        // Small-C packed NHWC: C in {8,16,32} packs 64//C positions per
        // 64-lane row so the chain runs at full width (the kernel's log2(C)
        // lane-split covers exactly these three values).
        const bool packMode = (cSize == 8) || (cSize == 16) || (cSize == 32);
        if (packMode) {
            taskMode = LRN_MODE_NHWC_PACK;
            rTier = 0; // no channel halo: single channel block, live = C
        } else {
            taskMode = LRN_MODE_NHWC;
            for (int64_t i = 0; i < LRN_R_TIER_COUNT; i++) {
                if (LRN_R_TIERS[i] >= depthRadius) {
                    rTier = LRN_R_TIERS[i];
                    break;
                }
            }
            OP_CHECK_IF(rTier < 0,
                        OP_LOGE(context->GetNodeName(), "no RTier candidate covers depth_radius %ld.", depthRadius),
                        return ge::GRAPH_FAILED);
        }
    } else {
        const bool wholeWindow = (depthRadius >= cSize - 1);
        if (cSize > 0 && cSize <= cChunk) {
            taskMode = wholeWindow ? LRN_MODE_BATCH_WHOLE : LRN_MODE_BATCH;
        }
        if (taskMode == LRN_MODE_CHUNK) {
            for (int64_t i = 0; i < LRN_R_TIER_COUNT; i++) {
                if (LRN_R_TIERS[i] >= depthRadius) {
                    rTier = LRN_R_TIERS[i];
                    break;
                }
            }
            // depth_radius is validated in [0, LRN_R_MAX] and the ladder ends at
            // LRN_R_MAX, so a tier always exists; the guard stays fail-closed.
            OP_CHECK_IF(rTier < 0,
                        OP_LOGE(context->GetNodeName(), "no RTier candidate covers depth_radius %ld.", depthRadius),
                        return ge::GRAPH_FAILED);
        }
    }
    int64_t cExt = 0;
    int64_t ubNeed = 0;
    if (isNhwc && taskMode == LRN_MODE_NHWC_PACK) {
        // Packed tiles are [PACK_ROWS, 64]: fp16 x16+x32+y32+y16, fp32 x32+y32.
        const int64_t pkElems = LRN_NHWC_PACK_ROWS * LRN_PACK_W;
        ubNeed = (xDtype == ge::DT_FLOAT) ? 2 * pkElems * LRN_FP32_BYTES_PER_ELEM :
                                            pkElems * (LRN_FP16_BYTES_PER_ELEM + LRN_FP32_BYTES_PER_ELEM +
                                                       LRN_FP32_BYTES_PER_ELEM + LRN_FP16_BYTES_PER_ELEM);
        ubNeed += 256; // 32B slot-alignment slack
    } else if (isNhwc) {
        // Padded physical channel-block width (32B tile row / 32B gather base):
        // the kernel mirrors align16(cChunk + 2*tier). The NHWC tile reserves
        // LRN_NHWC_POS_MAX position rows (the compile-time [pos, tileW] shape),
        // independent of the per-launch nb, so the reserved span uses POS_MAX.
        const int64_t nhwcTileW = ((cChunk + LRN_HALO_SIDES * rTier + 15) / 16) * 16;
        const int64_t posMax = LRN_NHWC_POS_MAX;
        if (xDtype == ge::DT_FLOAT) {
            ubNeed = posMax * (nhwcTileW + cChunk) * LRN_FP32_BYTES_PER_ELEM;
        } else {
            ubNeed = posMax * (nhwcTileW * (LRN_FP16_BYTES_PER_ELEM + LRN_FP32_BYTES_PER_ELEM) +
                               cChunk * (LRN_FP32_BYTES_PER_ELEM + LRN_FP16_BYTES_PER_ELEM));
        }
        ubNeed += 256; // 32B slot-alignment slack
    } else {
        cExt = cChunk + LRN_HALO_SIDES * rTier;
        ubNeed = (xDtype == ge::DT_FLOAT) ?
                     (LRN_X_TILE_SLOTS * cExt + LRN_Y_ROT_SLOTS * cChunk) * hwTile * LRN_FP32_BYTES_PER_ELEM :
                     hwTile * (LRN_X_TILE_SLOTS * cExt * LRN_FP16_BYTES_PER_ELEM +
                               LRN_Y32_RESIDENT_SLOTS * cChunk * LRN_FP32_BYTES_PER_ELEM +
                               LRN_Y_ROT_SLOTS * cChunk * LRN_FP16_BYTES_PER_ELEM);
    }
    OP_CHECK_IF(
        static_cast<int64_t>(ubSize) < ubNeed,
        OP_LOGE(context->GetNodeName(),
                "tile instance (cChunk=%ld, hwTile=%ld, rTier=%ld, cExt=%ld) for dtype %d "
                "needs %ld B of UB, exceeding the platform UB size %lu B.",
                cChunk, hwTile, rTier, cExt, static_cast<int32_t>(xDtype), ubNeed, static_cast<unsigned long>(ubSize)),
        return ge::GRAPH_FAILED);

    // ---- tiling data (LRNTiling comes from the pypto kernel via LRNTiling_tiling.h) ----
    // nb meaning depends on mode:
    //   BATCH/BATCH_WHOLE: images per task, cap NB*C <= cChunk (tile rows) and
    //     keep ~aivNum tasks in flight for load balance.
    //   CHUNK: unused (kernel never reads it; filled 1).
    //   NHWC: positions per task (<= LRN_NHWC_POS_MAX). Batch enough positions
    //     to amortize the per-task DMA/launch overhead while keeping >= ~aivNum
    //     tasks for load balance over a few waves.
    int64_t imagesPerTask = 1;
    if (isNhwc && taskMode == LRN_MODE_NHWC_PACK) {
        // Packed path: per-task work is fixed by LRN_NHWC_PACK_ROWS packed rows
        // in the kernel; nb is unused (filled 1).
        imagesPerTask = 1;
    } else if (isNhwc) {
        // Batch positions per task to amortize the per-task DMA/launch overhead
        // (the dominant cost of the single-position version). Empirical sweet
        // spot on a5: aim for ~one task per AIV core but cap the batch at 32
        // positions (measured 32 <= 16/64 on the alexnet/norm2 shapes; 64 only
        // helps a few window-degenerate shapes). nb <= LRN_NHWC_POS_MAX.
        const int64_t posTotal = nhwSize;
        const int64_t nCb = Ops::Base::CeilDiv(cSize, cChunk);
        OP_TILING_CHECK(LRNIsMulOverflow(posTotal, nCb),
                        OP_LOGE(context->GetNodeName(), "N * H * W * ceil(C / %ld) exceeds the int64_t range.", cChunk),
                        return ge::GRAPH_FAILED);
        int64_t nb = Ops::Base::CeilDiv(posTotal * nCb, std::max<int64_t>(static_cast<int64_t>(aivNum), 1));
        nb = std::max<int64_t>(1, nb);
        nb = std::min<int64_t>(nb, 32);
        nb = std::min<int64_t>(nb, std::max<int64_t>(posTotal, 1));
        imagesPerTask = nb;
    } else if (taskMode != LRN_MODE_CHUNK) {
        const int64_t hwBlksForNb = Ops::Base::CeilDiv(hwSize, hwTile);
        imagesPerTask = std::min(cChunk / cSize,
                                 std::max<int64_t>(1, (nSize * hwBlksForNb) / static_cast<int64_t>(aivNum)));
    }
    LRNTiling* tilingData = context->GetTilingData<LRNTiling>();
    tilingData->n = nSize;
    tilingData->c = cSize;
    tilingData->hw = hwSize;
    tilingData->r = depthRadius;
    tilingData->nb = imagesPerTask;
    tilingData->bias = bias;
    tilingData->alpha = alpha;
    tilingData->beta = beta;

    // ---- tiling key: tile-template selection (HwTile, CChunk, RTier) ----
    // GET_TPL_TILING_KEY takes the ACTUAL candidate values in TilingKey
    // field declaration order and encodes the candidate indices into the
    // packed 64-bit key. With hwTile/cChunk fixed on both sides, its
    // membership validation is the cross-side drift guard (a one-sided
    // literal change -> INVALID_TILING_KEY, rejected fail-closed here);
    // rTier is the only value actually selected at runtime. The build has
    // enumerated one kernel instance per (key, datatype) combination, so
    // the packed key selects the instance whose tile shapes / UB address
    // map match these values.
    const uint64_t tilingKey = GET_TPL_TILING_KEY(static_cast<uint64_t>(hwTile), static_cast<uint64_t>(cChunk),
                                                  static_cast<uint64_t>(rTier), static_cast<uint64_t>(taskMode));
    OP_CHECK_IF(tilingKey == INVALID_TILING_KEY,
                OP_LOGE(context->GetNodeName(),
                        "tile values (hwTile=%ld, cChunk=%ld, rTier=%ld, taskMode=%ld) are not a "
                        "valid TilingKey combination; extend the candidate set in the kernel key "
                        "schema (op_kernel/lrn.py LRNTilingKey) and rebuild for this platform.",
                        hwTile, cChunk, rTier, taskMode),
                return ge::GRAPH_FAILED);
    context->SetTilingKey(tilingKey);

    // ---- workspace: system reserve only (LRN has no custom workspace) ----
    size_t workspaceSize = ascendcPlatform.GetLibApiWorkSpaceSize();
    workSpaces[0] = workspaceSize;

    // ---- blockDim: pure-vector grid-stride launch ----
    // The kernel contains only section_vector (no cube API), so cube cores
    // must not enter the launch config (aic = 0 in CalcTschBlockDim). The
    // kernel walks its mode's flattened task grid with the grid-stride
    // interleave pl.range(core_id, total_tasks, num_cores) — every
    // concurrent wave covers one contiguous run of the grid, which
    // measured faster than per-core contiguous task runs (wave-locality;
    // per-core runs interleaved the wave's GM footprint, 20/26 regression
    // cases slower, up to +17%). blockDim = min(aivNum, totalTasks) keeps
    // every launched core on at least one task, so no launch-width
    // balancing is needed. No explicit empty-tensor branch is needed
    // either — empty tensors are short-circuited by the GE framework after
    // infershape (probe-verified: tiling is never entered), and should any
    // path reach tiling with an empty shape, totalTasks = 0 collapses the
    // kernel walk to a no-op.
    //   CHUNK: N * ceil(C/c_chunk) * ceil(HW/hw_tile)
    //   BATCH: ceil(N/nb) * ceil(HW/hw_tile)   (c_blks == 1 by construction)
    //   NHWC:  (N*H*W) * ceil(C/c_chunk)
    //   NHWC:  ceil((N*H*W)/nb) * ceil(C/c_chunk)   (nb positions per task)
    //   NHWC_PACK: ceil((N*H*W/pack)/PACK_ROWS) + (rem>0)  (pack=64/C)
    const int64_t hwBlks = Ops::Base::CeilDiv(hwSize, hwTile);
    int64_t totalTasks = 0;
    if (isNhwc && taskMode == LRN_MODE_NHWC_PACK) {
        const int64_t pack = LRN_PACK_W / std::max<int64_t>(cSize, 1);
        const int64_t posTotal = nhwSize;
        const int64_t fullRows = posTotal / pack;
        const int64_t rem = posTotal - fullRows * pack;
        totalTasks = Ops::Base::CeilDiv(fullRows, LRN_NHWC_PACK_ROWS) + (rem > 0 ? 1 : 0);
    } else if (isNhwc) {
        const int64_t cBlks = Ops::Base::CeilDiv(cSize, cChunk);
        const int64_t posBlks = Ops::Base::CeilDiv(nhwSize, imagesPerTask);
        OP_TILING_CHECK(LRNIsMulOverflow(posBlks, cBlks),
                        OP_LOGE(context->GetNodeName(), "task count exceeds the int64_t range."),
                        return ge::GRAPH_FAILED);
        totalTasks = posBlks * cBlks;
    } else if (taskMode == LRN_MODE_CHUNK) {
        const int64_t cBlks = Ops::Base::CeilDiv(cSize, cChunk);
        OP_TILING_CHECK(LRNIsMulOverflow(nSize, cBlks) || LRNIsMulOverflow(nSize * cBlks, hwBlks),
                        OP_LOGE(context->GetNodeName(), "task count exceeds the int64_t range."),
                        return ge::GRAPH_FAILED);
        totalTasks = nSize * cBlks * hwBlks;
    } else {
        const int64_t nBlks = Ops::Base::CeilDiv(nSize, imagesPerTask);
        OP_TILING_CHECK(LRNIsMulOverflow(nBlks, hwBlks),
                        OP_LOGE(context->GetNodeName(), "task count exceeds the int64_t range."),
                        return ge::GRAPH_FAILED);
        totalTasks = nBlks * hwBlks;
    }
    const uint32_t launchBlocks = static_cast<uint32_t>(std::min<int64_t>(totalTasks, static_cast<int64_t>(aivNum)));
    const uint32_t blockDim = ascendcPlatform.CalcTschBlockDim(launchBlocks, 0, aivNum);
    context->SetBlockDim(blockDim);

    OP_LOGI(context->GetNodeName(),
            "LRN tiling completed: blockDim=%u, aivNum=%u, N=%ld, C=%ld, H=%ld, W=%ld, HW=%ld, "
            "totalTasks=%ld, depth_radius=%ld, bias=%f, alpha=%f, beta=%f, data_format=%s, workspaceSize=%zu, "
            "hwTile=%ld (fixed), cChunk=%ld (fixed), rTier=%ld, taskMode=%ld, nb=%ld, cExt=%ld, "
            "ubNeed=%ld, ubSize=%lu.",
            blockDim, aivNum, nSize, cSize, hSize, wSize, hwSize, totalTasks, depthRadius, bias, alpha, beta,
            dataFormat.c_str(), workspaceSize, hwTile, cChunk, rTier, taskMode, imagesPerTask, cExt, ubNeed,
            static_cast<unsigned long>(ubSize));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLRN(gert::TilingParseContext* context)
{
    OP_CHECK_IF(context == nullptr, OP_LOGE(context, "TilingParseForLRN received null context."),
                return ge::GRAPH_FAILED);
    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_IF(platformInfoPtr == nullptr, OP_LOGE(context, "platformInfoPtr is null."), return ge::GRAPH_FAILED);
    auto compileInfoPtr = context->GetCompiledInfo<LRNCompileInfo>();
    OP_CHECK_IF(compileInfoPtr == nullptr, OP_LOGE(context, "compileInfoPtr is null."), return ge::GRAPH_FAILED);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    compileInfoPtr->aivNum = ascendcPlatform.GetCoreNumAiv();
    compileInfoPtr->aicNum = ascendcPlatform.GetCoreNumAic();
    compileInfoPtr->npuArch = ascendcPlatform.GetCurNpuArch();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfoPtr->ubSize);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfoPtr->l1Size);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(LRN).Tiling(LRNTilingFunc).TilingParse<LRNCompileInfo>(TilingParseForLRN);

} // namespace optiling
