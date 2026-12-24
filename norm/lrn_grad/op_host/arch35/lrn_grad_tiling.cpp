/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file lrn_grad_tiling.cpp
 * \brief Tiling implementation of the LRNGrad operator (AscendC form)
 *
 * Host and kernel share the tiling layout and tiling key: enable_pypto_kernel(lrn_grad) generates
 * LRNGradTilingKey_tilingkey.h and LRNGradTiling_tiling.h at the configure stage, and this file includes them
 * explicitly (the kernel side is op_kernel/lrn_grad.py).
 *
 * One task handles CHANNEL_BLOCK output channels x VL spatial positions (same as the kernel constants); tasks
 * are partitioned by (batch, channel block, spatial block) and rotated across cores. The TilingKey selects the
 * smallest RadiusCap bucket covering the runtime depth_radius (which decides the compile-time halo template).
 *
 * User-correctable parameter errors (shape/attribute values) are reported once at the layer holding the actual
 * values through OP_LOGE_FOR_*; framework contracts and internal invariants are reported through OP_LOGE.
 */

#include "exe_graph/runtime/tiling_context.h"
#include "tiling/platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "register/tilingdata_base.h"
#include "error_util.h"
#include "log/log.h"
#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <string>
// PyPTO generated headers: tilingkey first, then tiling
#include "LRNGradTilingKey_tilingkey.h"
#include "LRNGradTiling_tiling.h"

namespace optiling {

// Field layout must match the PyPTO generated LRNGradTiling struct read by the kernel
BEGIN_TILING_DATA_DEF(LRNGradTilingData)
TILING_DATA_FIELD_DEF(int64_t, nTotal)
TILING_DATA_FIELD_DEF(int64_t, channels)
TILING_DATA_FIELD_DEF(int64_t, hw)
TILING_DATA_FIELD_DEF(int64_t, radius)
TILING_DATA_FIELD_DEF(float, alpha)
TILING_DATA_FIELD_DEF(float, beta)
TILING_DATA_FIELD_DEF(float, bias)
TILING_DATA_FIELD_DEF(float, negTwoAb)
END_TILING_DATA_DEF
REGISTER_TILING_DATA_CLASS(LRNGrad, LRNGradTilingData)

// No static tiling info for this operator
struct LRNGradCompileInfo {};

// Keep in sync with CHANNEL_BLOCK/VL in op_kernel/lrn_grad.py
constexpr int64_t CHANNEL_BLOCK = 16;
constexpr int64_t VL = 64;
constexpr size_t DIMS_LIMIT = 4;
// Max radius supported by the kernel (must equal the last value of RADIUS_CAPS)
constexpr int64_t MAX_RADIUS = 48;
// RadiusCap candidates (must match the values of LRNGradTilingKey.RadiusCap); the packed key stores the index
constexpr int64_t RADIUS_CAPS[] = {0, 2, 4, 8, 16, 32, 48};
constexpr size_t RADIUS_CAP_COUNT = sizeof(RADIUS_CAPS) / sizeof(RADIUS_CAPS[0]);
constexpr size_t INPUT_NUM = 3;
constexpr size_t IDX_GRADS = 0;
constexpr size_t IDX_X = 1;
constexpr const char* INPUT_NAMES[] = {"grads", "x", "y"};
// Attribute indices (order must match the Attr declarations in lrn_grad_def.cpp)
constexpr size_t ATTR_IDX_DEPTH_RADIUS = 0;
constexpr size_t ATTR_IDX_BIAS = 1;
constexpr size_t ATTR_IDX_ALPHA = 2;
constexpr size_t ATTR_IDX_BETA = 3;
constexpr double NEG_TWO = -2.0;
constexpr size_t DIM_N = 0;
constexpr size_t DIM_C = 1;
constexpr size_t DIM_H = 2;
constexpr size_t DIM_W = 3;

// Preconditions: lhs and rhs are non-negative
static bool LRNGradIsMulOverflow(int64_t lhs, int64_t rhs) { return lhs != 0 && rhs != 0 && lhs > INT64_MAX / rhs; }

static uint64_t PickRadiusCapIndex(int64_t radius)
{
    for (size_t i = 0; i < RADIUS_CAP_COUNT; i++) {
        if (radius <= RADIUS_CAPS[i]) {
            return static_cast<uint64_t>(i);
        }
    }
    return RADIUS_CAP_COUNT; // out of range; rejected by the caller
}

static ge::graphStatus CheckSameShape(const gert::TilingContext* context, const gert::Shape& refShape)
{
    for (size_t idx = IDX_X; idx < INPUT_NUM; idx++) {
        auto input = context->GetInputShape(idx);
        OP_CHECK_NULL_WITH_CONTEXT(context, input);
        const auto& shape = input->GetStorageShape();
        OP_TILING_CHECK(
            shape.GetDimNum() != refShape.GetDimNum(),
            OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), INPUT_NAMES[idx],
                                         std::to_string(shape.GetDimNum()).c_str(), std::to_string(DIMS_LIMIT).c_str()),
            return ge::GRAPH_FAILED);
        const std::string paramNames = std::string(INPUT_NAMES[IDX_GRADS]) + "," + INPUT_NAMES[idx];
        const std::string shapes = Ops::Base::ToString(refShape) + " vs " + Ops::Base::ToString(shape);
        for (size_t i = 0; i < refShape.GetDimNum(); i++) {
            OP_TILING_CHECK(
                shape.GetDim(i) != refShape.GetDim(i),
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), paramNames.c_str(), shapes.c_str(),
                                                       "x and y must have the same shape as grads"),
                return ge::GRAPH_FAILED);
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus LRNGradTilingFunc(gert::TilingContext* context)
{
    // Catches a field added or removed on one side only: the kernel reads the generated LRNGradTiling struct
    static const size_t registeredTilingSize = LRNGradTilingData().GetDataSize();
    OP_CHECK_IF(registeredTilingSize != sizeof(LRNGradTiling),
                OP_LOGE(context, "registered tiling data size %zu != sizeof(LRNGradTiling) %zu", registeredTilingSize,
                        sizeof(LRNGradTiling)),
                return ge::GRAPH_FAILED);

    fe::PlatFormInfos* platformInfoPtr = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    int64_t coreNum = ascendcPlatform.GetCoreNumAiv();
    OP_CHECK_IF(coreNum == 0, OP_LOGE(context, "num of AIV core obtained is 0"), return ge::GRAPH_FAILED);

    auto attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const int64_t* depthRadiusPtr = attrs->GetAttrPointer<int64_t>(ATTR_IDX_DEPTH_RADIUS);
    const float* biasPtr = attrs->GetAttrPointer<float>(ATTR_IDX_BIAS);
    const float* alphaPtr = attrs->GetAttrPointer<float>(ATTR_IDX_ALPHA);
    const float* betaPtr = attrs->GetAttrPointer<float>(ATTR_IDX_BETA);
    OP_CHECK_NULL_WITH_CONTEXT(context, depthRadiusPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, biasPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, alphaPtr);
    OP_CHECK_NULL_WITH_CONTEXT(context, betaPtr);
    const int64_t radius = *depthRadiusPtr;
    const float bias = *biasPtr;
    const float alpha = *alphaPtr;
    const float beta = *betaPtr;
    OP_TILING_CHECK(radius < 0 || radius > MAX_RADIUS,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                        context->GetNodeName(), "depth_radius", std::to_string(radius).c_str(),
                        ("depth_radius should be in range [0, " + std::to_string(MAX_RADIUS) + "]").c_str()),
                    return ge::GRAPH_FAILED);
    // D = bias + alpha*sum(x^2) >= bias > 0 is the precondition for ln/exp numerical stability and for avoiding
    // division by zero. The attributes must also be finite: NaN compares false against anything so checking <= 0
    // alone lets it through, and +inf degenerates D and D^(-beta) (D = inf gives a zero gradient, and with
    // sum(x^2) = 0, 0*inf = NaN).
    OP_TILING_CHECK(!std::isfinite(bias) || bias <= 0.0F,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "bias", std::to_string(bias).c_str(),
                                                          "bias should be a finite positive value (D > 0)"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        !std::isfinite(alpha) || alpha <= 0.0F,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "alpha", std::to_string(alpha).c_str(),
                                              "alpha should be a finite positive value"),
        return ge::GRAPH_FAILED);
    OP_TILING_CHECK(!std::isfinite(beta) || beta <= 0.0F,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context->GetNodeName(), "beta", std::to_string(beta).c_str(),
                                                          "beta should be a finite positive value"),
                    return ge::GRAPH_FAILED);

    auto inputGrads = context->GetInputShape(IDX_GRADS);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputGrads);
    const auto& shapeGrads = inputGrads->GetStorageShape();
    OP_TILING_CHECK(shapeGrads.GetDimNum() != DIMS_LIMIT,
                    OP_LOGE_FOR_INVALID_SHAPEDIM(context->GetNodeName(), INPUT_NAMES[IDX_GRADS],
                                                 std::to_string(shapeGrads.GetDimNum()).c_str(),
                                                 std::to_string(DIMS_LIMIT).c_str()),
                    return ge::GRAPH_FAILED);
    if (CheckSameShape(context, shapeGrads) != ge::GRAPH_SUCCESS) {
        // Already reported by CheckSameShape with the offending input and shapes; do not report twice
        OP_LOGE_WITHOUT_REPORT(context, "CheckSameShape failed");
        return ge::GRAPH_FAILED;
    }
    const int64_t dimN = shapeGrads.GetDim(DIM_N);
    const int64_t dimC = shapeGrads.GetDim(DIM_C);
    const int64_t dimH = shapeGrads.GetDim(DIM_H);
    const int64_t dimW = shapeGrads.GetDim(DIM_W);
    const std::string gradsShapeStr = Ops::Base::ToString(shapeGrads);
    OP_TILING_CHECK(dimN < 0 || dimC < 0 || dimH < 0 || dimW < 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), INPUT_NAMES[IDX_GRADS], gradsShapeStr,
                                                          "dims must be non-negative, unknown dims are not allowed"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(dimC <= 0 || dimH <= 0 || dimW <= 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), INPUT_NAMES[IDX_GRADS], gradsShapeStr,
                                                          "C, H and W should be greater than 0"),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(LRNGradIsMulOverflow(dimH, dimW),
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), INPUT_NAMES[IDX_GRADS], gradsShapeStr,
                                                          "H * W exceeds the int64_t range"),
                    return ge::GRAPH_FAILED);
    const int64_t hw = dimH * dimW;
    OP_TILING_CHECK(LRNGradIsMulOverflow(dimC, hw) || LRNGradIsMulOverflow(dimC * hw, dimN),
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), INPUT_NAMES[IDX_GRADS], gradsShapeStr,
                                                          "N * C * H * W exceeds the int64_t range"),
                    return ge::GRAPH_FAILED);
    const int64_t nTotal = dimN;
    const int64_t channels = dimC;

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = 0U;

    LRNGradTiling* tilingData = context->GetTilingData<LRNGradTiling>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tilingData);
    tilingData->nTotal = nTotal;
    tilingData->channels = channels;
    tilingData->hw = hw;
    tilingData->radius = radius;
    tilingData->alpha = alpha;
    tilingData->beta = beta;
    tilingData->bias = bias;
    // Computed in f64 on the host and narrowed: kernel-side scalars are f32, where (2*alpha)*beta overflows to
    // inf once alpha or beta exceeds 1.7e38. An out-of-range |2*alpha*beta| is passed as +/-inf and the kernel
    // propagates it with IEEE semantics, same as TensorFlow computing this coefficient in f32.
    tilingData->negTwoAb = static_cast<float>(NEG_TWO * static_cast<double>(alpha) * static_cast<double>(beta));

    // The ceil addition is evaluated as x + (BLOCK - 1), so the guard threshold is INT64_MAX - (BLOCK - 1):
    // with C++ left-to-right association (x + BLOCK) - 1 would overflow first at x = INT64_MAX - (BLOCK - 1),
    // where the guard could not catch it. The channel bound also reserves 2*MAX_RADIUS because the kernel adds
    // c0 + CHANNEL_BLOCK + 2*radius and k + radius on the channel index.
    OP_TILING_CHECK(channels > INT64_MAX - (CHANNEL_BLOCK - 1 + 2 * MAX_RADIUS) || hw > INT64_MAX - (VL - 1),
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), INPUT_NAMES[IDX_GRADS], gradsShapeStr,
                                                          "C and H * W are too large to count the tasks"),
                    return ge::GRAPH_FAILED);
    const int64_t cBlocks = (channels + (CHANNEL_BLOCK - 1)) / CHANNEL_BLOCK;
    const int64_t wBlocks = (hw + (VL - 1)) / VL;
    OP_TILING_CHECK(LRNGradIsMulOverflow(cBlocks, wBlocks) || LRNGradIsMulOverflow(cBlocks * wBlocks, nTotal),
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context->GetNodeName(), INPUT_NAMES[IDX_GRADS], gradsShapeStr,
                                                          "task count exceeds the int64_t range"),
                    return ge::GRAPH_FAILED);
    const int64_t totalTasks = nTotal * cBlocks * wBlocks;
    // radius is already validated to be in [0, MAX_RADIUS] and the last candidate equals MAX_RADIUS, so this
    // out-of-range check is an unreachable, fail-closed guard
    const uint64_t capIndex = PickRadiusCapIndex(radius);
    OP_CHECK_IF(capIndex >= RADIUS_CAP_COUNT,
                OP_LOGE(context, "radius = %" PRId64 " exceeds max cap %" PRId64, radius, MAX_RADIUS),
                return ge::GRAPH_FAILED);
    // When N is 0 (empty input) totalTasks is 0; at least 1 block idles
    const uint32_t blockDim = static_cast<uint32_t>(std::min<int64_t>(coreNum, std::max<int64_t>(totalTasks, 1)));
    OP_CHECK_IF(context->SetBlockDim(blockDim) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "SetBlockDim failed, blockDim = %u", blockDim), return ge::GRAPH_FAILED);
    OP_CHECK_IF(context->SetTilingKey(capIndex) != ge::GRAPH_SUCCESS,
                OP_LOGE(context, "SetTilingKey failed, tilingKey = %" PRIu64, capIndex), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForLRNGrad([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(LRNGrad).Tiling(LRNGradTilingFunc).TilingParse<LRNGradCompileInfo>(TilingParseForLRNGrad);
} // namespace optiling
