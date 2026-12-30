/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "depthwise_conv1d_tiling.h"
#include "../depthwise_conv1d_shape.h"
#include "register/op_impl_registry.h"
#include "platform/platform_ascendc.h"
#include "log/log.h"
#include <algorithm>

namespace optiling {
namespace {
constexpr uint64_t kKeyPairs = 101ULL;
constexpr uint64_t kKeyRows = 102ULL;
constexpr uint64_t kKeyStream = 103ULL;
constexpr uint64_t kKeyShort = 104ULL;
} // namespace

static ge::graphStatus TilingPrepare4DepthwiseConv1dArch35(gert::TilingParseContext* context)
{
    auto compileInfo = context->GetCompiledInfo<DepthwiseConv1dArch35CompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    if (ascendcPlatform.GetSocVersion() != platform_ascendc::SocVersion::ASCEND950) {
        OP_LOGE(context->GetNodeName(), "DepthwiseConv1d only supports Ascend950, got soc=%d.",
                static_cast<int>(ascendcPlatform.GetSocVersion()));
        return ge::GRAPH_FAILED;
    }
    compileInfo->coreNum = std::max<uint64_t>(1ULL, static_cast<uint64_t>(ascendcPlatform.GetCoreNumAiv()));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus Tiling4DepthwiseConv1dArch35(gert::TilingContext* context)
{
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetInputDesc(0));
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetInputDesc(1));
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetOutputDesc(0));
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetInputShape(0));
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetInputShape(1));
    OP_CHECK_NULL_WITH_CONTEXT(context, context->GetOutputShape(0));
    const auto dtype = context->GetInputDesc(0)->GetDataType();
    if ((dtype != ge::DT_BF16 && dtype != ge::DT_FLOAT) || context->GetInputDesc(1)->GetDataType() != dtype ||
        context->GetOutputDesc(0)->GetDataType() != dtype) {
        OP_LOGE(context->GetNodeName(), "DepthwiseConv1d unsupported or mismatched dtype (x=%d, w=%d, y=%d).",
                static_cast<int>(dtype), static_cast<int>(context->GetInputDesc(1)->GetDataType()),
                static_cast<int>(context->GetOutputDesc(0)->GetDataType()));
        return ge::GRAPH_FAILED;
    }

    const auto attrs = depthwise_conv1d::ReadAttributes(context->GetAttrs());
    const gert::Shape* bias = nullptr;
    if (attrs.hasBias) {
        OP_CHECK_NULL_WITH_CONTEXT(context, context->GetInputDesc(2));
        OP_CHECK_NULL_WITH_CONTEXT(context, context->GetInputShape(2));
        if (context->GetInputDesc(2)->GetDataType() != dtype) {
            OP_LOGE(context->GetNodeName(), "DepthwiseConv1d bias dtype mismatch (expected=%d, got=%d).",
                    static_cast<int>(dtype), static_cast<int>(context->GetInputDesc(2)->GetDataType()));
            return ge::GRAPH_FAILED;
        }
        bias = &context->GetInputShape(2)->GetStorageShape();
    }
    const auto& xShape = context->GetInputShape(0)->GetStorageShape();
    const auto& wShape = context->GetInputShape(1)->GetStorageShape();
    const auto& yShape = context->GetOutputShape(0)->GetStorageShape();
    int64_t outLength = 0;
    if (!depthwise_conv1d::ValidateInputs(xShape, wShape, bias, attrs, dtype, false, outLength) ||
        yShape.GetDimNum() != 3 || yShape.GetDim(0) != xShape.GetDim(0) || yShape.GetDim(1) != xShape.GetDim(1) ||
        yShape.GetDim(2) != outLength) {
        OP_LOGE(context->GetNodeName(),
                "DepthwiseConv1d tiling input/output validation failed (x_rank=%zu, w_rank=%zu, y_rank=%zu, "
                "pad=%ld, dilation=%ld, has_bias=%ld, is_nlc=%ld, out_len=%ld).",
                xShape.GetDimNum(), wShape.GetDimNum(), yShape.GetDimNum(), attrs.pad, attrs.dilation, attrs.hasBias,
                attrs.isNlc, outLength);
        return ge::GRAPH_FAILED;
    }
    const int64_t batches = xShape.GetDim(0);
    const int64_t channels = xShape.GetDim(1);
    const int64_t length = xShape.GetDim(2);
    const int64_t taps = wShape.GetDim(2);
    const int64_t halo = (taps - 1) * attrs.dilation;

    const auto* compileInfo = reinterpret_cast<const DepthwiseConv1dArch35CompileInfo*>(context->GetCompileInfo());
    uint64_t coreNum = compileInfo != nullptr ? compileInfo->coreNum : 0;
    if (coreNum == 0) {
        auto platformInfo = context->GetPlatformInfo();
        OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
        coreNum = std::max<uint64_t>(1, platform_ascendc::PlatformAscendC(platformInfo).GetCoreNumAiv());
    }

    uint64_t tilingKey = kKeyRows;
    const int64_t rows = batches * channels;
    int64_t tiles = 0;
    int64_t tileRows = 1;
    int64_t tileWidth = outLength;
    if (attrs.isNlc) {
        tilingKey = kKeyStream;
        tiles = (rows / 128) * ((outLength + 127) / 128);
    } else if (taps == 4 && !attrs.pad && attrs.dilation == 1 && outLength <= 2) {
        const bool alignedPairs = batches == 1 && channels % 256 == 0 && outLength == 2 && dtype == ge::DT_BF16 &&
                                  static_cast<uint64_t>(channels / 256) <= coreNum;
        tilingKey = alignedPairs ? kKeyShort : kKeyPairs;
        tiles = alignedPairs ? channels / 256 : (rows + 127) / 128;
    } else {
        // Balance the final time slice so the right halo always overlaps valid input.
        const int64_t timeTiles = (outLength + 4095) / 4096;
        tileWidth = outLength / timeTiles;
        const int64_t maxWidth = (outLength + timeTiles - 1) / timeTiles;
        const int64_t pitch = (maxWidth + halo + 63) / 64 * 64;
        const int64_t groups = std::max<int64_t>(1, coreNum / (batches * timeTiles));
        // A single tile per core needs no ping-pong storage. Use the extra
        // space to avoid a second wave with only a handful of active cores.
        tileRows = std::min<int64_t>(128, (channels + groups - 1) / groups);
        if (tileRows * pitch > 24576 ||
            batches * timeTiles * ((channels + tileRows - 1) / tileRows) > static_cast<int64_t>(coreNum)) {
            tileRows = std::min<int64_t>(tileRows, 12288 / pitch);
        }
        tiles = batches * ((channels + tileRows - 1) / tileRows) * timeTiles;
    }
    const uint64_t blockDim = std::min<uint64_t>(coreNum, tiles);

    DepthwiseConv1dArch35TilingData tiling;
    tiling.set_batches(batches);
    tiling.set_channels(channels);
    tiling.set_length(length);
    tiling.set_outLength(outLength);
    tiling.set_tileRows(tileRows);
    tiling.set_tileWidth(tileWidth);
    tiling.set_dilation(attrs.dilation);
    tiling.set_hf32(attrs.hf32);
    tiling.set_pad(attrs.pad);
    tiling.set_tiles(tiles);
    tiling.set_taps(static_cast<int32_t>(taps));
    tiling.set_hasBias(static_cast<int32_t>(attrs.hasBias));

    auto* rawTiling = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTiling);
    tiling.SaveToBuffer(rawTiling->GetData(), rawTiling->GetCapacity());
    rawTiling->SetDataSize(tiling.GetDataSize());
    context->SetBlockDim(static_cast<uint32_t>(blockDim));
    context->SetTilingKey(tilingKey);
    size_t* workspaces = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaces);
    workspaces[0] = 0;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(DepthwiseConv1d)
    .Tiling(Tiling4DepthwiseConv1dArch35)
    .TilingParse<DepthwiseConv1dArch35CompileInfo>(TilingPrepare4DepthwiseConv1dArch35);
} // namespace optiling
