/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "conv3d_v2_tm_tiling_plan.h"
#include <algorithm>
#include "conv3d_v2_tm_tiling_search.h"

namespace optiling {
namespace conv_ops_tiling {
namespace w5hd_mmode_9201 {
namespace detail {
namespace {

bool IsSupported(const ConvAscendcShapesInfo& shape, const ConvAscendcAttrInfo& attrs, const ConvAscendcDescInfo& desc,
                 const ConvAscendcTilingFlag& flags, const conv_tiling::PlatformInfo& platform)
{
    if (platform.npuArch != Ops::Base::DAV_9201 || !flags.mSplitModeFlag || flags.quantFlag || flags.isConv3dDequant ||
        shape.kd != FILTER_DEPTH || shape.kh != FILTER_HEIGHT || shape.kw != FILTER_WIDTH || attrs.strideD != 1 ||
        attrs.strideH != 1 || attrs.strideW != 1 || attrs.dilationD != 1 || attrs.dilationH != 1 ||
        attrs.dilationW != 1) {
        return false;
    }
    if (desc.fMapFormat != ge::FORMAT_NCDHW || desc.weightFormat != ge::FORMAT_NCDHW ||
        desc.outFormat != ge::FORMAT_NCDHW ||
        (desc.fMapDtype != ge::DT_FLOAT16 && desc.fMapDtype != ge::DT_BF16 && desc.fMapDtype != ge::DT_FLOAT) ||
        desc.fMapDtype != desc.weightDtype || desc.fMapDtype != desc.outDtype ||
        (flags.hasBias && desc.biasDtype != desc.fMapDtype)) {
        return false;
    }
    return conv_tiling::IsWeight5HDMode3D(platform.npuArch, attrs.groups, conv_tiling::ConvFormat::NCDHW,
                                          conv_tiling::ConvFormat::NCDHW, dtypeMap.at(desc.weightDtype), FILTER_HW,
                                          shape.kd, shape.ci, shape.co, platform.ubSize, flags.isKernelSplit);
}

bool IsShapeInRange(const PlanParams& params)
{
    if (std::min({params.batch, params.cin, params.cout, params.din, params.hin, params.win, params.dout, params.hout,
                  params.wout, params.cores, params.ubSize, params.l1Size, params.l0aSize, params.l0bSize,
                  params.l0cSize}) <= 0) {
        return false;
    }
    // Reject unrepresentable M tiles and worst-case reload traffic before integer products.
    constexpr int64_t reloadMargin = 8;
    constexpr long double channelsPerReload = 64.0L;
    const long double mTotal = static_cast<long double>(params.hout) * params.wout;
    const long double kTotal = static_cast<long double>(PlanParams::KERNEL_VOLUME) * AlignUp(params.cin, params.K0());
    const long double macs = (mTotal + BLOCK) * (static_cast<long double>(params.cout) + BLOCK) * kTotal *
                             params.batch * params.dout *
                             (static_cast<long double>(params.elem) / conv_tiling::FP16_DTYPE_SIZE);
    const long double input = static_cast<long double>(params.elem) * params.batch * params.cin * params.din *
                              params.hin * params.win;
    return mTotal + MAX_M_L0 <= UINT32_MAX && params.cout <= UINT32_MAX - MAX_N_L0 &&
           macs * (reloadMargin + params.win + params.cout / channelsPerReload) + input < INT64_MAX;
}

PlanParams BuildPlanParams(const ConvAscendcShapesInfo& shape, const ConvAscendcAttrInfo& attrs,
                           const ConvAscendcDescInfo& desc, const ConvAscendcTilingFlag& flags,
                           const conv_tiling::PlatformInfo& platform)
{
    PlanParams params{};
    params.batch = shape.batch;
    params.cin = shape.ci;
    params.cout = shape.co;
    params.din = shape.di;
    params.hin = shape.hi;
    params.win = shape.wi;
    params.dout = shape.dout;
    params.hout = shape.ho;
    params.wout = shape.wo;
    params.padHead = attrs.padHead;
    params.padTop = attrs.padTop;
    params.weightDtype = dtypeMap.at(desc.weightDtype);
    params.elem = conv_tiling::DTYPE_SIZE_TAB.at(params.weightDtype);
    // IsSupported requires matching input, weight, output and optional bias types.
    params.biasSize = flags.hasBias ? params.elem : 0;
    params.biasFull = flags.hasBias;
    params.hf32 = desc.fMapDtype == ge::DT_FLOAT && attrs.hf32Mode == 1;
    params.cores = platform.aicoreNum;
    params.ubSize = platform.ubSize;
    params.l1Size = platform.l1Size;
    params.l0aSize = platform.l0ASize;
    params.l0bSize = platform.l0BSize;
    params.l0cSize = platform.l0CSize;
    return params;
}

void ApplyPlan(const TileConfig& tile, bool hasBias, conv_tiling::Conv3dTiling& api, NumBlocksRes& blocks)
{
    blocks.batchDim = tile.batchDim;
    blocks.doDim = tile.doDim;
    blocks.mDim = tile.mDim;
    blocks.nDim = tile.nDim;
    blocks.groupDim = 1;
    blocks.minCost = 0;
    api.l1TilingInfo.mAL1 = tile.mAl1;
    api.l1TilingInfo.nBL1 = tile.nBl1;
    api.l1TilingInfo.kAL1 = tile.kAl1;
    api.l1TilingInfo.kBL1 = tile.kBl1;
    api.l1TilingInfo.iterateMNOrder = static_cast<decltype(api.l1TilingInfo.iterateMNOrder)>(tile.iterateMnOrder);
    api.l1TilingInfo.biasFullLoadFlag = hasBias;
    api.l0TilingInfo.mL0 = tile.mL0;
    api.l0TilingInfo.nL0 = tile.nL0;
    api.l0TilingInfo.kL0 = tile.kL0;
    api.dbValue.pBufferFlag = tile.GetBufferFlag();
}

} // namespace
} // namespace detail

bool TryPlan(const ConvAscendcShapesInfo& shape, const ConvAscendcAttrInfo& attrs, const ConvAscendcDescInfo& desc,
             const ConvAscendcTilingFlag& flags, conv_tiling::Conv3dTiling& api, NumBlocksRes& blocks)
{
    const auto& platform = api.platformInfo;
    if (!detail::IsSupported(shape, attrs, desc, flags, platform)) {
        return false;
    }
    const auto params = detail::BuildPlanParams(shape, attrs, desc, flags, platform);
    TileConfig tile{};
    if (!detail::IsShapeInRange(params) || !Search(params, tile) ||
        (flags.hasBias && static_cast<uint64_t>(tile.nL0 * detail::BIAS_BT_ELEM_BYTES) > platform.btSize)) {
        return false;
    }
    // Commit atomically after a valid solution. Single-core sizes, UB, scalar fields and
    // the template key are still populated by the common Conv3DV2 host code.
    detail::ApplyPlan(tile, flags.hasBias, api, blocks);
    OP_LOGD(api.nodeType.c_str(), "W5HD M-mode tiling generated by the theoretical model.");
    return true;
}

} // namespace w5hd_mmode_9201
} // namespace conv_ops_tiling
} // namespace optiling
