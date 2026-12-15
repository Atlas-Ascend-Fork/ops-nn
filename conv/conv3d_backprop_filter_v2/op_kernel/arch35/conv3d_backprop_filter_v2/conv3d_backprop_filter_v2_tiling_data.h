/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_backprop_filter_v2_tiling_data.h
 * \brief
 */
#ifndef CONV3D_BACKPROP_FILTER_V2_TILING_DATA_H
#define CONV3D_BACKPROP_FILTER_V2_TILING_DATA_H

namespace AscendC {
namespace conv_bp_v2_kernel {
struct TConv3DDwTiling {
    // batch * dout 方向的单核分块数, 可达 2^32 及以上, 不能收窄为 32 位; 放在最前保证 8 字节对齐
    uint64_t singleCoreBatchDout = 1;
    uint32_t batch = 1;
    uint32_t cin = 1;
    uint32_t cout = 1;
    uint32_t cin1G = 1;
    uint32_t cout1G = 1;
    uint32_t dout = 1;
    uint32_t ho = 1;
    uint32_t wo = 1;
    uint32_t di = 1;
    uint32_t hi = 1;
    uint32_t wi = 1;
    uint32_t dk = 1;
    uint32_t hk = 1;
    uint32_t wk = 1;
    uint32_t strideD = 1;
    uint32_t strideH = 1;
    uint32_t strideW = 1;
    uint32_t padFront = 1;
    uint32_t padUp = 1;
    uint32_t padLeft = 1;
    uint32_t padRight = 1;
    uint32_t dilationD = 1;
    uint32_t dilationH = 1;
    uint32_t dilationW = 1;
    uint32_t bl1Bound = 1;
    uint32_t al1Bound = 1;
    uint32_t singleCoreHo = 1;
    uint32_t splitWo = 128;
    uint32_t singleCoreN = 1;
    uint32_t singleCoreK = 1;
    uint16_t group = 1;
    uint16_t realGroup = 1;
    uint16_t baseM = 1;
    uint16_t baseK = 1;
    uint16_t baseN = 1;
    uint16_t singleCoreCout = 1;
    uint16_t singleCoreM = 1;
    uint16_t singleCoreCin = 1;
    uint16_t coreNum = 1;
    uint8_t channelSize = 1;
    uint8_t al0Pbuffer = 1;
    uint8_t bl0Pbuffer = 1;
    uint8_t cl0Pbuffer = 1;
    uint8_t al1Pbuffer = 1;
    uint8_t bl1Pbuffer = 1;
    uint8_t m0 = 1;
    uint8_t k0 = 1;
    uint8_t n0 = 1;
    uint8_t stepKa = 1;
    uint8_t stepKb = 1;
    uint8_t iterateOrder = 1;
    uint8_t hf32Flag = 0;
    uint8_t streamkType = 1;
    // host 计算的非切分 W 窗口修正标志（!isSplitWo_ && b1NaturalW != wo），kernel 直接消费
    uint8_t needWWindow = 0;
    uint8_t rsv[7] = {0}; // reserved, keep zero; 补齐到 168 B (PostTiling 校验 size % 8 == 0)
};

struct Conv3DBackpropFilterV2TilingData {
    TConv3DDwTiling dwTiling;
};
} // namespace conv_bp_v2_kernel
} // namespace AscendC
#endif // CONV3D_BACKPROP_FILTER_V2_TILING_DATA_H
