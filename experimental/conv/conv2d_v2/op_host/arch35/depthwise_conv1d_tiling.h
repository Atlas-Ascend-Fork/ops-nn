/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_NN_DEPTHWISE_CONV1D_ARCH35_TILING_H
#define OPS_NN_DEPTHWISE_CONV1D_ARCH35_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
struct DepthwiseConv1dArch35CompileInfo {
    uint64_t coreNum = 1;
};

BEGIN_TILING_DATA_DEF(DepthwiseConv1dArch35TilingData)
TILING_DATA_FIELD_DEF(int64_t, batches);
TILING_DATA_FIELD_DEF(int64_t, channels);
TILING_DATA_FIELD_DEF(int64_t, length);
TILING_DATA_FIELD_DEF(int64_t, outLength);
TILING_DATA_FIELD_DEF(int32_t, tileRows);
TILING_DATA_FIELD_DEF(int32_t, tileWidth);
TILING_DATA_FIELD_DEF(int32_t, dilation);
TILING_DATA_FIELD_DEF(int32_t, hf32);
TILING_DATA_FIELD_DEF(int64_t, pad);
TILING_DATA_FIELD_DEF(int64_t, tiles);
TILING_DATA_FIELD_DEF(int32_t, taps);
TILING_DATA_FIELD_DEF(int32_t, hasBias);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(DepthwiseConv1d, DepthwiseConv1dArch35TilingData)
} // namespace optiling

#endif // OPS_NN_DEPTHWISE_CONV1D_ARCH35_TILING_H
