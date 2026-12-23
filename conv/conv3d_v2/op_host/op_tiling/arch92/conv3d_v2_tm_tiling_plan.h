/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_CONV3D_V2_TM_TILING_PLAN_H
#define OPS_CONV3D_V2_TM_TILING_PLAN_H

#include "../arch35/conv3d_v2_api_tiling.h"
#include "conv/common/op_host/op_tiling/arch35/conv_template_utils.h"

namespace optiling {
namespace conv_ops_tiling {
namespace w5hd_mmode_9201 {
bool TryPlan(const ConvAscendcShapesInfo& shape, const ConvAscendcAttrInfo& attrs, const ConvAscendcDescInfo& desc,
             const ConvAscendcTilingFlag& flags, conv_tiling::Conv3dTiling& api, NumBlocksRes& blocks);

} // namespace w5hd_mmode_9201
} // namespace conv_ops_tiling
} // namespace optiling
#endif // OPS_CONV3D_V2_TM_TILING_PLAN_H
