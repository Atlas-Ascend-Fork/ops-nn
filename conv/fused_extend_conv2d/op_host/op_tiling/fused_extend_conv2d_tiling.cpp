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
 * \file fused_extend_conv2d_tiling.cpp
 *        fuse_type / dual_output / y_dtype / y_req_dtype / act_type / scale_deq / scale_req / offset_req
 */

#include "error_util.h"
#include "arch51/fused_extend_conv2d_tiling_impl.h"
#include "op_host/tiling_templates_registry.h"
#include "register/op_def_registry.h"
#include "op_common/op_host/util/op_const_def.h"
#include "../../../common/op_host/op_tiling/conv_tiling_templates_registry.h"

using namespace optiling::conv_ops_tiling;

namespace optiling {
// using op_tiling register capability in "tiling_templates_registry" for AscendC fusedconv2d operator
CONV_REGISTER_TILING_TEMPLATE(FusedExtendConv2D, FusedExtendConv2dTiling, static_cast<int32_t>(Ops::Base::DAV_5162), 0);

IMPL_OP_OPTILING(FusedExtendConv2D).Tiling(ConvTilingFunc).TilingParse<ConvTilingParseInfo>(TilingPrepareForConv);
} // namespace optiling
