/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_NN_EXPERIMENTAL_DEPTHWISE_CONV1D_PROTO_H
#define OPS_NN_EXPERIMENTAL_DEPTHWISE_CONV1D_PROTO_H

#include "graph/operator_reg.h"

namespace ge {
// Note: `bias` is declared as a required input for uniform kernel GM arguments;
// when `has_bias == 0`, callers pass a non-null placeholder tensor (e.g. weight)
// and the kernel does not read bias data.
REG_OP(DepthwiseConv1d)
    .INPUT(x, TensorType({DT_BF16, DT_FLOAT}))
    .INPUT(weight, TensorType({DT_BF16, DT_FLOAT}))
    .INPUT(bias, TensorType({DT_BF16, DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_BF16, DT_FLOAT}))
    .ATTR(pad, Int, 0)
    .ATTR(has_bias, Int, 0)
    .ATTR(is_nlc, Int, 0)
    .ATTR(dilation, Int, 1)
    .ATTR(enable_hf32, Int, 0)
    .OP_END_FACTORY_REG(DepthwiseConv1d)
} // namespace ge

#endif // OPS_NN_EXPERIMENTAL_DEPTHWISE_CONV1D_PROTO_H
