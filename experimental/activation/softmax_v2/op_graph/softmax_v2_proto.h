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
 * \file softmax_v2_proto.h
 * \brief
 */
#ifndef EXPERIMENTAL_SOFTMAX_V2_PROTO_H_
#define EXPERIMENTAL_SOFTMAX_V2_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
 * @brief Computes softmax along one dimension, preserving the input shape.
 *
 * @par Inputs:
 * x: An ND tensor. Ascend 910B supports float16 and float32. Ascend 950PR&950DT
 * additionally support bfloat16 and ranks from 1 to 8. Double uses AI CPU.
 *
 * @par Attributes:
 * @li axes: A single reduction axis for Ascend 950PR&950DT. Defaults to {-1}.
 * @li half_to_float: Promote float16 output to float32 on Ascend 950PR&950DT.
 * Defaults to false.
 * @li dim: Reduction dimension for Ascend 910B. Defaults to 3.
 *
 * @par Outputs:
 * y: An ND tensor with the same shape as x and the same type unless promoted.
 */
REG_OP(SoftmaxV2)
    .INPUT(x, TensorType({DT_DOUBLE, DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_DOUBLE, DT_FLOAT16, DT_BF16, DT_FLOAT}))
    .ATTR(axes, ListInt, {-1})
    .ATTR(half_to_float, Bool, false)
    .ATTR(dim, Int, 3)
    .OP_END_FACTORY_REG(SoftmaxV2)

} // namespace ge
#endif
