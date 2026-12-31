/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_NN_INDEX_SCATTER_ADD_WITH_AXIS_PROTO_H_
#define OPS_NN_INDEX_SCATTER_ADD_WITH_AXIS_PROTO_H_

#include "graph/operator_reg.h"
#include "graph/operator.h"

namespace ge {
/**
* @brief Adds sparse "updates" to a variable reference.

* @par Inputs:
* Three inputs, including:
* @li var: An ND Tensor .
* Must be one of the following types: float16, bfloat16, float32, int32, int8, uint8

* @li indices: An ND Tensor of type int32 or int64

* @li updates: An ND Tensor .
* Must have the same data type as var.

* @par Attributes:
* axis: A required int. The axis along which to index. \n

* @par Outputs:
* var: A Tensor. Has the same type and format as input "var" . \n

* @par Third-party framework compatibility
* Compatible with the PyTorch operator ScatterAdd.
*/
#ifndef OPS_PROTO_DEF_SCATTERADDWITHAXIS
#define OPS_PROTO_DEF_SCATTERADDWITHAXIS
REG_OP(ScatterAddWithAxis)
    .INPUT(var, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT, DT_INT32, DT_INT8, DT_UINT8}))
    .INPUT(indices, TensorType::IndexNumberType())
    .INPUT(updates, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT, DT_INT32, DT_INT8, DT_UINT8}))
    .OUTPUT(var, TensorType({DT_FLOAT16, DT_BF16, DT_FLOAT, DT_INT32, DT_INT8, DT_UINT8}))
    .REQUIRED_ATTR(axis, Int)
    .OP_END_FACTORY_REG(ScatterAddWithAxis)
#endif // OPS_PROTO_DEF_SCATTERADDWITHAXIS
} // namespace ge

#endif // OPS_NN_INDEX_SCATTER_ADD_WITH_AXIS_PROTO_H_
