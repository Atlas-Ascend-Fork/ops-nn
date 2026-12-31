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
 * \file add_example_pypto_proto.h
 * \brief
 */
#ifndef OPS_OP_PROTO_INC_ADD_EXAMPLE_PYPTO_H_
#define OPS_OP_PROTO_INC_ADD_EXAMPLE_PYPTO_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
*@brief Returns x1 + x2.
*@par Inputs:
*Two inputs, including:
* @li x1: A ND Tensor. Must be one of the following types: float16.
* @li x2: A ND Tensor. Must be one of the following types: float16.

*@par Outputs:
*y: A ND Tensor. Must be one of the following types: float16.
*/
REG_OP(AddExamplePypto)
    .INPUT(x1, TensorType({DT_FLOAT16}))
    .INPUT(x2, TensorType({DT_FLOAT16}))
    .OUTPUT(y, TensorType({DT_FLOAT16}))
    .OP_END_FACTORY_REG(AddExamplePypto)

} // namespace ge

#endif // OPS_OP_PROTO_INC_ADD_EXAMPLE_PYPTO_H_
