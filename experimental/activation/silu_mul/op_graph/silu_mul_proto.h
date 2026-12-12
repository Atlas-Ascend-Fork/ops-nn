/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * Copyright (c) 2025 联通（广东）产业互联网有限公司.
 */

/*!
 * \file nn_activation.h
 * \brief
 */

#ifndef OPS_BUILT_IN_OP_PROTO_INC_NN_SILU_MUL_H_
#define OPS_BUILT_IN_OP_PROTO_INC_NN_SILU_MUL_H_

#include "graph/operator_reg.h"

namespace ge {
/**
    * @brief Performs Silu multiplication. z = silu(x) * y. \n

    * @par Inputs:
    * x: A tensor of type float, float16 or bfloat16. Shape support 2D ~ 8D.
    * The format must be ND.
    * y: A tensor of type float, float16 or bfloat16. Shape support 2D ~ 8D.
    * The format must be ND.

    * @par Outputs:
    * z: A tensor has the same type and format as "x".
    * Other dimensions of its shape are the same as those of "x". \n
    */
REG_OP(SiluMul)
    .INPUT(x, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .INPUT(y, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(z, TensorType({DT_BF16, DT_FLOAT16, DT_FLOAT}))
    .OP_END_FACTORY_REG(SiluMul)

} // namespace ge
#endif // OPS_BUILT_IN_OP_PROTO_INC_NN_SILU_MUL_H_