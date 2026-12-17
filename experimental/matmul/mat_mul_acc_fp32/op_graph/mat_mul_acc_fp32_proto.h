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
 * \file mat_mul_acc_fp32_proto.h
 * \brief
 */
#ifndef OP_PROTO_MAT_MUL_ACC_FP32_PROTO_H_
#define OP_PROTO_MAT_MUL_ACC_FP32_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
*@brief Computes a matmul whose output is the fp32 accumulator: acc = a @ b.

* @par Inputs:
* Two inputs, both ND and 2-D:
* a: A matrix of dtype float16, shape [M, K].
* b: A matrix of dtype float16, shape [K, N].

* @par Outputs:
* acc: A matrix of dtype float32, shape [M, N]. The fp32 accumulator before any
* downstream rounding.

* @par Restrictions:
* Warning: This operator supports only float16 inputs and a float32 output.
*/
REG_OP(MatMulAccFp32)
    .INPUT(a, TensorType({DT_FLOAT16}))
    .INPUT(b, TensorType({DT_FLOAT16}))
    .OUTPUT(acc, TensorType({DT_FLOAT}))
    .OP_END_FACTORY_REG(MatMulAccFp32)

} // namespace ge
#endif // OP_PROTO_MAT_MUL_ACC_FP32_PROTO_H_
