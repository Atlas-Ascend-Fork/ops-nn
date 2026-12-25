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
 * \file rms_norm_quant_v3_proto.h
 * \brief
 */
#ifndef OPS_NORM_RMS_NORM_QUANT_V3_PROTO_H_
#define OPS_NORM_RMS_NORM_QUANT_V3_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
* @brief RmsNormQuantV3 operator interface implementation.
* Extends RmsNormQuantV2 with optional rstd output.
* Calculating input: x, gamma, scales1, scales2, zero_points1, zero_points2, beta \n
* Calculating process: \n
*  rstd = np.rsqrt(np.mean(np.power(x, 2), reduce_axis, keepdims=True) + epsilon) \n
*  rmsnorm_out = x * rstd * gamma + beta \n
*  if div_mode is true: \n
*    y1 = round(rmsnorm_out / scales1 + zero_points1) \n
*    y2 = round(rmsnorm_out / scales2 + zero_points2) \n
*  if div_mode is false: \n
*    y1 = round(rmsnorm_out * scales1 + zero_points1) \n
*    y2 = round(rmsnorm_out * scales2 + zero_points2) \n

* @par Inputs
* @li x: A tensor. Support dtype: float32/float16/bfloat16, support format: ND.
*        The shape supports at least 1 dimension, and at most 8 dimensions.
* @li gamma: A tensor. Describing the weight of the rmsnorm operation.
*            Support dtype: float32/float16/bfloat16, support format: ND.
*            The shape supports 1 to 8 dimensions (no more than the rank of x) and must match the trailing dimensions
*            of x.
* @li scales1: A tensor. Describing the weight of the first quant operation.
*              Support dtype: float32/float16/bfloat16, support format: ND.
*              The shape must be a scalar, all-1, or match the trailing axes of x with the same number of elements as
*              gamma (differing from gamma only in leading 1-dims), with at most 8 dimensions.
* @li scales2: An optional input tensor. Describing the weight of the second quant operation.
*              Support dtype: float32/float16/bfloat16, support format: ND.
*              The shape must be the same as scales1, with at most 8 dimensions.
* @li zero_points1: An optional input tensor. Describing the bias of the first quant operation.
*                   Support dtype: int32/int8/float32/float16/bfloat16, support format: ND.
*                   The shape must be the same as scales1, with at most 8 dimensions.
* @li zero_points2: An optional input tensor. Describing the bias of the second quant operation.
*                   Support dtype: int32/int8/float32/float16/bfloat16, support format: ND.
*                   The shape must be the same as scales2, with at most 8 dimensions.
* @li beta: An optional input tensor. Describing the bias of the rmsnorm operation.
*           Support dtype: float32/float16/bfloat16, support format: ND.
*           The shape supports 1 to 8 dimensions and must match gamma.

* @par Attributes
* @li epsilon: An optional attribute. Describing the epsilon of the rmsnorm operation.
*              The type is float. Defaults to 1e-6.
* @li div_mode: An optional attribute. When div_mode is true, the quant operation uses division, otherwise, uses
*               multiplication.
*               The type is bool. Defaults to true.
* @li dst_type: An optional attribute. Output y1/y2 data type enum value. Support DT_INT8, DT_INT4, DT_HIFLOAT8,
*               DT_FP8_E5M2, DT_FP8_E4M3FN. Defaults to DT_INT8.
* @li output_rstd: An optional attribute. Whether to output rstd. The type is bool. Defaults to false.

* @par Outputs
* @li y1: A tensor. Describing the output of the first quant operation.
*                   Support dtype: int8/int4/hifloat8/float8e5m2/float8e4m3fn, support format: ND.
*                   The shape supports at least 1 dimension, and at most 8 dimensions.
* @li y2: A tensor. Describing the output of the second quant operation.
*                   Support dtype: int8/int4/hifloat8/float8e5m2/float8e4m3fn, support format: ND.
*                   The shape supports at least 1 dimension, and at most 8 dimensions. When scales2 is absent,
*                   y2 is an invalid placeholder tensor with shape [0] if x is empty, and shape [1] otherwise.
* @li rstd: A tensor. Describing the output of the reciprocal of standard deviation from RMS normalization.
*                     Support dtype: float32, support format: ND.
*                     The shape supports at least 1 dimension, and at most 8 dimensions.

* @attention Constraints
* @li When x dtype is FLOAT32, scales1/scales2 and zero_points1/zero_points2 must also be FLOAT32.
* @li When x dtype is FLOAT16 or BFLOAT16 and scales1/scales2 dtype is FLOAT32,
*     zero_points1/zero_points2 dtype must be FLOAT32 or INT32.
* @li When x dtype is FLOAT16 or BFLOAT16 and scales1/scales2 dtype is not FLOAT32,
*     scales1/scales2 dtype must match x dtype, and zero_points1/zero_points2 dtype must match x dtype or be INT8.
* @li When y dtype is INT4, the last dimension of x, gamma, and beta must be even.
* @li zero_points2 can only be provided when scales2 is present.
* @li In GE graph mode (operator IR), gamma and optional beta support 1 to 8 dimensions (rank <= rank of x, with gamma
*     matching the trailing dimensions of x for multi-axis normalization and beta matching gamma); the
*     aclnnRmsNormQuantV3 API restricts gamma and beta to 1-2 dimensions ([H] or [1, H], normalizing only the last axis
*     of x).
*/

REG_OP(RmsNormQuantV3)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(gamma, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .INPUT(scales1, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OPTIONAL_INPUT(scales2, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OPTIONAL_INPUT(zero_points1, TensorType({DT_INT32, DT_INT8, DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OPTIONAL_INPUT(zero_points2, TensorType({DT_INT32, DT_INT8, DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OPTIONAL_INPUT(beta, TensorType({DT_FLOAT16, DT_FLOAT, DT_BF16}))
    .OUTPUT(y1, TensorType({DT_INT8, DT_INT4, DT_HIFLOAT8, DT_FP8_E5M2, DT_FP8_E4M3FN}))
    .OUTPUT(y2, TensorType({DT_INT8, DT_INT4, DT_HIFLOAT8, DT_FP8_E5M2, DT_FP8_E4M3FN}))
    .OUTPUT(rstd, TensorType({DT_FLOAT}))
    .ATTR(epsilon, Float, 1e-6f)
    .ATTR(div_mode, Bool, true)
    .ATTR(dst_type, Int, DT_INT8)
    .ATTR(output_rstd, Bool, false)
    .OP_END_FACTORY_REG(RmsNormQuantV3)
} // namespace ge

#endif // OPS_NORM_RMS_NORM_QUANT_V3_PROTO_H_
