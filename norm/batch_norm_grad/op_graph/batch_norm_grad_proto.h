/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file batch_norm_grad_proto.h
 * \brief
 */

#ifndef OPS_BATCH_NORM_GRAD_PROTO_H_
#define OPS_BATCH_NORM_GRAD_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {
/**
*@brief Performs the backpropagation of BatchNorm.

*@par Inputs:
* Six inputs, including:
*@li y_backprop: A Tensor of type bfloat16, float16 or float32, with format NCHW, NHWC, NDHWC or NCDHW, for the
* gradient. NCHW and NHWC require 4D, NCDHW and NDHWC require 5D. The ND format, scalar (0D) input and empty tensors
* (a dimension not greater than 0) are not supported.
*@li x: A Tensor of the same shape, format and dtype as "y_backprop".
*@li scale: A 1D Tensor of type float32, with format ND, shape must be C channel.
*@li reserve_space_1: A 1D Tensor of type float32, with format ND, shape must be C channel. It is an output of
BatchNorm.
* When in training mode, it represents the saved mean of "x". And in inference mode, it represents the running mean of
"x".
*@li reserve_space_2: A 1D Tensor of type float32, with format ND, shape must be C channel. It is an output of
BatchNorm.
* When in training mode, it represents the saved inverse standard deviation of "x". And in inference mode, it represents
the running variance of "x".
*@li reserve_space_3: An unused optional Tensor of type float32, with format ND. It is a placeholder input
and its content is not involved in calculations. \n

*@par Attributes:
*@li epsilon: An optional float32. Defaults to "1e-4". A small float number used to add with the running variance of
"x" in inference mode. It is not used in training mode, and its value is not validated.
*@li data_format: An optional string. Defaults to "NHWC". Allowed values: "NHWC", "NCHW", "NDHWC", "NCDHW".
Retained for framework compatibility; the operator does not use this attribute to determine the data layout.
The layout is determined by the formats of "y_backprop" and "x".
*@li is_training: An optional bool. Defaults to "true". Specifies the operation is for training (default) or inference.
*@li output_mask: An optional ListBool. Defaults to [true, false, false]. Valid only in inference mode, where its
* length must be 3 (the length is not validated in training mode); it determines whether the outputs "x_backprop",
* "scale_backprop" and "offset_backprop" contain actual results. In training mode this attribute is ignored. \n

*@par Outputs:
*@li x_backprop: A Tensor of the same shape, rank, format and dtype as "x", for the gradient of "x".
*@li scale_backprop: A Tensor of type float32, with format ND, for the gradient of "scale", the same shape as scale.
*@li offset_backprop: A Tensor of type float32, with format ND, for the gradient of "offset", the same shape as scale.
*@li reserve_space_4: A Tensor of type float32, with format ND. Unused placeholder to match the output count of
* the TensorFlow operator FusedBatchNormGradV3. Its shape is a fixed 1-D zero-length shape {0}, and it contains
* no valid data.
*@li reserve_space_5: A Tensor of type float32, with format ND. Unused placeholder to match the output count of
* the TensorFlow operator FusedBatchNormGradV3. Its shape is a fixed 1-D zero-length shape {0}, and it contains
 * no valid data. \n

 *@par Formulas:
 * Let "dy" denote "y_backprop", "gamma" denote "scale", "m" denote the number of elements per channel, and "SUM_R"
 * denote the summation over all elements of one channel. \n
 * Training mode (mean = reserve_space_1, rstd = reserve_space_2):
 * x_hat = (x - mean) * rstd; scale_backprop = SUM_R(dy * x_hat); offset_backprop = SUM_R(dy);
 * x_backprop = gamma * rstd * (dy - (x_hat * scale_backprop + offset_backprop) / m). \n
 * Inference mode (running_mean = reserve_space_1, running_var = reserve_space_2):
 * rstd = 1 / sqrt(running_var + epsilon); x_backprop = dy * rstd * gamma;
 * scale_backprop = SUM_R(dy * (x - running_mean) * rstd); offset_backprop = SUM_R(dy). \n

 *@attention Constraints:
 * The preceding layer of this operator must be operator BatchNorm. \n
 * "y_backprop", "x" and "x_backprop" must have the same rank and format: 4D for NCHW/NHWC and 5D for NCDHW/NDHWC. \n
 * Empty tensors are not supported: every dimension of "y_backprop" must be greater than 0. \n
 * "scale", "reserve_space_1", "reserve_space_2", "scale_backprop" and "offset_backprop" are 1D tensors whose length
 * equals the number of channels. \n
 * "y_backprop" and "x" must have the same dtype; "scale", "reserve_space_1", "reserve_space_2" and "reserve_space_3"
 * must be float32. \n
 * The inputs are declared as AutoContiguous, so non-contiguous inputs are converted by the framework. \n
 * At graph compilation, -1 denotes an unknown dimension and [-2] an unknown rank. They must be resolved to concrete
 * shapes before execution; the tiling rejects any dimension of "y_backprop" that is not greater than 0. \n

*@see BatchNorm
*@par Third-party framework compatibility
* Compatible with the TensorFlow operator FusedBatchNormGradV3. The TensorFlow conversion plugin delivered in
* this repository registers the origin operator mapping for FusedBatchNormGradV3 only; mappings for
* FusedBatchNormGrad and FusedBatchNormGradV2 are not provided by the delivered plugin.
*/
REG_OP(BatchNormGrad)
    .INPUT(y_backprop, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(x, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .INPUT(scale, TensorType({DT_FLOAT}))
    .INPUT(reserve_space_1, TensorType({DT_FLOAT}))
    .INPUT(reserve_space_2, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(reserve_space_3, TensorType({DT_FLOAT}))
    .OUTPUT(x_backprop, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .OUTPUT(scale_backprop, TensorType({DT_FLOAT}))
    .OUTPUT(offset_backprop, TensorType({DT_FLOAT}))
    .OUTPUT(reserve_space_4, TensorType({DT_FLOAT}))
    .OUTPUT(reserve_space_5, TensorType({DT_FLOAT}))
    .ATTR(epsilon, Float, 1e-4)
    .ATTR(data_format, String, "NHWC")
    .ATTR(is_training, Bool, true)
    .ATTR(output_mask, ListBool, {true, false, false})
    .OP_END_FACTORY_REG(BatchNormGrad)

} // namespace ge
#endif // OPS_BATCH_NORM_GRAD_PROTO_H_
