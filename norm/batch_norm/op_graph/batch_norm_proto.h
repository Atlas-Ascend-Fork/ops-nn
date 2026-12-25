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
 * \file batch_norm_proto.h
 * \brief
 */
#ifndef OPS_NORM_BATCH_NORM_PROTO_H_
#define OPS_NORM_BATCH_NORM_PROTO_H_

#include "graph/operator_reg.h"

namespace ge {

/**
 * @brief Performs batch normalization with support for training/inference modes.
 *
 * @par Inputs
 * Five inputs, with format constraints as follows:
 * @li x: A tensor of type float16, bfloat16, or float32. The rank is determined by the data format of "x":
 *        - NHWC: 4D (batch, height, width, channels).
 *        - NCHW: at least 2D (batch, channels, ...).
 *        - NDHWC: 5D (batch, depth, height, width, channels).
 *        - NCDHW: 5D (batch, channels, depth, height, width).
 *        - ND: at least 2D.
 *        For NCHW, NCDHW and ND, the channel is dim 1; for NHWC and NDHWC, the channel is the last dim.
 *        Empty tensors are not supported: every dimension of "x" must be greater than 0.
 * @li scale: A 1D tensor of type float32, with length equal to the number of channels in "x".
 *        Specifies the scaling factor (gamma) applied after normalization.
 * @li offset: A 1D tensor of type float32, with length equal to the number of channels in "x".
 *        Specifies the offset (beta) applied after scaling.
 * @li mean: A 1D tensor of type float32, with length equal to the number of channels in "x".
 *        - Inference mode (is_training=false): Must be provided as input, representing the
 *          moving mean computed during training.
 *        - Training mode (is_training=true): Optional input. It is read only when "variance" is also provided and
 *          exponential_avg_factor is not treated as 1.0f; otherwise it is ignored and "batch_mean" equals the mean
 *          of the current batch.
 * @li variance: A 1D tensor of type float32, with length equal to the number of channels in "x".
 *        - Inference mode (is_training=false): Must be provided as input, representing the
 *          moving variance computed during training.
 *        - Training mode (is_training=true): Optional input. It is read only when "mean" is also provided and
 *          exponential_avg_factor is not treated as 1.0f; otherwise it is ignored and "batch_variance" equals
 *          the Bessel-corrected variance of the current batch.
 *
 * @par Attributes
 * @li epsilon: Optional float32. Small value added to variance to avoid division by zero.
 *        Defaults to 0.0001f.
 * @li data_format: Optional string retained for framework compatibility. Defaults to "NHWC".
 *        Allowed values: "NHWC", "NCHW", "NDHWC", "NCDHW".
 *        The operator does not use this attribute to determine the data layout; the layout is determined by the
 *        data format of "x".
 * @li is_training: Optional bool. Specifies operation mode:
 *        - true: Training mode (computes batch mean/variance and updates moving stats).
 *        - false: Inference mode (uses provided mean/variance for normalization).
 *        Defaults to true.
 * @li exponential_avg_factor: Optional float32. Factor for updating moving averages during training.
 *        Formula: new_mean = (1 - exponential_avg_factor) * old_mean +
 *        exponential_avg_factor * (mean of the current batch).
 *        A value within a relative tolerance of 1e-6 of 1.0f is treated as 1.0f, i.e. "mean" and "variance" are
 *        not used. Defaults to 1.0f.
 *
 * @par Outputs
 * Six required outputs, with shape and format matching "x" unless specified:
 * @li y: A tensor with the same rank, type, and format as "x", containing normalized values.
 * @li batch_mean: A 1D tensor of type float32 (channel dimension).
 *        - Training mode: Mean of the current batch (computed over the reduction dimensions). When
 *          exponential_avg_factor is not treated as 1.0f and both "mean" and "variance" are provided, it is
 *          the updated running mean: exponential_avg_factor * (mean of the current batch) +
 *          (1 - exponential_avg_factor) * input "mean"; otherwise it equals the mean of the current batch.
 *        - Inference mode: Equal to input "mean".
 * @li batch_variance: A 1D tensor of type float32 (channel dimension).
 *        - Training mode: Variance of the current batch with Bessel's correction (biased variance * R / (R - 1),
 *          where R is the number of elements per channel). When exponential_avg_factor is not treated as 1.0f
 *          and both "mean" and "variance" are provided, the Bessel-corrected variance is further updated as
 *          exponential_avg_factor * (Bessel-corrected variance of the current batch) +
 *          (1 - exponential_avg_factor) * input "variance".
 *        - Inference mode: Equal to input "variance".
 * @li reserve_space_1: A 1D tensor of type float32 (channel dimension). Reserved for gradient computation.
 *        - Training mode: Mean of the current batch, not updated by the moving average.
 *        - Inference mode: Same as input "mean".
 * @li reserve_space_2: A 1D tensor of type float32 (channel dimension). Reserved for gradient computation.
 *        - Training mode: saved inv_var (1/sqrt(epsilon + variance), where "variance" is the biased batch
 *          variance without Bessel's correction), to be reused in the backward gradient computation.
 *        - Inference mode: Same as input "variance".
 * @li reserve_space_3: A 1D tensor of type float32 with exactly one element.
 *        Exists solely for TensorFlow compatibility and is never written by the operator.
 *
 * @par Dynamic shape and rank
 * At graph compilation, -1 denotes an unknown dimension and [-2] an unknown rank. They must be resolved to
 * concrete shapes before execution; the tiling rejects any dimension of "x" that is not greater than 0.
 */
REG_OP(BatchNorm)
    .INPUT(x, "T1")
    .INPUT(scale, "T2")
    .INPUT(offset, "T2")
    .OPTIONAL_INPUT(mean, "T2")
    .OPTIONAL_INPUT(variance, "T2")
    .OUTPUT(y, "T1")
    .OUTPUT(batch_mean, "T2")
    .OUTPUT(batch_variance, "T2")
    .OUTPUT(reserve_space_1, "T2")
    .OUTPUT(reserve_space_2, "T2")
    .OUTPUT(reserve_space_3, "T2")
    .ATTR(epsilon, Float, 1e-4f)
    .ATTR(data_format, String, "NHWC")
    .ATTR(is_training, Bool, true)
    .ATTR(exponential_avg_factor, Float, 1.0f)
    .DATATYPE(T1, TensorType({DT_FLOAT, DT_FLOAT16, DT_BF16}))
    .DATATYPE(T2, TensorType({DT_FLOAT}))
    .OP_END_FACTORY_REG(BatchNorm)
} // namespace ge

#endif // OPS_NORM_BATCH_NORM_PROTO_H_
