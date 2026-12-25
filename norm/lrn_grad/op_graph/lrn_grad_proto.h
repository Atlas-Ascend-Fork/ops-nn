/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file lrn_grad_proto.h
 * \brief GEIR prototype of the LRNGrad operator (reuses the canndev REG_OP(LRNGrad) interface, enabled on 950PR and
 * 960DT)
 *
 * Same name, signature and default values as TensorFlow LRNGrad; the tf_plugin (framework/
 * lrn_grad_tf_plugin.cpp, AutoMappingFn + ImplyType::TVM) passes it through without any conversion.
 */
#ifndef OPS_NN_NORM_LRN_GRAD_PROTO_H_
#define OPS_NN_NORM_LRN_GRAD_PROTO_H_

#include "graph/operator_reg.h"
#include "graph/types.h"

namespace ge {

/**
 * @brief LRNGrad computes the backward gradient z = dL/dx of LRN (Local Response Normalization). \n
 * The normalization window slides along the C dimension (NCHW), window width = 2*depth_radius+1. \n
 *
 * @par Inputs:
 * @li grads: 4D Tensor, upstream gradient dL/dy, dtype float16/float32, format NCHW. \n
 * @li x: 4D Tensor, input of the LRN forward pass (source of truth of D), same shape and dtype as grads. \n
 * @li y: 4D Tensor, output of the LRN forward pass (feeds the y*grads/D cross term), same shape and dtype as grads. \n
 *
 * @par Outputs:
 * @li z: 4D Tensor, backward gradient dL/dx, same shape and dtype as grads. \n
 *
 * @par Attributes:
 * @li depth_radius: Int, radius of the normalization window, window width = 2*depth_radius+1, default 5,
 *     value range [0, 48] (kernel capability). \n
 * @li bias: Float, constant term k of the denominator, default 1.0, must be positive. \n
 * @li alpha: Float, scale factor alpha (TF semantics, not divided by the window width), default 1.0,
 *     must be positive. \n
 * @li beta: Float, exponent beta, default 0.5, must be positive. \n
 *
 * @par Third-party framework compatibility
 * Compatible with the TensorFlow operator LRNGrad.
 */
REG_OP(LRNGrad)
    .INPUT(grads, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT}))
    .INPUT(y, TensorType({DT_FLOAT16, DT_FLOAT}))
    .OUTPUT(z, TensorType({DT_FLOAT16, DT_FLOAT}))
    .ATTR(depth_radius, Int, 5)
    .ATTR(bias, Float, 1.0)
    .ATTR(alpha, Float, 1.0)
    .ATTR(beta, Float, 0.5)
    .OP_END_FACTORY_REG(LRNGrad)

} // namespace ge

#endif // OPS_NN_NORM_LRN_GRAD_PROTO_H_
