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
 * \file fused_extend_conv2d_proto.h
 * \brief FusedExtendConv2D operator prototype.
 */

#ifndef FUSED_EXTENDCONV2D_PROTO_H
#define FUSED_EXTENDCONV2D_PROTO_H

#include "graph/operator_reg.h"
namespace ge {

/**
 * @brief FusedExtendConv2D computes Conv followed by a shared activation and a Vector fusion tail.
 * @par Inputs:
 * @li x: Required 4D input, NCHW origin format.
 * @li filter: Required 4D convolution filter, NCHW origin format.
 * @li bias: Optional bias.
 * @li x2: Optional fp16 ND second input of element-wise add.
 * @li relu_weight: Optional DT_FLOAT ND ReLU weight.
 * @li relu_value: Optional ND ReLU value.
 * @li scale_deq: Optional ND dequantization parameter, DT_INT64 / DT_UINT64.
 * @li scale_req: Optional ND requantization parameter, DT_INT64 / DT_UINT64 / DT_FLOAT.
 * @li offset_req: Optional DT_FLOAT ND requantization offset.
 * @par Outputs:
 * @li y: Required 4D NCHW output, including the non-quantized output.
 * @li y_req: Required 4D NCHW requantized output.
 * @par Attributes:
 * @li strides: Required ListInt convolution strides.
 * @li pads: Optional ListInt convolution pads.
 * @li dilations: Optional ListInt convolution dilations.
 * @li groups: Optional Int convolution groups.
 * @li data_format: Optional String convolution data format.
 * @li offset_x: Optional Int convolution offset.
 * @li round_mode: Optional String rounding mode.
 * @li pad_mode: Optional String padding mode.
 * @li op_impl_mode: Optional Int implementation mode.
 * @li dual_output: Optional Bool, exposes fp16 y together with int8 y_req for requantization.
 * @li y_dtype: Optional Int dtype of output y.
 * @li y_req_dtype: Optional Int dtype of output y_req.
 * @li act_type: Optional String shared activation type for both outputs:
 * ["none", "sigmoid", "silu", "gelu", "tanh", "relu", "leakyrelu", "prelu"].
 * @li fuse_type: Optional String Vector fusion type: ["none", "add", "add_relu"]. none is quant-only (no Add tail).
 */
REG_OP(FusedExtendConv2D)
    .INPUT(x, TensorType({DT_FLOAT16, DT_FLOAT, DT_INT8, DT_BF16, DT_FLOAT8_E4M3FN}))
    .INPUT(filter, TensorType({DT_FLOAT16, DT_FLOAT, DT_INT8, DT_BF16, DT_FLOAT8_E4M3FN}))
    .OPTIONAL_INPUT(bias, TensorType({DT_FLOAT16, DT_FLOAT, DT_INT32, DT_BF16}))
    .OPTIONAL_INPUT(x2, TensorType({DT_FLOAT16}))
    .OPTIONAL_INPUT(relu_weight, TensorType({DT_FLOAT}))
    .OPTIONAL_INPUT(relu_value, TensorType({DT_FLOAT16, DT_INT8, DT_BF16, DT_FLOAT8_E4M3FN, DT_HIFLOAT8}))
    .OPTIONAL_INPUT(scale_deq, TensorType({DT_INT64, DT_UINT64}))
    .OPTIONAL_INPUT(scale_req, TensorType({DT_INT64, DT_UINT64, DT_FLOAT}))
    .OPTIONAL_INPUT(offset_req, TensorType({DT_FLOAT}))
    .OUTPUT(y, TensorType({DT_FLOAT16, DT_FLOAT, DT_INT8, DT_BF16, DT_FLOAT8_E4M3FN}))
    .OUTPUT(y_req, TensorType({DT_FLOAT16, DT_FLOAT, DT_INT8, DT_BF16, DT_FLOAT8_E4M3FN}))
    .REQUIRED_ATTR(strides, ListInt)
    .ATTR(pads, ListInt, {0, 0, 0, 0})
    .ATTR(dilations, ListInt, {1, 1, 1, 1})
    .ATTR(groups, Int, 1)
    .ATTR(data_format, String, "NCHW")
    .ATTR(offset_x, Int, 0)
    .ATTR(round_mode, String, "rint")
    .ATTR(pad_mode, String, "SPECIFIC")
    .ATTR(op_impl_mode, Int, 0)
    .ATTR(dual_output, Bool, false)
    .ATTR(y_dtype, Int, -1)
    .ATTR(y_req_dtype, Int, -1)
    .ATTR(act_type, String, "none")
    .ATTR(fuse_type, String, "none")
    .OP_END_FACTORY_REG(FusedExtendConv2D)

} // namespace ge
#endif // FUSED_EXTENDCONV2D_PROTO_H
