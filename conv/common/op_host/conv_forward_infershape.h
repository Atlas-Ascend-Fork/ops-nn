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
 * \file conv_forward_infershape.h
 * \brief Shared declarations for forward convolution shape inference.
 *
 * The generic Conv2D-like entry points take only the standard operator parameter indices. Operator-specific
 * wrappers, input/output index layouts and extra output shape handling stay in each operator's host directory.
 */

#ifndef OPS_CONV_FORWARD_INFERSHAPE_H_
#define OPS_CONV_FORWARD_INFERSHAPE_H_

#include <cstdint>

#include <exe_graph/runtime/infer_shape_context.h>
#include <exe_graph/runtime/infer_shape_range_context.h>
#include "graph/ge_error_codes.h"

namespace ConvForward {
// Parameter indices of a standard convolution-like operator.
struct OpParamIdx {
    int32_t fMapIdx = 0;
    int32_t weightIdx = 0;
    int32_t biasIdx = 0;
    int32_t outputIdx = 0;
    int32_t strideIdx = 0;
    int32_t padIdx = 0;
    int32_t dilationIdx = 0;
    int32_t groupsIdx = 0;
    int32_t padModeIdx = 0;
    int32_t roundModeIdx = 0;
    // extend conv2d idx
    int32_t scale0Idx = 0;
    int32_t scale1Idx = 0;
    int32_t reluWeight0Idx = 0;
    int32_t reluWeight1Idx = 0;
    int32_t clipValue0Idx = 0;
    int32_t clipValue1Idx = 0;
    int32_t output1Idx = 0;
    int32_t enableRelu0Idx = 0;
    int32_t enableRelu1Idx = 0;
    int32_t dualOutIdx = 0;
};
} // namespace ConvForward

namespace Ops {
namespace NN {
namespace Conv {
using ConvForward::OpParamIdx;

// Generic Conv2D-like InferShape entry. It validates the common convolution inputs and attributes and writes the
// primary output shape selected by opParamIdx.outputIdx. It does not mirror any operator-specific secondary output.
ge::graphStatus InferShapeForConv2DLike(gert::InferShapeContext* context, const OpParamIdx& opParamIdx);

// Generic Conv2D-like InferShapeRange entry. It writes the output shape range selected by opParamIdx.outputIdx and
// does not mirror any operator-specific secondary output range.
ge::graphStatus InferShapeRangeForConv2DLike(gert::InferShapeRangeContext* context, const OpParamIdx& opParamIdx);
} // namespace Conv
} // namespace NN
} // namespace Ops

#endif // OPS_CONV_FORWARD_INFERSHAPE_H_
