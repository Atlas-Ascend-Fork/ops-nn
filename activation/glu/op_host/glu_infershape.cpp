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
 * \file glu_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "util/shape_util.h"
#include "register/op_impl_registry.h"
#include <string>
#include <vector>
#include "base/err_msg.h"

using namespace ge;

namespace {
constexpr size_t GLU_IN_X = 0;
constexpr size_t GLU_OUT_Y = 0;
constexpr size_t GLU_ATTR_DIM = 0;
const size_t SPLIT_NUM = 2;

const char* GetInferShapeNodeName(const gert::InferShapeContext* context)
{
    return (context == nullptr || context->GetNodeName() == nullptr) ? "glu" : context->GetNodeName();
}

void ReportInferShapeError(gert::InferShapeContext* context, const std::string& msgReason)
{
    const std::string msgOpName = std::string(GetInferShapeNodeName(context));
    REPORT_PREDEFINED_ERR_MSG("EZ1014", (std::vector<const char*>{"opName", "reason"}),
                              (std::vector<const char*>{msgOpName.c_str(), msgReason.c_str()}));
}

bool NormalizeAndCheckSplitDim(int64_t& splitDim, size_t xDimNum, int64_t rawSplitDim)
{
    if (splitDim < 0) {
        splitDim += xDimNum;
    }
    OP_CHECK_IF((splitDim < 0 || splitDim >= static_cast<int64_t>(xDimNum)),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    "GLU", "dim", std::to_string(rawSplitDim),
                    ("The value of attr [dim] must be in the range [-" + std::to_string(xDimNum) + ", " +
                     std::to_string(xDimNum - 1) + "], but got [" + std::to_string(rawSplitDim) + "]")),
                return false);
    return true;
}
} // namespace

namespace ops {
static ge::graphStatus InferShapeForGlu(gert::InferShapeContext* context)
{
    auto x_shape = context->GetInputShape(GLU_IN_X);
    OP_CHECK_IF(x_shape == nullptr, OP_LOGE_WITH_INVALID_INPUT(GetInferShapeNodeName(context), "x"),
                return ge::GRAPH_FAILED);
    auto out_shape_y = context->GetOutputShape(GLU_ATTR_DIM);
    if (out_shape_y == nullptr) {
        ReportInferShapeError(context,
                              "Shape inference could not store the shape of output 0. Contact technical support with "
                              "the operator name and this message");
        return ge::GRAPH_FAILED;
    };
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        ReportInferShapeError(context,
                              "Shape inference could not read the attributes of the operator, so the required "
                              "attribute dim is unavailable. Check that attribute dim is set to the dimension to be "
                              "split, in the range [-rank, rank - 1] of input x, and run again");
        return ge::GRAPH_FAILED;
    };

    auto split_dim_ptr = attrs->GetAttrPointer<int64_t>(GLU_ATTR_DIM);
    if (split_dim_ptr == nullptr) {
        ReportInferShapeError(context,
                              "Shape inference could not read the required attribute dim. Check that attribute dim is "
                              "set to the dimension to be split, in the range [-rank, rank - 1] of input x, and run "
                              "again");
        return ge::GRAPH_FAILED;
    };

    auto split_dim = *split_dim_ptr;
    *out_shape_y = *x_shape;
    size_t x_dim_num = x_shape->GetDimNum();

    OP_CHECK_IF(x_dim_num == 0,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    "GLU", "x", std::to_string(x_dim_num),
                    ("input x dim num is " + std::to_string(x_dim_num) + ", scalar input x is not supported")),
                return GRAPH_FAILED);

    OP_CHECK_IF(Ops::Base::IsUnknownRank(*x_shape), OP_LOGD("GLU", "input x is unknown rank, no need to check."),
                return GRAPH_SUCCESS);

    if (!NormalizeAndCheckSplitDim(split_dim, x_dim_num, *split_dim_ptr)) {
        return GRAPH_FAILED;
    }

    // 动态shape场景split_dim_value传入-1不做处理
    auto split_dim_value = x_shape->GetDim(split_dim);
    if (split_dim_value > 0) {
        out_shape_y->SetDim(split_dim, split_dim_value / SPLIT_NUM);
    }
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(GLU).InferShape(InferShapeForGlu);
} // namespace ops
