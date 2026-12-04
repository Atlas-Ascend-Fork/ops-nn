/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file log_softmax_grad_tiling_base.cpp
 * \brief
 */

#include "op_common/op_host/tiling_base_util.h"
#include "op_host/tiling_templates_registry.h"
#include "log_softmax_grad_tiling.h"

namespace optiling {
using namespace Ops::Base;
ge::graphStatus LogSoftmaxGradTilingBase::GetAndCheckDtypes()
{
    OP_LOGD("LogSoftmaxGradTilingBase", "check dtypes enter");
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);

    auto gradDesc = context_->GetInputDesc(CONST_ZERO);
    OP_CHECK_NULL_WITH_CONTEXT(context_, gradDesc);
    auto gradDtype = gradDesc->GetDataType();

    auto xDesc = context_->GetInputDesc(CONST_ONE);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xDesc);
    xDtype_ = xDesc->GetDataType();

    auto yDesc = context_->GetOutputDesc(CONST_ZERO);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yDesc);
    yDtype_ = yDesc->GetDataType();
    if ((gradDtype != yDtype_) || (xDtype_ != yDtype_)) {
        std::string dtypeMsg = ToString(gradDtype) + ", " + ToString(xDtype_) + " and " + ToString(yDtype_);
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), "grad, x and y", dtypeMsg.c_str(),
                                               "The dtypes of input grad, input x and output y must be the same");
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(
        (xDtype_ != ge::DT_FLOAT16) && (xDtype_ != ge::DT_FLOAT) && (xDtype_ != ge::DT_BF16),
        OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "x", ToString(xDtype_).c_str(), "FLOAT, FLOAT16 or BF16"),
        return ge::GRAPH_FAILED);

    xDtypeSize_ = xDtype_ == ge::DT_FLOAT ? FLOAT32_BYTES : FLOAT16_BYTES;
    yDtypeSize_ = xDtypeSize_;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LogSoftmaxGradTilingBase::GetDimsAndCheckShapeValid()
{
    auto xShape = context_->GetInputShape(CONST_ZERO);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShape);
    auto xStorageShape = Ops::Base::EnsureNotScalar(xShape->GetStorageShape());
    xShapeSize_ = xStorageShape.GetDimNum();

    auto xShape1 = context_->GetInputShape(CONST_ONE);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShape1);
    auto xStorageShape1 = Ops::Base::EnsureNotScalar(xShape1->GetStorageShape());
    int64_t xShapeSize1 = xStorageShape1.GetDimNum();

    auto yShape = context_->GetOutputShape(CONST_ZERO);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yShape);
    auto yStorageShape = Ops::Base::EnsureNotScalar(yShape->GetStorageShape());
    int64_t yShapeSize = yStorageShape.GetDimNum();
    if (xShapeSize_ != yShapeSize || xShapeSize_ != xShapeSize1) {
        std::string dimNumMsg = std::to_string(xShapeSize_) + ", " + std::to_string(xShapeSize1) + " and " +
                                std::to_string(yShapeSize);
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            context_->GetNodeName(), "grad, x and y", dimNumMsg.c_str(),
            "The shape dims of input grad, input x and output y must be the same");
        return ge::GRAPH_FAILED;
    }

    if (xShapeSize_ > MAX_DIMS) {
        std::string correctMsg = "less than or equal to " + std::to_string(MAX_DIMS);
        OP_LOGE_FOR_INVALID_SHAPEDIM(context_->GetNodeName(), "grad", std::to_string(xShapeSize_).c_str(),
                                     correctMsg.c_str());
        return ge::GRAPH_FAILED;
    }

    OP_CHECK_IF(xShapeSize_ == CONST_ZERO,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "grad", "0",
                                                         "The shape dim of input grad must be greater than 0"),
                return ge::GRAPH_FAILED);

    xShape_.resize(xShapeSize_);
    for (int i = 0; i < xShapeSize_; i++) {
        if (xStorageShape.GetDim(i) != yStorageShape.GetDim(i) || xStorageShape.GetDim(i) != xStorageShape1.GetDim(i)) {
            std::string shapesMsg = ToString(xStorageShape) + ", " + ToString(xStorageShape1) + " and " +
                                    ToString(yStorageShape);
            std::string reasonMsg = "The shapes of input grad, input x and output y must be the same";
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context_->GetNodeName(), "grad, x and y", shapesMsg.c_str(),
                                                   reasonMsg.c_str());
            return ge::GRAPH_FAILED;
        }
        OP_CHECK_IF(
            xStorageShape.GetDim(i) <= CONST_ZERO,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "grad", ToString(xStorageShape).c_str(),
                                                  "All axes of input grad must be positive numbers"),
            return ge::GRAPH_FAILED);
        xShape_[i] = xStorageShape.GetDim(i);
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LogSoftmaxGradTilingBase::GetAndCheckAxes()
{
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    auto axisListPtr = attrs->GetListInt(CONST_ZERO);
    if (axisListPtr == nullptr || axisListPtr->GetSize() == CONST_ZERO) {
        // 默认-1轴reduce
        reduceAxes_ = xShapeSize_ - CONST_ONE;
    } else {
        OP_CHECK_IF(axisListPtr->GetSize() != CONST_ONE,
                    OP_LOGE_FOR_INVALID_LISTSIZE(context_->GetNodeName(), "axis",
                                                 std::to_string(axisListPtr->GetSize()).c_str(), "1"),
                    return ge::GRAPH_FAILED);
        reduceAxes_ = axisListPtr->GetData()[CONST_ZERO];
        if (reduceAxes_ < -xShapeSize_ || reduceAxes_ > xShapeSize_ - CONST_ONE) {
            std::string reasonMsg = "The value of attribute axis depends on the number of shape axes of input grad";
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "axis", std::to_string(reduceAxes_).c_str(),
                                                  reasonMsg.c_str());
            return ge::GRAPH_FAILED;
        }

        reduceAxes_ = reduceAxes_ < CONST_ZERO ? reduceAxes_ + xShapeSize_ : reduceAxes_;
    }

    return ge::GRAPH_SUCCESS;
}

// 复用SoftmaxGrad的tiling解析
IMPL_OP_OPTILING(LogSoftmaxGrad)
    .Tiling(TilingForSoftmaxGrad)
    .TilingParse<SoftmaxGradCompileInfo>(TilingPrepareForSoftmaxGrad);

} // namespace optiling
