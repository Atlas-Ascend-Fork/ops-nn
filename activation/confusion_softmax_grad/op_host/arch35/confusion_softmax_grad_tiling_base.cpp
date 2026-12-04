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
 * \file confusion_softmax_grad_tiling_base.cpp
 * \brief
 */

#include "op_common/op_host/tiling_base_util.h"
#include "confusion_softmax_grad_tiling.h"

namespace optiling {
ge::graphStatus ConfusionSoftmaxGradTilingBase::GetAndCheckDtypes()
{
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);

    auto xDesc = context_->GetInputDesc(CONST_ZERO);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xDesc);
    xDtype_ = xDesc->GetDataType();

    auto xDesc1 = context_->GetInputDesc(CONST_ONE);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xDesc1);
    ge::DataType xDtype1 = xDesc1->GetDataType();

    auto yDesc = context_->GetOutputDesc(CONST_ZERO);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yDesc);
    yDtype_ = yDesc->GetDataType();
    if (xDtype_ != yDtype_ || xDtype_ != xDtype1) {
        std::string dtypeMsg = Ops::Base::ToString(xDtype_) + ", " + Ops::Base::ToString(xDtype1) + " and " +
                               Ops::Base::ToString(yDtype_);
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), "grad, x and y", dtypeMsg.c_str(),
                                               "The dtypes of input grad, input x and output y must be the same");
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(xDtype_ != ge::DT_FLOAT16 && xDtype_ != ge::DT_FLOAT && xDtype_ != ge::DT_BF16,
                OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "grad", Ops::Base::ToString(xDtype_).c_str(),
                                          "FLOAT, FLOAT16 or BF16"),
                return ge::GRAPH_FAILED);

    if (xDtype_ == ge::DT_FLOAT) {
        xDtypeSize_ = FLOAT32_BYTES;
    } else if (xDtype_ == ge::DT_FLOAT16 || xDtype_ == ge::DT_BF16) {
        xDtypeSize_ = FLOAT16_BYTES;
    }

    yDtypeSize_ = xDtypeSize_;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ConfusionSoftmaxGradTilingBase::GetDimsAndCheckShapeValid()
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
            std::string shapesMsg = Ops::Base::ToString(xStorageShape) + ", " + Ops::Base::ToString(xStorageShape1) +
                                    " and " + Ops::Base::ToString(yStorageShape);
            std::string reasonMsg = "The shapes of input grad, input x and output y must be the same";
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context_->GetNodeName(), "grad, x and y", shapesMsg.c_str(),
                                                   reasonMsg.c_str());
            return ge::GRAPH_FAILED;
        }
        OP_CHECK_IF(xStorageShape.GetDim(i) <= CONST_ZERO,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "grad",
                                                          Ops::Base::ToString(xStorageShape).c_str(),
                                                          "All axes of input grad must be positive numbers"),
                    return ge::GRAPH_FAILED);
        xShape_[i] = xStorageShape.GetDim(i);
    }

    return ge::GRAPH_SUCCESS;
}
ge::graphStatus ConfusionSoftmaxGradTilingBase::GetShapeAttrsInfo()
{
    OP_CHECK_IF(context_ == nullptr, OP_LOGE("ConfusionSoftmaxGradTilingBase", "context is nullptr."),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(GetAndCheckDtypes() != ge::GRAPH_SUCCESS, , return ge::GRAPH_FAILED);
    OP_CHECK_IF(GetDimsAndCheckShapeValid() != ge::GRAPH_SUCCESS, , return ge::GRAPH_FAILED);

    reduceAxes_ = xShapeSize_ - 1;
    // 合轴(a1_, r_, a0_)
    a1_ = DIM_NUM_ONE;
    r_ = xShape_[reduceAxes_];
    a0_ = DIM_NUM_ONE;
    for (int i = 0; i < xShapeSize_; i++) {
        if (i < reduceAxes_) {
            a1_ *= xShape_[i];
        } else if (i > reduceAxes_) {
            a0_ *= xShape_[i];
        }
    }

    OP_LOGD(context_->GetNodeName(), "input original shape is:(%s), axes is:%ld, fused shape is: (%ld, %ld, %ld)\n",
            VectorToString(xShape_).c_str(), reduceAxes_, a1_, r_, a0_);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingForConfusionSoftmaxGrad(gert::TilingContext* context)
{
    if (context == nullptr) {
        OP_LOGE("ConfusionSoftmaxGradTilingBase", "Tiling context is nullptr");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context->GetNodeName(), "ConfusionSoftmaxGradTilingBase Ascendc enter");
    return Ops::NN::Optiling::TilingRegistry::GetInstance().DoTilingImpl(context);
}

IMPL_OP_OPTILING(ConfusionSoftmaxGrad)
    .Tiling(TilingForConfusionSoftmaxGrad)
    .TilingParse<SoftmaxGradCompileInfo>(TilingPrepareForSoftmaxGrad);

} // namespace optiling
