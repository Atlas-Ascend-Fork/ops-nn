/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file log_softmax_v2_tiling_base.cpp
 * \brief
 */

#include "op_common/op_host/tiling_base_util.h"
#include "log_softmax_v2_tiling.h"

namespace optiling {
using namespace Ops::Base;
ge::graphStatus LogSoftmaxV2TilingBase::GetAndCheckDtypes()
{
    OP_LOGD("LogSoftmaxV2TilingBase", "check dtypes enter");
    auto attrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrs);

    auto xDesc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xDesc);
    xDtype_ = xDesc->GetDataType();

    auto yDesc = context_->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yDesc);
    yDtype_ = yDesc->GetDataType();
    if (xDtype_ != yDtype_) {
        std::string dtypeMsg = ToString(xDtype_) + " and " + ToString(yDtype_);
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), "logits and logsoftmax", dtypeMsg.c_str(),
                                               "The dtypes of input logits and output logsoftmax must be the same");
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(xDtype_ != ge::DT_FLOAT16 && xDtype_ != ge::DT_FLOAT && xDtype_ != ge::DT_BF16,
                OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "logits", ToString(xDtype_).c_str(),
                                          "FLOAT, FLOAT16 or BF16"),
                return ge::GRAPH_FAILED);

    xDtypeSize_ = xDtype_ == ge::DT_FLOAT ? FLOAT32_BYTES : FLOAT16_BYTES;
    yDtypeSize_ = xDtypeSize_;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus LogSoftmaxV2TilingBase::GetDimsAndCheckShapeValid()
{
    auto xShape = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, xShape);
    auto xStorageShape = Ops::Base::EnsureNotScalar(xShape->GetStorageShape());
    xShapeSize_ = xStorageShape.GetDimNum();

    auto yShape = context_->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yShape);
    auto yStorageShape = Ops::Base::EnsureNotScalar(yShape->GetStorageShape());
    int64_t yShapeSize = yStorageShape.GetDimNum();
    if (xShapeSize_ != yShapeSize) {
        std::string dimsMsg = std::to_string(xShapeSize_) + " and " + std::to_string(yShapeSize);
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            context_->GetNodeName(), "logits and logsoftmax", dimsMsg.c_str(),
            "The shape dims of input logits and output logsoftmax must be the same");
        return ge::GRAPH_FAILED;
    }

    if (xShapeSize_ > MAX_DIMS) {
        std::string correctMsg = "less than or equal to " + std::to_string(MAX_DIMS);
        OP_LOGE_FOR_INVALID_SHAPEDIM(context_->GetNodeName(), "logits", std::to_string(xShapeSize_).c_str(),
                                     correctMsg.c_str());
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_IF(xShapeSize_ == 0,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "logits", "0",
                                                         "The shape dim of input logits must be greater than 0"),
                return ge::GRAPH_FAILED);
    xShape_.resize(xShapeSize_);
    for (int i = 0; i < xShapeSize_; i++) {
        if (xStorageShape.GetDim(i) != yStorageShape.GetDim(i)) {
            std::string shapesMsg = ToString(xStorageShape) + " and " + ToString(yStorageShape);
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context_->GetNodeName(), "logits and logsoftmax", shapesMsg.c_str(),
                                                   "The shapes of input logits and output logsoftmax must be the same");
            return ge::GRAPH_FAILED;
        }
        OP_CHECK_IF(
            xStorageShape.GetDim(i) <= 0,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "logits", ToString(xStorageShape).c_str(),
                                                  "All axes of input logits must be positive numbers"),
            return ge::GRAPH_FAILED);
        xShape_[i] = xStorageShape.GetDim(i);
    }

    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(LogSoftmaxV2).Tiling(TilingForSoftmaxV2).TilingParse<SoftmaxV2CompileInfo>(TilingPrepareForSoftmaxV2);
} // namespace optiling
