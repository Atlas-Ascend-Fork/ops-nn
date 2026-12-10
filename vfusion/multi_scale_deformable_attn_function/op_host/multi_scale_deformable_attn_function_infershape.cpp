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
 * \file multi_scale_deformable_attn_function_infershape.cpp
 * \brief
 */
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "platform/platform_info.h"
#include "register/op_def_registry.h"
#include "util/math_util.h"
#include "register/op_impl_registry.h"
#include "util/shape_util.h"

using namespace ge;
namespace {
constexpr size_t INPUT_VALUE_INDEX = 0;
constexpr size_t INPUT_LOCAT_INDEX = 3;
constexpr size_t OUTPUT_Y_INDEX = 0;
constexpr size_t INPUT_VALUE_DIM_0 = 0;
constexpr size_t INPUT_VALUE_DIM_3 = 3;
constexpr size_t INPUT_LOCAT_DIM_5 = 5;
constexpr size_t INPUT_LOCAT_DIM_2 = 2;
constexpr size_t INPUT_LOCAT_DIM_1 = 1;
constexpr size_t OUTPUT_DIM_0 = 0;
constexpr size_t OUTPUT_DIM_1 = 1;
constexpr size_t OUTPUT_DIM_2 = 2;
constexpr int64_t COORDINATE_SIZE = 2;
constexpr int64_t DYNAMIC_DIM_VALUE = -1;
} // namespace

namespace ops {
static ge::graphStatus SetMultiScaleDeformableAttnOutputShape(gert::InferShapeContext* context,
                                                              const gert::Shape* valueShape,
                                                              const gert::Shape* samplingLocationsShape,
                                                              gert::Shape* yShape, size_t locationRank)
{
    const int64_t locationDim1 = samplingLocationsShape->GetDim(INPUT_LOCAT_DIM_1);
    const bool isTranspose = locationDim1 >= 0 && locationDim1 < 32;
    if (isTranspose && locationRank <= INPUT_LOCAT_DIM_5) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "Missing the query dimension in transposed sampling_locations.");
        ge::ReportPredefinedErrMsg("EZ1001", {"message"},
                                   {("MultiScaleDeformableAttnFunction: missing the query dimension in transposed "
                                     "sampling_locations. Got rank " +
                                     std::to_string(locationRank) + ", expected at least 6.")
                                        .c_str()});
        return ge::GRAPH_FAILED;
    }
    int64_t numHeads = isTranspose ? locationDim1 : samplingLocationsShape->GetDim(INPUT_LOCAT_DIM_2);
    int64_t numQueries = isTranspose ? samplingLocationsShape->GetDim(INPUT_LOCAT_DIM_5) : locationDim1;
    if (locationDim1 < 0 && locationRank > INPUT_LOCAT_DIM_5) {
        // With numQueries >= 32, dimension 5 is 2 only in the regular layout.
        const int64_t locationDim5 = samplingLocationsShape->GetDim(INPUT_LOCAT_DIM_5);
        if (locationDim5 != COORDINATE_SIZE) {
            numQueries = locationDim5 >= 0 ? locationDim5 : DYNAMIC_DIM_VALUE;
            numHeads = DYNAMIC_DIM_VALUE;
        }
    }

    const int64_t channels = valueShape->GetDim(INPUT_VALUE_DIM_3);
    int64_t outputChannels = DYNAMIC_DIM_VALUE;
    if (numHeads == 0 || channels == 0) {
        outputChannels = 0;
    } else if (numHeads >= 0 && channels >= 0) {
        outputChannels = numHeads * channels;
    }
    const size_t outputRank = 3;
    yShape->SetDimNum(outputRank);
    yShape->SetDim(OUTPUT_DIM_0, valueShape->GetDim(INPUT_VALUE_DIM_0));
    yShape->SetDim(OUTPUT_DIM_1, numQueries);
    yShape->SetDim(OUTPUT_DIM_2, outputChannels);
    return GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeForMultiScaleDeformableAttnFunction(gert::InferShapeContext* context)
{
    const gert::Shape* valueShape = context->GetInputShape(INPUT_VALUE_INDEX);
    if (valueShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    const gert::Shape* samplingLocationsShape = context->GetInputShape(INPUT_LOCAT_INDEX);
    if (samplingLocationsShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    gert::Shape* yShape = context->GetOutputShape(OUTPUT_Y_INDEX);
    if (yShape == nullptr) {
        return ge::GRAPH_FAILED;
    }
    if (Ops::Base::IsUnknownRank(*valueShape) || Ops::Base::IsUnknownRank(*samplingLocationsShape)) {
        Ops::Base::SetUnknownRank(*yShape);
        return ge::GRAPH_SUCCESS;
    }
    const size_t locationRank = samplingLocationsShape->GetDimNum();
    if (valueShape->GetDimNum() <= INPUT_VALUE_DIM_3 || locationRank <= INPUT_LOCAT_DIM_2) {
        OP_LOGE_WITHOUT_REPORT(context->GetNodeName(), "Missing required dimensions in value or sampling_locations.");
        ge::ReportPredefinedErrMsg(
            "EZ1001", {"message"},
            {("MultiScaleDeformableAttnFunction: value rank " + std::to_string(valueShape->GetDimNum()) +
              " (minimum 4), sampling_locations rank " + std::to_string(locationRank) + " (minimum 3).")
                 .c_str()});
        return ge::GRAPH_FAILED;
    }

    return SetMultiScaleDeformableAttnOutputShape(context, valueShape, samplingLocationsShape, yShape, locationRank);
}

static ge::graphStatus InferDataTypeForMultiScaleDeformableAttnFunction(gert::InferDataTypeContext* context)
{
    const ge::DataType value_dtype = context->GetInputDataType(0);
    context->SetOutputDataType(0, value_dtype);
    return GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(MultiScaleDeformableAttnFunction)
    .InferShape(InferShapeForMultiScaleDeformableAttnFunction)
    .InferDataType(InferDataTypeForMultiScaleDeformableAttnFunction);
} // namespace ops
