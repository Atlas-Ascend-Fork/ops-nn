/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "quant_matmul_activation_quant_common.h"

#include <string>

#include "opdev/common_types.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "log/log.h"
#include "matmul/common/op_host/log_format_util.h"
#include "quant_matmul_activation_quant_checker.h"
#include "quant_matmul_activation_quant_util.h"

using namespace op;
using namespace QBMMActivationQuant;
using Ops::NN::FormatString;

namespace {

static aclnnStatus CheckInputRanks(const QuantMatmulActivationQuantParams& params, const char* apiName)
{
    auto x1DimNum = params.x1->GetViewShape().GetDimNum();
    auto x2DimNum = params.x2->GetViewShape().GetDimNum();
    if (x1DimNum < MIN_MATRIX_RANK || x1DimNum > MAX_MATRIX_RANK) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(apiName, "x1", FormatString("%zuD", x1DimNum).c_str(),
                                                 FormatString("the rank of x1 must be in the range [2, 6]"));
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (x2DimNum < MIN_MATRIX_RANK || x2DimNum > MAX_MATRIX_RANK) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(apiName, "x2", FormatString("%zuD", x2DimNum).c_str(),
                                                 FormatString("the rank of x2 must be in the range [2, 6]"));
        return ACLNN_ERR_PARAM_INVALID;
    }

    return ACLNN_SUCCESS;
}

static aclnnStatus CheckWeightNdInputs(const aclTensor* x1, const aclTensor* x2, const char* apiName)
{
    const auto status = CheckPlatformAndInputs(x1, x2, apiName);
    OP_CHECK(status == ACLNN_SUCCESS,
             OP_LOGE_WITHOUT_REPORT(
                 status, "Check status == ACLNN_SUCCESS failed after CheckPlatformAndInputs() in %s.", __func__),
             return status);
    OP_LOGD("WeightND input validation succeeded.");
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckShape(const QuantMatmulActivationQuantParams& params, const char* apiName)
{
    const auto shapeInfo = GetMatmulShapeInfo(params);
    OP_CHECK(CheckKDimensionsMatch(params, shapeInfo, apiName) == ACLNN_SUCCESS,
             OP_LOGE_WITHOUT_REPORT(
                 ACLNN_ERR_PARAM_INVALID,
                 "Check CheckKDimensionsMatch(params, shapeInfo, apiName) == ACLNN_SUCCESS failed in %s.", __func__),
             return ACLNN_ERR_PARAM_INVALID);

    OP_CHECK(CheckMKN(shapeInfo.mDim, shapeInfo.kDim, shapeInfo.nDim, apiName),
             OP_LOGE_WITHOUT_REPORT(
                 ACLNN_ERR_PARAM_INVALID,
                 "Check CheckMKN(shapeInfo.mDim, shapeInfo.kDim, shapeInfo.nDim, apiName) failed in %s.", __func__),
             return ACLNN_ERR_PARAM_INVALID);
    if (IsMxFp4Input(params.x1, params.x2, params.y, params.yScale)) {
        OP_CHECK(CheckFp4Shape(params, shapeInfo, apiName) == ACLNN_SUCCESS,
                 OP_LOGE_WITHOUT_REPORT(
                     ACLNN_ERR_PARAM_INVALID,
                     "Check CheckFp4Shape(params, shapeInfo, apiName) == ACLNN_SUCCESS failed in %s.", __func__),
                 return ACLNN_ERR_PARAM_INVALID);
    }
    OP_CHECK(
        CheckMxScaleLastDim(params, apiName) == ACLNN_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID,
                               "Check CheckMxScaleLastDim(params, apiName) == ACLNN_SUCCESS failed in %s.", __func__),
        return ACLNN_ERR_PARAM_INVALID);

    OP_CHECK(CheckBiasShape(params, shapeInfo.nDim, apiName) == ACLNN_SUCCESS,
             OP_LOGE_WITHOUT_REPORT(
                 ACLNN_ERR_PARAM_INVALID,
                 "Check CheckBiasShape(params, shapeInfo.nDim, apiName) == ACLNN_SUCCESS failed in %s.", __func__),
             return ACLNN_ERR_PARAM_INVALID);

    OP_CHECK(CheckInputScaleShapes(params, shapeInfo, apiName) == ACLNN_SUCCESS,
             OP_LOGE_WITHOUT_REPORT(
                 ACLNN_ERR_PARAM_INVALID,
                 "Check CheckInputScaleShapes(params, shapeInfo, apiName) == ACLNN_SUCCESS failed in %s.", __func__),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(CheckOutputShape(params, shapeInfo, apiName) == ACLNN_SUCCESS,
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID,
                                    "Check CheckOutputShape(params, shapeInfo, apiName) == ACLNN_SUCCESS failed in %s.",
                                    __func__),
             return ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckParams(const QuantMatmulActivationQuantParams& params, const char* apiName)
{
    OP_LOGD("Parameter validation started.");
    OP_CHECK(CheckDtype(params, apiName) == ACLNN_SUCCESS,
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID,
                                    "Check CheckDtype(params, apiName) == ACLNN_SUCCESS failed in %s.", __func__),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(CheckShape(params, apiName) == ACLNN_SUCCESS,
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID,
                                    "Check CheckShape(params, apiName) == ACLNN_SUCCESS failed in %s.", __func__),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(
        CheckInputFormats(params, Format::FORMAT_ND, apiName) == ACLNN_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(
            ACLNN_ERR_PARAM_INVALID,
            "Check CheckInputFormats(params, Format::FORMAT_ND, apiName) == ACLNN_SUCCESS failed in %s.", __func__),
        return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(CheckAttributes(params, apiName) == ACLNN_SUCCESS,
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID,
                                    "Check CheckAttributes(params, apiName) == ACLNN_SUCCESS failed in %s.", __func__),
             return ACLNN_ERR_PARAM_INVALID);
    OP_LOGD("Parameter validation succeeded.");

    return ACLNN_SUCCESS;
}

static aclnnStatus BuildExecutor(QuantMatmulActivationQuantParams& params, aclOpExecutor* executor, const char* apiName)
{
    OP_CHECK(CheckX3(params, apiName) == ACLNN_SUCCESS,
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID,
                                    "Check CheckX3(params, apiName) == ACLNN_SUCCESS failed in %s.", __func__),
             return ACLNN_ERR_PARAM_INVALID);
    const bool transposeX1Before = params.transposeX1;
    OP_CHECK(
        PrepareCommonInputs(params, executor) == ACLNN_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR,
                               "Check PrepareCommonInputs(params, executor) == ACLNN_SUCCESS failed in %s.", __func__),
        return ACLNN_ERR_INNER_NULLPTR);
    auto reformattedX2 = QuantMatmulActivationQuantAclnnCheck::SetTensorToNDFormat(params.x2);
    OP_CHECK(reformattedX2 != nullptr,
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR,
                                    "Check reformattedX2 != nullptr failed after "
                                    "QuantMatmulActivationQuantAclnnCheck::SetTensorToNDFormat() in %s.",
                                    __func__),
             return ACLNN_ERR_INNER_NULLPTR);
    params.x2 = reformattedX2;
    const bool transposeX2Before = params.transposeX2;
    OP_CHECK(QuantMatmulActivationQuantAclnnCheck::TensorContiguousProcess(params.x2, params.transposeX2, executor),
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR,
                                    "Check QuantMatmulActivationQuantAclnnCheck::TensorContiguousProcess(params.x2, "
                                    "params.transposeX2, executor) failed in %s.",
                                    __func__),
             return ACLNN_ERR_INNER_NULLPTR);
    op::Shape x1ScaleExpectShape;
    op::Shape x2ScaleExpectShape;
    GetExpectedScaleShapes(params, GetMatmulShapeInfo(params), x1ScaleExpectShape, x2ScaleExpectShape);
    auto ret = MxScaleContiguousProcess(params.x1Scale, params.transposeX1 != transposeX1Before, x1ScaleExpectShape,
                                        executor, "x1, x1Scale", apiName);
    OP_CHECK(ret == ACLNN_SUCCESS,
             OP_LOGE_WITHOUT_REPORT(ret, "Check ret == ACLNN_SUCCESS failed after MxScaleContiguousProcess() in %s.",
                                    __func__),
             return ret);
    ret = MxScaleContiguousProcess(params.x2Scale, params.transposeX2 != transposeX2Before, x2ScaleExpectShape,
                                   executor, "x2, x2Scale", apiName);
    OP_CHECK(ret == ACLNN_SUCCESS,
             OP_LOGE_WITHOUT_REPORT(ret, "Check ret == ACLNN_SUCCESS failed after MxScaleContiguousProcess() in %s.",
                                    __func__),
             return ret);

    OP_CHECK(CheckGroupSize(params, apiName),
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "Check CheckGroupSize(params, apiName) failed in %s.",
                                    __func__),
             return ACLNN_ERR_PARAM_INVALID);

    ret = CheckParams(params, apiName);
    OP_CHECK(ret == ACLNN_SUCCESS,
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID,
                                    "Check ret == ACLNN_SUCCESS failed after CheckParams() in %s.", __func__),
             return ACLNN_ERR_PARAM_INVALID);

    return AddQuantMatmulActivationQuantTasks(params, executor);
}

} // namespace

namespace QBMMActivationQuant {

aclnnStatus GetWorkspaceSize(const char* apiName, QuantMatmulActivationQuantParams params, uint64_t* workspaceSize,
                             aclOpExecutor** executor)
{
    auto ret = CheckWeightNdInputs(params.x1, params.x2, apiName);
    OP_CHECK(
        ret == ACLNN_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(ret, "Check ret == ACLNN_SUCCESS failed after CheckWeightNdInputs() in %s.", __func__),
        return ret);

    params.yDtype = params.x1->GetDataType();

    OP_CHECK(CheckNotNull(params) == ACLNN_SUCCESS,
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_NULLPTR,
                                    "Check CheckNotNull(params) == ACLNN_SUCCESS failed in %s.", __func__),
             return ACLNN_ERR_PARAM_NULLPTR);

    OP_CHECK(CheckTensorViews(params, apiName) == ACLNN_SUCCESS,
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID,
                                    "Check CheckTensorViews(params, apiName) == ACLNN_SUCCESS failed in %s.", __func__),
             return ACLNN_ERR_PARAM_INVALID);

    OP_CHECK(CheckInputRanks(params, apiName) == ACLNN_SUCCESS,
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID,
                                    "Check CheckInputRanks(params, apiName) == ACLNN_SUCCESS failed in %s.", __func__),
             return ACLNN_ERR_PARAM_INVALID);

    auto uniqueExecutor = CREATE_EXECUTOR();
    auto executorPtr = uniqueExecutor.get();
    OP_CHECK(executorPtr != nullptr,
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_CREATE_EXECUTOR,
                                    "Check executorPtr != nullptr failed after uniqueExecutor.get() in %s.", __func__),
             return ACLNN_ERR_INNER_CREATE_EXECUTOR);
    OP_CHECK(PrepareInputViews(params, executorPtr),
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR,
                                    "Check PrepareInputViews(params, executorPtr) failed in %s.", __func__),
             return ACLNN_ERR_INNER_NULLPTR);

    ret = BuildExecutor(params, executorPtr, apiName);
    OP_CHECK(ret == ACLNN_SUCCESS,
             OP_LOGE_WITHOUT_REPORT(ret, "Check ret == ACLNN_SUCCESS failed after BuildExecutor() in %s.", __func__),
             return ret);

    OP_CHECK(workspaceSize != nullptr,
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_NULLPTR, "Check workspaceSize != nullptr failed in %s.", __func__),
             return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK(executor != nullptr,
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_NULLPTR, "Check executor != nullptr failed in %s.", __func__),
             return ACLNN_ERR_PARAM_NULLPTR);
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);

    return ACLNN_SUCCESS;
}

} // namespace QBMMActivationQuant
