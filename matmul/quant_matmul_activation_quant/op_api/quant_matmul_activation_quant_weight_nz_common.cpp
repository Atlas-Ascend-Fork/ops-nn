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
    auto x2DimNum = params.x2->GetStorageShape().GetDimNum();
    const auto x2ViewDimNum = params.x2->GetViewShape().GetDimNum();
    if (x2ViewDimNum < MIN_MATRIX_RANK || x2ViewDimNum > MAX_MATRIX_RANK) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(apiName, "x2 view", FormatString("%zuD", x2ViewDimNum).c_str(),
                                                 "the logical rank of x2 must be in the range [2, 6]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (x1DimNum < MIN_MATRIX_RANK || x1DimNum > MAX_MATRIX_RANK) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(apiName, "x1", FormatString("%zuD", x1DimNum).c_str(),
                                                 FormatString("the rank of x1 must be in the range [2, 6]"));
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (x2DimNum < MIN_NZ_STORAGE_RANK || x2DimNum > MAX_NZ_STORAGE_RANK) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(apiName, "x2", FormatString("%zuD", x2DimNum).c_str(),
                                                 FormatString("the rank of x2 must be in the range [4, 8]"));
        return ACLNN_ERR_PARAM_INVALID;
    }

    return ACLNN_SUCCESS;
}

static aclnnStatus CheckWeightNzInputs(const aclTensor* x1, const aclTensor* x2, const char* apiName)
{
    const auto status = CheckPlatformAndInputs(x1, x2, apiName);
    OP_CHECK(status == ACLNN_SUCCESS,
             OP_LOGE_WITHOUT_REPORT(
                 status, "Check status == ACLNN_SUCCESS failed after CheckPlatformAndInputs() in %s.", __func__),
             return status);

    if (static_cast<ge::Format>(ge::GetPrimaryFormat(x2->GetStorageFormat())) != Format::FORMAT_FRACTAL_NZ) {
        OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(apiName, "x2", op::ToString(x2->GetStorageFormat()).GetString(),
                                               "the format of x2 must be FRACTAL_NZ");
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (x2->GetDataType() == op::DataType::DT_FLOAT8_E5M2) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(apiName, "x2", op::ToString(x2->GetDataType()).GetString(),
                                              "the FLOAT8_E5M2 dtype of x2 is supported only in ND format");
        return ACLNN_ERR_PARAM_INVALID;
    }

    OP_LOGD("WeightNZ input validation succeeded.");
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

    // NZ情况下，x2的k和n不能为1
    int64_t dim1 = params.x2->GetViewShape().GetDimNum() - 1;
    int64_t dim2 = params.x2->GetViewShape().GetDimNum() - LAST_SECOND_DIM_INDEX;
    if (params.x2->GetViewShape().GetDim(dim2) == 1 || params.x2->GetViewShape().GetDim(dim1) == 1) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            apiName, params.transposeX2 ? "x2 N, x2 K" : "x2 K, x2 N",
            FormatString("%lld, %lld", static_cast<long long>(params.x2->GetViewShape().GetDim(dim2)),
                         static_cast<long long>(params.x2->GetViewShape().GetDim(dim1)))
                .c_str(),
            "when the format of x2 is FRACTAL_NZ, the K and N dimensions of x2 cannot be 1");
        return ACLNN_ERR_PARAM_INVALID;
    }

    OP_CHECK(CheckMKN(shapeInfo.mDim, shapeInfo.kDim, shapeInfo.nDim, apiName),
             OP_LOGE_WITHOUT_REPORT(
                 ACLNN_ERR_PARAM_INVALID,
                 "Check CheckMKN(shapeInfo.mDim, shapeInfo.kDim, shapeInfo.nDim, apiName) failed in %s.", __func__),
             return ACLNN_ERR_PARAM_INVALID);
    if (IsMxFp4Input(params.x1, params.x2, params.y, params.yScale)) {
        if (params.transposeX1) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                apiName, "transposeX1", "true",
                "when the format of x2 is FRACTAL_NZ and the dtypes of x1, x2 and y are FP4, x1 cannot be transposed");
            return ACLNN_ERR_PARAM_INVALID;
        }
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
    OP_CHECK(CheckInputFormats(params, Format::FORMAT_FRACTAL_NZ, apiName) == ACLNN_SUCCESS,
             OP_LOGE_WITHOUT_REPORT(
                 ACLNN_ERR_PARAM_INVALID,
                 "Check CheckInputFormats(params, Format::FORMAT_FRACTAL_NZ, apiName) == ACLNN_SUCCESS failed in %s.",
                 __func__),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(CheckAttributes(params, apiName) == ACLNN_SUCCESS,
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID,
                                    "Check CheckAttributes(params, apiName) == ACLNN_SUCCESS failed in %s.", __func__),
             return ACLNN_ERR_PARAM_INVALID);
    OP_LOGD("Parameter validation succeeded.");

    return ACLNN_SUCCESS;
}

static aclnnStatus BuildExecutor(QuantMatmulActivationQuantParams& params, bool transposeX2View,
                                 aclOpExecutor* executor, const char* apiName)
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
    op::Shape x1ScaleExpectShape;
    op::Shape x2ScaleExpectShape;
    GetExpectedScaleShapes(params, GetMatmulShapeInfo(params), x1ScaleExpectShape, x2ScaleExpectShape);
    auto ret = MxScaleContiguousProcess(params.x1Scale, params.transposeX1 != transposeX1Before, x1ScaleExpectShape,
                                        executor, "x1, x1Scale", apiName);
    OP_CHECK(ret == ACLNN_SUCCESS,
             OP_LOGE_WITHOUT_REPORT(ret, "Check ret == ACLNN_SUCCESS failed after MxScaleContiguousProcess() in %s.",
                                    __func__),
             return ret);
    ret = MxScaleContiguousProcess(params.x2Scale, transposeX2View, x2ScaleExpectShape, executor, "x2, x2Scale",
                                   apiName);
    OP_CHECK(ret == ACLNN_SUCCESS,
             OP_LOGE_WITHOUT_REPORT(ret, "Check ret == ACLNN_SUCCESS failed after MxScaleContiguousProcess() in %s.",
                                    __func__),
             return ret);

    // x2 was normalized once before NZ storage validation. Do not infer transpose again.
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

aclnnStatus GetWeightNzWorkspaceSize(const char* apiName, QuantMatmulActivationQuantParams params,
                                     uint64_t* workspaceSize, aclOpExecutor** executor)
{
    auto ret = CheckWeightNzInputs(params.x1, params.x2, apiName);
    OP_CHECK(
        ret == ACLNN_SUCCESS,
        OP_LOGE_WITHOUT_REPORT(ret, "Check ret == ACLNN_SUCCESS failed after CheckWeightNzInputs() in %s.", __func__),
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

    OP_CHECK(Ops::NN::CheckWeightNzViewStrideValid(params.x2),
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID,
                                    "Check Ops::NN::CheckWeightNzViewStrideValid(params.x2) failed in %s.", __func__),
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
    const bool transposeX2Before = params.transposeX2;
    OP_CHECK(QuantMatmulActivationQuantAclnnCheck::NormalizeWeightNzView(params.x2, params.transposeX2, executorPtr),
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR,
                                    "Check QuantMatmulActivationQuantAclnnCheck::NormalizeWeightNzView(params.x2, "
                                    "params.transposeX2, executorPtr) failed in %s.",
                                    __func__),
             return ACLNN_ERR_INNER_NULLPTR);

    const auto weightNzShape = QuantMatmulActivationQuantAclnnCheck::GetWeightNzShape(params.x2, params.transposeX2);
    if (!QuantMatmulActivationQuantAclnnCheck::CheckWeightNzStorageShape(weightNzShape, params.x2->GetStorageShape())) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            apiName, "x2", op::ToString(params.x2->GetStorageShape()).GetString(),
            FormatString(
                "the storage shape of x2 must match the FRACTAL_NZ shape %s. Use the WeightNZ preprocessing API "
                "to convert the input tensor",
                op::ToString(weightNzShape).GetString())
                .c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }

    ret = BuildExecutor(params, params.transposeX2 != transposeX2Before, executorPtr, apiName);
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
