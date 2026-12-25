/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cmath>

#include "aclnn/aclnn_base.h"

#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/format_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/shape_utils.h"
#include "opdev/platform.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "op_api/aclnn_util_nn.h"
#include "common/inc/op_host/op_const_def_nn.h"

#include "rms_norm_hi_f4_quant.h"
#include "aclnn_rms_norm_hi_f4_quant.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

constexpr int IDX_0 = 0;
constexpr int IDX_1 = 1;
constexpr int IDX_2 = 2;
constexpr int64_t MIN_X_DIM_NUM = 1;
constexpr int64_t MAX_X_DIM_NUM = 7;

static bool CheckNotNull(const aclTensor* x, const aclTensor* gamma, const aclTensor* yOut, const aclTensor* scaleOut,
                         bool outputRstd, const aclTensor* rstdOut)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(gamma, return false);
    OP_CHECK_NULL(yOut, return false);
    OP_CHECK_NULL(scaleOut, return false);
    if (outputRstd) {
        OP_CHECK_NULL(rstdOut, return false);
    }
    return true;
}

static aclnnStatus CheckScaleAlg(int64_t scaleAlg)
{
    if (scaleAlg != 0 && scaleAlg != 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "scale_alg should be 0 or 1, but got %ld.", scaleAlg);
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckEpsilon(double epsilon)
{
    const float epsilonF32 = static_cast<float>(epsilon);
    if (!std::isfinite(epsilonF32) || epsilonF32 <= 0.0f) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "epsilon must be a finite positive number at float32 precision, but got %lf.",
                epsilon);
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckDtype(const aclTensor* x, const aclTensor* gamma, const aclTensor* beta)
{
    const DataType xDtype = x->GetDataType();
    if (xDtype != DataType::DT_FLOAT16 && xDtype != DataType::DT_BF16) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x dtype should be float16 or bfloat16, but got %s.",
                ToString(xDtype).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }
    const DataType gammaDtype = gamma->GetDataType();
    if (gammaDtype != DataType::DT_FLOAT16 && gammaDtype != DataType::DT_BF16 && gammaDtype != DataType::DT_FLOAT) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "gamma dtype should be float16, bfloat16 or float32, but got %s.",
                ToString(gammaDtype).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (beta != nullptr && beta->GetDataType() != gammaDtype) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "beta dtype should be the same as gamma dtype, but got %s and %s.",
                ToString(beta->GetDataType()).GetString(), ToString(gammaDtype).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckOutputDtype(const aclTensor* yOut, const aclTensor* scaleOut, bool outputRstd,
                                    const aclTensor* rstdOut)
{
    if (yOut->GetDataType() != Ops::NN::DT_HIFLOAT4) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "y dtype should be HIFLOAT4, but got %s.",
                ToString(yOut->GetDataType()).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (scaleOut->GetDataType() != Ops::NN::DT_HIFLOAT4_SCALE) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "scale dtype should be HIFLOAT4_SCALE, but got %s.",
                ToString(scaleOut->GetDataType()).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (outputRstd && rstdOut->GetDataType() != DataType::DT_FLOAT) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "rstd dtype should be float32, but got %s.",
                ToString(rstdOut->GetDataType()).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckShape(const aclTensor* x, const aclTensor* gamma, const aclTensor* beta)
{
    const Shape& xShape = x->GetViewShape();
    const Shape& gammaShape = gamma->GetViewShape();
    const int64_t xDimNum = static_cast<int64_t>(xShape.GetDimNum());
    if (xDimNum < MIN_X_DIM_NUM || xDimNum > MAX_X_DIM_NUM) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x rank must be in [%ld, %ld], but got %ld.", MIN_X_DIM_NUM, MAX_X_DIM_NUM,
                xDimNum);
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t lastDim = xShape.GetDim(xDimNum - 1);
    if (gammaShape.GetDimNum() != 1 || gammaShape.GetDim(0) != lastDim) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "gamma shape must be [%ld], but got %s.", lastDim,
                ToString(gammaShape).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (beta != nullptr && (beta->GetViewShape().GetDimNum() != 1 || beta->GetViewShape().GetDim(0) != lastDim)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "beta shape must be [%ld], but got %s.", lastDim,
                ToString(beta->GetViewShape()).GetString());
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus ComputeRmsNormHiF4Quant(const aclTensor* x, const aclTensor* gamma, const aclTensor* beta,
                                           double epsilon, bool outputRstd, int64_t scaleAlg, aclTensor* yOut,
                                           aclTensor* scaleOut, aclTensor* rstdOut, aclOpExecutor* executor)
{
    aclTensor* y_output = executor->AllocTensor(yOut->GetViewShape(), yOut->GetDataType(), yOut->GetViewFormat());
    aclTensor* scale_output = executor->AllocTensor(scaleOut->GetViewShape(), scaleOut->GetDataType(),
                                                    scaleOut->GetViewFormat());
    aclTensor* rstd_output = (outputRstd) ?
                                 executor->AllocTensor(rstdOut->GetViewShape(), rstdOut->GetDataType(),
                                                       rstdOut->GetViewFormat()) :
                                 executor->AllocTensor(op::Shape({0}), op::DataType::DT_FLOAT, op::Format::FORMAT_ND);

    auto outs = l0op::RmsNormHiF4Quant(x, gamma, beta, epsilon, outputRstd, scaleAlg, y_output, scale_output,
                                       rstd_output, executor);

    auto yComputeOut = std::get<IDX_0>(outs);
    auto scaleComputeOut = std::get<IDX_1>(outs);
    auto rstdComputeOut = std::get<IDX_2>(outs);

    CHECK_RET(yComputeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(scaleComputeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyYResult = l0op::ViewCopy(yComputeOut, yOut, executor);
    CHECK_RET(viewCopyYResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyScaleResult = l0op::ViewCopy(scaleComputeOut, scaleOut, executor);
    CHECK_RET(viewCopyScaleResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    if (outputRstd) {
        CHECK_RET(rstdComputeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto viewCopyRstdResult = l0op::ViewCopy(rstdComputeOut, rstdOut, executor);
        CHECK_RET(viewCopyRstdResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    return ACLNN_SUCCESS;
}

aclnnStatus aclnnRmsNormHiF4QuantGetWorkspaceSize(const aclTensor* x, const aclTensor* gamma, const aclTensor* beta,
                                                  double epsilon, bool outputRstd, int64_t scaleAlg, aclTensor* yOut,
                                                  aclTensor* scaleOut, aclTensor* rstdOut, uint64_t* workspaceSize,
                                                  aclOpExecutor** executor)
{
    OP_LOGD("Enter aclnnRmsNormHiF4QuantGetWorkspaceSize.");
    L2_DFX_PHASE_1(aclnnRmsNormHiF4Quant, DFX_IN(x, gamma, beta, epsilon, outputRstd, scaleAlg),
                   DFX_OUT(yOut, scaleOut, rstdOut));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    CHECK_RET(CheckScaleAlg(scaleAlg) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckNotNull(x, gamma, yOut, scaleOut, outputRstd, rstdOut), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckEpsilon(epsilon) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckDtype(x, gamma, beta) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckOutputDtype(yOut, scaleOut, outputRstd, rstdOut) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(x, gamma, beta) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);

    auto xCont = l0op::Contiguous(x, uniqueExecutor.get());
    auto gammaCont = l0op::Contiguous(gamma, uniqueExecutor.get());

    CHECK_RET(xCont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(gammaCont != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const aclTensor* betaCont = (beta == nullptr) ? nullptr : l0op::Contiguous(beta, uniqueExecutor.get());

    auto ret = ComputeRmsNormHiF4Quant(xCont, gammaCont, betaCont, epsilon, outputRstd, scaleAlg, yOut, scaleOut,
                                       rstdOut, uniqueExecutor.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    OP_LOGD("Finish aclnnRmsNormHiF4QuantGetWorkspaceSize.");
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnRmsNormHiF4Quant(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnRmsNormHiF4Quant);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
