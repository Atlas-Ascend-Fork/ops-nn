/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_situ_glu_group.h"
#include "situ_glu_group.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_executor.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "op_api/aclnn_util.h"
#include <cmath>

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

constexpr int64_t SPLIT_NUM = 2;
constexpr size_t SITU_GLU_GROUP_MAX_DIM_LEN = 8;

static const std::initializer_list<DataType> X_DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT, DataType::DT_FLOAT16,
                                                                     DataType::DT_BF16};

static bool CheckNotNull(const aclTensor* x, const aclTensor* out)
{
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(out, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* x, const aclTensor* weight, const aclTensor* groupIndex,
                            const aclTensor* out)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(x, X_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(out, X_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SAME(x, out, return false);
    if (weight != nullptr) {
        OP_CHECK_DTYPE_NOT_MATCH(weight, DataType::DT_FLOAT, return false);
    }
    if (groupIndex != nullptr) {
        OP_CHECK_DTYPE_NOT_MATCH(groupIndex, DataType::DT_INT64, return false);
    }
    return true;
}

static bool CheckShape(const aclTensor* x, const aclTensor* weight, const aclTensor* groupIndex, int64_t dim,
                       const aclTensor* out)
{
    OP_CHECK_MAX_DIM(x, SITU_GLU_GROUP_MAX_DIM_LEN, return false);
    OP_CHECK_MIN_DIM(x, 1, return false);

    // out 不支持非连续（与文档及 situ 系列算子一致）；非连续 out 直接拒绝，返回 161002。
    if (!IsContiguous(out)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "out must be a contiguous tensor, but got a non-contiguous tensor.");
        return false;
    }

    auto xShape = x->GetViewShape();
    const int64_t xDimNum = static_cast<int64_t>(xShape.GetDimNum());
    if (dim < -xDimNum || dim >= xDimNum) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "dim must be in [-%ld, %ld], but got %ld.", xDimNum, xDimNum - 1, dim);
        return false;
    }
    const int64_t cutDim = dim < 0 ? dim + xDimNum : dim;
    const size_t cutDimIdx = static_cast<size_t>(cutDim);
    const int64_t cutDimSize = xShape.GetDim(cutDimIdx);
    if (cutDimSize < 0 || cutDimSize % SPLIT_NUM != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x size at dim %ld must be divisible by 2, but got %ld.", cutDim, cutDimSize);
        return false;
    }

    // out must equal x with the dim axis halved, other axes identical.
    auto outShape = out->GetViewShape();
    if (static_cast<int64_t>(outShape.GetDimNum()) != xDimNum) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "out rank (%zu) must equal x rank (%ld).", outShape.GetDimNum(), xDimNum);
        return false;
    }
    for (int64_t i = 0; i < xDimNum; ++i) {
        const size_t idx = static_cast<size_t>(i);
        const int64_t expectDim = (i == cutDim) ? cutDimSize / SPLIT_NUM : xShape.GetDim(idx);
        if (outShape.GetDim(idx) != expectDim) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "out shape at dim %ld should be %ld, but got %ld.", i, expectDim,
                    outShape.GetDim(idx));
            return false;
        }
    }

    // weight element count must equal the product of x dims before the dim axis (bs).
    int64_t bs = 1;
    for (int64_t i = 0; i < cutDim; ++i) {
        bs *= xShape.GetDim(static_cast<size_t>(i));
    }
    if (weight != nullptr) {
        const int64_t weightElementNum = weight->GetViewShape().GetShapeSize();
        if (weightElementNum != bs) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "weight element num (%ld) must equal product of x dims before dim axis (%ld).", weightElementNum,
                    bs);
            return false;
        }
    }

    if (groupIndex != nullptr) {
        auto groupIndexShape = groupIndex->GetViewShape();
        if (groupIndexShape.GetDimNum() != 1) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "group_index must be 1D, but got %zu dims.", groupIndexShape.GetDimNum());
            return false;
        }
        if (groupIndexShape.GetDim(0) <= 0) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "group_index must be non-empty, but got %ld elements.",
                    groupIndexShape.GetDim(0));
            return false;
        }
    }
    return true;
}

static bool CheckAttrs(int64_t groupListType, float beta, float linearBeta)
{
    if (groupListType != 0 && groupListType != 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "group_list_type must be 0 (cumsum) or 1 (count), but got %ld.",
                groupListType);
        return false;
    }
    if (!std::isfinite(beta) || beta == 0.0f) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "beta must be finite and non-zero, but got %f.", beta);
        return false;
    }
    if (!std::isfinite(linearBeta)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "linear_beta must be finite, but got %f.", linearBeta);
        return false;
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensor* x, const aclTensor* weight, const aclTensor* groupIndex, int64_t dim,
                               float beta, float linearBeta, int64_t groupListType, const aclTensor* out)
{
    CHECK_RET(CheckNotNull(x, out), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtypeValid(x, weight, groupIndex, out), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(x, weight, groupIndex, dim, out), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckAttrs(groupListType, beta, linearBeta), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnSituGluGroupGetWorkspaceSize(const aclTensor* x, const aclTensor* weightOptional,
                                              const aclTensor* groupIndexOptional, int64_t dim, float beta,
                                              float linearBeta, bool activateLeft, int64_t groupListType,
                                              const aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnSituGluGroup,
                   DFX_IN(x, weightOptional, groupIndexOptional, dim, beta, linearBeta, activateLeft, groupListType),
                   DFX_OUT(out));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(x, weightOptional, groupIndexOptional, dim, beta, linearBeta, groupListType, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // Empty tensor: nothing to compute.
    if (x->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto xContiguous = l0op::Contiguous(x, uniqueExecutor.get());
    CHECK_RET(xContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const aclTensor* weightContiguous = nullptr;
    if (weightOptional != nullptr) {
        weightContiguous = l0op::Contiguous(weightOptional, uniqueExecutor.get());
        CHECK_RET(weightContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    const aclTensor* groupIndexContiguous = nullptr;
    if (groupIndexOptional != nullptr) {
        groupIndexContiguous = l0op::Contiguous(groupIndexOptional, uniqueExecutor.get());
        CHECK_RET(groupIndexContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    auto result = l0op::SituGluGroup(xContiguous, weightContiguous, groupIndexContiguous, dim, beta, linearBeta,
                                     activateLeft, groupListType, uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // out is guaranteed contiguous (validated in CheckShape); copy the result into the user output.
    auto viewCopyResult = l0op::ViewCopy(result, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnSituGluGroup(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnSituGluGroup);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
