/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_foreach_addcdiv_list.h"
#include "foreach_addcdiv_list.h"
#include "../../foreach_utils/op_host/foreach_contiguous_helper.h"
#include "aclnn_kernels/contiguous.h"
#include "op_api/op_api_def_nn.h"
#include "opdev/op_dfx.h"
#include "opdev/make_op_executor.h"
#include "op_api/aclnn_util_nn.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/tensor_view_utils.h"
#include "../../foreach_utils/op_host/foreach_null_check_helper.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static const std::initializer_list<DataType> TENSOR_DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT, DataType::DT_FLOAT16,
                                                                          DataType::DT_BF16};

static inline aclnnStatus CheckListSize(const aclTensorList* x1, const aclTensorList* list)
{
    if (x1->Size() == list->Size()) {
        return ACLNN_SUCCESS;
    }
    return ACLNN_ERR_PARAM_INVALID;
}

static inline aclnnStatus CheckFormat(const aclTensorList* x1, const aclTensorList* x2, const aclTensorList* x3,
                                      const aclTensorList* out)
{
    const aclTensorList* lists[] = {x1, x2, x3, out};
    for (size_t listIdx = 0; listIdx < sizeof(lists) / sizeof(lists[0]); ++listIdx) {
        for (uint64_t i = 0; i < lists[listIdx]->Size(); ++i) {
            const aclTensor* tensor = (*lists[listIdx])[i];
            if (IsPrivateFormat(tensor->GetStorageFormat())) {
                return ACLNN_ERR_PARAM_INVALID;
            }
        }
    }
    return ACLNN_SUCCESS;
}

static inline aclnnStatus CheckDtype(const aclTensorList* x1, const aclTensorList* x2, const aclTensorList* x3,
                                     const aclTensor* scalars, const aclTensorList* out)
{
    CHECK_RET(CheckTensorListNotNull(x1, "x1"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckTensorListNotNull(x2, "x2"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckTensorListNotNull(x3, "x3"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckTensorListNotNull(out, "out"), ACLNN_ERR_PARAM_INVALID);

    OP_CHECK_DTYPE_NOT_SUPPORT((*x1)[0], TENSOR_DTYPE_SUPPORT_LIST, return ACLNN_ERR_PARAM_INVALID);
    const auto xDtype = (*x1)[0]->GetDataType();
    OP_CHECK_DTYPE_NOT_MATCH(scalars, xDtype, return ACLNN_ERR_PARAM_INVALID);

    for (uint64_t i = 0; i < x1->Size(); ++i) {
        OP_CHECK_DTYPE_NOT_MATCH((*x1)[i], xDtype, return ACLNN_ERR_PARAM_INVALID);
        OP_CHECK_DTYPE_NOT_MATCH((*x2)[i], xDtype, return ACLNN_ERR_PARAM_INVALID);
        OP_CHECK_DTYPE_NOT_MATCH((*x3)[i], xDtype, return ACLNN_ERR_PARAM_INVALID);
    }
    for (uint64_t i = 0; i < out->Size(); ++i) {
        OP_CHECK_DTYPE_NOT_MATCH((*out)[i], xDtype, return ACLNN_ERR_PARAM_INVALID);
    }
    return ACLNN_SUCCESS;
}

static inline aclnnStatus CheckShape(const aclTensorList* x1, const aclTensorList* x2, const aclTensorList* x3,
                                     const aclTensor* scalars, const aclTensorList* out)
{
    const aclTensorList* lists[] = {x1, x2, x3, out};
    for (size_t listIdx = 0; listIdx < sizeof(lists) / sizeof(lists[0]); ++listIdx) {
        for (uint64_t i = 0; i < lists[listIdx]->Size(); ++i) {
            if ((*lists[listIdx])[i]->GetViewShape().GetDimNum() > MAX_SUPPORT_DIMS_NUMS) {
                return ACLNN_ERR_PARAM_INVALID;
            }
        }
    }
    if (scalars->GetViewShape().GetDimNum() > MAX_SUPPORT_DIMS_NUMS) {
        return ACLNN_ERR_PARAM_INVALID;
    }

    // scalars pairs element-wise with the x1 tensor list.
    if (scalars->GetViewShape().GetShapeSize() != static_cast<int64_t>(x1->Size())) {
        return ACLNN_ERR_PARAM_INVALID;
    }

    for (uint64_t i = 0; i < x1->Size(); ++i) {
        const int64_t x1Size = (*x1)[i]->GetViewShape().GetShapeSize();
        const int64_t x2Size = (*x2)[i]->GetViewShape().GetShapeSize();
        const int64_t x3Size = (*x3)[i]->GetViewShape().GetShapeSize();
        const int64_t outSize = (*out)[i]->GetViewShape().GetShapeSize();
        if (x2Size != x1Size || x3Size != x1Size || outSize < x1Size) {
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    return ACLNN_SUCCESS;
}

static inline aclnnStatus CheckParams(const aclTensorList* x1, const aclTensorList* x2, const aclTensorList* x3,
                                      const aclTensor* scalars, const aclTensorList* out)
{
    OP_CHECK_NULL(x1, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(x2, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(x3, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(scalars, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(out, return ACLNN_ERR_PARAM_NULLPTR);

    // Length consistency must be checked before any indexed access: aclTensorList::operator[] does not
    // perform bounds checking, so a shorter x2/x3/out would otherwise cause an out-of-bounds read.
    CHECK_RET(CheckListSize(x1, x2) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckListSize(x1, x3) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckListSize(x1, out) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);

    // An empty tensor list is a valid no-op; return before touching (*x1)[0].
    if (x1->Size() == 0) {
        return ACLNN_SUCCESS;
    }

    // The tensor-list count limit is a tiling-data capacity constraint and is validated by tiling.
    CHECK_RET(CheckDtype(x1, x2, x3, scalars, out) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckFormat(x1, x2, x3, out) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(x1, x2, x3, scalars, out) == ACLNN_SUCCESS, ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static aclnnStatus ExecForeachAddcdivListGetWorkspaceSize(const aclTensorList* x1, const aclTensorList* x2,
                                                          const aclTensorList* x3, const aclTensor* scalars,
                                                          const aclTensorList* out, uint64_t* workspaceSize,
                                                          aclOpExecutor** executor)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(x1, x2, x3, scalars, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (x1->Size() == 0) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto contiguousTensorsX1 = ForeachMakeContiguousTensorList(x1, uniqueExecutor.get());
    CHECK_RET(contiguousTensorsX1 != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto contiguousTensorsX2 = ForeachMakeContiguousTensorList(x2, uniqueExecutor.get());
    CHECK_RET(contiguousTensorsX2 != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto contiguousTensorsX3 = ForeachMakeContiguousTensorList(x3, uniqueExecutor.get());
    CHECK_RET(contiguousTensorsX3 != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto contiguousOut = ForeachMakeContiguousTensorList(out, uniqueExecutor.get());
    CHECK_RET(contiguousOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // scalars is read by a flat tensor index in the kernel; a strided or shared-storage view would pair
    // the wrong scalar, so normalize it the same way as x1/x2/x3/out.
    const aclTensor* contiguousScalars = scalars;
    if (!(op::IsContiguous(scalars) && scalars->GetStorageShape() == scalars->GetViewShape())) {
        contiguousScalars = l0op::Contiguous(scalars, uniqueExecutor.get());
        CHECK_RET(contiguousScalars != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    auto result = l0op::ForeachAddcdivList(contiguousTensorsX1, contiguousTensorsX2, contiguousTensorsX3,
                                           contiguousScalars, contiguousOut, uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);

    CHECK_RET(ForeachViewCopyToOutputTensorList(contiguousOut, out, uniqueExecutor.get()), ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnForeachAddcdivListGetWorkspaceSize(const aclTensorList* x1, const aclTensorList* x2,
                                                    const aclTensorList* x3, const aclTensor* scalars,
                                                    const aclTensorList* out, uint64_t* workspaceSize,
                                                    aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnForeachAddcdivList, DFX_IN(x1, x2, x3, scalars), DFX_OUT(out));
    return ExecForeachAddcdivListGetWorkspaceSize(x1, x2, x3, scalars, out, workspaceSize, executor);
}

aclnnStatus aclnnForeachAddcdivList(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                    aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnForeachAddcdivList);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
