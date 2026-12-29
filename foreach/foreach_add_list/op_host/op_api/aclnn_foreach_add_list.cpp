/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_foreach_add_list.h"
#include "foreach_add_list_v2.h"
#include "../../foreach_utils/op_host/foreach_contiguous_helper.h"
#include "aclnn_kernels/contiguous.h"
#include "op_api/op_api_def_nn.h"
#include "op_api/aclnn_util_nn.h"
#include "opdev/op_dfx.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/platform.h"
#include "opdev/make_op_executor.h"
#include "opdev/tensor_view_utils.h"
#include "../../foreach_utils/op_host/foreach_null_check_helper.h"
#include <string>
#include <vector>
#include "base/err_msg.h"
#include "op_common/op_host/util/op_const_def.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static const std::initializer_list<DataType> ASCEND910BC_TENSOR_DTYPE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_INT32, DataType::DT_BF16,
    DataType::DT_INT16, DataType::DT_INT8,    DataType::DT_UINT8};

// V1 forwards the alpha tensor without changing its storage type. Keep these pairs aligned with OpDef.
static const std::initializer_list<DataType> ALPHA_TENSOR_FLOAT_SUPPORT_LIST = {DataType::DT_FLOAT};
static const std::initializer_list<DataType> ALPHA_TENSOR_FLOAT16_SUPPORT_LIST = {DataType::DT_FLOAT16};
static const std::initializer_list<DataType> ALPHA_TENSOR_INT32_SUPPORT_LIST = {DataType::DT_INT32};
static const std::initializer_list<DataType> ALPHA_TENSOR_INT64_SUPPORT_LIST = {DataType::DT_INT32, DataType::DT_INT64};

static const std::initializer_list<DataType> EMPTY_LIST = {};

static const std::initializer_list<DataType>& GetDtypeSupportList()
{
    static const std::initializer_list<DataType> regbaseTypes = {
        DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_INT32, DataType::DT_BF16,
        DataType::DT_INT16, DataType::DT_INT8,    DataType::DT_UINT8, DataType::DT_INT64};
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    if (Ops::NN::AclnnUtil::IsRegbase(curArch)) {
        return regbaseTypes;
    }
    if (curArch != Ops::Base::DAV_2201) {
        return EMPTY_LIST;
    }
    return ASCEND910BC_TENSOR_DTYPE_DTYPE_SUPPORT_LIST;
}

static inline bool CheckNotNull(const aclTensorList* x1, const aclTensorList* x2, const aclTensor* alpha,
                                const aclTensorList* out)
{
    OP_CHECK_NULL(out, return false);
    OP_CHECK_NULL(x1, return false);
    OP_CHECK_NULL(x2, return false);
    OP_CHECK_NULL(alpha, return false);
    return true;
}

static inline bool CheckFormat(const aclTensorList* x1, const aclTensorList* x2, const aclTensorList* out)
{
    for (uint64_t i = 0; i < x1->Size(); i++) {
        if (IsPrivateFormat((*x1)[i]->GetStorageFormat()) || IsPrivateFormat((*x2)[i]->GetStorageFormat()) ||
            IsPrivateFormat((*out)[i]->GetStorageFormat())) {
            OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s",
                                   "Format only supports ND, NCHW, NHWC, HWCN, NDHWC, NCDHW.");
            REPORT_PREDEFINED_ERR_MSG(
                "EZ0035", (std::vector<const char*>{"param_name", "op_name", "incorrect_format", "reason"}),
                (std::vector<const char*>{
                    std::string((IsPrivateFormat((*x1)[i]->GetStorageFormat()) ?
                                     "x1" :
                                     (IsPrivateFormat((*x2)[i]->GetStorageFormat()) ? "x2" : "out")))
                        .c_str(),
                    "aclnnForeachAddList",
                    (std::to_string(static_cast<int>(
                         (IsPrivateFormat((*x1)[i]->GetStorageFormat()) ?
                              (*x1)[i]->GetStorageFormat() :
                              (IsPrivateFormat((*x2)[i]->GetStorageFormat()) ? (*x2)[i]->GetStorageFormat() :
                                                                               (*out)[i]->GetStorageFormat())))))
                        .c_str(),
                    "Format only supports ND, NCHW, NHWC, HWCN, NDHWC, NCDHW."}));
            return false;
        }
    }
    return true;
}

static inline bool CheckDtypeValid(const aclTensorList* x1, const aclTensorList* x2, const aclTensor* alpha,
                                   const aclTensorList* out)
{
    const auto& dtypeList = GetDtypeSupportList();
    if (dtypeList.size() == 0) {
        const std::string reason = (("support for " +
                                     std::string(op::ToString(GetCurrentPlatformInfo().GetSocVersion()).GetString()) +
                                     " is not implemented"));
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
        REPORT_PREDEFINED_ERR_MSG("EZ3002", (std::vector<const char*>{"optype", "opskernel", "reason"}),
                                  (std::vector<const char*>{"ForeachAddList", "AiCore", reason.c_str()}));
        return false;
    }

    if (x1->Size() == 0) {
        return true;
    }

    auto inputDtype = (*x1)[0]->GetDataType();
    OP_CHECK_DTYPE_NOT_SUPPORT((*x1)[0], dtypeList, return false);

    if (inputDtype == DataType::DT_BF16 || inputDtype == DataType::DT_FLOAT) {
        OP_CHECK_DTYPE_NOT_SUPPORT(alpha, ALPHA_TENSOR_FLOAT_SUPPORT_LIST, return false);
    } else if (inputDtype == DataType::DT_FLOAT16) {
        OP_CHECK_DTYPE_NOT_SUPPORT(alpha, ALPHA_TENSOR_FLOAT16_SUPPORT_LIST, return false);
    } else if (inputDtype == DataType::DT_INT64) {
        OP_CHECK_DTYPE_NOT_SUPPORT(alpha, ALPHA_TENSOR_INT64_SUPPORT_LIST, return false);
    } else if (inputDtype == DataType::DT_INT32 || inputDtype == DataType::DT_INT16 ||
               inputDtype == DataType::DT_INT8 || inputDtype == DataType::DT_UINT8) {
        OP_CHECK_DTYPE_NOT_SUPPORT(alpha, ALPHA_TENSOR_INT32_SUPPORT_LIST, return false);
    }

    for (uint64_t i = 0; i < x2->Size(); i++) {
        OP_CHECK_DTYPE_NOT_MATCH((*x2)[i], inputDtype, return false);
    }
    for (uint64_t i = 0; i < x1->Size(); i++) {
        OP_CHECK_DTYPE_NOT_MATCH((*x1)[i], inputDtype, return false);
    }
    for (uint64_t i = 0; i < out->Size(); i++) {
        OP_CHECK_DTYPE_NOT_MATCH((*out)[i], inputDtype, return false);
    }
    return true;
}

static inline bool CheckShape(const aclTensorList* x1, const aclTensorList* x2, const aclTensorList* out)
{
    for (uint64_t i = 0; i < x1->Size(); i++) {
        OP_CHECK_MAX_DIM((*x1)[i], MAX_SUPPORT_DIMS_NUMS, return false);
    }

    if (x2->Size() != x1->Size() || x1->Size() != out->Size()) {
        const bool x2Mismatch = x1->Size() != x2->Size();
        const char* parameter = x2Mismatch ? "x2" : "out";
        const auto actualSize = x2Mismatch ? x2->Size() : out->Size();
        const std::string reason = ((
            "Tensor lists must have the same number of tensors, x1=" + std::to_string(x1->Size()) +
            ", x2=" + std::to_string(x2->Size()) + ", out=" + std::to_string(out->Size())));
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
        REPORT_PREDEFINED_ERR_MSG("EZ0038",
                                  (std::vector<const char*>{"param_name", "op_name", "incorrect_size", "reason"}),
                                  (std::vector<const char*>{std::string(parameter).c_str(), "aclnnForeachAddList",
                                                            (std::to_string(actualSize)).c_str(), reason.c_str()}));
        return false;
    }

    for (uint64_t i = 0; i < x1->Size(); i++) {
        OP_CHECK_SHAPE_NOT_EQUAL((*x1)[i], (*x2)[i], return false);
    }

    for (uint64_t i = 0; i < x1->Size(); i++) {
        OP_CHECK_SHAPE_NOT_EQUAL((*x1)[i], (*out)[i], return false);
    }
    return true;
}

static inline aclnnStatus CheckParams(const aclTensorList* x1, const aclTensorList* x2, const aclTensor* alpha,
                                      const aclTensorList* out)
{
    CHECK_RET(CheckNotNull(x1, x2, alpha, out), ACLNN_ERR_PARAM_NULLPTR);

    // Check every entry in tensor lists is not null, to avoid null pointer
    // dereference in CheckDtypeValid/CheckShape/CheckFormat.
    CHECK_RET(CheckTensorListNotNull(x1, "x1"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckTensorListNotNull(x2, "x2"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckTensorListNotNull(out, "out"), ACLNN_ERR_PARAM_INVALID);

    CHECK_RET(CheckDtypeValid(x1, x2, alpha, out), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(x1, x2, out), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckFormat(x1, x2, out), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static aclnnStatus ExecForeachAddListGetWorkspaceSize(const aclTensorList* x1, const aclTensorList* x2,
                                                      const aclTensor* alpha, const aclTensorList* out,
                                                      uint64_t* workspaceSize, aclOpExecutor** executor)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(x1, x2, alpha, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (x1->Size() == 0 || x2->Size() == 0) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 输出如果非连续，需要转连续作为kernel输出buffer；连续/空则直接使用
    auto contiguousOut = ForeachMakeContiguousTensorList(out, uniqueExecutor.get());
    CHECK_RET(contiguousOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 输入如果非连续，需要转连续（空tensor直接用，保持索引一致）
    auto contiguousTensorsX2 = ForeachMakeContiguousTensorList(x2, uniqueExecutor.get());
    CHECK_RET(contiguousTensorsX2 != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto contiguousTensorsX1 = ForeachMakeContiguousTensorList(x1, uniqueExecutor.get());
    CHECK_RET(contiguousTensorsX1 != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // alpha为1元素aclTensor透传给kernel。tiling层要求alpha的storage_shape恰为1个元素
    // （foreach_add_list_tiling_arch35.cpp校验storageShape.GetShapeSize()==1），若alpha为
    // 共享storage的切片（storage_shape != view_shape，如带view offset的切片），透传会被
    // tiling拒绝且报错深层不友好。故与x1/x2/out一致做Contiguous规整（对storage_shape !=
    // view_shape的view生成独立规范tensor）。V2为aclScalar经ConvertToTensor生成规范tensor，
    // 无此问题。
    const aclTensor* contiguousAlpha = alpha;
    if (!(op::IsContiguous(alpha) && alpha->GetStorageShape() == alpha->GetViewShape())) {
        contiguousAlpha = l0op::Contiguous(alpha, uniqueExecutor.get());
        CHECK_RET(contiguousAlpha != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    // 复用V2桥接，alpha(aclTensor*)直接透传，输出到连续buffer
    auto result = l0op::ForeachAddListV2(contiguousTensorsX1, contiguousTensorsX2, contiguousAlpha, contiguousOut,
                                         uniqueExecutor.get());
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 将连续计算结果拷贝到输出out上，out可能是非连续的tensor（空/连续跳过）
    CHECK_RET(ForeachViewCopyToOutputTensorList(contiguousOut, out, uniqueExecutor.get()), ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnForeachAddListGetWorkspaceSize(const aclTensorList* x1, const aclTensorList* x2,
                                                const aclTensor* alpha, aclTensorList* out, uint64_t* workspaceSize,
                                                aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnForeachAddList, DFX_IN(x1, x2, alpha), DFX_OUT(out));
    return ExecForeachAddListGetWorkspaceSize(x1, x2, alpha, out, workspaceSize, executor);
}

aclnnStatus aclnnForeachAddList(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                const aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnForeachAddList);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
