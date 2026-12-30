/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SCATTER_ELEMENTS_V2_LAUNCHERS_H
#define SCATTER_ELEMENTS_V2_LAUNCHERS_H

#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/platform.h"
#include "op_api/aclnn_util_nn.h"
#include "op_common/op_host/util/op_const_def.h"

// Keep the launchers for built-in operators private to aclnn_scatter.cpp.
// The experimental package does not link the other operators' L0 wrappers.
namespace l0op {
namespace {
using namespace op;
OP_TYPE_REGISTER(LinearIndex);
OP_TYPE_REGISTER(ScatterAddWithSorted);
OP_TYPE_REGISTER(ScatterAdd);
OP_TYPE_REGISTER(ScatterUpdate);

const aclTensor* LinearIndex(const aclTensor* indices, const aclTensor* var, int64_t axis, bool combine,
                             aclOpExecutor* executor)
{
    L0_DFX(LinearIndex, indices, var);

    auto npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    if (npuArch != Ops::Base::DAV_2201) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[LinearIndex] only support DAV_2201 (Ascend 910B/910_93)");
        return nullptr;
    }

    if (!CheckType(indices->GetDataType(), {op::DataType::DT_INT32, op::DataType::DT_INT64})) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "[LinearIndex] indices must be in int32,int64");
        return nullptr;
    }

    op::Shape outShape = indices->GetViewShape();
    if (combine) {
        int64_t combineShape = 1;
        for (size_t i = 0; i < outShape.GetDimNum(); ++i) {
            combineShape *= outShape.GetDim(i);
        }
        outShape.SetDimNum(1);
        outShape.SetDim(0, combineShape);
    }
    auto index = executor->AllocTensor(outShape, op::DataType::DT_INT32, indices->GetViewFormat());
    OP_CHECK(index != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "LinearIndex: aclOpExecutor::AllocTensor returned nullptr for index."),
             return nullptr);

    FVector<int64_t> shapeVector;
    op::Shape varShape = var->GetViewShape();
    for (size_t i = 0; i < varShape.GetDimNum(); ++i) {
        shapeVector.emplace_back(varShape.GetDim(i));
    }
    aclIntArray* shapeArray = executor->AllocIntArray(shapeVector.data(), shapeVector.size());
    OP_CHECK(
        shapeArray != nullptr,
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "LinearIndex: aclOpExecutor::AllocIntArray returned nullptr for shapeArray."),
        return nullptr);
    auto shapeTensor = executor->ConvertToTensor(shapeArray, ToOpDataType(ACL_INT32));
    OP_CHECK(shapeTensor != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR,
                     "LinearIndex: aclOpExecutor::ConvertToTensor returned nullptr for shapeTensor."),
             return nullptr);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(LinearIndex, OP_INPUT(indices, shapeTensor), OP_OUTPUT(index),
                                           OP_ATTR(axis, combine));
    OP_CHECK(ret == ACLNN_SUCCESS,
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR,
                                    "LinearIndexAiCore ADD_TO_LAUNCHER_LIST_AICORE failed. ret: %d.", ret),
             return nullptr);
    return index;
}

const aclTensor* ScatterAddWithSorted(const aclTensor* self, const aclTensor* value, const aclTensor* sorted_index,
                                      const aclTensor* pos, const std::string& reduction, aclOpExecutor* executor)
{
    L0_DFX(ScatterAddWithSorted, self, value, sorted_index, pos);
    // ASCEND950平台支持DT_FLOAT, DT_FLOAT16, DT_INT32, DT_BF16
    auto npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    if (npuArch != Ops::Base::DAV_2201 && !Ops::NN::AclnnUtil::IsRegbase(npuArch)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "[ScatterAddWithSorted] requires Ascend 910B, 910_93 or a RegBase platform. Got architecture %d.",
                static_cast<int32_t>(npuArch));
        return nullptr;
    }

    auto selfOut = const_cast<aclTensor*>(self);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(ScatterAddWithSorted, OP_INPUT(selfOut, value, sorted_index, pos),
                                           OP_OUTPUT(selfOut), OP_ATTR(reduction));
    OP_CHECK(ret == ACLNN_SUCCESS,
             OP_LOGE_WITHOUT_REPORT(ret,
                                    "ScatterAddWithSorted ADD_TO_LAUNCHER_LIST_AICORE failed, rc=%d; "
                                    "propagate the lower-layer error.",
                                    ret),
             return nullptr);
    return selfOut;
}

// ExecScatterBase checks the RegBase dtype, reduction and broadcast layout
// before selecting either of these in-place, first-axis AiCore operators.
const aclTensor* ScatterAdd(const aclTensor* varRef, const aclTensor* indices, const aclTensor* updates,
                            bool useLocking, aclOpExecutor* executor)
{
    L0_DFX(ScatterAdd, varRef, indices, updates, useLocking);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(ScatterAdd, OP_INPUT(varRef, indices, updates), OP_OUTPUT(varRef),
                                           OP_ATTR(useLocking));
    CHECK_RET(ret == ACLNN_SUCCESS, nullptr);
    return varRef;
}

const aclTensor* ScatterUpdate(const aclTensor* self, const aclTensor* indices, const aclTensor* updates,
                               aclOpExecutor* executor, bool useLocking)
{
    L0_DFX(ScatterUpdate, self, indices, updates, useLocking);
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(ScatterUpdate, OP_INPUT(self, indices, updates), OP_OUTPUT(self),
                                           OP_ATTR(useLocking));
    CHECK_RET(ret == ACLNN_SUCCESS, nullptr);
    return self;
}
} // namespace
} // namespace l0op

#endif // SCATTER_ELEMENTS_V2_LAUNCHERS_H
