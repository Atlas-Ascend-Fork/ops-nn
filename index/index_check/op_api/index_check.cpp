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
 * \file index_check.cpp
 * \brief IndexCheck L0 interface implementation
 */

#include "index_check.h"
#include "opdev/op_log.h"
#include "opdev/op_executor.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/platform.h"
#include "op_api/aclnn_util_nn.h"
#include "op_common/op_host/util/op_const_def.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(IndexCheck);

constexpr uint64_t MAX_TENSOR_NUM = 8;
static const std::initializer_list<op::DataType> aicoreDtypeSupportList = {op::DataType::DT_INT64,
                                                                           op::DataType::DT_INT32};

static bool IsAiCoreSupport(const aclTensorList* indices)
{
    op::DataType firstDtype = op::DataType::DT_UNDEFINED;
    for (size_t i = 0; i < indices->Size(); i++) {
        const aclTensor* tensor = (*indices)[i];
        if (tensor == nullptr) {
            OP_LOGW("indices[%zu] is null, skip IndexCheck.", i);
            return false;
        }
        auto dtype = tensor->GetDataType();
        if (!CheckType(dtype, aicoreDtypeSupportList)) {
            OP_LOGW("The dtype %s of indices tensor[%zu] is not supported, should be in dtype support list %s.",
                    op::ToString(dtype).GetString(), i, op::ToString(aicoreDtypeSupportList).GetString());
            return false;
        }
        if (i == 0) {
            firstDtype = dtype;
        } else if (dtype != firstDtype) {
            OP_LOGW("All indices tensors must have the same dtype, but tensor[%zu] is %s while tensor[0] is %s.", i,
                    op::ToString(dtype).GetString(), op::ToString(firstDtype).GetString());
            return false;
        }
    }
    return true;
}

void IndexCheck(const aclTensor* bounds, const aclTensorList* indices, aclOpExecutor* executor)
{
    if (bounds == nullptr || indices == nullptr || executor == nullptr) {
        OP_LOGW("IndexCheck received null input, skip.");
        return;
    }
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    if (curArch != Ops::Base::DAV_2201 && !Ops::NN::AclnnUtil::IsRegbase(curArch)) {
        OP_LOGD("IndexCheck is not supported on current platform, skip.");
        return;
    }

    if (bounds->GetDataType() != op::DataType::DT_INT64) {
        OP_LOGW("bounds dtype should be INT64, got %s, skip IndexCheck.",
                op::ToString(bounds->GetDataType()).GetString());
        return;
    }

    if (!IsAiCoreSupport(indices)) {
        OP_LOGD("Unsupported dtype of indices in IndexCheck, skip.");
        return;
    }

    if (indices->Size() == 0) {
        OP_LOGD("Skipping IndexCheck because there are no available indices.");
        return;
    }

    if (static_cast<int64_t>(bounds->Size()) != static_cast<int64_t>(indices->Size())) {
        OP_LOGW("bounds size %zu not equal indices size %zu, skip IndexCheck.", static_cast<size_t>(bounds->Size()),
                indices->Size());
        return;
    }

    if (indices->Size() > MAX_TENSOR_NUM) {
        OP_LOGW("indices tensor num %zu exceeds max %zu, skip IndexCheck.", indices->Size(),
                static_cast<size_t>(MAX_TENSOR_NUM));
        return;
    }

    L0_DFX(IndexCheck, bounds, indices);

    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(IndexCheck, OP_INPUT(bounds, indices));

    OP_CHECK(ret == ACLNN_SUCCESS,
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR,
                                    "IndexCheckAiCore ADD_TO_LAUNCHER_LIST_AICORE failed. ret: %d.", ret),
             return);
}

} // namespace l0op
