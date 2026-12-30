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
 * \file convolution.cpp
 * \brief
 */

#include "convolution.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_def.h"
#include "opdev/platform.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "op_common/log/log.h"
#include "opdev/shape_utils.h"
#include "aclnn_kernels/transpose.h"
#include "op_api/aclnn_util_nn.h"

using namespace op;

namespace l0op {

OP_TYPE_REGISTER(DepthwiseConv1d);

const aclTensor* DepthwiseConv1dDirect(const aclTensor* input, const aclTensor* weight, const aclTensor* bias,
                                       int64_t pad, int64_t hasBias, int64_t isNlc, int64_t dilation, int64_t hf32,
                                       aclTensor* output, aclOpExecutor* executor)
{
    auto makeNd = [&](const aclTensor* t) -> aclTensor* {
        auto v = executor->CreateView(t, t->GetViewShape(), t->GetViewOffset());
        if (v != nullptr) {
            v->SetStorageFormat(op::Format::FORMAT_ND);
            v->SetViewFormat(op::Format::FORMAT_ND);
            v->SetOriginalFormat(op::Format::FORMAT_ND);
            v->SetStorageShape(t->GetViewShape());
            v->SetOriginalShape(t->GetViewShape());
        }
        return v;
    };
    auto xView = makeNd(input);
    auto wView = makeNd(weight);
    // `bias` is a required kernel input slot controlled by `has_bias`; pass `weight` as a
    // non-null placeholder when bias is omitted so the kernel ABI stays uniform.
    auto bView = makeNd(bias != nullptr ? bias : weight);
    auto yView = makeNd(output);
    if (xView == nullptr || wView == nullptr || bView == nullptr || yView == nullptr) {
        return nullptr;
    }
    auto ret = ADD_TO_LAUNCHER_LIST_AICORE(DepthwiseConv1d, OP_INPUT(xView, wView, bView), OP_OUTPUT(yView),
                                           OP_ATTR(pad, hasBias, isNlc, dilation, hf32));
    if (ret != ACLNN_SUCCESS) {
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_FIND_KERNEL_ERROR,
                               "DepthwiseConv1d ADD_TO_LAUNCHER_LIST_AICORE failed, rc=%d.", ret);
        return nullptr;
    }
    return yView;
}

} // namespace l0op
