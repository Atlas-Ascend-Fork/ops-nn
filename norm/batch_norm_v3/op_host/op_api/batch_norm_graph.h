/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_NN_BATCH_NORM_GRAPH_H
#define OPS_NN_BATCH_NORM_GRAPH_H

#include "op_api/aclnn_util_nn.h"
#include "opdev/format_utils.h"
#include "opdev/tensor_view_utils.h"

namespace Ops::NN {
constexpr size_t MAX_BN_DIMS = 5;
constexpr size_t BN2D_INPUT_DIMS = 4;

inline int64_t GetBatchNormDimC(const aclTensor* input)
{
    auto viewShape = input->GetViewShape();
    if (Ops::NN::AclnnUtil::IsRegbase()) {
        if (input->GetStorageFormat() == op::Format::FORMAT_NDHWC ||
            input->GetStorageFormat() == op::Format::FORMAT_NHWC) {
            return viewShape[viewShape.GetDimNum() - 1];
        }
    }
    return viewShape[1];
}

} // namespace Ops::NN

#endif
