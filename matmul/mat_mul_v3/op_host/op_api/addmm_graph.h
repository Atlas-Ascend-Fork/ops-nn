/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_NN_MATMUL_ADDMM_GRAPH_H
#define OPS_NN_MATMUL_ADDMM_GRAPH_H

#include "aclnn/aclnn_base.h"

namespace Ops {
namespace NN {
aclnnStatus ExecAddmmGraph(const aclTensor* self, const aclTensor* mat1, const aclTensor* mat2, const aclScalar* beta,
                           const aclScalar* alpha, aclTensor* out, int8_t cubeMathType, aclOpExecutor* executor);
aclnnStatus PrepareAddmmWeightNz(const aclTensor* self, const aclTensor* mat1, const aclTensor* mat2,
                                 const aclScalar* beta, const aclScalar* alpha, aclTensor* out, int8_t cubeMathType,
                                 uint64_t* workspaceSize, aclOpExecutor** executor);
} // namespace NN
} // namespace Ops

#endif
