/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_LEVEL0_SITU_GLU_GROUP_H_
#define OP_API_INC_LEVEL0_SITU_GLU_GROUP_H_

#include "opdev/op_executor.h"

namespace l0op {

/**
 * @brief SituGluGroup kernel-level interface.
 *
 * Allocates the output tensor y (same shape as x with the dim axis halved) and registers the kernel
 * in the launch list. Optional tensor inputs (weight, groupIndex) can be nullptr when not provided.
 *
 * Preconditions: x is non-null with rank >= 1, dim (after negative-axis normalization) is in
 * [0, x.rank), and the split axis length at dim is even. The caller is expected to validate these
 * (as aclnnSituGluGroupGetWorkspaceSize does); this function also rejects violations defensively
 * and returns nullptr.
 *
 * @param x             Required input: x tensor (rank >= 1), split axis at dim must be even
 * @param weight        Optional input: per-row scalar weight (FLOAT), can be nullptr
 * @param groupIndex    Optional input: 1-D int64 group token counts, can be nullptr
 * @param dim           Axis of x to split; normalized value must be in [0, x.rank)
 * @param beta          SiTU gate scale factor (float)
 * @param linearBeta    Linear tanh scale factor for up path (float)
 * @param activateLeft  Whether the gate is the front half of x
 * @param groupListType Semantics of groupIndex (0=cumsum, 1=count)
 * @param executor      Op executor for tensor allocation and kernel registration
 * @return the allocated output tensor, or nullptr on failure (including invalid x/dim/even-axis)
 */
const aclTensor* SituGluGroup(const aclTensor* x, const aclTensor* weight, const aclTensor* groupIndex, int64_t dim,
                              float beta, float linearBeta, bool activateLeft, int64_t groupListType,
                              aclOpExecutor* executor);

} // namespace l0op

#endif // OP_API_INC_LEVEL0_SITU_GLU_GROUP_H_
