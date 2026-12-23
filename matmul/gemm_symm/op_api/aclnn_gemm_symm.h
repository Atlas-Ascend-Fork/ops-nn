/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OP_API_INC_GEMM_SYMM_H
#define OP_API_INC_GEMM_SYMM_H

#include "aclnn/aclnn_base.h"
#include "aclnnop/aclnn_util.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Symmetric-matrix multiply aclnn interface with two modes selected by isInplace:
 *
 * - isInplace = false: output-symmetric (non-inplace) mode
 *   Y = alpha * (A @ B) + beta * C. The caller guarantees that A @ B is
 *   symmetric; a is (..., m, k), b is (..., k, m), c is optional (..., m, m),
 *   y is (..., m, m). The full symmetric matrix is written to y; c is not
 *   overwritten. k == 0 skips the matmul and computes Y = beta * C.
 *   side must be "out" and fillMode must be "full".
 *
 * - isInplace = true: inplace mode (cublas symm). side determines which operand
 *   is symmetric: side="left" makes a symmetric (A_sym @ B); side="right" makes
 *   b symmetric (A @ B_sym, temporarily not supported). Only the fillMode
 *   triangle ("up"/"low", incl. the diagonal) of the symmetric operand is read
 *   and its mirrored triangle may hold arbitrary data. c is (..., m, n). The
 *   result is written back into c in place: y must be nullptr and c is
 *   required as the in/out buffer.
 *
 * In non-inplace mode c may be null only when beta is 0; inplace always requires c
 * because it is the in/out buffer. In output-symmetric mode cubeMathType 4
 * keeps the fp32 product through Fixpipe; other values cast it to fp16 or bf16
 * in Fixpipe. In input-symmetric mode 16-bit inputs ignore cubeMathType
 * (output keeps the input dtype), while FLOAT32 inputs require cubeMathType
 * 1 or 3 (HF32 compute, fp32 accumulate/output).
 */
ACLNN_API aclnnStatus aclnnGemmSymmGetWorkspaceSize(const aclTensor* a, const aclTensor* b, const aclTensor* c,
                                                    aclTensor* y, const aclScalar* alphaOptional,
                                                    const aclScalar* betaOptional, bool transposeA, bool transposeB,
                                                    bool isInplace, const char* fillMode, const char* side,
                                                    int8_t cubeMathType, uint64_t* workspaceSize,
                                                    aclOpExecutor** executor);

ACLNN_API aclnnStatus aclnnGemmSymm(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                    aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif
