/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_mat_mul_acc_fp32.h"
#include "mat_mul_acc_fp32.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "level0/fill.h"
#include "opdev/op_log.h"
#include "opdev/op_dfx.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/platform.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static constexpr int64_t kMatMulRank = 2;

// Returns ACLNN_ERR_PARAM_NULLPTR for a null tensor and ACLNN_ERR_PARAM_INVALID for every other
// rejection: the two are distinct codes in the aclnn contract (161001 vs 161002), as documented in
// docs/aclnnMatMulAccFp32.md, so a bool return conflating them would be wrong.
// op_host/mat_mul_acc_fp32_def.cpp registers the kernel only for ascend910b and ascend910_93, and both
// report NpuArch::DAV_2201 (2026-12 verified on Ascend910B2C and Ascend910_93). The def also sets
// NeedCheckSupportFlag(false), so without this guard a call on any other arch would fail deep inside
// kernel launch with an opaque error; reject it up front instead.
static aclnnStatus CheckPlatform()
{
    const NpuArch curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    OP_CHECK(curArch == NpuArch::DAV_2201,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "aclnnMatMulAccFp32 only supports ascend910b/ascend910_93 (NpuArch=DAV_2201), got NpuArch=%d",
                     static_cast<int32_t>(curArch)),
             return ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

// Fills acc with zeros for the degenerate K == 0 case. The sum over an empty contraction axis is the
// empty sum, i.e. 0, so acc must be written rather than left holding whatever the caller's buffer had.
// Same construction as matmul/addmv/op_host/op_api/aclnn_addmv.cpp:FillZeroOutput.
static aclnnStatus FillZeroOutput(aclTensor* acc, aclOpExecutor* executor)
{
    FVector<int64_t> fillShape;
    for (size_t i = 0; i < acc->GetViewShape().GetDimNum(); ++i) {
        fillShape.push_back(acc->GetViewShape().GetDim(i));
    }
    auto dims = executor->ConvertToTensor(fillShape.data(), fillShape.size(), op::DataType::DT_INT64);
    CHECK_RET(dims != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto shapeArray = executor->AllocIntArray(fillShape.data(), fillShape.size());
    CHECK_RET(shapeArray != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto valueScalar = executor->AllocScalar(0);
    CHECK_RET(valueScalar != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto valueTensor = executor->ConvertToTensor(valueScalar, acc->GetDataType());
    CHECK_RET(valueTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto fillTensor = l0op::Fill(dims, valueTensor, shapeArray, executor);
    CHECK_RET(fillTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyResult = l0op::ViewCopy(fillTensor, acc, executor);
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckParams(const aclTensor* a, const aclTensor* b, const aclTensor* acc)
{
    // First, before anything else: the arch gate must also cover the empty-tensor early return below.
    const aclnnStatus platRet = CheckPlatform();
    CHECK_RET(platRet == ACLNN_SUCCESS, platRet);

    OP_CHECK_NULL(a, return ACLNN_ERR_PARAM_NULLPTR);   // 161001
    OP_CHECK_NULL(b, return ACLNN_ERR_PARAM_NULLPTR);   // 161001
    OP_CHECK_NULL(acc, return ACLNN_ERR_PARAM_NULLPTR); // 161001

    // dtype: a/b must be fp16, acc must be fp32.
    OP_CHECK(
        a->GetDataType() == DataType::DT_FLOAT16,
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "a dtype must be FLOAT16, got %s", op::ToString(a->GetDataType()).GetString()),
        return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(
        b->GetDataType() == DataType::DT_FLOAT16,
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "b dtype must be FLOAT16, got %s", op::ToString(b->GetDataType()).GetString()),
        return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(acc->GetDataType() == DataType::DT_FLOAT,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "acc dtype must be FLOAT, got %s",
                     op::ToString(acc->GetDataType()).GetString()),
             return ACLNN_ERR_PARAM_INVALID);

    // rank: a and b must be 2-D.
    OP_CHECK(a->GetViewShape().GetDimNum() == kMatMulRank,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "a must be 2-D, got rank %zu", a->GetViewShape().GetDimNum()),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(b->GetViewShape().GetDimNum() == kMatMulRank,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "b must be 2-D, got rank %zu", b->GetViewShape().GetDimNum()),
             return ACLNN_ERR_PARAM_INVALID);

    const int64_t m = a->GetViewShape().GetDim(0);
    const int64_t k = a->GetViewShape().GetDim(1);
    const int64_t kb = b->GetViewShape().GetDim(0);
    const int64_t n = b->GetViewShape().GetDim(1);
    OP_CHECK(k == kb, OP_LOGE(ACLNN_ERR_PARAM_INVALID, "a cols (%ld) must equal b rows (%ld)", k, kb),
             return ACLNN_ERR_PARAM_INVALID);

    // acc shape must be [M, N].
    const op::Shape& accShape = acc->GetViewShape();
    OP_CHECK(accShape.GetDimNum() == kMatMulRank,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "acc must be 2-D, got rank %zu", accShape.GetDimNum()),
             return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK(accShape.GetDim(0) == m && accShape.GetDim(1) == n,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "acc shape must be [%ld, %ld], got [%ld, %ld]", m, n, accShape.GetDim(0),
                     accShape.GetDim(1)),
             return ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnMatMulAccFp32GetWorkspaceSize(const aclTensor* a, const aclTensor* b, aclTensor* acc,
                                               uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnMatMulAccFp32, DFX_IN(a, b), DFX_OUT(acc));

    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // Propagate the exact status from CheckParams so a null tensor surfaces as
    // ACLNN_ERR_PARAM_NULLPTR (161001) and only the value checks as ACLNN_ERR_PARAM_INVALID (161002).
    // This must run before the empty-tensor early return so null pointers and the arch gate are
    // still reported.
    const aclnnStatus paramRet = CheckParams(a, b, acc);
    CHECK_RET(paramRet == ACLNN_SUCCESS, paramRet);

    // Empty tensor: nothing to compute. Note a->IsEmpty()/b->IsEmpty() is true when ANY dim is 0,
    // so it covers both "M or N is 0" (acc has no element either -- nothing to write) and
    // "K == 0 with M, N > 0" (acc IS non-empty and must be written: a sum over an empty contraction
    // axis is the empty sum, i.e. zero). Returning early without writing acc in the second case would
    // hand back an uninitialized buffer.
    if (a->IsEmpty() || b->IsEmpty()) {
        if (!acc->IsEmpty()) {
            const aclnnStatus fillRet = FillZeroOutput(acc, uniqueExecutor.get());
            CHECK_RET(fillRet == ACLNN_SUCCESS, fillRet);
            *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        } else {
            *workspaceSize = 0;
        }
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // Contiguous if a/b are non-contiguous.
    auto aContiguous = l0op::Contiguous(a, uniqueExecutor.get());
    CHECK_RET(aContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto bContiguous = l0op::Contiguous(b, uniqueExecutor.get());
    CHECK_RET(bContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // Compute: fp16 x fp16 -> fp32 accumulator.
    auto matmulResult = l0op::MatMulAccFp32(aContiguous, bContiguous, uniqueExecutor.get());
    CHECK_RET(matmulResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // Copy the fp32 accumulator into the caller-provided output (handles non-contiguous out).
    auto viewCopyResult = l0op::ViewCopy(matmulResult, acc, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnMatMulAccFp32(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                               const aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnMatMulAccFp32);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
