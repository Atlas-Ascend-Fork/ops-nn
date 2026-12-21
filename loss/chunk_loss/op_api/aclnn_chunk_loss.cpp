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
 * \file aclnn_chunk_loss.cpp
 * \brief aclnnChunkLoss 对外 C API 实现
 *
 * 校验输入并调用 l0op::ChunkLoss 构图执行。
 */
#include "aclnn_chunk_loss.h"

#include <cmath>

#include "chunk_loss.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "op_api/aclnn_util_nn.h"
#include "opdev/common_types.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

static constexpr const char* kApiName = "aclnnChunkLossGetWorkspaceSize";

static bool CheckNdFormat(const aclTensor* tensor, const char* name)
{
    const auto storage = tensor->GetStorageFormat();
    const auto view = tensor->GetViewFormat();
    if (storage == op::Format::FORMAT_ND || view == op::Format::FORMAT_ND) {
        return true;
    }
    OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s: %s requires ND storage or view format, got storage=%d view=%d", kApiName,
            name, static_cast<int>(storage), static_cast<int>(view));
    return false;
}

static aclnnStatus ViewCopyIfNeeded(const aclTensor* src, aclTensor* dst, aclOpExecutor* executor, const char* name)
{
    if (src == dst) {
        return ACLNN_SUCCESS;
    }
    auto copied = l0op::ViewCopy(src, dst, executor);
    if (copied == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "%s: failed to schedule view copy for %s", kApiName, name);
        return ACLNN_ERR_INNER_NULLPTR;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnChunkLossGetWorkspaceSize(const aclTensor* hidden, const aclTensor* weight, const aclTensor* labels,
                                           double alpha, int64_t ignoreIndex, aclTensor* loss, aclTensor* maxOut,
                                           aclTensor* sumOut, aclTensor* dH, uint64_t* workspaceSize,
                                           aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnChunkLoss, DFX_IN(hidden, weight, labels, alpha, ignoreIndex),
                   DFX_OUT(loss, maxOut, sumOut, dH));
    auto nullParam = [](const char* name) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "%s: %s is nullptr", kApiName, name);
        return ACLNN_ERR_PARAM_NULLPTR;
    };
    if (hidden == nullptr) {
        return nullParam("hidden");
    }
    if (weight == nullptr) {
        return nullParam("weight");
    }
    if (labels == nullptr) {
        return nullParam("labels");
    }
    if (loss == nullptr) {
        return nullParam("loss");
    }
    if (maxOut == nullptr) {
        return nullParam("maxOut");
    }
    if (sumOut == nullptr) {
        return nullParam("sumOut");
    }
    if (dH == nullptr) {
        return nullParam("dH");
    }
    if (workspaceSize == nullptr) {
        return nullParam("workspaceSize");
    }
    if (executor == nullptr) {
        return nullParam("executor");
    }
    if (!std::isfinite(alpha) || alpha <= 0.0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s: alpha=%g must be finite and > 0", kApiName, alpha);
        return ACLNN_ERR_PARAM_INVALID;
    }
    const float alpha32 = static_cast<float>(alpha);
    if (!std::isfinite(alpha32) || alpha32 <= 0.0f) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s: alpha=%g must stay finite and > 0 after conversion to float32", kApiName,
                alpha);
        return ACLNN_ERR_PARAM_INVALID;
    }
    auto hType = hidden->GetDataType();
    if ((hType != DataType::DT_FLOAT16 && hType != DataType::DT_BF16) || hType != weight->GetDataType() ||
        labels->GetDataType() != DataType::DT_INT64 || loss->GetDataType() != DataType::DT_FLOAT ||
        maxOut->GetDataType() != DataType::DT_FLOAT || sumOut->GetDataType() != DataType::DT_FLOAT ||
        dH->GetDataType() != hType) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "%s: expected hidden=weight=dH (FP16 or BF16), labels INT64, loss/maxOut/sumOut FP32, "
                "got hidden=%d weight=%d labels=%d loss=%d maxOut=%d sumOut=%d dH=%d",
                kApiName, static_cast<int>(hType), static_cast<int>(weight->GetDataType()),
                static_cast<int>(labels->GetDataType()), static_cast<int>(loss->GetDataType()),
                static_cast<int>(maxOut->GetDataType()), static_cast<int>(sumOut->GetDataType()),
                static_cast<int>(dH->GetDataType()));
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!CheckNdFormat(hidden, "hidden") || !CheckNdFormat(weight, "weight") || !CheckNdFormat(labels, "labels") ||
        !CheckNdFormat(loss, "loss") || !CheckNdFormat(maxOut, "maxOut") || !CheckNdFormat(sumOut, "sumOut") ||
        !CheckNdFormat(dH, "dH")) {
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (hidden->GetViewShape().GetDimNum() != 2 || weight->GetViewShape().GetDimNum() != 2 ||
        labels->GetViewShape().GetDimNum() != 1 || loss->GetViewShape().GetDimNum() != 0 ||
        maxOut->GetViewShape().GetDimNum() != 1 || sumOut->GetViewShape().GetDimNum() != 1 ||
        dH->GetViewShape().GetDimNum() != 2) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "%s: expected ranks hidden=2 weight=2 labels=1 loss=0 maxOut=1 sumOut=1 dH=2, "
                "got hidden=%zu weight=%zu labels=%zu loss=%zu maxOut=%zu sumOut=%zu dH=%zu",
                kApiName, hidden->GetViewShape().GetDimNum(), weight->GetViewShape().GetDimNum(),
                labels->GetViewShape().GetDimNum(), loss->GetViewShape().GetDimNum(),
                maxOut->GetViewShape().GetDimNum(), sumOut->GetViewShape().GetDimNum(), dH->GetViewShape().GetDimNum());
        return ACLNN_ERR_PARAM_INVALID;
    }
    int64_t m = hidden->GetViewShape().GetDim(0);
    int64_t h = hidden->GetViewShape().GetDim(1);
    int64_t v = weight->GetViewShape().GetDim(0);
    if (m < 1 || h < 1 || v < 1 || weight->GetViewShape().GetDim(1) != h || labels->GetViewShape().GetDim(0) != m) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "%s: expected positive M/H/V, hidden.H=weight.H and hidden.M=labels.M, "
                "got hidden.M=%ld hidden.H=%ld V=%ld weight.H=%ld labels.M=%ld",
                kApiName, static_cast<long>(m), static_cast<long>(h), static_cast<long>(v),
                static_cast<long>(weight->GetViewShape().GetDim(1)),
                static_cast<long>(labels->GetViewShape().GetDim(0)));
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (maxOut->GetViewShape().GetDim(0) != m || sumOut->GetViewShape().GetDim(0) != m ||
        dH->GetViewShape().GetDim(0) != m || dH->GetViewShape().GetDim(1) != h) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "%s: expected maxOut and sumOut [%ld], dH [%ld, %ld], got maxOut [%ld], sumOut [%ld], dH [%ld, %ld]",
                kApiName, static_cast<long>(m), static_cast<long>(m), static_cast<long>(h),
                static_cast<long>(maxOut->GetViewShape().GetDim(0)),
                static_cast<long>(sumOut->GetViewShape().GetDim(0)), static_cast<long>(dH->GetViewShape().GetDim(0)),
                static_cast<long>(dH->GetViewShape().GetDim(1)));
        return ACLNN_ERR_PARAM_INVALID;
    }

    // Validate first so a rejected argument does not leave an unreleased executor.
    auto uniqueExecutor = CREATE_EXECUTOR();
    if (uniqueExecutor.get() == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_CREATE_EXECUTOR, "%s: failed to create executor", kApiName);
        return ACLNN_ERR_INNER_CREATE_EXECUTOR;
    }
    auto* exec = uniqueExecutor.get();
    auto hiddenCont = l0op::Contiguous(hidden, exec);
    auto weightCont = l0op::Contiguous(weight, exec);
    auto labelsCont = l0op::Contiguous(labels, exec);
    auto lossCont = l0op::Contiguous(loss, exec);
    auto maxOutCont = l0op::Contiguous(maxOut, exec);
    auto sumOutCont = l0op::Contiguous(sumOut, exec);
    auto dHCont = l0op::Contiguous(dH, exec);
    if (hiddenCont == nullptr || weightCont == nullptr || labelsCont == nullptr || lossCont == nullptr ||
        maxOutCont == nullptr || sumOutCont == nullptr || dHCont == nullptr) {
        OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "%s: failed to prepare contiguous tensors", kApiName);
        return ACLNN_ERR_INNER_NULLPTR;
    }

    auto result = l0op::ChunkLoss(hiddenCont, weightCont, labelsCont, alpha32, ignoreIndex, lossCont, maxOutCont,
                                  sumOutCont, dHCont, exec);
    if (result == nullptr) {
        // The launcher reports the original failure at L0.
        return ACLNN_ERR_INNER_NULLPTR;
    }
    if (ViewCopyIfNeeded(lossCont, loss, exec, "loss") != ACLNN_SUCCESS ||
        ViewCopyIfNeeded(maxOutCont, maxOut, exec, "maxOut") != ACLNN_SUCCESS ||
        ViewCopyIfNeeded(sumOutCont, sumOut, exec, "sumOut") != ACLNN_SUCCESS ||
        ViewCopyIfNeeded(dHCont, dH, exec, "dH") != ACLNN_SUCCESS) {
        return ACLNN_ERR_INNER_NULLPTR;
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnChunkLoss(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnChunkLoss);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
