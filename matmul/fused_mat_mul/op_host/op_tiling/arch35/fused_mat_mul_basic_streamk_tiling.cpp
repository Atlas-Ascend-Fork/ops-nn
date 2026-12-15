/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file fused_mat_mul_basic_streamk_tiling.cpp
 * \brief
 */
#include "fused_mat_mul_basic_streamk_tiling.h"
#include "fused_mat_mul_tiling_advanced.h"
#include "fused_mat_mul_tiling_strategy.h"
#include "fused_mat_mul_common.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_tiling_helper.h"
#include "matmul/common/op_host/math_util_nn.h"

namespace optiling {
namespace fused_matmul {
using namespace strategy;
using namespace matmul_v3_advanced;
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulStreamKTiling, DAV_3510, BASIC_STREAM_K_INHERITED_FROM_MMV3);
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulBatchStreamKTiling, DAV_3510, BATCH_STREAM_K_INHERITED_FROM_BMMV3);
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulStreamKTiling, DAV_9201, BASIC_STREAM_K_INHERITED_FROM_MMV3);
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulStreamKTiling, DAV_9202, BASIC_STREAM_K_INHERITED_FROM_MMV3);
// BMM add/mul pure-SK Blaze: add/mul run the BmmStreamK assembly on dav9201/dav9202 as well.
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulBatchStreamKTiling, DAV_9201, BATCH_STREAM_K_INHERITED_FROM_BMMV3);
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulBatchStreamKTiling, DAV_9202, BATCH_STREAM_K_INHERITED_FROM_BMMV3);

bool FusedMatMulStreamKTiling::IsCapable()
{
    if (args_.batchInfo->batchC > 1) {
        return false;
    }
    const auto* attrs = context_->GetAttrs();
    const char* opTypePtr = attrs != nullptr ? attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX) : nullptr;
    if (opTypePtr == nullptr) {
        return false;
    }
    const std::string opType(opTypePtr);
    const bool isSingleAiv = MatMulV3TilingHelper::GetAivToAicRatio(compileInfo_) == NUM_ONE;
    if (isSingleAiv && (opType.empty() || opType == "sigmoid")) {
        // Single-AIV archs: relu/16cast32 run the AIC fixpipe path, gelu runs the cmct streamk
        // epilogue, add/mul run the Blaze streamk epilogue (FuseAndOut) — all ratio-adaptive.
        // empty/sigmoid have no streamK entries on these archs.
        return false;
    }
    // Only the op types in FusedOpTypeSupportStreamK support Stream-K.
    if (FusedOpTypeSupportStreamK.find(opType) == FusedOpTypeSupportStreamK.end()) {
        return false;
    }

    // AIV epilogues only support pure SK here (no mixed DP and SK tiles).
    if (IsAddMulOpType(opType) || IsGeluOpType(opType)) {
        const uint64_t mCnt = ops::CeilDiv(args_.mValue, BASIC_BLOCK_SIZE_256);
        const uint64_t nCnt = ops::CeilDiv(args_.nValue, BASIC_BLOCK_SIZE_256);
        if (mCnt * nCnt > compileInfo_.aicNum / NUM_TWO) {
            return false;
        }
    }

    return MatMulV3BasicStreamKTiling::IsCapable();
}

ge::graphStatus FusedMatMulStreamKTiling::DoOpTiling()
{
    ge::graphStatus status = MatMulV3BasicStreamKTiling::DoOpTiling();
    auto attrs = context_->GetAttrs();
    const char* opTypePtr = attrs != nullptr ? attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX) : nullptr;
    std::string opType = opTypePtr == nullptr ? "" : opTypePtr;
    if (IsAddMulOpType(opType)) {
        basicApi_ = false;
    }
    return status;
}

bool FusedMatMulBatchStreamKTiling::IsCapable()
{
    if (!IsFusedMatMulBmmShape(context_)) {
        return false;
    }
    const auto* attrs = context_->GetAttrs();
    const char* opTypePtr = attrs != nullptr ? attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX) : nullptr;
    if (opTypePtr == nullptr) {
        return false;
    }
    const std::string opType(opTypePtr);
    if (opType != "relu" && opType != "add" && opType != "mul") {
        return false;
    }

    return BatchMatMulV3BasicStreamKTiling::IsCapable();
}

ge::graphStatus FusedMatMulBatchStreamKTiling::DoOpTiling()
{
    const auto* attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const char* opTypePtr = attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, opTypePtr);
    return BatchMatMulV3BasicStreamKTiling::DoOpTiling();
}

uint64_t FusedMatMulBatchStreamKTiling::GetTilingKey() const
{
    MatMulV3TilingKey tmp = MatMulV3TilingKey();
    MatMulV3TilingKey& tilingKey = tilingKeyObj == nullptr ? tmp : *tilingKeyObj;
    return tilingKey.SetTrans(args_.isATrans, args_.isBTrans)
        .SetBatchModel(MatMulV3BatchModel::FUSED_BATCH_MODEL)
        .SetModel(MatMulV3Model::STREAM_K)
        .SetFullLoad(MatMulV3FullLoad::NONE_FULL_LOAD)
        .SetL0C2Out(GetL0C2OutFlag())
        .SetApiLevel(MatMulV3ApiLevel::TENSOR_LEVEL)
        .GetTilingKey();
}

} // namespace fused_matmul
} // namespace optiling
