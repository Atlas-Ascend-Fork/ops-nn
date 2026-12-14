/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file fused_mat_mul_batch_asw_basic_tiling.cpp
 * \brief
 */
#include "fused_mat_mul_batch_asw_basic_tiling.h"

#include <memory>
#include <new>

#include "fused_mat_mul_tiling_advanced.h"
#include "fused_mat_mul_tiling_strategy.h"
#include "fused_mat_mul_common.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_tiling_helper.h"

namespace optiling {
namespace fused_matmul {
using namespace strategy;
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulBatchAswBasicApiTiling, DAV_3510, ASWT_BASIC_INHERITED_FROM_BMMV3);
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulBatchAswBasicApiTiling, DAV_9201, ASWT_BASIC_INHERITED_FROM_BMMV3);
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulBatchAswBasicApiTiling, DAV_9202, ASWT_BASIC_INHERITED_FROM_BMMV3);
MM_REGISTER_TILING_TEMPLATE(FusedMatMul, FusedMatMulBatchAswBasicApiTiling, DAV_RESV, ASWT_BASIC_INHERITED_FROM_BMMV3);

bool FusedMatMulBatchAswBasicApiTiling::IsCapable()
{
    if (compileInfo_.npuArch == NpuArch::DAV_RESV) {
        return IsFusedMatMulBmmShape(context_) && BatchMatMulV3AswBasicTiling::IsCapable();
    }
    auto attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    std::string opType = attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX);
    if (opType == "scale_add") {
        // A 2D scale_add uses the same batch template with effective batch 1.
        return true;
    }
    if (!IsFusedMatMulBmmShape(context_)) {
        return false;
    }
    const auto ratio = matmul_v3_advanced::MatMulV3TilingHelper::GetAivToAicRatio(compileInfo_);
    if (ratio == matmul_v3_advanced::NUM_ONE && opType != "relu") {
        return false;
    }
    if (opType != "relu" && opType != "add" && opType != "mul" && !opType.empty()) {
        return false;
    }
    return BatchMatMulV3AswBasicTiling::IsCapable();
}

uint64_t FusedMatMulBatchAswBasicApiTiling::GetTilingKey() const
{
    const auto* attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const std::string opType = attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX);
    MatMulV3TilingKey tmp;
    MatMulV3TilingKey* key = tilingKeyObj == nullptr ? &tmp : tilingKeyObj;
    FusedMatmulTilingKey scaleAddKey;
    auto l0c2Out = MatMulV3L0C2Out::ON_THE_FLY;
    auto apiLevel = MatMulV3ApiLevel::BASIC_LEVEL;
    if (opType == "scale_add") {
        key = &scaleAddKey.SetFusedOpType(FusedOpType::SCALE_ADD);
        const auto ratio = matmul_v3_advanced::MatMulV3TilingHelper::GetAivToAicRatio(compileInfo_);
        l0c2Out = ratio == matmul_v3_advanced::NUM_ONE ? MatMulV3L0C2Out::ND_FIXPIPE_1_1 :
                                                         MatMulV3L0C2Out::ND_FIXPIPE_1_2;
        apiLevel = MatMulV3ApiLevel::TENSOR_LEVEL;
    } else if ((opType == "relu" || opType.empty()) && compileInfo_.npuArch != NpuArch::DAV_RESV) {
        apiLevel = MatMulV3ApiLevel::TENSOR_LEVEL;
    }
    return key->SetTrans(args_.isATrans, args_.isBTrans)
        .SetModel(MatMulV3Model::BASIC)
        .SetBatchModel(MatMulV3BatchModel::FUSED_BATCH_MODEL)
        .SetFullLoad(MatMulV3FullLoad::NONE_FULL_LOAD)
        .SetL0C2Out(l0c2Out)
        .SetApiLevel(apiLevel)
        .GetTilingKey();
}

ge::graphStatus FusedMatMulBatchAswBasicApiTiling::GetTilingDataProcess(FusedMatMulTilingData& tilingData) const
{
    const ge::graphStatus ret = BatchMatMulV3AswBasicTiling::GetTilingDataProcess(tilingData.matMulTilingData);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }

    const auto* attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);
    const std::string opType = attrs->GetAttrPointer<char>(ATTR_OP_TYPE_IDX);
    if (opType != "scale_add") {
        return ge::GRAPH_SUCCESS;
    }

    const auto* alpha = attrs->GetAttrPointer<float>(ATTR_ALPHA_IDX);
    const auto* beta = attrs->GetAttrPointer<float>(ATTR_BETA_IDX);
    tilingData.alpha = alpha == nullptr ? DEFAULT_ALPHA : *alpha;
    tilingData.beta = beta == nullptr ? DEFAULT_BETA : *beta;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FusedMatMulBatchAswBasicApiTiling::GetTilingData(TilingResult& tiling) const
{
    std::shared_ptr<FusedMatMulTilingData> tilingData;
    try {
        tilingData = std::make_shared<FusedMatMulTilingData>();
    } catch (const std::bad_alloc&) {
        OP_LOGE(context_->GetNodeName(), "Failed to allocate memory for tilingData");
        return ge::GRAPH_FAILED;
    }
    const ge::graphStatus ret = GetTilingDataProcess(*tilingData);
    tiling.tilingData = tilingData;
    tiling.tilingDataSize = sizeof(FusedMatMulTilingData);
    return ret;
}

} // namespace fused_matmul
} // namespace optiling
