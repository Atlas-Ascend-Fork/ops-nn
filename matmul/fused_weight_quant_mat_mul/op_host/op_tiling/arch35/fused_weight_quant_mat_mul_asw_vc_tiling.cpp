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
 * \file fused_weight_quant_mat_mul_asw_vc_tiling.cpp
 * \brief FusedWeightQuantMatMul ASW-VC tiling 实现（A16W4 pergroup + relu）。
 *        tiling key：底座 15 个模板参数 + FUSED_OPTYPE（见 fused_weight_quant_mat_mul_tilingkey.h），
 *        其余字段与底座 WeightQuantBatchMatmulV2TilingASWVC::GetTilingKey 完全一致。
 */

#include "fused_weight_quant_mat_mul_asw_vc_tiling.h"
#include "matmul/weight_quant_batch_matmul_v2/op_host/op_tiling/weight_quant_batch_matmul_v2_tiling.h"
#include "matmul/weight_quant_batch_matmul_v2/op_kernel/arch35/weight_quant_batch_matmul_v2_arch35_tiling_data.h"
#include "../../../op_kernel/arch35/fused_weight_quant_mat_mul_tilingkey.h"

using namespace platform_ascendc;

namespace optiling {
namespace fused_weight_quant_mat_mul {

ge::graphStatus FusedWeightQuantMatMulASWVCTiling::GetShapeAttrsInfo()
{
    auto ret = GetFusedShapeAttrsInfo(context_, matmulInfoPtr_, opName_, fusedOpType_, shiftValue_);
    if (ret != ge::GRAPH_SUCCESS) {
        return ret;
    }
    ConfigureReuseScenarios();
    return ge::GRAPH_SUCCESS;
}

uint64_t FusedWeightQuantMatMulASWVCTiling::GetTilingKey() const
{
    constexpr uint64_t socVersionType = FWQM_SOC_SUPPORT_MMAD_S8S4;
    constexpr uint64_t subSocVersionType = FWQM_DEFAULT;
    constexpr uint64_t antiquantScenario = FWQM_DEFAULT;
    // 反量化在 vector 流水完成（ASW 为 FIXPIPE_ANTIQUANT），算法大类归 VECTOR_ANTIQUANT
    constexpr uint64_t algorithm = FWQM_ALGO_VECTOR_ANTIQUANT;
    constexpr uint64_t subAlgorithm = FWQM_SUB_ALGO_ASW_VC;
    constexpr uint64_t templateCustom = static_cast<uint64_t>(Mte2Configuration::MTE2_INNER_SIZE_512_BUF_NUM_2);
    constexpr uint64_t apiConstexpr = 0UL;
    bool transA = matmulInfoPtr_->transA;
    bool transB = matmulInfoPtr_->transB;
    uint64_t antiquantType = static_cast<uint64_t>(matmulInfoPtr_->antiQuantType);
    uint64_t quantType = matmulInfoPtr_->cDtype == ge::DT_INT8 ? static_cast<uint64_t>(matmulInfoPtr_->quantType) :
                                                                 static_cast<uint64_t>(QuantType::NONE);
    bool hasAntiquantOffset = matmulInfoPtr_->hasAntiQuantOffset;
    bool hasBias = matmulInfoPtr_->hasBias;
    // A16W4 仅支持 fp16 bias（checker 保证），ASW-VC 选择器 IS_BIAS_INT32 固定实例化为 0
    constexpr bool isBiasInt32 = false;
    constexpr bool isWeightNz = true;
    uint64_t tilingKey = GET_TPL_TILING_KEY(
        socVersionType, subSocVersionType, antiquantScenario, algorithm, subAlgorithm, templateCustom, apiConstexpr,
        transA, transB, antiquantType, quantType, hasAntiquantOffset, hasBias, isBiasInt32, isWeightNz, fusedOpType_);
    return tilingKey;
}

REGISTER_TILING_TEMPLATE("FusedWeightQuantMatMul", FusedWeightQuantMatMulASWVCTiling, FWQM_ASW_VC_PRIORITY);

} // namespace fused_weight_quant_mat_mul
} // namespace optiling
