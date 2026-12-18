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
 * \file quant_batch_matmul_v4_x2_pergroup_tiling.cpp
 * \brief QuantBatchMatmulV4 wrapper over the qbmmv3 X2 per-group tiling (DAV_RESV).
 */
#include "quant_batch_matmul_v4_x2_pergroup_tiling.h"

#include "error_util.h"
#include "log/log.h"
#include "op_host/tiling_templates_registry.h"

// QuantBatchMatmulV4 tiling-key declaration (TRANS / QUANT_TYPE / OPTION_ATTRS / WEIGHTNZ /
// KERNEL_TEMPLATE_TYPE). Only one tiling-key declaration may exist per TU; the qbmmv3 one
// stays inside quant_batch_matmul_v3_pergroup_tilling.cpp.
#include "../../../op_kernel/arch35/quant_batch_matmul_v4_tiling_key.h"

namespace optiling {

bool QuantBatchMatmulV4X2PerGroupTiling::CheckDtype() const
{
    QuantBatchMatmulV4Checker4MmadS8S4 checker(context_, inputParams_);
    OP_TILING_CHECK(!checker.CheckDtype(), CUBE_INNER_ERR_REPORT(inputParams_.opName, "CheckDtype failed."),
                    return false);
    return true;
}

bool QuantBatchMatmulV4X2PerGroupTiling::CheckShape(const std::vector<gert::Shape*>& mandatoryShape,
                                                    const gert::StorageShape* biasShape,
                                                    const gert::StorageShape* pertokenShape,
                                                    const std::vector<int64_t>& dimValueOfMKN) const
{
    QuantBatchMatmulV4Checker4MmadS8S4 checker(context_, inputParams_);
    OP_TILING_CHECK(!checker.CheckShape(mandatoryShape, biasShape, pertokenShape, dimValueOfMKN),
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "CheckShape failed."), return false);
    return true;
}

bool QuantBatchMatmulV4X2PerGroupTiling::AnalyzeDtype()
{
    // x2_scale is the per-group deq_scale on the v4 IR; it is mandatory for this mode.
    OP_TILING_CHECK(context_->GetOptionalInputDesc(GetScaleIdx()) == nullptr,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "For X2 Per-Group, x2Scale must exist."), return false);
    return X2PerGroupTiling::AnalyzeDtype();
}

bool QuantBatchMatmulV4X2PerGroupTiling::SetPlatformInfoForTiling()
{
    // QuantBatchMatmulV4CompileInfo is not layout-compatible with the v3 struct the shared
    // base reinterprets; query the platform directly like the v4 ASW route.
    if (!compileInfoInit_) {
        InitCompileInfo();
    }
    OP_LOGE_IF(compileInfo_.aicNum <= 0, false, inputParams_.opName, "aicNum must be > 0, actual aicNum: %u",
               compileInfo_.aicNum);
    aicoreParams_.aicNum = compileInfo_.aicNum;
    inputParams_.libApiWorkSpaceSize = compileInfo_.workspaceNum;
    aicoreParams_.ubSize = compileInfo_.ubSize;
    aicoreParams_.l1Size = compileInfo_.l1Size;
    aicoreParams_.l0aSize = compileInfo_.l0aSize;
    aicoreParams_.l0cSize = compileInfo_.l0cSize;
    aicoreParams_.blockDim = 0;
    return true;
}

ge::graphStatus QuantBatchMatmulV4X2PerGroupTiling::CheckContext()
{
    // Same override pattern as AdaptiveSlidingWindowTilingV4: the base CheckContext reads
    // the scale port with the mandatory accessors, which return nullptr for the OPTIONAL
    // x2_scale port. Scale presence is enforced in AnalyzeDtype ("x2Scale must exist").
    auto x1Shape = context_->GetInputShape(GetX1Idx());
    auto x1Desc = context_->GetInputDesc(GetX1Idx());
    auto x2Shape = context_->GetInputShape(GetX2Idx());
    auto x2Desc = context_->GetInputDesc(GetX2Idx());
    auto outputShape = context_->GetOutputShape(0);
    auto outputDesc = context_->GetOutputDesc(0);
    auto attrs = context_->GetAttrs();
    OP_TILING_CHECK(attrs == nullptr,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "Function context_->GetAttrs() failed!"),
                    return ge::GRAPH_FAILED);
    auto dtypeAttr = attrs->GetAttrPointer<int64_t>(0);

    OPS_CHECK_NULL_WITH_CONTEXT(context_, x1Shape);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, x1Desc);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, x2Shape);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, x2Desc);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, outputShape);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, outputDesc);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, dtypeAttr);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetRawTilingData());
    OPS_CHECK_NULL_WITH_CONTEXT(context_, context_->GetRawTilingData()->GetData());
    OP_TILING_CHECK(
        context_->GetRawTilingData()->GetCapacity() < tilingDataSize_,
        CUBE_INNER_ERR_REPORT(inputParams_.opName, "context tiling data capacity %zu < actual tiling data size %zu.",
                              context_->GetRawTilingData()->GetCapacity(), tilingDataSize_),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

const gert::Shape& QuantBatchMatmulV4X2PerGroupTiling::GetScaleShape(const size_t index)
{
    // The shared AnalyzeInputs reads the scale through this virtual accessor; the
    // mandatory accessor used by the base cannot see the OPTIONAL x2_scale port.
    // AnalyzeDtype has already rejected an absent scale before AnalyzeInputs runs.
    return context_->GetOptionalInputShape(index)->GetOriginShape();
}

uint64_t QuantBatchMatmulV4X2PerGroupTiling::GetTilingKey() const
{
    // Re-encode the qbmmv3 kernel type (12 streaming / 13 A-resident / 14 B-resident) into
    // the QuantBatchMatmulV4 argument layout. transA is always false on this route; transB
    // maps to the combined TRANS field. QUANT_TYPE stays NONE (the LUT route owns its own
    // encodings) and WEIGHTNZ marks the FRACTAL_NZ weights the per-group checker enforces.
    const uint64_t trans = inputParams_.transB ? static_cast<uint64_t>(QBMMV4_B_TRANS) :
                                                 static_cast<uint64_t>(QBMMV4_NOT_TRANS);
    uint64_t kernelType = QBMMV4_X2_PERGROUP;
    if (bFullLoad_) {
        kernelType = QBMMV4_X2_PERGROUP_BFULL;
    } else if (aFullLoad_) {
        kernelType = QBMMV4_X2_PERGROUP_AFULL;
    }
    return GET_TPL_TILING_KEY(
        trans, static_cast<uint64_t>(QBMMV4_QUANT_TYPE_NONE), static_cast<uint64_t>(QBMMV4_OPTION_ATTR_NONE),
        static_cast<uint64_t>(QBMMV4_IS_WEIGHT_NZ), static_cast<uint64_t>(QBMMV4_SCALE_ND), kernelType);
}

REGISTER_TILING_TEMPLATE("QuantBatchMatmulV4", QuantBatchMatmulV4X2PerGroupTiling, X2_PERGROUP_V4_PRIORITY);
} // namespace optiling
