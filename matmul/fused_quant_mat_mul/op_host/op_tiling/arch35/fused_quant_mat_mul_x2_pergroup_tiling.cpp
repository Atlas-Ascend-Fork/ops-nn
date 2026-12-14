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
 * \file fused_quant_mat_mul_x2_pergroup_tiling.cpp
 * \brief FusedQuantMatMul wrapper over the qbmmv3 X2 per-group tiling (DAV_RESV).
 */
#include "fused_quant_mat_mul_x2_pergroup_tiling.h"

#include "error_util.h"
#include "log/log.h"
#include "op_host/tiling_templates_registry.h"

// FusedQuantMatMul tiling-key declaration (ATRANS / BTRANS / BATCHMODE / KERNELTYPE /
// OPTYPE). Only one tiling-key declaration may exist per TU; the qbmmv3 one stays inside
// quant_batch_matmul_v3_pergroup_tilling.cpp.
#include "../../../op_kernel/arch35/fused_quant_mat_mul_tilingkey.h"

using namespace FusedQuantMatMulTilingKey;

namespace optiling {

const uint64_t GROUP_MKN_BIT_SIZE = 0xFFFF;

bool FusedQuantMatMulX2PerGroupTiling::AnalyzeAttrs()
{
    auto attrs = context_->GetAttrs();
    OP_TILING_CHECK(attrs == nullptr, CUBE_INNER_ERR_REPORT(inputParams_.opName, "GetAttrs return nullptr."),
                    return false);

    // FusedQuantMatMul attr order: dtype, compute_type, transpose_x1, transpose_x2,
    // group_size, fused_op_type. The shared base parser has no fqmm compute_type skip, so
    // the attributes are read here instead.
    size_t idx = 0;
    auto dtypePtr = attrs->GetAttrPointer<int64_t>(idx++);
    OP_TILING_CHECK(dtypePtr == nullptr, CUBE_INNER_ERR_REPORT(inputParams_.opName, "Attr dtype is nullptr."),
                    return false);
    idx++; // skip compute_type
    auto transposeX1Ptr = attrs->GetAttrPointer<bool>(idx++);
    auto transposeX2Ptr = attrs->GetAttrPointer<bool>(idx++);
    auto groupSizePtr = attrs->GetAttrPointer<int64_t>(idx++);
    auto fusedOpTypePtr = attrs->GetAttrPointer<char>(idx++);

    inputParams_.outDtype = *dtypePtr;
    inputParams_.transA = transposeX1Ptr ? *transposeX1Ptr : false;
    inputParams_.transB = transposeX2Ptr ? *transposeX2Ptr : false;
    // A negative group_size (proto default is -1) must not fall into the uint64 cast: it
    // would wrap to 0xFFFF... and decode a bogus K segment of 65535, only to be rejected
    // later by the checker's [64, 65472] range with a misleading message. Clamp to 0
    // (non-pergroup semantics) with a warning, the same treatment the onnx plugins use.
    int64_t groupSizeAttr = 0;
    if (groupSizePtr != nullptr && *groupSizePtr >= 0) {
        groupSizeAttr = *groupSizePtr;
    } else if (groupSizePtr != nullptr) {
        OP_LOGW(inputParams_.opName, "group_size %ld is negative, keep 0 (non-pergroup).", *groupSizePtr);
    }
    inputParams_.groupSize = static_cast<uint64_t>(groupSizeAttr);
    if (inputParams_.groupSize != 0ULL) {
        inputParams_.groupSizeK = inputParams_.groupSize & GROUP_MKN_BIT_SIZE;
        inputParams_.groupSizeN = (inputParams_.groupSize >> 16U) & GROUP_MKN_BIT_SIZE;
        inputParams_.groupSizeM = (inputParams_.groupSize >> 32U) & GROUP_MKN_BIT_SIZE;
    }
    // The pergroup route only implements the relu epilogue; swiglu/gelu x pergroup and an
    // absent fused_op_type are out of scope (v1 boundary). The parsed value is gated in
    // IsCapable() - never rejected here: GetShapeAttrsInfo (this function) runs BEFORE
    // IsCapable, so a rejection at this point aborts the whole tiling instead of letting
    // the registry fall through to the Swiglu/Unary strategies. FusedQuantMatMulSwigluTiling
    // follows the same split (parse in AnalyzeAttrs, gate in IsCapable).
    const char* fusedOpType = fusedOpTypePtr != nullptr ? fusedOpTypePtr : "";
    fusedOpType_ = fusedOpType;
    return true;
}

bool FusedQuantMatMulX2PerGroupTiling::IsCapable()
{
    // relu-only route: a swiglu request reaching this wrapper (the registry tries it
    // first; swiglu's 2-D scale also satisfies the per-group shape signals) returns
    // false here and the framework continues with the Swiglu strategy.
    if (fusedOpType_ != "relu") {
        return false;
    }
    return X2PerGroupTiling::IsCapable();
}

bool FusedQuantMatMulX2PerGroupTiling::AnalyzeDtype()
{
    inputParams_.aDtype = context_->GetInputDesc(GetX1Idx())->GetDataType();
    inputParams_.bDtype = context_->GetInputDesc(GetX2Idx())->GetDataType();
    auto scaleDesc = context_->GetOptionalInputDesc(GetScaleIdx());
    // x2_scale is the per-group deq_scale on the fqmm IR; mandatory for this mode.
    OP_TILING_CHECK(scaleDesc == nullptr,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "For X2 Per-Group, x2Scale must exist."), return false);
    inputParams_.scaleDtype = scaleDesc->GetDataType();
    auto pertokenScaleDesc = context_->GetOptionalInputDesc(GetPertokenIdx());
    inputParams_.perTokenScaleDtype = pertokenScaleDesc != nullptr ? pertokenScaleDesc->GetDataType() :
                                                                     inputParams_.perTokenScaleDtype;
    auto biasDesc = context_->GetOptionalInputDesc(GetBiasIdx());
    inputParams_.biasDtype = biasDesc != nullptr ? biasDesc->GetDataType() : ge::DT_INT32;
    inputParams_.cDtype = context_->GetOutputDesc(0)->GetDataType();
    SetFormat();
    inputParams_.scaleFormat = static_cast<ge::Format>(ge::GetPrimaryFormat(scaleDesc->GetStorageFormat()));

    OP_TILING_CHECK(!CheckDtype(), CUBE_INNER_ERR_REPORT(inputParams_.opName, "CheckDtype failed!"), return false);
    return true;
}

bool FusedQuantMatMulX2PerGroupTiling::CheckDtype() const
{
    FusedQuantMatMulChecker checker(context_, inputParams_);
    OP_TILING_CHECK(!checker.CheckDtype(), CUBE_INNER_ERR_REPORT(inputParams_.opName, "CheckDtype fail"), return false);
    return true;
}

bool FusedQuantMatMulX2PerGroupTiling::CheckShape(const std::vector<gert::Shape*>& mandatoryShape,
                                                  const gert::StorageShape* biasShape,
                                                  const gert::StorageShape* pertokenShape,
                                                  const std::vector<int64_t>& dimValueOfMKN) const
{
    // Same IsCapable-before-validation rule as the AnalyzeAttrs gate below: CheckShape
    // also runs inside GetShapeAttrsInfo, BEFORE IsCapable. A request this strategy will
    // decline anyway (swiglu/gelu: group_size 0 with a 2-D [2, N] scale) must not be
    // validated against the checker's pergroup/perchannel shape contract here - the
    // swiglu scale trips the perchannel rank-1 rule ("x2Scale's dimension must be 1")
    // and aborts the tiling instead of letting the registry fall through to the Swiglu
    // strategy, which owns its own [2, N] scale validation.
    if (fusedOpType_ != "relu") {
        return true;
    }
    (void)pertokenShape; // rejected by the checker (x1Scale port must be null)
    auto scaleShape = context_->GetOptionalInputShape(GetScaleIdx());
    const std::vector<const gert::StorageShape*> optionalInputShape = {biasShape, scaleShape};
    FusedQuantMatMulChecker checker(context_, inputParams_);
    OP_TILING_CHECK(!checker.CheckShape(mandatoryShape, optionalInputShape, dimValueOfMKN),
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "CheckShape fail"), return false);
    return true;
}

ge::graphStatus FusedQuantMatMulX2PerGroupTiling::CheckContext()
{
    // Same override pattern as FusedQuantMatMulASWTiling: the base CheckContext reads the
    // scale port with the mandatory accessors, which return nullptr for the OPTIONAL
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

const gert::Shape& FusedQuantMatMulX2PerGroupTiling::GetScaleShape(const size_t index)
{
    // The shared AnalyzeInputs reads the scale through this virtual accessor; the
    // mandatory accessor used by the base cannot see the OPTIONAL x2_scale port.
    // AnalyzeDtype has already rejected an absent scale before AnalyzeInputs runs.
    return context_->GetOptionalInputShape(index)->GetOriginShape();
}

uint64_t FusedQuantMatMulX2PerGroupTiling::GetTilingKey() const
{
    // Re-encode the qbmmv3 kernel type (12 streaming / 13 A-resident / 14 B-resident) into
    // the FusedQuantMatMul argument layout with OPTYPE = RELU. transA is always false on
    // this route; BATCHMODE stays WITH_BATCH, matching the qbmmv3 pergroup encoding.
    uint64_t kernelType = TPL_VEC_EPILOGUE_X2_PERGROUP;
    if (bFullLoad_) {
        kernelType = TPL_VEC_EPILOGUE_X2_PERGROUP_BFULL;
    } else if (aFullLoad_) {
        kernelType = TPL_VEC_EPILOGUE_X2_PERGROUP_AFULL;
    }
    return GET_TPL_TILING_KEY(static_cast<uint64_t>(inputParams_.transA), static_cast<uint64_t>(inputParams_.transB),
                              static_cast<uint64_t>(TPL_WITH_BATCH), kernelType, static_cast<uint64_t>(F_OPTYPE_RELU));
}

REGISTER_TILING_TEMPLATE("FusedQuantMatMul", FusedQuantMatMulX2PerGroupTiling, X2_PERGROUP_FQMM_PRIORITY);
} // namespace optiling
