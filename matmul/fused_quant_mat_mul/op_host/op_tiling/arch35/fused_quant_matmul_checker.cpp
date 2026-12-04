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
 * \file fused_quant_matmul_checker.cpp
 * \brief
 */
#include "fused_quant_matmul_checker.h"

#include <algorithm>
#include <map>

#include "../../../../common/op_host/op_tiling/tiling_type_mm.h"
#include "error_util.h"
#include "log/log.h"
#include "op_api/op_util.h"

namespace {
// X2 per-group scale stores [..., ceilDiv(K, G), N]: rank >= 2 (same as the v3 checker).
constexpr size_t FQMM_X2_PERGROUP_SCALE_MIN_RANK = 2;
} // namespace

namespace optiling {

bool FusedQuantMatMulChecker::IsX2PerGroupCandidate() const
{
    // Early per-group detection for the dtype phase (isX2PerGroup is computed later by the
    // tiling base's SetQuantMode). Signals: PG group encoding [1, 1, G] with G != 0,
    // multi-dim scale, no x2Table. See QuantBatchMatmulV4Checker4MmadS8S4 for the v4 twin.
    // X2 per-group only groups along K; the M/N segments of the group_size encoding carry
    // no semantics on this route (amct annotates [0, 0, G], the legacy uint64 callers use
    // [1, 1, G] - both accepted, matching the qbmmv3 checker after 91c96ee34a).
    if (inputParams_.groupSizeK == 0UL) {
        return false;
    }
    if (context_->GetOptionalInputDesc(GetX2TableIdx()) != nullptr &&
        context_->GetOptionalInputShape(GetX2TableIdx()) != nullptr) {
        return false;
    }
    const gert::StorageShape* scaleShape = context_->GetOptionalInputShape(GetScaleIdx());
    return scaleShape != nullptr && scaleShape->GetStorageShape().GetDimNum() >= FQMM_X2_PERGROUP_SCALE_MIN_RANK;
}

bool FusedQuantMatMulChecker::CheckX2PerGroupDtypes() const
{
    static const std::vector<ge::DataType> legalPergroupX1Dtypes = {ge::DT_INT8};
    static const std::vector<ge::DataType> legalPergroupX2Dtypes = {ge::DT_INT8, ge::DT_INT4};
    static const std::vector<ge::DataType> legalPergroupOutputDtypes = {ge::DT_INT8, ge::DT_FLOAT16};
    OP_TILING_CHECK(std::find(legalPergroupX1Dtypes.begin(), legalPergroupX1Dtypes.end(), inputParams_.aDtype) ==
                        legalPergroupX1Dtypes.end(),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "x1", ge::TypeUtils::DataTypeToSerialString(inputParams_.aDtype).c_str(),
                        "for X2 Per-Group, the dtype of x1 must be INT8"),
                    return false);
    OP_TILING_CHECK(std::find(legalPergroupX2Dtypes.begin(), legalPergroupX2Dtypes.end(), inputParams_.bDtype) ==
                        legalPergroupX2Dtypes.end(),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "x2", ge::TypeUtils::DataTypeToSerialString(inputParams_.bDtype).c_str(),
                        "for X2 Per-Group, the dtype of x2 must be INT8 or INT4"),
                    return false);
    OP_TILING_CHECK(std::find(legalPergroupOutputDtypes.begin(), legalPergroupOutputDtypes.end(),
                              inputParams_.cDtype) == legalPergroupOutputDtypes.end(),
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                        inputParams_.opName, "y", ge::TypeUtils::DataTypeToSerialString(inputParams_.cDtype).c_str(),
                        "for X2 Per-Group, the dtype of y must be INT8 or FLOAT16"),
                    return false);
    // Per-group needs the FP32 multi-dim deq_scale: the AIV-side UB dequant route. The UINT64
    // FixPipe per-group route stays qbmmv3-only (its already-delivered capability).
    OP_TILING_CHECK(
        inputParams_.scaleDtype != ge::DT_FLOAT,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(inputParams_.opName, "x2Scale",
                                              ge::TypeUtils::DataTypeToSerialString(inputParams_.scaleDtype).c_str(),
                                              "for X2 Per-Group, the dtype of x2Scale must be FLOAT32"),
        return false);
    // relu on the pergroup route consumes bias in the AIV FP32 epilogue: FP16 [N] or FP32 [N]
    // (FP32 loads straight into the FP32 UB buffer, no cast).
    OP_TILING_CHECK(
        (context_->GetOptionalInputDesc(GetBiasIdx()) != nullptr &&
         context_->GetOptionalInputShape(GetBiasIdx()) != nullptr) &&
            inputParams_.biasDtype != ge::DT_FLOAT16 && inputParams_.biasDtype != ge::DT_FLOAT,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(inputParams_.opName, "bias",
                                              ge::TypeUtils::DataTypeToSerialString(inputParams_.biasDtype).c_str(),
                                              "for X2 Per-Group, the dtype of bias must be FLOAT16 or FLOAT32"),
        return false);
    // Optional ports that the pergroup mode cannot carry: x3 (swiglu-only), x1Scale,
    // offsets, x2Table. x2Offset is additionally rejected by the shared CheckX2PerGroup.
    OP_TILING_CHECK(context_->GetOptionalInputShape(X3_INDEX_FQMM) != nullptr,
                    OP_LOGE(inputParams_.opName, "For X2 Per-Group, x3 should be null."), return false);
    OP_TILING_CHECK((context_->GetOptionalInputDesc(GetPertokenIdx()) != nullptr &&
                     context_->GetOptionalInputShape(GetPertokenIdx()) != nullptr),
                    OP_LOGE(inputParams_.opName, "For X2 Per-Group, X1Scale should be null."), return false);
    OP_TILING_CHECK((context_->GetOptionalInputDesc(X1_OFFSET_INDEX_FQMM) != nullptr &&
                     context_->GetOptionalInputShape(X1_OFFSET_INDEX_FQMM) != nullptr),
                    OP_LOGE(inputParams_.opName, "For X2 Per-Group, X1Offset should be null."), return false);
    OP_TILING_CHECK((context_->GetOptionalInputDesc(Y_OFFSET_INDEX_FQMM) != nullptr &&
                     context_->GetOptionalInputShape(Y_OFFSET_INDEX_FQMM) != nullptr),
                    OP_LOGE(inputParams_.opName, "For X2 Per-Group, YOffset should be null."), return false);
    OP_TILING_CHECK((context_->GetOptionalInputDesc(GetX2TableIdx()) != nullptr &&
                     context_->GetOptionalInputShape(GetX2TableIdx()) != nullptr),
                    OP_LOGE(inputParams_.opName, "For X2 Per-Group, X2Table should be null."), return false);
    // y_scale: FP32 [1] per-tensor requant multiplier; presence is linked to y == INT8.
    const auto yScaleDesc = context_->GetOptionalInputDesc(Y_SCALE_INDEX_FQMM);
    const auto yScaleShape = context_->GetOptionalInputShape(Y_SCALE_INDEX_FQMM);
    const bool hasYScale = yScaleDesc != nullptr && yScaleShape != nullptr;
    if (hasYScale) {
        OP_TILING_CHECK(
            yScaleDesc->GetDataType() != ge::DT_FLOAT,
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                inputParams_.opName, "yScale", ge::TypeUtils::DataTypeToSerialString(yScaleDesc->GetDataType()).c_str(),
                "for X2 Per-Group requant, the dtype of yScale must be FLOAT32"),
            return false);
        const auto& shape = yScaleShape->GetStorageShape();
        OP_TILING_CHECK(
            shape.GetDimNum() != 1 || shape.GetDim(0) != 1,
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                inputParams_.opName, "yScale", std::to_string(shape.GetDimNum() == 0 ? 0 : shape.GetDim(0)).c_str(),
                "for X2 Per-Group requant, yScale must be a per-tensor FP32 tensor of shape [1]"),
            return false);
    }
    // Linkage: y=INT8 <=> y_scale exists.
    OP_TILING_CHECK(
        inputParams_.cDtype == ge::DT_INT8 && !hasYScale,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opName, "yScale", "null",
                                              "for X2 Per-Group, yScale is required when the dtype of y is INT8"),
        return false);
    OP_TILING_CHECK(
        inputParams_.cDtype != ge::DT_INT8 && hasYScale,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(inputParams_.opName, "yScale", "not null",
                                              "for X2 Per-Group, yScale must be null when the dtype of y is not INT8"),
        return false);
    return true;
}

bool FusedQuantMatMulChecker::CheckDtypesInRange() const
{
    // DAV_RESV X2 per-group (+ relu / requant) has its own dtype contract; the per-channel rules
    // below (1D scale, INT32 bias) do not apply.
    if (IsX2PerGroupCandidate()) {
        return CheckX2PerGroupDtypes();
    }
    return QuantBatchMatmulV3Checker4MmadS8S4::CheckDtypesInRange();
}

bool FusedQuantMatMulChecker::CheckX2PerGroupOutputDtype() const
{
    // fqmm relaxes the qbmmv3 FP16-only gate: INT8 is the requant output and is linked to
    // y_scale presence in CheckX2PerGroupDtypes.
    OP_TILING_CHECK(
        inputParams_.cDtype != ge::DT_FLOAT16 && inputParams_.cDtype != ge::DT_INT8,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(inputParams_.opName, "output",
                                              ge::TypeUtils::DataTypeToSerialString(inputParams_.cDtype).c_str(),
                                              "for X2 Per-Group, the dtype of output must be INT8 or FLOAT16"),
        return false);
    return true;
}

bool FusedQuantMatMulChecker::CheckShape(const std::vector<gert::Shape*>& mandtoryShape,
                                         const std::vector<const gert::StorageShape*>& optionalInputShape,
                                         const std::vector<int64_t>& dimValueOfMKN) const
{
    // mandtoryShape = [x1Shape, x2Shape]
    // optionalInputShape = [biasShape, scaleShape]
    OP_TILING_CHECK(mandtoryShape.size() < 2 || optionalInputShape.size() < 2,
                    CUBE_INNER_ERR_REPORT(inputParams_.opName, "check input is illegal."), return false);

    auto& x1Shape = *mandtoryShape[0]; // using index 0 to get x1Shape
    auto& x2Shape = *mandtoryShape[1]; // using index 1 to get x2Shape

    auto biasShape = optionalInputShape[0];  // using index 0 to get biasShape
    auto scaleShape = optionalInputShape[1]; // using index 1 to get x2ScaleShape
    auto offsetShape = context_->GetOptionalInputShape(GetOffsetIdx());
    if (!CheckShapeInRangeForOptionalInputs(scaleShape, biasShape, offsetShape) ||
        !CheckDimValue(scaleShape, biasShape, offsetShape, dimValueOfMKN) ||
        !CheckShapeInBoundary(x1Shape, GetX1Idx()) || !CheckShapeInBoundary(x2Shape, GetX2Idx())) {
        return false;
    }
    if (!ExtraInputCheck()) {
        return false;
    }
    return true;
}

bool FusedQuantMatMulChecker::CheckDimValue(const gert::StorageShape* scaleShape, const gert::StorageShape* biasShape,
                                            const gert::StorageShape* offsetShape,
                                            const std::vector<int64_t>& dimValueOfMKN) const
{
    auto x2Inner = dimValueOfMKN[2]; // using index 2 to get x2Inner
    auto x2Outer = dimValueOfMKN[3]; // using index 3 to get x2Outer
    // 检查kA是否等于kB
    auto kBSize = static_cast<uint64_t>(inputParams_.transB ? x2Inner : x2Outer);
    OP_TILING_CHECK(
        inputParams_.kSize != kBSize,
        CUBE_INNER_ERR_REPORT(inputParams_.opName, "kA[%lu] is not equal to kB[%lu]", inputParams_.kSize, kBSize),
        return false);

    // scale必须存在
    OP_TILING_CHECK(scaleShape == nullptr, OP_LOGE(inputParams_.opName, "X2Scale does not exist"), return false);

    // bias的shape等于nSize（pergroup与非pergroup共用）
    OP_TILING_CHECK(
        biasShape != nullptr && static_cast<uint64_t>(biasShape->GetStorageShape().GetDim(0)) != inputParams_.nSize,
        CUBE_INNER_ERR_REPORT(inputParams_.opName,
                              "The biasShape of FusedQuantMatMul should equal n, but it is %ld while n is %lu.",
                              biasShape->GetStorageShape().GetDim(0), inputParams_.nSize),
        return false);

    // DAV_RESV X2 per-group: delegate to the shared per-group rules (group encoding range,
    // transA=false, x2 NZ, INT4 even inner axis, scale rank==x2Rank with trailing
    // [ceilDiv(K,G), N] and identical batch dims, offset/pertoken null).
    if (IsX2PerGroupCandidate()) {
        return CheckX2PerGroup(scaleShape->GetStorageShape(), context_->GetInputShape(GetX2Idx())->GetOriginShape());
    }

    // scaleShape必须是1或nSize
    if (scaleShape != nullptr) {
        OP_TILING_CHECK(
            !(scaleShape->GetStorageShape().GetDim(0) == 1 ||
              static_cast<uint64_t>(scaleShape->GetStorageShape().GetDim(0)) == inputParams_.nSize),
            CUBE_INNER_ERR_REPORT(inputParams_.opName, "The scale dimension value must be 1 or n[%lu], but it is %ld.",
                                  inputParams_.nSize, scaleShape->GetStorageShape().GetDim(0)),
            return false);
    }

    // offsetShape必须是1或nSize
    if (offsetShape != nullptr) {
        OP_TILING_CHECK(
            !(offsetShape->GetStorageShape().GetDim(0) == 1 ||
              static_cast<uint64_t>(offsetShape->GetStorageShape().GetDim(0)) == inputParams_.nSize),
            CUBE_INNER_ERR_REPORT(inputParams_.opName, "offset dim value must be 1 or n[%lu], but it is %ld",
                                  inputParams_.nSize, offsetShape->GetStorageShape().GetDim(0)),
            return false);
    }
    return true;
}

bool FusedQuantMatMulChecker::CheckShapeInRangeForOptionalInputs(const gert::StorageShape* scaleShape,
                                                                 const gert::StorageShape* biasShape,
                                                                 const gert::StorageShape* offsetShape) const
{
    // Per-group scale is multi-dim ([..., ceilDiv(K, G), N]); its rank/batch dims are
    // validated by the shared CheckX2PerGroup in CheckDimValue. Keep bias 1D and the
    // offset rules (the shared per-group path additionally rejects any offset).
    const bool isPergroup = IsX2PerGroupCandidate();
    if (!isPergroup && scaleShape != nullptr) {
        auto scaleDimNum = scaleShape->GetStorageShape().GetDimNum();
        OP_TILING_CHECK(
            scaleDimNum != 1,
            CUBE_INNER_ERR_REPORT(inputParams_.opName, "x2Scale's dimension must be 1, actually is : %lu", scaleDimNum),
            return false);
    }

    // bias维数只能是1维
    if (biasShape != nullptr) {
        auto biasDimNum = biasShape->GetStorageShape().GetDimNum();
        OP_TILING_CHECK(biasDimNum != 1,
                        CUBE_INNER_ERR_REPORT(inputParams_.opName,
                                              "The bias dimension should equal to 1, but it is %lu.", biasDimNum),
                        return false);
    }

    if (offsetShape != nullptr) {
        // 当outDtype不为INT8时，offset不存在
        OP_TILING_CHECK(
            inputParams_.cDtype != ge::DT_INT8,
            CUBE_INNER_ERR_REPORT(inputParams_.opName, "When outputDtype is not INT8, x2Offset must be null"),
            return false);
        // offset维数只能是1维
        OP_TILING_CHECK(
            offsetShape->GetStorageShape().GetDimNum() != 1,
            CUBE_INNER_ERR_REPORT(inputParams_.opName, "The x2Offset shape should be 1 dimension, but it is %lu",
                                  offsetShape->GetStorageShape().GetDimNum()),
            return false);
    }
    return true;
}

} // namespace optiling
