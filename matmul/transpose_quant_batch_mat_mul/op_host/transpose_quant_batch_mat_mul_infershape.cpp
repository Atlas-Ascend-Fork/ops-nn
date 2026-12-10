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
 * \file transpose_quant_batch_mat_mul_infershape.cpp
 * \brief
 */
#include <string>

#include "error_util.h"
#include "common/op_host/matmul_common_infershape.h"
#include "matmul/common/op_host/log_format_util.h"
#include "matmul/common/op_host/math_util_nn.h"
#include "graph/utils/type_utils.h"
#include "../../../common/inc/op_host/op_const_def_nn.h"
using namespace gert;
namespace {
#define CHECK(cond, log_func, return_expr) \
    do {                                   \
        if (cond) {                        \
            log_func;                      \
            return_expr;                   \
        }                                  \
    } while (0)
const size_t X1_SCALE_IDX = 3;
const size_t X2_SCALE_IDX = 4;
const size_t DIM_2 = 2;
const size_t DIM_1 = 1;
const size_t DIM_0 = 0;
const size_t VALID_BATCH_SPLIT_FACTOR = 1;
constexpr static int64_t UNKNOWN_DIM = static_cast<int64_t>(-1);
constexpr static int64_t N_DIM_NUM = 2;
constexpr static size_t PERM_DIM_NUM = 3;
// MX group size along k (the only groupSizeK the op accepts); mirrors
// SUPPORTED_GROUP_SIZE in the tiling.
constexpr int64_t MX_GROUP_SIZE = 32;
// fp4x2 carriers hold two fp4 values per stored byte, so a byte-count shape
// dimension doubles to the logical fp4 count.
constexpr int64_t FP4X2_VALUES_PER_BYTE = 2;
// One MX scale slot covers two consecutive 32-element fp4 groups along k.
constexpr int64_t FP4X2_GROUPS_PER_SCALE_SLOT = 2;
// FRACTAL_NZ storage shape of x2: {batch, n1, k1, n0, k0}.
constexpr static size_t NZ_DIM_BATCH = 0;
constexpr static size_t NZ_DIM_N1 = 1;
constexpr static size_t NZ_DIM_K1 = 2;
constexpr static size_t NZ_DIM_N0 = 3;
constexpr static size_t NZ_DIM_K0 = 4;

static inline bool IsMicroScaling(const ge::DataType& dtypeX1Scale, const ge::DataType& dtypeX2Scale)
{
    return dtypeX1Scale == ge::DT_FLOAT8_E8M0 && dtypeX2Scale == ge::DT_FLOAT8_E8M0;
}

static inline bool IsHIFP8(const ge::DataType& dtypeX1, const ge::DataType& dtypeX2)
{
    return dtypeX1 == ge::DT_HIFLOAT8 && dtypeX2 == ge::DT_HIFLOAT8;
}

static inline bool IsHIFP4(const ge::DataType& dtypeX1, const ge::DataType& dtypeX2)
{
    return dtypeX1 == Ops::NN::DT_HIFLOAT4 && dtypeX2 == Ops::NN::DT_HIFLOAT4;
}

static inline bool IsFp4NzX2(const gert::CompileTimeTensorDesc* x2Desc)
{
    return x2Desc != nullptr && x2Desc->GetDataType() == ge::DT_FLOAT4_E2M1 &&
           ge::GetPrimaryFormat(x2Desc->GetStorageFormat()) == ge::FORMAT_FRACTAL_NZ;
}

static bool CheckDtypeValid(const char* nameOp, const ge::DataType& dtypeX1, const ge::DataType& dtypeX2,
                            const ge::DataType& dtypeX1Scale, const ge::DataType& dtypeX2Scale)
{
    // A2/A3 INT8 W8A8: per-token and per-channel scales are both FP32.
    if (dtypeX1 == ge::DT_INT8 && dtypeX2 == ge::DT_INT8) {
        CHECK(dtypeX1Scale != ge::DT_FLOAT || dtypeX2Scale != ge::DT_FLOAT,
              OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                  nameOp, "x1Scale, x2Scale",
                  Ops::NN::FormatString("%s, %s", Ops::Base::ToString(dtypeX1Scale).c_str(),
                                        Ops::Base::ToString(dtypeX2Scale).c_str())
                      .c_str(),
                  Ops::NN::FormatString("The dtypes of %s must be %s in INT8 W8A8 mode", "x1Scale, x2Scale", "FLOAT")
                      .c_str()),
              return false);
        return true;
    }
    // MXFP8 / MXFP4
    if (IsMicroScaling(dtypeX1Scale, dtypeX2Scale)) {
        const bool isMXFP4 = (dtypeX1 == ge::DT_FLOAT4_E2M1 && dtypeX2 == ge::DT_FLOAT4_E2M1);
        const bool isMXFP8 = (dtypeX1 == ge::DT_FLOAT8_E4M3FN && dtypeX2 == ge::DT_FLOAT8_E4M3FN);
        CHECK(
            !isMXFP4 && !isMXFP8,
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(nameOp, "x1, x2",
                                                   Ops::NN::FormatString("%s, %s", Ops::Base::ToString(dtypeX1).c_str(),
                                                                         Ops::Base::ToString(dtypeX2).c_str())
                                                       .c_str(),
                                                   Ops::NN::FormatString("The dtypes of %s must be %s or %s in MX mode",
                                                                         "x1, x2", "FLOAT8_E4M3FN", "FLOAT4_E2M1")
                                                       .c_str()),
            return false);
        // HIFP4 data dtype is already identified by IsHIFP4; the scale dtype is checked below.
    } else if (!IsHIFP4(dtypeX1, dtypeX2) && !IsHIFP8(dtypeX1, dtypeX2)) {
        // FP8
        CHECK((dtypeX1 != ge::DT_FLOAT8_E4M3FN && dtypeX1 != ge::DT_FLOAT8_E5M2) ||
                  (dtypeX2 != ge::DT_FLOAT8_E4M3FN && dtypeX2 != ge::DT_FLOAT8_E5M2),
              OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                  nameOp, "x1, x2",
                  Ops::NN::FormatString("%s, %s", Ops::Base::ToString(dtypeX1).c_str(),
                                        Ops::Base::ToString(dtypeX2).c_str())
                      .c_str(),
                  Ops::NN::FormatString("The dtypes of %s must be %s or %s", "x1, x2", "FLOAT8_E4M3FN", "FLOAT8_E5M2")
                      .c_str()),
              return false);
    }
    // MXFP8/FP8/HIFP4 scale dtype check
    if (IsHIFP4(dtypeX1, dtypeX2)) {
        CHECK(
            dtypeX1Scale != Ops::NN::DT_HIFLOAT4_SCALE || dtypeX2Scale != Ops::NN::DT_HIFLOAT4_SCALE,
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                nameOp, "x1Scale, x2Scale",
                Ops::NN::FormatString("%s, %s", Ops::Base::ToString(dtypeX1Scale).c_str(),
                                      Ops::Base::ToString(dtypeX2Scale).c_str())
                    .c_str(),
                Ops::NN::FormatString("The dtypes of %s must be %s in HIFP4 mode", "x1Scale, x2Scale", "HIFLOAT4_SCALE")
                    .c_str()),
            return false);
    } else if (!IsHIFP8(dtypeX1, dtypeX2)) {
        CHECK((dtypeX1Scale != ge::DT_FLOAT && dtypeX1Scale != ge::DT_FLOAT8_E8M0) ||
                  (dtypeX2Scale != ge::DT_FLOAT && dtypeX2Scale != ge::DT_FLOAT8_E8M0),
              OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                  nameOp, "x1Scale, x2Scale",
                  Ops::NN::FormatString("%s, %s", Ops::Base::ToString(dtypeX1Scale).c_str(),
                                        Ops::Base::ToString(dtypeX2Scale).c_str())
                      .c_str(),
                  Ops::NN::FormatString("The dtypes of %s must be %s or %s", "x1Scale, x2Scale", "FLOAT", "FLOAT8_E8M0")
                      .c_str()),
              return false);
    } else {
        CHECK(dtypeX2Scale != ge::DT_UINT64,
              OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                  nameOp, "x2Scale", Ops::Base::ToString(dtypeX2Scale).c_str(),
                  Ops::NN::FormatString("The dtype of %s must be %s in HIFP8 mode", "x2Scale", "UINT64").c_str()),
              return false);
    }
    return true;
}

static bool CheckPerm(const char* nameOp, const TypedContinuousVector<int64_t>* permX1,
                      const TypedContinuousVector<int64_t>* permX2, const TypedContinuousVector<int64_t>* permY)
{
    CHECK(permX1 == nullptr, OP_LOGE_WITH_INVALID_INPUT(nameOp, "permX1"), return false);
    CHECK(permX2 == nullptr, OP_LOGE_WITH_INVALID_INPUT(nameOp, "permX2"), return false);
    CHECK(permY == nullptr, OP_LOGE_WITH_INVALID_INPUT(nameOp, "permY"), return false);

    if (permX1->GetSize() != PERM_DIM_NUM) {
        OP_LOGE_FOR_INVALID_LISTSIZE(nameOp, "permX1", std::to_string(permX1->GetSize()).c_str(),
                                     std::to_string(PERM_DIM_NUM).c_str());
        return false;
    }
    if (permX2->GetSize() != PERM_DIM_NUM) {
        OP_LOGE_FOR_INVALID_LISTSIZE(nameOp, "permX2", std::to_string(permX2->GetSize()).c_str(),
                                     std::to_string(PERM_DIM_NUM).c_str());
        return false;
    }
    if (permY->GetSize() != PERM_DIM_NUM) {
        OP_LOGE_FOR_INVALID_LISTSIZE(nameOp, "permY", std::to_string(permY->GetSize()).c_str(),
                                     std::to_string(PERM_DIM_NUM).c_str());
        return false;
    }
    const auto permX1Data = permX1->GetData();
    const auto permX2Data = permX2->GetData();
    const auto permYData = permY->GetData();
    CHECK(permX1Data == nullptr || permX2Data == nullptr || permYData == nullptr,
          OP_LOGE(nameOp, "perm list data is nullptr"), return false);

    const bool checkPermX1 = (permX1Data[0] == 1 && permX1Data[1] == 0 && permX1Data[2] == 2); // permX1 is [1,0,2]
    CHECK(!checkPermX1,
          OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
              nameOp, "permX1",
              Ops::NN::FormatString("[%ld, %ld, %ld]", permX1Data[0], permX1Data[1], permX1Data[2]).c_str(),
              Ops::NN::FormatString("The value of %s must be %s", "permX1", "[1,0,2]").c_str()),
          return false);

    const bool checkPermX2 = (permX2Data[0] == 0 && permX2Data[1] == 1 && permX2Data[2] == 2) ||
                             (permX2Data[0] == 0 && permX2Data[1] == 2 && permX2Data[2] == 1);
    CHECK(!checkPermX2,
          OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
              nameOp, "permX2",
              Ops::NN::FormatString("[%ld, %ld, %ld]", permX2Data[0], permX2Data[1], permX2Data[2]).c_str(),
              Ops::NN::FormatString("The value of %s must be %s", "permX2", "{[0,1,2], [0,2,1]}").c_str()),
          return false);

    const bool checkPermY = (permYData[0] == 1 && permYData[1] == 0 && permYData[2] == 2);
    CHECK(
        !checkPermY,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            nameOp, "permY", Ops::NN::FormatString("[%ld, %ld, %ld]", permYData[0], permYData[1], permYData[2]).c_str(),
            Ops::NN::FormatString("The value of %s must be %s", "permY", "[1,0,2]").c_str()),
        return false);
    return true;
}

static bool TransposeShape(const Shape& src, const TypedContinuousVector<int64_t>& perm, Shape& dst)
{
    if (perm.GetSize() == 0) {
        dst = src;
        return true;
    }

    if (src.GetDimNum() != perm.GetSize() || dst.GetDimNum() != 0) {
        return false;
    }

    for (size_t idxDst = 0; idxDst < perm.GetSize(); ++idxDst) {
        dst.AppendDim(src.GetDim(*(perm.GetData() + idxDst)));
    }

    return true;
}

static ge::graphStatus SetShapeY(const char* nameOp, Shape& shapeY, const Shape& shapeX1Transposed,
                                 const Shape& shapeX2Transposed)
{
    constexpr int64_t expectedDim = 3; // the dim of y should be 3
    shapeY.SetDimNum(expectedDim);
    const int64_t mDim = shapeX1Transposed.GetDim(1);
    const int64_t batchDim = shapeX1Transposed.GetDim(0);
    const int64_t nDim = shapeX2Transposed.GetDim(2);
    // m, b, n
    shapeY.SetDim(0, mDim);
    shapeY.SetDim(1, batchDim);
    shapeY.SetDim(N_DIM_NUM, nDim);
    OP_LOGD(nameOp, "y_shape: %s", Ops::Base::ToString(shapeY).c_str());
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus InferShapeForTransposeQuantBatchMatMul(InferShapeContext* context)
{
    CHECK(context == nullptr, OP_LOGE("TransposeQuantBatchMatMul", "context is null"), return ge::GRAPH_FAILED);

    auto shapeX1 = context->GetInputShape(0);
    auto shapeX2 = context->GetInputShape(1);
    auto shapeY = context->GetOutputShape(0);
    auto attrs = context->GetAttrs();
    const char* nameOp = context->GetNodeName();
    CHECK(nameOp == nullptr, OP_LOGE("TransposeQuantBatchMatMul", "node name is null"), return ge::GRAPH_FAILED);
    CHECK(shapeX1 == nullptr || shapeX2 == nullptr || shapeY == nullptr || attrs == nullptr,
          OP_LOGE(nameOp, "input/output shape or attrs is nullptr"), return ge::GRAPH_FAILED);

    const auto dtype = attrs->GetAttrPointer<int64_t>(0); // dtype index is 0
    CHECK(dtype == nullptr, OP_LOGE_WITH_INVALID_INPUT(nameOp, "dtype"), return ge::GRAPH_FAILED);
    auto tensorX1 = context->GetInputDesc(0);
    auto tensorX2 = context->GetInputDesc(1);
    CHECK(tensorX1 == nullptr || tensorX2 == nullptr, OP_LOGE(nameOp, "x1 or x2 desc is nullptr"),
          return ge::GRAPH_FAILED);
    const ge::DataType dtypeX1 = tensorX1->GetDataType();
    const ge::DataType dtypeX2 = tensorX2->GetDataType();
    const bool isHIFP8 = IsHIFP8(dtypeX1, dtypeX2);
    auto tensorX1Scale = context->GetOptionalInputDesc(X1_SCALE_IDX);
    auto tensorX2Scale = context->GetOptionalInputDesc(X2_SCALE_IDX);
    CHECK(!isHIFP8 && tensorX1Scale == nullptr, OP_LOGE_WITH_INVALID_INPUT(nameOp, "x1Scale"), return ge::GRAPH_FAILED);
    CHECK(tensorX2Scale == nullptr, OP_LOGE_WITH_INVALID_INPUT(nameOp, "x2Scale"), return ge::GRAPH_FAILED);

    const ge::DataType dtypeX1Scale = isHIFP8 ? ge::DT_UINT64 : tensorX1Scale->GetDataType();
    const ge::DataType dtypeX2Scale = tensorX2Scale->GetDataType();
    CHECK(!CheckDtypeValid(nameOp, dtypeX1, dtypeX2, dtypeX1Scale, dtypeX2Scale),
          OP_LOGE_WITHOUT_REPORT(nameOp, "check dtype failed"), return ge::GRAPH_FAILED);

    const auto permX1 = attrs->GetListInt(2);                        // permX1 index is 2
    const auto permX2 = attrs->GetListInt(3);                        // permX2 index is 3
    const auto permY = attrs->GetListInt(4);                         // permY index is 4
    const auto batchSplitFactor = attrs->GetAttrPointer<int32_t>(5); // batchSplitFactor index is 5
    CHECK(!CheckPerm(nameOp, permX1, permX2, permY), OP_LOGE_WITHOUT_REPORT(nameOp, "check perm failed"),
          return ge::GRAPH_FAILED);
    if (dtypeX1 == ge::DT_INT8 && dtypeX2 == ge::DT_INT8) {
        const auto permX2Data = permX2->GetData();
        const bool kcPerm = permX2Data[0] == 0 && permX2Data[1] == 1 && permX2Data[2] == 2;
        CHECK(!kcPerm,
              OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                  nameOp, "permX2",
                  Ops::NN::FormatString("[%ld, %ld, %ld]", permX2Data[0], permX2Data[1], permX2Data[2]).c_str(),
                  Ops::NN::FormatString("The value of %s must be %s in INT8 W8A8 mode", "permX2", "[0,1,2]").c_str()),
              return ge::GRAPH_FAILED);
    }
    Shape shapeX1Transposed;
    // A weight-NZ x2 carries its FRACTAL_NZ storage shape {batch, n1, k1, n0, k0} here;
    // fold it back to the logical {batch, k1*k0, n1*n0} before the permutation.
    Shape shapeX2Logical;
    const size_t x2DimNum = shapeX2->GetDimNum();
    if (x2DimNum == PERM_DIM_NUM) {
        shapeX2Logical = *shapeX2;
    } else {
        const std::string x2Format = ge::TypeUtils::FormatToSerialString(
            static_cast<ge::Format>(ge::GetPrimaryFormat(tensorX2->GetStorageFormat())));
        CHECK(ge::GetPrimaryFormat(tensorX2->GetStorageFormat()) != ge::FORMAT_FRACTAL_NZ,
              OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(
                  nameOp, "x2", x2Format.c_str(),
                  Ops::NN::FormatString("Five-dim %s must be in %s format", "x2", "FRACTAL_NZ").c_str()),
              return ge::GRAPH_FAILED);
        CHECK((shapeX2->GetDim(NZ_DIM_N0) != UNKNOWN_DIM && shapeX2->GetDim(NZ_DIM_N0) <= 0) ||
                  (shapeX2->GetDim(NZ_DIM_K0) != UNKNOWN_DIM && shapeX2->GetDim(NZ_DIM_K0) <= 0),
              OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(nameOp, "x2", Ops::Base::ToString(*shapeX2).c_str(),
                                                     "The fractal dims of x2 must be positive"),
              return ge::GRAPH_FAILED);
        int64_t kDim = UNKNOWN_DIM;
        int64_t nDim = UNKNOWN_DIM;
        if (shapeX2->GetDim(NZ_DIM_K1) != UNKNOWN_DIM && shapeX2->GetDim(NZ_DIM_K0) != UNKNOWN_DIM) {
            CHECK(ge::MulOverflow(shapeX2->GetDim(NZ_DIM_K1), shapeX2->GetDim(NZ_DIM_K0), kDim),
                  OP_LOGE(nameOp, "k1 * k0 overflows int64, k1=%ld k0=%ld", shapeX2->GetDim(NZ_DIM_K1),
                          shapeX2->GetDim(NZ_DIM_K0)),
                  return ge::GRAPH_FAILED);
        }
        if (shapeX2->GetDim(NZ_DIM_N1) != UNKNOWN_DIM && shapeX2->GetDim(NZ_DIM_N0) != UNKNOWN_DIM) {
            CHECK(ge::MulOverflow(shapeX2->GetDim(NZ_DIM_N1), shapeX2->GetDim(NZ_DIM_N0), nDim),
                  OP_LOGE(nameOp, "n1 * n0 overflows int64, n1=%ld n0=%ld", shapeX2->GetDim(NZ_DIM_N1),
                          shapeX2->GetDim(NZ_DIM_N0)),
                  return ge::GRAPH_FAILED);
        }
        shapeX2Logical = Shape({shapeX2->GetDim(NZ_DIM_BATCH), kDim, nDim});
    }
    Shape shapeX2Transposed;
    CHECK(!TransposeShape(*shapeX1, *permX1, shapeX1Transposed), OP_LOGE(nameOp, "failed to transpose shape of x1"),
          return ge::GRAPH_FAILED);
    CHECK(!TransposeShape(shapeX2Logical, *permX2, shapeX2Transposed),
          OP_LOGE(nameOp, "failed to transpose shape of x2"), return ge::GRAPH_FAILED);

    // MXFP4 x2 in FRACTAL_NZ can reach GE with byte-count shapes: the torchair relabel path (dyn execution-time
    // InferShape) reconnects the packed uint8 Data (two fp4 per byte) directly to the op, so the runtime shape stays
    // byte-based. Restore the packed axis (the given x2 last dim) only when the halved relation holds exactly and
    // x2Scale agrees, with the same cross-check as the tiling GetX2LogicalOriginShape: k slot kX2 * 2 == kX1 and
    // x2Scale group count == CeilDiv(CeilDiv(kX1, 32), 2); n slot nX2 * 2 == the x2Scale n. Only an ORIGINAL 3-D x2 is
    // restored: a 5-D storage shape is folded above to a 3-D logical shape (REV-011). A malformed call whose x2Scale n
    // is exactly twice the x2 n is still restored by the n slot (v003 R-DYN-001).
    if (IsFp4NzX2(tensorX2) && x2DimNum == PERM_DIM_NUM && shapeX1Transposed.GetDimNum() == PERM_DIM_NUM &&
        shapeX2Transposed.GetDimNum() == PERM_DIM_NUM) {
        const int64_t* permX2Data = permX2->GetData();
        const Shape* x2ScaleShape = context->GetOptionalInputShape(X2_SCALE_IDX);
        if (permX2Data[DIM_1] == 2) { // k slot sourced from the packed given dim (perm_x2 = [0, 2, 1])
            const int64_t kX1 = shapeX1Transposed.GetDim(DIM_2);
            const int64_t kX2 = shapeX2Transposed.GetDim(DIM_1);
            // x2Scale follows the perm_x2 layout with one group slot per two
            // 32-element fp4 groups along k, so the k group count sits at the
            // same given-dim index as the k slot. A genuinely halved logical k
            // (x2 carrying 256 logical fp4 against x1 k = 512) has a group
            // count of k / 64 = 4 and must NOT be restored to 512.
            bool scaleGroupAgrees = false;
            if (x2ScaleShape != nullptr && x2ScaleShape->GetDimNum() > permX2Data[DIM_1]) {
                const int64_t scaleGroups = x2ScaleShape->GetDim(permX2Data[DIM_1]);
                scaleGroupAgrees = scaleGroups > 0 &&
                                   scaleGroups == Ops::NN::MathUtil::CeilDivision(
                                                      Ops::NN::MathUtil::CeilDivision(kX1, MX_GROUP_SIZE),
                                                      FP4X2_GROUPS_PER_SCALE_SLOT);
            }
            if (kX1 > 0 && kX2 > 0 && kX2 * FP4X2_VALUES_PER_BYTE == kX1 && scaleGroupAgrees) {
                shapeX2Transposed.SetDim(DIM_1, kX1);
            }
        }
        if (permX2Data[DIM_2] == 2) { // n slot sourced from the packed given dim (perm_x2 = [0, 1, 2])
            if (x2ScaleShape != nullptr && x2ScaleShape->GetDimNum() > permX2Data[DIM_2]) {
                const int64_t nDim = shapeX2Transposed.GetDim(DIM_2);
                const int64_t scaleN = x2ScaleShape->GetDim(permX2Data[DIM_2]);
                if (nDim > 0 && scaleN > 0 && nDim * FP4X2_VALUES_PER_BYTE == scaleN) {
                    shapeX2Transposed.SetDim(DIM_2, scaleN);
                }
            }
        }
    }

    // Check x1 and x2 shape
    CHECK((shapeX1Transposed.GetDimNum() != PERM_DIM_NUM) || (shapeX2Transposed.GetDimNum() != PERM_DIM_NUM),
          OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
              nameOp, "x1, x2",
              Ops::NN::FormatString("%zu, %zu", shapeX1Transposed.GetDimNum(), shapeX2Transposed.GetDimNum()).c_str(),
              Ops::NN::FormatString("The shape dims of %s must be %zu", "x1, x2", PERM_DIM_NUM).c_str()),
          return ge::GRAPH_FAILED);
    // Check x1 and x2 k-axis
    const int64_t kX1 = shapeX1Transposed.GetDim(DIM_2);
    const int64_t kX2 = shapeX2Transposed.GetDim(DIM_1);
    CHECK(kX1 != UNKNOWN_DIM && kX2 != UNKNOWN_DIM && kX1 != kX2,
          OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
              nameOp, "x1, x2",
              Ops::NN::FormatString("%s, %s", Ops::Base::ToString(shapeX1Transposed).c_str(),
                                    Ops::Base::ToString(shapeX2Transposed).c_str())
                  .c_str(),
              Ops::NN::FormatString("%s of %s must be equal", "K-axis", "x1, x2").c_str()),
          return ge::GRAPH_FAILED);
    // Check x1 and x2 batch-axis
    const int64_t batchX1 = shapeX1Transposed.GetDim(DIM_0);
    const int64_t batchX2 = shapeX2Transposed.GetDim(DIM_0);
    CHECK(batchX1 != UNKNOWN_DIM && batchX2 != UNKNOWN_DIM && batchX1 != batchX2,
          OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
              nameOp, "x1, x2",
              Ops::NN::FormatString("%s, %s", Ops::Base::ToString(shapeX1Transposed).c_str(),
                                    Ops::Base::ToString(shapeX2Transposed).c_str())
                  .c_str(),
              Ops::NN::FormatString("%s of %s must be equal", "Batch-axis", "x1, x2").c_str()),
          return ge::GRAPH_FAILED);

    CHECK(batchSplitFactor == nullptr, OP_LOGE_WITH_INVALID_INPUT(nameOp, "batchSplitFactor"), return ge::GRAPH_FAILED);
    CHECK(
        *batchSplitFactor != static_cast<int32_t>(VALID_BATCH_SPLIT_FACTOR),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            nameOp, "batchSplitFactor", std::to_string(*batchSplitFactor).c_str(),
            Ops::NN::FormatString("The value of %s must be %zu", "batchSplitFactor", VALID_BATCH_SPLIT_FACTOR).c_str()),
        return ge::GRAPH_FAILED);

    // Set shapeY
    const ge::graphStatus ret = SetShapeY(nameOp, *shapeY, shapeX1Transposed, shapeX2Transposed);
    CHECK(ret != ge::GRAPH_SUCCESS, OP_LOGE_WITHOUT_REPORT(nameOp, "set shapeY failed"), return ge::GRAPH_FAILED);
    // no need to SetDataType in runtime
    return ge::GRAPH_SUCCESS;
}

} // namespace

namespace Ops::NN::MatMul {
IMPL_OP_INFERSHAPE(TransposeQuantBatchMatMul).InferShape(InferShapeForTransposeQuantBatchMatMul);
}
