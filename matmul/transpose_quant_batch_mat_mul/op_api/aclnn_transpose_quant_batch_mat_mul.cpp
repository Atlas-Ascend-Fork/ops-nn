/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <algorithm>
#include <limits>
#include <string>
#include <vector>

#include "aclnn_transpose_quant_batch_mat_mul.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "log/log.h"
#include "matmul/common/op_host/log_format_util.h"
#include "../../../common/inc/op_host/op_const_def_nn.h"

#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/transpose.h"
#include "matmul/common/op_host/op_api/matmul.h"
#include "aclnn_kernels/transdata.h"
#include "transpose_quant_batch_mat_mul.h"

#include "matmul/common/op_host/op_api/cube_util.h"
#include "matmul/common/op_host/op_api/matmul_util.h"
#include "matmul/common/op_host/math_util_nn.h"

using namespace std;
using namespace op;
using namespace Ops::NN;

namespace tqbmm {
constexpr std::size_t kNzViewDim = 3;
constexpr std::size_t kNzStorageDim = 5;
constexpr int64_t kBatchAxis = 0;
constexpr int64_t kNzRowAxis = 1;
constexpr int64_t kNzColAxis = 2;
// FRACTAL_NZ fractal geometry: 16 rows per fractal and a 32-byte block row.
// FP4 packs two values per byte (64 values per row); one-byte dtypes hold 32 values per row.
constexpr int64_t kNzM0 = 16;
constexpr int64_t kNzRowBytes = 32;
constexpr int64_t kFp4ValuesPerByte = 2;
constexpr int64_t kFp4NzN0 = kNzRowBytes * kFp4ValuesPerByte;
constexpr int64_t kOneByteNzN0 = kNzRowBytes;

static bool ReportInvalidTensorStorage(const aclTensor* tensor, const char* opName, const char* name,
                                       const char* reason)
{
    const std::string layout = std::string("viewShape=") + op::ToString(tensor->GetViewShape()).GetString() +
                               ", strides=" + op::ToString(tensor->GetViewStrides()).GetString() +
                               ", offset=" + std::to_string(tensor->GetViewOffset()) +
                               ", storageShape=" + op::ToString(tensor->GetStorageShape()).GetString();
    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName, name, layout.c_str(), reason);
    return false;
}

// Contiguous 3-D logical strides, or a batch-expanded view (batch stride 0) with contiguous
// inner strides, are fully covered by the padded NZ bound; other stride layouts also need the
// linear stride check.
static bool IsNzStridesStandard(const aclTensor* tensor, const op::Shape& viewShape)
{
    const auto& strides = tensor->GetViewStrides();
    constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
    int64_t expected = 1;
    for (int64_t i = static_cast<int64_t>(viewShape.GetDimNum()) - 1; i >= 0; --i) {
        const int64_t dim = viewShape.GetDim(i);
        if (dim <= 1) {
            continue;
        }
        if (i == kBatchAxis && strides[kBatchAxis] == 0) {
            continue;
        }
        if (strides[i] != expected) {
            return false;
        }
        if (expected > kMax / dim) {
            return false;
        }
        expected *= dim;
    }
    return true;
}

// Linear max-index check: maxIndex = offset + sum((viewShape[i] - 1) * strides[i]).
// Subtract from the remaining capacity so neither multiplication nor accumulation can overflow.
static bool CheckLinearTensorStorageBounds(const aclTensor* tensor, const op::Shape& viewShape, int64_t storageElements,
                                           int64_t offset, const char* opName, const char* name)
{
    const auto& strides = tensor->GetViewStrides();
    int64_t remaining = storageElements - 1 - offset;
    for (std::size_t i = 0; i < viewShape.GetDimNum(); ++i) {
        const int64_t steps = viewShape.GetDim(i) - 1;
        if (steps != 0 && strides[i] > remaining / steps) {
            return ReportInvalidTensorStorage(tensor, opName, name, "view shape, strides and offset exceed storage");
        }
        remaining -= steps * strides[i];
    }
    return true;
}

// WeightNz x2 stores a 3-D logical view (batch, M, N) as padded 5-D FRACTAL_NZ blocks
// (batch, N1, M1, 16, N0). The 32-byte NZ block row holds N0 = 64 FP4 elements or N0 = 32
// one-byte elements. Each batch occupies ceil(M/16)*16 * ceil(N/N0)*N0 storage elements
// (the M/M0*M0 and N/N0*N0 padded blocks); the kernel loads full fractal blocks, so the
// padded footprint (not just the logical view extent) must fit in the declared storage.
static bool CheckNzTensorStorageBounds(const aclTensor* tensor, const op::Shape& viewShape, int64_t storageElements,
                                       int64_t offset, bool isFp4, const char* opName, const char* name)
{
    // WeightNz x2 only uses FP4 and one-byte dtypes.
    const int64_t nzN0 = isFp4 ? kFp4NzN0 : kOneByteNzN0;
    const int64_t batch = viewShape.GetDim(kBatchAxis);
    const int64_t m = viewShape.GetDim(kNzRowAxis);
    const int64_t n = viewShape.GetDim(kNzColAxis);
    constexpr int64_t kMax = std::numeric_limits<int64_t>::max();
    if (m > kMax - (kNzM0 - 1) || n > kMax - (nzN0 - 1)) {
        return ReportInvalidTensorStorage(tensor, opName, name, "view shape, strides and offset exceed storage");
    }
    const int64_t m1 = (m + kNzM0 - 1) / kNzM0;
    const int64_t n1 = (n + nzN0 - 1) / nzN0;
    if (m1 > kMax / kNzM0 || n1 > kMax / nzN0) {
        return ReportInvalidTensorStorage(tensor, opName, name, "view shape, strides and offset exceed storage");
    }
    const int64_t paddedM = m1 * kNzM0;
    const int64_t paddedN = n1 * nzN0;
    if (paddedM > kMax / paddedN) {
        return ReportInvalidTensorStorage(tensor, opName, name, "view shape, strides and offset exceed storage");
    }
    const int64_t batchSpan = paddedM * paddedN;
    // View dimensions are strictly positive here; the kernel lays out the batch blocks
    // contiguously with stride equal to the padded per-batch footprint, regardless of the
    // declared logical batch stride.
    const int64_t available = storageElements - offset;
    if (batchSpan > available / batch) {
        return ReportInvalidTensorStorage(tensor, opName, name, "view shape, strides and offset exceed storage");
    }
    return true;
}

// Check the caller's descriptor before any unpacking, CreateView, Contiguous or kernel preparation.
// View shape, strides, storage shape and offset are all expressed in declared tensor elements;
// 4-bit dtypes count 4-bit elements in storage as well, not bytes.
// This validates the declared storage only; aclTensor does not expose the caller's allocation size.
bool CheckTensorStorageBounds(const aclTensor* tensor, const char* opName, const char* name)
{
    // Required/optional null semantics belong to each operator's existing parameter checks.
    if (tensor == nullptr) {
        return true;
    }
    const auto& viewShape = tensor->GetViewShape();
    const auto& strides = tensor->GetViewStrides();
    const auto& storageShape = tensor->GetStorageShape();
    const int64_t offset = tensor->GetViewOffset();
    if (viewShape.GetDimNum() != strides.size()) {
        return ReportInvalidTensorStorage(tensor, opName, name, "view shape and strides must have the same rank");
    }
    if (offset < 0) {
        return ReportInvalidTensorStorage(tensor, opName, name, "offset must be nonnegative");
    }
    bool emptyView = false;
    for (std::size_t i = 0; i < viewShape.GetDimNum(); ++i) {
        if (viewShape.GetDim(i) < 0 || strides[i] < 0) {
            return ReportInvalidTensorStorage(tensor, opName, name, "view dimensions and strides must be nonnegative");
        }
        emptyView = emptyView || viewShape.GetDim(i) == 0;
    }
    bool emptyStorage = false;
    for (std::size_t i = 0; i < storageShape.GetDimNum(); ++i) {
        if (storageShape.GetDim(i) < 0) {
            return ReportInvalidTensorStorage(tensor, opName, name, "storage dimensions must be nonnegative");
        }
        emptyStorage = emptyStorage || storageShape.GetDim(i) == 0;
    }
    // Empty-view/empty-storage semantics:
    // - a nonempty view cannot use empty storage;
    // - an empty view has no element to access, but its offset must still stay consistent with the
    //   declared storage: inside a non-empty storage, or 0 for empty storage.
    if (emptyStorage) {
        if (!emptyView) {
            return ReportInvalidTensorStorage(tensor, opName, name, "a nonempty view cannot use empty storage");
        }
        if (offset > 0) {
            return ReportInvalidTensorStorage(tensor, opName, name, "offset is outside storage");
        }
        return true;
    }
    int64_t storageElements = 1;
    for (std::size_t i = 0; i < storageShape.GetDimNum(); ++i) {
        const int64_t dim = storageShape.GetDim(i);
        // Negative dimensions were rejected above; the empty-storage case has already returned,
        // so every dimension is strictly positive here.
        if (storageElements > std::numeric_limits<int64_t>::max() / dim) {
            return ReportInvalidTensorStorage(tensor, opName, name, "storage element count overflows int64");
        }
        storageElements *= dim;
    }
    const auto dtype = tensor->GetDataType();
    const auto format = ge::GetPrimaryFormat(tensor->GetStorageFormat());
    const bool isFp4 = dtype == op::DataType::DT_FLOAT4_E2M1 || dtype == op::DataType::DT_FLOAT4_E1M2;
    const bool isNz = format == op::Format::FORMAT_FRACTAL_NZ;
    if (offset >= storageElements) {
        return ReportInvalidTensorStorage(tensor, opName, name, "offset is outside storage");
    }
    // An empty view has no element to access; its offset consistency was checked above.
    if (emptyView) {
        return true;
    }
    // WeightNz x2 stores a 3-D logical view as padded 5-D FRACTAL_NZ blocks; other tensors use
    // the declared strides directly.
    if (isNz && viewShape.GetDimNum() == kNzViewDim && storageShape.GetDimNum() == kNzStorageDim) {
        if (!CheckNzTensorStorageBounds(tensor, viewShape, storageElements, offset, isFp4, opName, name)) {
            return false;
        }
        if (!IsNzStridesStandard(tensor, viewShape)) {
            return CheckLinearTensorStorageBounds(tensor, viewShape, storageElements, offset, opName, name);
        }
        return true;
    }
    return CheckLinearTensorStorageBounds(tensor, viewShape, storageElements, offset, opName, name);
}
} // namespace tqbmm

// Supported dtype combinations: {x1, x2, x1Scale, x2Scale}
// x1Scale is optional only in HIFP8 mode; DT_UNDEFINED is used as a placeholder when omitted.
static const std::vector<std::vector<op::DataType>> X_SCALE_DTYPE_SUPPORT_LIST = {
    // FP8
    {DataType::DT_FLOAT8_E5M2, DataType::DT_FLOAT8_E5M2, DataType::DT_FLOAT, DataType::DT_FLOAT},
    {DataType::DT_FLOAT8_E5M2, DataType::DT_FLOAT8_E4M3FN, DataType::DT_FLOAT, DataType::DT_FLOAT},
    {DataType::DT_FLOAT8_E4M3FN, DataType::DT_FLOAT8_E5M2, DataType::DT_FLOAT, DataType::DT_FLOAT},
    {DataType::DT_FLOAT8_E4M3FN, DataType::DT_FLOAT8_E4M3FN, DataType::DT_FLOAT, DataType::DT_FLOAT},
    // MXFP8
    {DataType::DT_FLOAT8_E4M3FN, DataType::DT_FLOAT8_E4M3FN, DataType::DT_FLOAT8_E8M0, DataType::DT_FLOAT8_E8M0},
    // MXFP4
    {DataType::DT_FLOAT4_E2M1, DataType::DT_FLOAT4_E2M1, DataType::DT_FLOAT8_E8M0, DataType::DT_FLOAT8_E8M0},
    // HIFP8 (x1Scale is optional)
    {DataType::DT_HIFLOAT8, DataType::DT_HIFLOAT8, DataType::DT_UINT64, DataType::DT_UINT64},
    {DataType::DT_HIFLOAT8, DataType::DT_HIFLOAT8, DataType::DT_UNDEFINED, DataType::DT_UINT64},
    // HIFP4
    {Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4, Ops::NN::DT_HIFLOAT4_SCALE, Ops::NN::DT_HIFLOAT4_SCALE},
    // A2/A3 INT8 W8A8: per-token x1Scale and per-channel x2Scale are both FP32
    {DataType::DT_INT8, DataType::DT_INT8, DataType::DT_FLOAT, DataType::DT_FLOAT},
};
static const std::initializer_list<op::DataType> OUT_DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT16, DataType::DT_BF16};
static const std::initializer_list<op::DataType> OUT_DTYPE_SUPPORT_LIST_HIFP8 = {
    DataType::DT_FLOAT16, DataType::DT_BF16, DataType::DT_HIFLOAT8};
static constexpr size_t EXPECTED_DIM = 3;
static constexpr size_t EXPECTED_SCALE_DIM = 1;
static constexpr size_t EXPECTED_MX_SCALE_DIM = 4;
static constexpr size_t EXPECTED_NZ_DIM = 5;
static constexpr int TQBMM_VALID_K = 512;
static constexpr int TQBMM_VALID_N = 128;
static constexpr int64_t W8A8_K_ALIGN = 32;
static constexpr int64_t W8A8_N_ALIGN = 16;
static const uint64_t GROUP_M_OFFSET = 32;
static const uint64_t GROUP_N_OFFSET = 16;
static const uint64_t GROUP_MNK_BIT_SIZE = 0xFFFF;
static constexpr uint64_t K_ALIGNMENT64 = 64UL;
static const int64_t SUPPORTED_GROUP_SIZE = 32;
static const int64_t NUM_TWO = 2;
static const int64_t NUM_THREE = 3;
static const char* const OP_NAME_ND = "aclnnTransposeQuantBatchMatMulGetWorkspaceSize";
static const char* const OP_NAME_WEIGHTNZ = "aclnnTransposeQuantBatchMatMulWeightNzGetWorkspaceSize";

static inline bool IsMicroScaling(const aclTensor* x1Scale, const aclTensor* x2Scale)
{
    if (x1Scale == nullptr || x2Scale == nullptr) {
        return false;
    }
    return x1Scale->GetDataType() == op::DataType::DT_FLOAT8_E8M0 &&
           x2Scale->GetDataType() == op::DataType::DT_FLOAT8_E8M0;
}

static inline bool IsHIFP8(const aclTensor* x1, const aclTensor* x2)
{
    return x1->GetDataType() == op::DataType::DT_HIFLOAT8 && x2->GetDataType() == op::DataType::DT_HIFLOAT8;
}

static inline bool IsHIFP4(const aclTensor* x1, const aclTensor* x2, const aclTensor* x1Scale, const aclTensor* x2Scale)
{
    if (x1 == nullptr || x2 == nullptr || x1Scale == nullptr || x2Scale == nullptr) {
        return false;
    }
    return x1->GetDataType() == Ops::NN::DT_HIFLOAT4 && x2->GetDataType() == Ops::NN::DT_HIFLOAT4 &&
           x1Scale->GetDataType() == Ops::NN::DT_HIFLOAT4_SCALE && x2Scale->GetDataType() == Ops::NN::DT_HIFLOAT4_SCALE;
}

inline static bool CheckNotNull(const char* opName, const aclTensor* x1, const aclTensor* x2, const aclTensor* out,
                                const aclTensor* x1Scale, const aclTensor* x2Scale, const aclIntArray* permX1,
                                const aclIntArray* permX2, const aclIntArray* permY)
{
    OP_CHECK(x1 != nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "x1"), return false);
    OP_CHECK(x2 != nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "x2"), return false);
    // HIFP8 mode allows x1Scale to be null.
    if (!IsHIFP8(x1, x2)) {
        OP_CHECK(x1Scale != nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "x1Scale"), return false);
    }
    OP_CHECK(x2Scale != nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "x2Scale"), return false);
    OP_CHECK(permX1 != nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "permX1"), return false);
    OP_CHECK(permX2 != nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "permX2"), return false);
    OP_CHECK(permY != nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "permY"), return false);
    OP_CHECK(out != nullptr, OP_LOGE_WITH_INVALID_INPUT(opName, "out"), return false);
    return true;
}

static inline op::DataType NormalizeScaleDtype(const aclTensor* scale)
{
    if (scale == nullptr) {
        return op::DataType::DT_UNDEFINED;
    }
    return scale->GetDataType() == op::DataType::DT_INT64 ? op::DataType::DT_UINT64 : scale->GetDataType();
}

static const aclTensor* ProcessScaleDtype(const aclTensor* scale, aclOpExecutor* executor)
{
    if (scale == nullptr || scale->GetDataType() != op::DataType::DT_INT64) {
        return scale;
    }
    auto* view = executor->CreateView(scale, scale->GetViewShape(), scale->GetViewOffset());
    if (view == nullptr) {
        return nullptr;
    }
    view->SetDataType(op::DataType::DT_UINT64);
    return view;
}

inline static bool CheckDtypeValid(const char* opName, const aclTensor* x1, const aclTensor* x2,
                                   const aclTensor* x1Scale, const aclTensor* x2Scale, const aclTensor* out,
                                   int32_t dtype)
{
    // HIFP8: INT64 scales follow the UINT64 contract and are handled as views without modifying caller tensors.
    std::vector<op::DataType> dtypeComb = {x1->GetDataType(), x2->GetDataType(), NormalizeScaleDtype(x1Scale),
                                           NormalizeScaleDtype(x2Scale)};
    bool isDtypeCombSupported = false;
    for (const auto& supportedComb : X_SCALE_DTYPE_SUPPORT_LIST) {
        if (std::equal(dtypeComb.begin(), dtypeComb.end(), supportedComb.begin())) {
            isDtypeCombSupported = true;
            break;
        }
    }
    if (!isDtypeCombSupported) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            opName, "x1, x2, x1Scale, x2Scale",
            Ops::NN::FormatString("x1[%s], x2[%s], x1Scale[%s], x2Scale[%s]",
                                  op::ToString(x1->GetDataType()).GetString(),
                                  op::ToString(x2->GetDataType()).GetString(),
                                  x1Scale == nullptr ? "null" : op::ToString(x1Scale->GetDataType()).GetString(),
                                  op::ToString(x2Scale->GetDataType()).GetString())
                .c_str(),
            Ops::NN::FormatString("The dtype combination of %s must be in the supported combination list",
                                  "x1, x2, x1Scale, x2Scale")
                .c_str());
        return false;
    }
    // A2/A3 INT8 W8A8 binaries register BF16 only. FP16 passes the generic list below but fails
    // during binary selection.
    if (x1->GetDataType() == DataType::DT_INT8 && x2->GetDataType() == DataType::DT_INT8) {
        if (out->GetDataType() != DataType::DT_BF16 || dtype != static_cast<int32_t>(DataType::DT_BF16)) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                opName, "out", op::ToString(out->GetDataType()).GetString(),
                Ops::NN::FormatString("INT8 W8A8 requires %s to be BF16 and dtype to be %d", "out",
                                      static_cast<int32_t>(DataType::DT_BF16))
                    .c_str());
            return false;
        }
    } else if (IsHIFP8(x1, x2)) {
        if (!CheckType(out->GetDataType(), OUT_DTYPE_SUPPORT_LIST_HIFP8)) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                opName, "out", op::ToString(out->GetDataType()).GetString(),
                Ops::NN::FormatString("The dtype of %s must be in %s", "out",
                                      op::ToString(OUT_DTYPE_SUPPORT_LIST_HIFP8).GetString())
                    .c_str());
            return false;
        }
    } else {
        if (!CheckType(out->GetDataType(), OUT_DTYPE_SUPPORT_LIST)) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                opName, "out", op::ToString(out->GetDataType()).GetString(),
                Ops::NN::FormatString("The dtype of %s must be in %s", "out",
                                      op::ToString(OUT_DTYPE_SUPPORT_LIST).GetString())
                    .c_str());
            return false;
        }
    }
    if (static_cast<int32_t>(out->GetDataType()) != dtype) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            opName, "out", op::ToString(out->GetDataType()).GetString(),
            Ops::NN::FormatString("The dtype of %s must be out dtype(%d)", "out", dtype).c_str());
        return false;
    }
    return true;
}

inline static bool CheckScalex1Valid(const char* opName, const aclTensor* x1Scale, int64_t batch, int64_t m,
                                     int64_t numGroup, bool isMXFP8, bool isHIFP8, bool isHIFP4 = false)
{
    OP_LOGD("X1Scale %s", op::ToString(x1Scale->GetViewShape()).GetString());
    auto dimTensorScale = x1Scale->GetViewShape().GetDimNum();
    if (isHIFP4) {
        if (dimTensorScale != EXPECTED_MX_SCALE_DIM) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                opName, "x1Scale", Ops::NN::FormatString("%zu", dimTensorScale).c_str(),
                Ops::NN::FormatString("In %s scene, the shape dim of %s must be %d", "HIFP4", "x1Scale",
                                      static_cast<int>(EXPECTED_MX_SCALE_DIM))
                    .c_str());
            return false;
        }
        if (x1Scale->GetViewShape().GetDim(0) != m || x1Scale->GetViewShape().GetDim(1) != batch ||
            x1Scale->GetViewShape().GetDim(NUM_TWO) != numGroup || x1Scale->GetViewShape().GetDim(NUM_THREE) != 1) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName, "x1Scale", op::ToString(x1Scale->GetViewShape()).GetString(),
                Ops::NN::FormatString("In %s scene, the shape of %s must be %s", "HIFP4", "x1Scale",
                                      Ops::NN::FormatString("[%ld, %ld, %ld, 1]", m, batch, numGroup).c_str())
                    .c_str());
            return false;
        }
        return true;
    }
    if (isHIFP8) {
        // In HIFP8 mode, x1Scale is optional; when provided, its shape must be [1].
        if (dimTensorScale != EXPECTED_SCALE_DIM) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                opName, "x1Scale", Ops::NN::FormatString("%zu", dimTensorScale).c_str(),
                Ops::NN::FormatString("In %s scene, the shape dim of %s must be %d", "HIFP8", "x1Scale",
                                      static_cast<int>(EXPECTED_SCALE_DIM))
                    .c_str());
            return false;
        }
        if (x1Scale->GetViewShape().GetDim(0) != 1) {
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                opName, "x1Scale", Ops::NN::FormatString("%ld", x1Scale->GetViewShape().GetDim(0)).c_str(),
                Ops::NN::FormatString("In %s scene, the shape of %s must be %s", "HIFP8", "x1Scale", "[1]").c_str());
            return false;
        }
        return true;
    } else if (isMXFP8) {
        if (dimTensorScale != EXPECTED_MX_SCALE_DIM) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                opName, "x1Scale", Ops::NN::FormatString("%zu", dimTensorScale).c_str(),
                Ops::NN::FormatString("In %s scene, the shape dim of %s must be %d", "MXFP8", "x1Scale",
                                      static_cast<int>(EXPECTED_MX_SCALE_DIM))
                    .c_str());
            return false;
        }
        if (x1Scale->GetViewShape().GetDim(0) != m || x1Scale->GetViewShape().GetDim(1) != batch ||
            x1Scale->GetViewShape().GetDim(NUM_TWO) != numGroup ||
            x1Scale->GetViewShape().GetDim(NUM_THREE) != NUM_TWO) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName, "x1Scale", op::ToString(x1Scale->GetViewShape()).GetString(),
                Ops::NN::FormatString("In %s scene, the shape of %s must be %s", "MXFP8", "x1Scale",
                                      Ops::NN::FormatString("[%ld, %ld, %ld, 2]", m, batch, numGroup).c_str())
                    .c_str());
            return false;
        }
    } else {
        if (dimTensorScale != EXPECTED_SCALE_DIM) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                opName, "x1Scale", Ops::NN::FormatString("%zu", dimTensorScale).c_str(),
                Ops::NN::FormatString("The shape dim of %s must be %zu", "x1Scale", EXPECTED_SCALE_DIM).c_str());
            return false;
        }
        if (x1Scale->GetViewShape().GetDim(0) != m) {
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                opName, "x1Scale", Ops::NN::FormatString("%ld", x1Scale->GetViewShape().GetDim(0)).c_str(),
                Ops::NN::FormatString("%s of %s must be equal to %s of %s (%ld)", "Shape[0]", "x1Scale", "m-axis", "x1",
                                      m)
                    .c_str());
            return false;
        }
    }
    return true;
}

inline static bool CheckScalex2Valid(const char* opName, const aclTensor* x2Scale, int64_t batch, int64_t n,
                                     int64_t numGroup, const aclIntArray* permX2, bool isMXFP8, bool isHIFP4 = false)
{
    OP_LOGD("X2Scale %s", op::ToString(x2Scale->GetViewShape()).GetString());
    auto dimTensorScale = x2Scale->GetViewShape().GetDimNum();
    if (isHIFP4) {
        if (dimTensorScale != EXPECTED_MX_SCALE_DIM) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                opName, "x2Scale", Ops::NN::FormatString("%zu", dimTensorScale).c_str(),
                Ops::NN::FormatString("In %s scene, the shape dim of %s must be %d", "HIFP4", "x2Scale",
                                      static_cast<int>(EXPECTED_MX_SCALE_DIM))
                    .c_str());
            return false;
        }
        int64_t scaleN = x2Scale->GetViewShape().GetDim((*permX2)[NUM_TWO]);
        int64_t scaleGroupNum = x2Scale->GetViewShape().GetDim((*permX2)[1]);
        std::vector<int64_t> dims = {batch, numGroup, n, 1};
        if (x2Scale->GetViewShape().GetDim(0) != batch || scaleN != n || scaleGroupNum != numGroup ||
            x2Scale->GetViewShape().GetDim(NUM_THREE) != 1) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName, "x2Scale", op::ToString(x2Scale->GetViewShape()).GetString(),
                Ops::NN::FormatString(
                    "In %s scene, the shape of %s must be %s", "HIFP4", "x2Scale",
                    Ops::NN::FormatString("[%ld, %ld, %ld, 1]", batch, dims[(*permX2)[1]], dims[(*permX2)[NUM_TWO]])
                        .c_str())
                    .c_str());
            return false;
        }
        return true;
    }
    if (isMXFP8) {
        if (dimTensorScale != EXPECTED_MX_SCALE_DIM) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                opName, "x2Scale", Ops::NN::FormatString("%zu", dimTensorScale).c_str(),
                Ops::NN::FormatString("In %s scene, the shape dim of %s must be %d", "MXFP8", "x2Scale",
                                      static_cast<int>(EXPECTED_MX_SCALE_DIM))
                    .c_str());
            return false;
        }
        int64_t scaleN = x2Scale->GetViewShape().GetDim((*permX2)[NUM_TWO]);
        int64_t scaleGroupNum = x2Scale->GetViewShape().GetDim((*permX2)[1]);
        std::vector<int64_t> dims = {batch, numGroup, n, NUM_TWO};
        if (x2Scale->GetViewShape().GetDim(0) != batch || scaleN != n || scaleGroupNum != numGroup ||
            x2Scale->GetViewShape().GetDim(NUM_THREE) != NUM_TWO) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName, "x2Scale", op::ToString(x2Scale->GetViewShape()).GetString(),
                Ops::NN::FormatString(
                    "In %s scene, the shape of %s must be %s", "MXFP8", "x2Scale",
                    Ops::NN::FormatString("[%ld, %ld, %ld, 2]", batch, dims[(*permX2)[1]], dims[(*permX2)[NUM_TWO]])
                        .c_str())
                    .c_str());
            return false;
        }
    } else {
        int64_t scaleDim0 = x2Scale->GetViewShape().GetDim(0);
        if (dimTensorScale != EXPECTED_SCALE_DIM) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                opName, "x2Scale", Ops::NN::FormatString("%zu", dimTensorScale).c_str(),
                Ops::NN::FormatString("The shape dim of %s must be %zu", "x2Scale", EXPECTED_SCALE_DIM).c_str());
            return false;
        }
        if (scaleDim0 != n) {
            OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(opName, "x2Scale",
                                                      Ops::NN::FormatString("%ld", scaleDim0).c_str(),
                                                      Ops::NN::FormatString("%s of %s must be equal to %s of %s (%ld)",
                                                                            "Shape[0]", "x2Scale", "n-axis", "x2", n)
                                                          .c_str());
            return false;
        }
    }
    return true;
}

inline static bool CheckScaleValid(const char* opName, const aclTensor* x1Scale, const aclTensor* x2Scale,
                                   int64_t batch, int64_t m, int64_t n, int64_t k, const aclIntArray* permX2,
                                   bool isMXFP8, bool isHIFP8, bool isHIFP4 = false)
{
    int64_t numGroup = isHIFP4 ? MathUtil::CeilDivision(k, K_ALIGNMENT64) :
                                 MathUtil::CeilDivision(MathUtil::CeilDivision(k, SUPPORTED_GROUP_SIZE), NUM_TWO);
    // Validate the dimension and shape of x1Scale.
    if (!(isHIFP8 && x1Scale == nullptr) &&
        !CheckScalex1Valid(opName, x1Scale, batch, m, numGroup, isMXFP8, isHIFP8, isHIFP4)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x1Scale is invalid");
        return false;
    }
    // Validate the dimension and shape of x2Scale.
    if (!CheckScalex2Valid(opName, x2Scale, batch, n, numGroup, permX2, isMXFP8, isHIFP4)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x2Scale is invalid");
        return false;
    }
    return true;
}

static bool CheckPermValid(const char* opName, const aclIntArray* permX1, const aclIntArray* permX2,
                           const aclIntArray* permY, bool isMXFP8, bool isHIFP8, bool isHIFP4 = false,
                           bool /*isW8A8*/ = false)
{
    if (permX1->Size() != EXPECTED_DIM) {
        OP_LOGE_FOR_INVALID_LISTSIZE(opName, "permX1", std::to_string(permX1->Size()).c_str(),
                                     std::to_string(EXPECTED_DIM).c_str());
        return false;
    }
    if (permX2->Size() != EXPECTED_DIM) {
        OP_LOGE_FOR_INVALID_LISTSIZE(opName, "permX2", std::to_string(permX2->Size()).c_str(),
                                     std::to_string(EXPECTED_DIM).c_str());
        return false;
    }
    if (permY->Size() != EXPECTED_DIM) {
        OP_LOGE_FOR_INVALID_LISTSIZE(opName, "permY", std::to_string(permY->Size()).c_str(),
                                     std::to_string(EXPECTED_DIM).c_str());
        return false;
    }
    // Transpose cases currently supported.
    constexpr int64_t kDim0 = 0;
    constexpr int64_t kDim1 = 1;
    constexpr int64_t kDim2 = 2;

    auto allowedPermX1 = ((*permX1)[kDim0] == 1 && (*permX1)[kDim1] == 0 && (*permX1)[kDim2] == 2); // 1 0 2
    auto allowedPermX2 = ((*permX2)[kDim0] == 0 && (*permX2)[kDim1] == 1 && (*permX2)[kDim2] == 2); // 0 1 2
    auto allowedPermY = ((*permY)[kDim0] == 1 && (*permY)[kDim1] == 0 && (*permY)[kDim2] == 2);     // 1 0 2    // 1 0 2
    std::string permX2ErrorInfo = "[0, 1, 2].";
    if (isMXFP8 || isHIFP8 || isHIFP4) {
        allowedPermX2 = allowedPermX2 ||
                        ((*permX2)[kDim0] == 0 && (*permX2)[kDim1] == NUM_TWO && (*permX2)[kDim2] == 1);
        permX2ErrorInfo = "[0, 1, 2] or [0, 2, 1].";
    }

    if (!allowedPermX1) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            opName, "permX1",
            Ops::NN::FormatString("[%ld, %ld, %ld]", (*permX1)[0], (*permX1)[1], (*permX1)[2]).c_str(),
            Ops::NN::FormatString("The value of %s must be %s", "permX1", "[1, 0, 2]").c_str());
        return false;
    }
    if (!allowedPermX2) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            opName, "permX2",
            Ops::NN::FormatString("[%ld, %ld, %ld]", (*permX2)[0], (*permX2)[1], (*permX2)[2]).c_str(),
            Ops::NN::FormatString("The value of %s must be %s", "permX2", permX2ErrorInfo.c_str()).c_str());
        return false;
    }
    if (!allowedPermY) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            opName, "permY", Ops::NN::FormatString("[%ld, %ld, %ld]", (*permY)[0], (*permY)[1], (*permY)[2]).c_str(),
            Ops::NN::FormatString("The value of %s must be %s", "permY", "[1, 0, 2]").c_str());
        return false;
    }
    return true;
}
static bool CheckBatchAndKDimsValid(const char* opName, op::Shape& x1Shape, op::Shape& x2Shape, int64_t x1KDim,
                                    int64_t x2KDim, int64_t x1BatchDim, int64_t x2BatchDim)
{
    if (x1BatchDim != x2BatchDim) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            opName, "x1, x2",
            Ops::NN::FormatString("%s, %s", op::ToString(x1Shape).GetString(), op::ToString(x2Shape).GetString())
                .c_str(),
            Ops::NN::FormatString("%s of %s must be equal", "batch-axis", "x1, x2").c_str());
        return false;
    }
    if (x1KDim != x2KDim) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            opName, "x1, x2",
            Ops::NN::FormatString("%s, %s", op::ToString(x1Shape).GetString(), op::ToString(x2Shape).GetString())
                .c_str(),
            Ops::NN::FormatString("%s of %s must be equal", "K-axis", "x1, x2").c_str());
        return false;
    }
    return true;
}

static bool CheckShapeValid(const char* opName, const aclTensor* x1, const aclTensor* x2, const aclTensor* x1Scale,
                            const aclTensor* x2Scale, const aclIntArray* permX1, const aclIntArray* permX2,
                            bool isMXFP8, bool isHIFP4 = false)
{
    op::Shape x1Shape = x1->GetViewShape();
    op::Shape x2Shape = x2->GetViewShape();
    if ((x1Shape.GetDimNum() != EXPECTED_DIM) || (x2Shape.GetDimNum() != EXPECTED_DIM)) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            opName, "x1, x2", Ops::NN::FormatString("%zu, %zu", x1Shape.GetDimNum(), x2Shape.GetDimNum()).c_str(),
            Ops::NN::FormatString("The shape dims of %s must be %zu", "x1, x2", EXPECTED_DIM).c_str());
        return false;
    }
    int64_t x1KDim = x1->GetViewShape().GetDim((*permX1)[2]);
    int64_t x2KDim = x2->GetViewShape().GetDim((*permX2)[1]);
    int64_t x1BatchDim = x1->GetViewShape().GetDim((*permX1)[0]);
    int64_t x2BatchDim = x2->GetViewShape().GetDim((*permX2)[0]);
    int64_t m = x1->GetViewShape().GetDim((*permX1)[1]);
    int64_t n = x2->GetViewShape().GetDim((*permX2)[2]);

    if (!CheckBatchAndKDimsValid(opName, x1Shape, x2Shape, x1KDim, x2KDim, x1BatchDim, x2BatchDim)) {
        return false;
    }
    bool isHIFP8 = IsHIFP8(x1, x2);
    bool isW8A8 = x1->GetDataType() == DataType::DT_INT8 && x2->GetDataType() == DataType::DT_INT8;
    if (isW8A8) {
        if (x1KDim % W8A8_K_ALIGN != 0 || n % W8A8_N_ALIGN != 0) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName, "x1, x2", Ops::NN::FormatString("K=%ld, N=%ld", x1KDim, n).c_str(),
                Ops::NN::FormatString("INT8 W8A8 requires K divisible by %ld and N divisible by %ld", W8A8_K_ALIGN,
                                      W8A8_N_ALIGN)
                    .c_str());
            return false;
        }
        if (x1Scale->GetViewShape().GetDimNum() != static_cast<size_t>(NUM_TWO) ||
            x2Scale->GetViewShape().GetDimNum() != static_cast<size_t>(NUM_TWO) ||
            x1Scale->GetViewShape().GetDim(0) != m || x1Scale->GetViewShape().GetDim(1) != x1BatchDim ||
            x2Scale->GetViewShape().GetDim(0) != x1BatchDim || x2Scale->GetViewShape().GetDim(1) != n) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName, "x1Scale, x2Scale", "invalid",
                Ops::NN::FormatString("INT8 W8A8 requires x1Scale [M, B] = [%ld, %ld] and x2Scale [B, N] = [%ld, %ld]",
                                      m, x1BatchDim, x1BatchDim, n)
                    .c_str());
            return false;
        }
        return true;
    }
    if (!isMXFP8 && !isHIFP8 && !isHIFP4) {
        // Check shape k n
        if (x1KDim != TQBMM_VALID_K || n != TQBMM_VALID_N) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(opName, "x2", op::ToString(x2Shape).GetString(),
                                                  Ops::NN::FormatString("The k-axis and n-axis of %s must be %d and %d",
                                                                        "x2", TQBMM_VALID_K, TQBMM_VALID_N)
                                                      .c_str());
            return false;
        }
    } else if (isMXFP8 || isHIFP4) {
        if (static_cast<uint64_t>(x1KDim) % K_ALIGNMENT64 != 0) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName, "x1", op::ToString(x1Shape).GetString(),
                Ops::NN::FormatString("%s of %s must be exactly divisible by %lu", "K-axis", "x1", K_ALIGNMENT64)
                    .c_str());
            return false;
        }
        // fp4x2 packs two values per byte along the packed axis. When permX2 maps the packed
        // axis (the given x2 last dim) to the n slot (permX2 = [0, 1, 2]), the logical N must
        // be even; an odd N leaves a half-filled byte at each row end and the kernel would
        // read past the row boundary (silent miscompute, issue #11695 / #11700).
        const bool x2Is4BitPacked = x2->GetDataType() == DataType::DT_FLOAT4_E2M1 ||
                                    x2->GetDataType() == Ops::NN::DT_HIFLOAT4;
        if (x2Is4BitPacked && (*permX2)[NUM_TWO] == NUM_TWO && n % NUM_TWO != 0) {
            const std::string modeName = isHIFP4 ? "HIFP4" : "MXFP4";
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                opName, "x2", op::ToString(x2Shape).GetString(),
                Ops::NN::FormatString(
                    "In %s case with permX2 = [0, 1, 2], %s of %s must be %s for fp4x2 packing, got N = %ld",
                    modeName.c_str(), "N-axis", "x2", "even", n)
                    .c_str());
            return false;
        }
    }
    return CheckScaleValid(opName, x1Scale, x2Scale, x1BatchDim, m, n, x1KDim, permX2, isMXFP8, isHIFP8, isHIFP4);
}

static inline bool CheckWeightNz(const char* opName, const aclTensor* x2, bool isMXFP8, bool isHIFP8,
                                 bool isW8A8 = false)
{
    if (!isMXFP8 && !isHIFP8 && !isW8A8) {
        OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(opName, "x2", "FRACTAL_NZ",
                                               Ops::NN::FormatString("In %s case, the format of %s cannot be %s",
                                                                     "non-mx and non-hifp8 mode", "x2", "FRACTAL_NZ")
                                                   .c_str());
        return false;
    }
    auto storageShapeDim = x2->GetStorageShape().GetDimNum();
    OP_CHECK(
        storageShapeDim == EXPECTED_NZ_DIM,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            opName, "x2", Ops::NN::FormatString("%zu", storageShapeDim).c_str(),
            Ops::NN::FormatString("The storage shape dim of %s must be %d", "x2", static_cast<int>(EXPECTED_NZ_DIM))
                .c_str()),
        return false);
    return true;
}

static inline bool ValidGroupSize(uint64_t groupSizeM, uint64_t groupSizeN, uint64_t groupSizeK)
{
    return (groupSizeM == 0 || groupSizeM == 1) && (groupSizeN == 0 || groupSizeN == 1) &&
           groupSizeK == SUPPORTED_GROUP_SIZE;
}

static inline bool InferGroupSize(const char* opName, int64_t& groupSize, bool isMXFP8)
{
    uint64_t groupSizeK = static_cast<uint64_t>(groupSize) & GROUP_MNK_BIT_SIZE;
    uint64_t groupSizeN = (static_cast<uint64_t>(groupSize) >> GROUP_N_OFFSET) & GROUP_MNK_BIT_SIZE;
    uint64_t groupSizeM = (static_cast<uint64_t>(groupSize) >> GROUP_M_OFFSET) & GROUP_MNK_BIT_SIZE;
    if (isMXFP8 && !ValidGroupSize(groupSizeM, groupSizeN, groupSizeK)) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            opName, "groupSizeM, groupSizeN, groupSizeK",
            Ops::NN::FormatString("%lu, %lu, %lu", groupSizeM, groupSizeN, groupSizeK).c_str(),
            Ops::NN::FormatString("The values of %s must be %s, and the value of %s must be %d",
                                  "groupSizeM and groupSizeN", "0 or 1", "groupSizeK",
                                  static_cast<int>(SUPPORTED_GROUP_SIZE))
                .c_str());
        return false;
    }
    OP_LOGD("Inferred groupSize: groupSizeM: %lu, groupSizeN: %lu, groupSizeK: %lu.", groupSizeM, groupSizeN,
            groupSizeK);
    groupSize = groupSizeK;
    return true;
}

inline static aclnnStatus CheckParams(const char* opName, const aclTensor* x1, const aclTensor* x2,
                                      const aclTensor* x1Scale, const aclTensor* x2Scale, aclTensor* out, int32_t dtype,
                                      const aclIntArray* permX1, const aclIntArray* permX2, const aclIntArray* permY,
                                      int32_t batchSplitFactor, int64_t groupSize)
{
    // Check null
    CHECK_RET(CheckNotNull(opName, x1, x2, out, x1Scale, x2Scale, permX1, permX2, permY), ACLNN_ERR_PARAM_NULLPTR);
    // Validate the caller's view/storage descriptors before Contiguous, CreateView or kernel preparation.
    // A contiguous view with an out-of-range offset would otherwise bypass Contiguous copying and reach
    // the kernel with an invalid address, causing an aicore exception instead of ACLNN_ERR_PARAM_INVALID.
    CHECK_RET(tqbmm::CheckTensorStorageBounds(x1, opName, "x1"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(tqbmm::CheckTensorStorageBounds(x2, opName, "x2"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(tqbmm::CheckTensorStorageBounds(x1Scale, opName, "x1Scale"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(tqbmm::CheckTensorStorageBounds(x2Scale, opName, "x2Scale"), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(tqbmm::CheckTensorStorageBounds(out, opName, "out"), ACLNN_ERR_PARAM_INVALID);
    bool isW8A8 = x1->GetDataType() == DataType::DT_INT8 && x2->GetDataType() == DataType::DT_INT8;
    auto soc = GetCurrentPlatformInfo().GetSocVersion();
    bool isA2A3 = soc == SocVersion::ASCEND910B || soc == SocVersion::ASCEND910_93;
    if (isW8A8) {
        if (!isA2A3) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                opName, "platform", Ops::NN::FormatString("%d", static_cast<int>(soc)).c_str(),
                Ops::NN::FormatString("INT8 W8A8 only supports %s", "Ascend910B or Ascend910_93").c_str());
            return ACLNN_ERR_PARAM_INVALID;
        }
    } else if (!IsNpuArch3510Series()) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            opName, "platform",
            Ops::NN::FormatString("%d", static_cast<int>(GetCurrentPlatformInfo().GetCurNpuArch())).c_str(),
            Ops::NN::FormatString("The value of %s can only be %s", "platform", "DAV_3510 or DAV_9201 or DAV_9202")
                .c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    bool isMXFP8 = IsMicroScaling(x1Scale, x2Scale);
    bool isHIFP8 = IsHIFP8(x1, x2);
    bool isHIFP4 = IsHIFP4(x1, x2, x1Scale, x2Scale);
    if (isHIFP4) {
        // Keep this allow list in sync with IsHifp4ArchSupported() in
        // op_host/op_tiling/arch35/transpose_quant_batch_mat_mul_common.h.
        const auto npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
        if (npuArch != NpuArch::DAV_9201 && npuArch != NpuArch::DAV_9202) {
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
                opName, "x1, x2, x1Scale, x2Scale", "hifloat4",
                Ops::NN::FormatString("hifloat4 (%s) is supported only on %s", "HIFP4", "Ascend960DT/Ascend960PR")
                    .c_str());
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    CHECK_RET(CheckPermValid(opName, permX1, permX2, permY, isMXFP8, isHIFP8, isHIFP4, isW8A8),
              ACLNN_ERR_PARAM_INVALID);
    // check shape
    CHECK_RET(CheckShapeValid(opName, x1, x2, x1Scale, x2Scale, permX1, permX2, isMXFP8, isHIFP4),
              ACLNN_ERR_PARAM_INVALID);
    // check dtype
    CHECK_RET(CheckDtypeValid(opName, x1, x2, x1Scale, x2Scale, out, dtype), ACLNN_ERR_PARAM_INVALID);
    // check nz
    if (ge::GetPrimaryFormat(x2->GetStorageFormat()) == Format::FORMAT_FRACTAL_NZ) {
        CHECK_RET(CheckWeightNz(opName, x2, isMXFP8, isHIFP8, isW8A8), ACLNN_ERR_PARAM_INVALID);
    }
    // x1, out, x1Scale and x2Scale must not be in FRACTAL_NZ format.
    if (ge::GetPrimaryFormat(x1->GetStorageFormat()) == Format::FORMAT_FRACTAL_NZ ||
        ge::GetPrimaryFormat(out->GetStorageFormat()) == Format::FORMAT_FRACTAL_NZ ||
        (x1Scale != nullptr && ge::GetPrimaryFormat(x1Scale->GetStorageFormat()) == Format::FORMAT_FRACTAL_NZ) ||
        ge::GetPrimaryFormat(x2Scale->GetStorageFormat()) == Format::FORMAT_FRACTAL_NZ) {
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(
            opName, "x1, out, x1Scale, x2Scale",
            Ops::NN::FormatString("%s, %s, %s, %s", op::ToString(x1->GetStorageFormat()).GetString(),
                                  op::ToString(out->GetStorageFormat()).GetString(),
                                  x1Scale != nullptr ? op::ToString(x1Scale->GetStorageFormat()).GetString() : "null",
                                  op::ToString(x2Scale->GetStorageFormat()).GetString())
                .c_str(),
            Ops::NN::FormatString("The formats of %s cannot be %s", "x1, out, x1Scale, x2Scale", "FRACTAL_NZ").c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    // groupSize validation for MXFP8.
    CHECK_RET(InferGroupSize(opName, groupSize, isMXFP8), ACLNN_ERR_PARAM_INVALID);
    if (batchSplitFactor != 1) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            opName, "batchSplitFactor", Ops::NN::FormatString("%d", batchSplitFactor).c_str(),
            Ops::NN::FormatString("The value of %s must be %d", "batchSplitFactor", 1).c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static const aclTensor* BuildTransposeQuantBatchMatMulGraph(const aclTensor* x1, const aclTensor* x2,
                                                            const aclTensor* x1Scale, const aclTensor* x2Scale,
                                                            int32_t dtype, int64_t groupSize, const aclIntArray* permX1,
                                                            const aclIntArray* permX2, const aclIntArray* permY,
                                                            int32_t batchSplitFactor, aclOpExecutor* executor)
{
    // Make the tensors contiguous.
    auto contiguousX1 = l0op::Contiguous(x1, executor);
    OP_CHECK(contiguousX1 != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "The input x1 preprocess failed: Contiguous returned nullptr."),
             return nullptr);
    auto reformX1 = l0op::ReFormat(contiguousX1, op::Format::FORMAT_ND);
    OP_CHECK(reformX1 != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "The input x1 preprocess failed: ReFormat returned nullptr."),
             return nullptr);

    auto contiguousX2 = l0op::Contiguous(x2, executor);
    OP_CHECK(contiguousX2 != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "The input x2 preprocess failed: Contiguous returned nullptr."),
             return nullptr);
    auto reformX2 = contiguousX2;
    if (ge::GetPrimaryFormat(x2->GetStorageFormat()) != op::Format::FORMAT_FRACTAL_NZ) {
        reformX2 = l0op::ReFormat(contiguousX2, op::Format::FORMAT_ND);
        OP_CHECK(reformX2 != nullptr,
                 OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "The input x2 preprocess failed: ReFormat returned nullptr."),
                 return nullptr);
    } else {
        reformX2->SetStorageShape(x2->GetStorageShape());
    }

    auto contiguousX1Scale = x1Scale;
    if (contiguousX1Scale != nullptr) {
        contiguousX1Scale = l0op::Contiguous(x1Scale, executor);
        OP_CHECK(contiguousX1Scale != nullptr,
                 OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "The input x1Scale preprocess failed: Contiguous returned nullptr."),
                 return nullptr);
        // Public x1Scale is [M, B]. The W8A8 kernel reads a contiguous [B, M] token scale.
        if (x1->GetDataType() == DataType::DT_INT8) {
            int64_t permData[2] = {1, 0};
            auto perm = executor->AllocIntArray(permData, 2);
            OP_CHECK(perm != nullptr, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "W8A8 x1Scale perm alloc failed."),
                     return nullptr);
            contiguousX1Scale = l0op::Transpose(contiguousX1Scale, perm, executor);
            OP_CHECK(contiguousX1Scale != nullptr, OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "W8A8 x1Scale transpose failed."),
                     return nullptr);
            contiguousX1Scale = l0op::Contiguous(contiguousX1Scale, executor);
            OP_CHECK(contiguousX1Scale != nullptr,
                     OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "W8A8 x1Scale post-transpose contiguous failed."),
                     return nullptr);
        }
    }
    auto contiguousX2Scale = x2Scale;
    if (contiguousX2Scale != nullptr) {
        contiguousX2Scale = l0op::Contiguous(x2Scale, executor);
        OP_CHECK(contiguousX2Scale != nullptr,
                 OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "The input x2Scale preprocess failed: Contiguous returned nullptr."),
                 return nullptr);
    }
    contiguousX1Scale = ProcessScaleDtype(contiguousX1Scale, executor);
    contiguousX2Scale = ProcessScaleDtype(contiguousX2Scale, executor);
    OP_CHECK(contiguousX1Scale != nullptr || x1Scale == nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "The input x1Scale dtype view creation failed."), return nullptr);
    OP_CHECK(contiguousX2Scale != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "The input x2Scale dtype view creation failed."), return nullptr);

    // Invoke tqbmm l0 api
    return l0op::TransposeQuantBatchMatMul(reformX1, reformX2, nullptr, contiguousX1Scale, contiguousX2Scale, dtype,
                                           groupSize, permX1, permX2, permY, batchSplitFactor, executor);
}

aclnnStatus aclnnTransposeQuantBatchMatMulGetWorkspaceSize(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* bias, const aclTensor* x1Scale, const aclTensor* x2Scale,
    int32_t dtype, int64_t groupSize, const aclIntArray* permX1, const aclIntArray* permX2, const aclIntArray* permY,
    int32_t batchSplitFactor, aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnTransposeQuantBatchMatMul,
                   DFX_IN(x1, x2, bias, x1Scale, x2Scale, dtype, groupSize, permX1, permX2, permY, batchSplitFactor),
                   DFX_OUT(out));
    const char* opName = OP_NAME_ND;

    // Create the op executor.
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // Check input parameters.
    auto ret = CheckParams(opName, x1, x2, x1Scale, x2Scale, out, dtype, permX1, permX2, permY, batchSplitFactor,
                           groupSize);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    // Handle empty tensors.
    if (x1->IsEmpty() || x2->IsEmpty()) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            opName, "x1, x2",
            Ops::NN::FormatString("%s, %s", op::ToString(x1->GetViewShape()).GetString(),
                                  op::ToString(x2->GetViewShape()).GetString())
                .c_str(),
            Ops::NN::FormatString("%s cannot be empty tensors", "x1, x2").c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    // Bias is not supported currently.
    if (bias != nullptr) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            opName, "bias", "", Ops::NN::FormatString("The value of %s must be %s", "bias", "null").c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    // Build the matmul graph.
    const aclTensor* tqbmmOut = nullptr;
    tqbmmOut = BuildTransposeQuantBatchMatMulGraph(x1, x2, x1Scale, x2Scale, dtype, groupSize, permX1, permX2, permY,
                                                   batchSplitFactor, uniqueExecutor.get());
    CHECK_RET(tqbmmOut != nullptr, ACLNN_ERR_PARAM_INVALID);

    tqbmmOut = l0op::Cast(tqbmmOut, out->GetDataType(), uniqueExecutor.get());
    CHECK_RET(tqbmmOut != nullptr, ACLNN_ERR_PARAM_INVALID);
    auto viewCopyResult = l0op::ViewCopy(tqbmmOut, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_PARAM_INVALID);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnTransposeQuantBatchMatMul(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                           const aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnTransposeQuantBatchMatMul);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnTransposeQuantBatchMatMulWeightNzGetWorkspaceSize(
    const aclTensor* x1, const aclTensor* x2, const aclTensor* bias, const aclTensor* x1Scale, const aclTensor* x2Scale,
    int32_t dtype, int64_t groupSize, const aclIntArray* permX1, const aclIntArray* permX2, const aclIntArray* permY,
    int32_t batchSplitFactor, aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnTransposeQuantBatchMatMulWeightNz,
                   DFX_IN(x1, x2, bias, x1Scale, x2Scale, dtype, groupSize, permX1, permX2, permY, batchSplitFactor),
                   DFX_OUT(out));
    const char* opName = OP_NAME_WEIGHTNZ;

    // Create the op executor.
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // Check input parameters.
    auto ret = CheckParams(opName, x1, x2, x1Scale, x2Scale, out, dtype, permX1, permX2, permY, batchSplitFactor,
                           groupSize);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // x2 format must be NZ
    if (ge::GetPrimaryFormat(x2->GetStorageFormat()) != Format::FORMAT_FRACTAL_NZ) {
        OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(
            opName, "x2", op::ToString(x2->GetStorageFormat()).GetString(),
            Ops::NN::FormatString("The format of %s must be %s", "x2", "FRACTAL_NZ").c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    // Handle empty tensors.
    if (x1->IsEmpty() || x2->IsEmpty()) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            opName, "x1, x2",
            Ops::NN::FormatString("%s, %s", op::ToString(x1->GetViewShape()).GetString(),
                                  op::ToString(x2->GetViewShape()).GetString())
                .c_str(),
            Ops::NN::FormatString("The shapes of %s cannot be %s", "x1, x2", "empty").c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    // Bias is not supported currently.
    if (bias != nullptr) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            opName, "bias", "not nullptr", Ops::NN::FormatString("The value of %s must be %s", "bias", "null").c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    // Build the matmul graph.
    const aclTensor* tqbmmOut = nullptr;
    tqbmmOut = BuildTransposeQuantBatchMatMulGraph(x1, x2, x1Scale, x2Scale, dtype, groupSize, permX1, permX2, permY,
                                                   batchSplitFactor, uniqueExecutor.get());
    CHECK_RET(tqbmmOut != nullptr, ACLNN_ERR_PARAM_INVALID);

    tqbmmOut = l0op::Cast(tqbmmOut, out->GetDataType(), uniqueExecutor.get());
    CHECK_RET(tqbmmOut != nullptr, ACLNN_ERR_PARAM_INVALID);
    auto viewCopyResult = l0op::ViewCopy(tqbmmOut, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_PARAM_INVALID);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnTransposeQuantBatchMatMulWeightNz(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                                   const aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnTransposeQuantBatchMatMulWeightNz);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
