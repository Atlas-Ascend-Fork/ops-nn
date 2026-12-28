/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_NN_QUANT_MATMUL_UTIL_H
#define OPS_NN_QUANT_MATMUL_UTIL_H

#include <algorithm>
#include <cinttypes>
#include <initializer_list>
#include <utility>

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "common/inc/op_host/op_const_def_nn.h"
#include "cube_util.h"
#include "matmul_util.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "log/log.h"
#include "matmul/common/op_host/log_format_util.h"

namespace Ops {
namespace NN {

constexpr uint32_t MATRIX_DIM_COUNT = 2U;
constexpr uint32_t MAX_MATRIX_RANK = 6U; // Up to four batch axes followed by two matrix axes.

inline bool GetQuantMatmulShapeSize(const op::Shape& shape, int64_t& size, const char* apiName, const char* tensorName,
                                    const char* shapeName)
{
    bool isEmpty = false;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        const int64_t dim = shape.GetDim(i);
        if (dim < 0) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(apiName, FormatString("%s.%s", tensorName, shapeName),
                                                  op::ToString(shape).GetString(),
                                                  FormatString("dimension[%zu]=%ld must be non-negative", i, dim));
            return false;
        }
        isEmpty = isEmpty || dim == 0;
    }
    size = isEmpty ? 0 : shape.GetShapeSize();
    if (size < 0) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(apiName, FormatString("%s.%s", tensorName, shapeName),
                                              op::ToString(shape).GetString(), "element count exceeds the int64 range");
        return false;
    }
    return true;
}

// Check the original descriptor in its own element units, before any unpacking or view replacement.
inline bool CheckQuantMatmulViewBounds(const aclTensor* tensor, const char* apiName = "QuantMatmul",
                                       const char* tensorName = "tensor")
{
    const auto& viewShape = tensor->GetViewShape();
    const auto& strides = tensor->GetViewStrides();
    const int64_t offset = tensor->GetViewOffset();
    if (strides.size() != viewShape.GetDimNum()) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            apiName, FormatString("%s.viewStrides", tensorName), op::ToString(strides).GetString(),
            FormatString("stride count %zu must equal view rank %zu", strides.size(), viewShape.GetDimNum()));
        return false;
    }
    if (offset < 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(apiName, FormatString("%s.viewOffset", tensorName),
                                              FormatString("%ld", offset), "view offset must be non-negative");
        return false;
    }
    int64_t viewSize = 0;
    int64_t storageSize = 0;
    if (!GetQuantMatmulShapeSize(viewShape, viewSize, apiName, tensorName, "viewShape") ||
        !GetQuantMatmulShapeSize(tensor->GetStorageShape(), storageSize, apiName, tensorName, "storageShape")) {
        return false;
    }
    if (viewSize != 0 && offset >= storageSize) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            apiName, FormatString("%s.viewOffset", tensorName), FormatString("%ld", offset),
            FormatString("a nonempty view requires offset < storage element count %ld", storageSize));
        return false;
    }
    // Subtract each axis' span from the available capacity. Broadcast and singleton axes consume no span.
    int64_t remaining = viewSize == 0 ? 0 : storageSize - 1 - offset;
    for (size_t i = 0; i < viewShape.GetDimNum(); ++i) {
        if (strides[i] < 0) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(apiName, FormatString("%s.viewStrides[%zu]", tensorName, i),
                                                  FormatString("%ld", strides[i]),
                                                  "negative strides are not supported");
            return false;
        }
        if (viewSize == 0 || viewShape.GetDim(i) == 1) {
            continue;
        }
        const int64_t extent = viewShape.GetDim(i) - 1;
        if (strides[i] > remaining / extent) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                apiName, FormatString("%s.viewStrides[%zu]", tensorName, i), FormatString("%ld", strides[i]),
                FormatString("view exceeds storage bounds: dimension[%zu]=%ld requires stride <= %ld; "
                             "remaining span=%ld, viewOffset=%ld, storage element count=%ld",
                             i, viewShape.GetDim(i), remaining / extent, remaining, offset, storageSize));
            return false;
        }
        remaining -= extent * strides[i];
    }
    return true;
}

inline bool CheckQuantMatmulTensorViews(const char* apiName,
                                        std::initializer_list<std::pair<const char*, const aclTensor*>> tensors)
{
    for (const auto& [name, tensor] : tensors) {
        if (tensor != nullptr && !CheckQuantMatmulViewBounds(tensor, apiName, name)) {
            return false;
        }
    }
    return true;
}

// Logical NZ matrix views can carry either PyTorch's logical batch strides or the padded physical ones.
// Check after CheckQuantMatmulViewBounds, which validates the ranks and both element counts.
inline bool CheckQuantMatmulNzBatchStrides(const aclTensor* tensor, const char* apiName = "QuantMatmul",
                                           const char* tensorName = "tensor")
{
    const auto& viewShape = tensor->GetViewShape();
    const auto& storage = tensor->GetStorageShape();
    const auto& strides = tensor->GetViewStrides();
    if (tensor->GetViewOffset() != 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(apiName, FormatString("%s.viewOffset", tensorName),
                                              FormatString("%ld", tensor->GetViewOffset()),
                                              "NZ weight requires a zero view offset");
        return false;
    }
    if (viewShape.GetDimNum() < MATRIX_DIM_COUNT) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(apiName, FormatString("%s.viewShape", tensorName),
                                              op::ToString(viewShape).GetString(),
                                              "NZ weight requires at least two matrix axes");
        return false;
    }
    if (storage.GetDimNum() != viewShape.GetDimNum() + MATRIX_DIM_COUNT) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(apiName, FormatString("%s.storageShape", tensorName),
                                              op::ToString(storage).GetString(),
                                              FormatString("NZ storage rank %zu must equal view rank %zu plus two",
                                                           storage.GetDimNum(), viewShape.GetDimNum()));
        return false;
    }
    int64_t logicalStride = viewShape.GetShapeSize();
    int64_t physicalStride = storage.GetShapeSize();
    bool logical = true;
    bool physical = true;
    for (size_t i = 0; i + MATRIX_DIM_COUNT < viewShape.GetDimNum(); ++i) {
        const int64_t dim = viewShape.GetDim(i);
        if (dim != storage.GetDim(i)) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                apiName, FormatString("%s.viewShape", tensorName), op::ToString(viewShape).GetString(),
                FormatString("NZ batch dimension[%zu]=%ld must equal storage dimension[%zu]=%ld", i, dim, i,
                             storage.GetDim(i)));
            return false;
        }
        if (dim <= 0) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(apiName, FormatString("%s.viewShape", tensorName),
                                                  op::ToString(viewShape).GetString(),
                                                  FormatString("NZ batch dimension[%zu]=%ld must be positive", i, dim));
            return false;
        }
        logicalStride /= dim;
        physicalStride /= dim;
        if (dim > 1) {
            logical = logical && strides[i] == logicalStride;
            physical = physical && strides[i] == physicalStride;
            if (!logical && !physical) {
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    apiName, FormatString("%s.viewStrides", tensorName), op::ToString(strides).GetString(),
                    FormatString(
                        "NZ batch strides must consistently use either logical or padded physical layout; "
                        "neither layout matches through batch axis %zu (stride=%ld, logical=%ld, physical=%ld)",
                        i, strides[i], logicalStride, physicalStride));
                return false;
            }
        }
    }
    return true;
}

inline const aclTensor* ContiguousMxScale(const aclTensor* scale, aclOpExecutor* executor)
{
    CHECK_RET(scale != nullptr && executor != nullptr, nullptr);
    if (scale->GetDataType() != op::DataType::DT_FLOAT8_E8M0 || op::IsContiguous(scale)) {
        return l0op::Contiguous(scale, executor);
    }

    // Contiguous may dispatch to kernels without E8M0 support. E8M0 and UINT8 are both
    // one byte: reinterpret the descriptor to copy the encoding without a numeric cast.
    // Build a UINT8 view backed by the original storage, then restore the logical
    // shape, strides and offset. Contiguous copies the logical view elements,
    // applying the view offset exactly once.
    auto byteView = executor->CreateView(scale, scale->GetStorageShape(), 0);
    CHECK_RET(byteView != nullptr, nullptr);
    byteView->SetViewShape(scale->GetViewShape());
    byteView->SetViewStrides(scale->GetViewStrides());
    byteView->SetViewOffset(scale->GetViewOffset());
    byteView->SetViewFormat(scale->GetViewFormat());
    byteView->SetStorageFormat(scale->GetStorageFormat());
    byteView->SetOriginalFormat(scale->GetOriginalFormat());
    byteView->SetOriginalShape(scale->GetViewShape());
    byteView->SetDataType(op::DataType::DT_UINT8);

    const auto contiguousBytes = l0op::Contiguous(byteView, executor);
    CHECK_RET(contiguousBytes != nullptr, nullptr);
    // Keep the descriptor captured by the copy task as UINT8; restore E8M0 on a new view.
    auto result = executor->CreateView(contiguousBytes, contiguousBytes->GetViewShape(),
                                       contiguousBytes->GetViewOffset());
    CHECK_RET(result != nullptr, nullptr);
    result->SetDataType(op::DataType::DT_FLOAT8_E8M0);
    return result;
}

inline bool IsNdCompatibleBaseFormat(op::Format format)
{
    using op::Format;
    const std::initializer_list<Format> supportedFormats = {
        Format::FORMAT_ND,    Format::FORMAT_NCHW,  Format::FORMAT_NHWC, Format::FORMAT_HWCN,
        Format::FORMAT_NCDHW, Format::FORMAT_NDHWC, Format::FORMAT_NCL};
    return std::find(supportedFormats.begin(), supportedFormats.end(), format) != supportedFormats.end();
}

namespace detail {
constexpr size_t VECTOR_SCALE_RANK = 1; // Per-tensor and per-channel scale vectors have no batch axes.

inline bool CanCollapseQuantMatmulScaleBatch(const aclTensor* tensor, const aclTensor* scale)
{
    if (scale == nullptr) {
        return true;
    }
    const auto scaleRank = scale->GetViewShape().GetDimNum();
    const auto scaleType = scale->GetDataType();
    const bool hasBlockAxis = scaleType == op::DataType::DT_FLOAT8_E8M0 || scaleType == DT_HIFLOAT4_SCALE;
    if (!IsNdCompatibleBaseFormat(scale->GetStorageFormat())) {
        return false;
    }
    if (scaleRank == VECTOR_SCALE_RANK && !hasBlockAxis) {
        return true;
    }
    const auto rank = tensor->GetViewShape().GetDimNum();
    // MX and HiF4 scales carry one trailing block axis in addition to the two matrix axes.
    // Private ScaleNZ storage and malformed scale batches keep their normal checks.
    const auto expectedScaleRank = hasBlockAxis ? rank + 1 : rank;
    if (scaleRank != expectedScaleRank) {
        return false;
    }
    for (size_t dim = 0; dim + MATRIX_DIM_COUNT < rank; ++dim) {
        if (scale->GetViewShape().GetDim(dim) != tensor->GetViewShape().GetDim(dim)) {
            return false;
        }
    }
    return true;
}

inline const aclTensor* CreateQuantMatmulBatchView(const aclTensor* tensor, const op::Shape& shape,
                                                   aclOpExecutor* executor)
{
    CHECK_RET(tensor != nullptr, nullptr);
    // Keep the offset in the view descriptor so Contiguous applies it only once.
    auto view = executor->CreateView(tensor, shape, tensor->GetStorageShape(), tensor->GetViewStrides(), 0);
    CHECK_RET(view != nullptr, nullptr);
    view->SetViewOffset(tensor->GetViewOffset());
    view->SetViewFormat(tensor->GetViewFormat());
    view->SetStorageFormat(tensor->GetStorageFormat());
    view->SetOriginalFormat(tensor->GetOriginalFormat());
    return view;
}

inline bool IsQuantMatmulInt4(op::DataType dtype)
{
    return dtype == op::DataType::DT_INT4 || dtype == op::DataType::DT_INT32;
}

inline bool IsQuantMatmulSameWidthPair(op::DataType x1DataType, op::DataType x2DataType)
{
    using op::DataType;
    const auto isFp8 = [](DataType dtype) {
        return dtype == DataType::DT_FLOAT8_E4M3FN || dtype == DataType::DT_FLOAT8_E5M2;
    };
    return (IsQuantMatmulInt4(x1DataType) && IsQuantMatmulInt4(x2DataType)) ||
           (isFp8(x1DataType) && isFp8(x2DataType)) ||
           (x1DataType == x2DataType && (x1DataType == DataType::DT_INT8 || x1DataType == DataType::DT_HIFLOAT8 ||
                                         x1DataType == DataType::DT_FLOAT4_E2M1));
}

inline bool CheckQuantMatmulMatrixSize(const aclTensor* tensor, const char* name, const char* apiName, size_t mnAxis,
                                       int64_t& mnDim)
{
    const auto& shape = tensor->GetViewShape();
    const size_t rank = shape.GetDimNum();
    const bool packed = tensor->GetDataType() == op::DataType::DT_INT32;
    constexpr int64_t INT4_NUMS_IN_INT32 = 8;
    int64_t elements = packed ? INT4_NUMS_IN_INT32 : 1;
    for (size_t i = 0; i < rank; ++i) {
        const int64_t dim = shape.GetDim(i);
        if (dim <= 0 || dim > INT32_MAX) {
            const bool isBatchDim = i + MATRIX_DIM_COUNT < rank;
            // The API allows zero for M and N. Empty tensors bypass this check.
            const int32_t minDim = i == mnAxis ? 0 : 1;
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                apiName, name, op::ToString(shape).GetString(),
                FormatString("%s dimension %zu must be in [%d, %d], but got %" PRId64, isBatchDim ? "batch" : "matrix",
                             i, minDim, INT32_MAX, dim));
            return false;
        }
        if (elements > INT64_MAX / dim) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                apiName, name, op::ToString(shape).GetString(),
                FormatString("the logical element count must not exceed %" PRId64 " (partial product=%" PRId64
                             ", dimension[%zu]=%" PRId64 "%s)",
                             INT64_MAX, elements, i, dim, packed ? ", 8 INT4 elements per INT32" : ""));
            return false;
        }
        elements *= dim;
    }
    mnDim = shape.GetDim(mnAxis);
    // ConvertTensorToInt4 expands the last axis after transposed views have been normalized.
    if (packed) {
        const size_t unpackAxis = rank - (IsTransposeLastTwoDims(tensor) ? MATRIX_DIM_COUNT : 1U);
        const int64_t packedDim = shape.GetDim(unpackAxis);
        if (packedDim > INT32_MAX / INT4_NUMS_IN_INT32) {
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                apiName, name, op::ToString(shape).GetString(),
                FormatString("dimension %zu must not exceed %d after INT4 unpacking, but got %" PRId64 " * %" PRId64,
                             unpackAxis, INT32_MAX, packedDim, INT4_NUMS_IN_INT32));
            return false;
        }
        if (unpackAxis == mnAxis) {
            mnDim *= INT4_NUMS_IN_INT32;
        }
    }
    return true;
}

} // namespace detail

// Check the original descriptors after view validation and before NZ conversion, batch collapse or INT4 unpacking.
inline bool CheckQuantMatmulTilingLimits(const aclTensor* x1, const aclTensor* x2, const aclTensor* x1Scale,
                                         bool transposeX1, bool transposeX2, const char* apiName)
{
    if (op::GetCurrentPlatformInfo().GetCurNpuArch() != Ops::Base::DAV_3510 ||
        !detail::IsQuantMatmulSameWidthPair(x1->GetDataType(), x2->GetDataType())) {
        return true;
    }
    const auto& x1ViewShape = x1->GetViewShape();
    const auto& x2ViewShape = x2->GetViewShape();
    const size_t x1Rank = x1ViewShape.GetDimNum();
    const size_t x2Rank = x2ViewShape.GetDimNum();
    // Preserve the existing per-interface handling of empty tensors and invalid ranks.
    if (x1Rank < MATRIX_DIM_COUNT || x2Rank < MATRIX_DIM_COUNT || x1->IsEmpty() || x2->IsEmpty()) {
        return true;
    }
    int64_t m = 0;
    int64_t n = 0;
    const size_t mAxis = x1Rank - (transposeX1 ? 1U : MATRIX_DIM_COUNT);
    const size_t nAxis = x2Rank - (transposeX2 ? MATRIX_DIM_COUNT : 1U);
    if (!detail::CheckQuantMatmulMatrixSize(x1, "x1", apiName, mAxis, m) ||
        !detail::CheckQuantMatmulMatrixSize(x2, "x2", apiName, nAxis, n)) {
        return false;
    }
    // Align batch axes from the right. CheckOutShape separately verifies the caller's output descriptor.
    int64_t batch = 1;
    for (size_t i = MATRIX_DIM_COUNT; i < std::max(x1Rank, x2Rank); ++i) {
        const int64_t x1BatchDim = i < x1Rank ? x1ViewShape.GetDim(x1Rank - 1 - i) : 1;
        const int64_t x2BatchDim = i < x2Rank ? x2ViewShape.GetDim(x2Rank - 1 - i) : 1;
        const int64_t dim = std::max(x1BatchDim, x2BatchDim);
        if (batch > UINT32_MAX / dim) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                apiName, "x1, x2",
                FormatString("%s, %s", op::ToString(x1ViewShape).GetString(), op::ToString(x2ViewShape).GetString()),
                FormatString("the broadcast batch size must not exceed %u"
                             " (partial product=%" PRId64 ", next dimension=%" PRId64 ")",
                             UINT32_MAX, batch, dim));
            return false;
        }
        batch *= dim;
    }
    if (n > INT64_MAX / m / batch) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            apiName, "out", FormatString("batch=%" PRId64 ", M=%" PRId64 ", N=%" PRId64, batch, m, n),
            FormatString("the output element count (batch * M * N) must not exceed %" PRId64, INT64_MAX));
        return false;
    }
    // INT4 without per-token scaling requires a 2D weight and fuses the activation batch into M.
    if (detail::IsQuantMatmulInt4(x1->GetDataType()) && x1Scale == nullptr && x2Rank == MATRIX_DIM_COUNT &&
        m > INT32_MAX / batch) {
        // The validated batch and M are bounded by UINT32_MAX and INT32_MAX, so their product fits in int64.
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            apiName, "x1", op::ToString(x1ViewShape).GetString(),
            FormatString("For INT4 inputs, when x1 has no per-token scale and x2 has rank %zu, "
                         "the fused dimension batch * M must not exceed %d, "
                         "but got batch=%" PRId64 ", M=%" PRId64 ", batch * M=%" PRId64,
                         x2Rank, INT32_MAX, batch, m, batch * m));
        return false;
    }
    return true;
}

struct QuantMatmulBatchShapes {
    op::Shape matrix;
    op::Shape scale;
};

// Return true when at least one batch axis can be folded. An empty scale shape reuses the original scale.
inline bool NeedCollapseQuantMatmulBroadcastBatch(const aclTensor* tensor, const aclTensor* other,
                                                  const aclTensor* scale, const aclTensor* out,
                                                  QuantMatmulBatchShapes& shapes)
{
    if (tensor == nullptr || other == nullptr || out == nullptr) {
        return false;
    }
    // Some tiling paths on other architectures require identical batch dimensions on both operands.
    if (!IsNpuArch3510Series()) {
        return false;
    }
    const auto& shape = tensor->GetViewShape();
    const auto& otherShape = other->GetViewShape();
    const auto& outShape = out->GetViewShape();
    const size_t rank = shape.GetDimNum();
    const size_t otherRank = otherShape.GetDimNum();
    const size_t outRank = outShape.GetDimNum();
    if (!IsNdCompatibleBaseFormat(tensor->GetStorageFormat()) || rank <= MATRIX_DIM_COUNT || rank > MAX_MATRIX_RANK ||
        otherRank < MATRIX_DIM_COUNT || otherRank > MAX_MATRIX_RANK || outRank != std::max(rank, otherRank)) {
        return false;
    }
    // A batched scale must match its matrix in batch rank and in the size of each batch axis.
    if (!detail::CanCollapseQuantMatmulScaleBatch(tensor, scale)) {
        return false;
    }
    // The matrix has batch axes here. The check above accepts only a null scale, a plain 1-D scale,
    // or a scale with matching leading batch axes. MX and HiF4 have three trailing scale axes.
    const bool hasScaleBatch = scale != nullptr && scale->GetViewShape().GetDimNum() > detail::VECTOR_SCALE_RANK;
    shapes.matrix = shape;
    shapes.scale = hasScaleBatch ? scale->GetViewShape() : op::Shape{};
    constexpr int64_t SINGLETON_BATCH_SIZE = 1;
    bool changed = false;
    for (size_t dim = 0; dim + MATRIX_DIM_COUNT < rank; ++dim) {
        const size_t outDim = outRank - rank + dim;
        // A zero stride maps every index on the expanded batch axis to the same stored slice.
        if (shape.GetDim(dim) <= SINGLETON_BATCH_SIZE || tensor->GetViewStrides()[dim] != 0 ||
            outDim < outRank - otherRank) {
            continue;
        }
        const size_t otherDim = outDim - (outRank - otherRank);
        // The other operand must retain this output batch after the collapse.
        if (otherShape.GetDim(otherDim) != shape.GetDim(dim) || other->GetViewStrides()[otherDim] == 0 ||
            outShape.GetDim(outDim) != shape.GetDim(dim) || (hasScaleBatch && scale->GetViewStrides()[dim] != 0)) {
            continue;
        }
        shapes.matrix.SetDim(dim, SINGLETON_BATCH_SIZE);
        if (hasScaleBatch) {
            shapes.scale.SetDim(dim, SINGLETON_BATCH_SIZE);
        }
        changed = true;
    }
    return changed;
}

inline bool CollapseQuantMatmulBroadcastBatch(const aclTensor*& tensor, const aclTensor*& scale,
                                              const QuantMatmulBatchShapes& shapes, aclOpExecutor* executor)
{
    const auto collapsedTensor = detail::CreateQuantMatmulBatchView(tensor, shapes.matrix, executor);
    CHECK_RET(collapsedTensor != nullptr, false);
    const aclTensor* collapsedScale = scale;
    if (shapes.scale.GetDimNum() != 0) {
        collapsedScale = detail::CreateQuantMatmulBatchView(scale, shapes.scale, executor);
        CHECK_RET(collapsedScale != nullptr, false);
    }
    // Replace the operands together after all required views have been created.
    tensor = collapsedTensor;
    scale = collapsedScale;
    return true;
}

} // namespace NN
} // namespace Ops

#endif // OPS_NN_QUANT_MATMUL_UTIL_H
