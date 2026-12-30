/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn_index_v2.h"

#include <algorithm>
#include <cstdint>
#include <vector>

#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "experimental_index_l0.h"
#include "op_common/op_host/util/op_const_def.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"

using namespace op;

namespace {
constexpr size_t MAX_DIM_LEN = 8;

const std::initializer_list<DataType> VALUE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT, DataType::DT_DOUBLE, DataType::DT_FLOAT16, DataType::DT_BF16,  DataType::DT_INT16,
    DataType::DT_INT32, DataType::DT_INT64,  DataType::DT_INT8,    DataType::DT_UINT8, DataType::DT_BOOL};

const std::initializer_list<DataType> INDEX_DTYPE_SUPPORT_LIST = {DataType::DT_INT64, DataType::DT_INT32,
                                                                  DataType::DT_BOOL};

bool CheckNotNull(const aclTensor* self, const aclTensorList* indices, const aclTensor* out)
{
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(indices, return false);
    OP_CHECK_NULL(out, return false);
    for (uint64_t i = 0; i < indices->Size(); ++i) {
        OP_CHECK_NULL((*indices)[i], return false);
    }
    return true;
}

bool CheckDtype(const aclTensor* self, const aclTensorList* indices, const aclTensor* out, bool is950)
{
    if (!is950 || self->GetDataType() != DataType::DT_COMPLEX64) {
        OP_CHECK_DTYPE_NOT_SUPPORT(self, VALUE_DTYPE_SUPPORT_LIST, return false);
    }
    OP_CHECK_DTYPE_NOT_MATCH(self, out->GetDataType(), return false);
    for (uint64_t i = 0; i < indices->Size(); ++i) {
        if ((*indices)[i]->GetViewShape().GetShapeSize() == 0) {
            continue;
        }
        OP_CHECK_DTYPE_NOT_SUPPORT((*indices)[i], INDEX_DTYPE_SUPPORT_LIST, return false);
    }
    return true;
}

bool HasBoolIndex(const aclTensorList* indices)
{
    for (uint64_t i = 0; i < indices->Size(); ++i) {
        if ((*indices)[i]->GetDataType() == DataType::DT_BOOL) {
            return true;
        }
    }
    return false;
}

bool IsScalarSelfWithSingleIndex(const aclTensor* self, const aclTensorList* indices)
{
    return self->GetViewShape().GetDimNum() == 0 && indices->Size() == 1;
}

bool HasIndicesBeyondSelfRank(const aclTensor* self, const aclTensorList* indices)
{
    return indices->Size() > self->GetViewShape().GetDimNum();
}

bool CheckFormat(const aclTensor* self, const aclTensorList* indices, const aclTensor* out)
{
    if (IsPrivateFormat(self->GetStorageFormat()) || IsPrivateFormat(out->GetStorageFormat())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Index does not support private format for self or out.");
        return false;
    }
    for (uint64_t i = 0; i < indices->Size(); ++i) {
        if (IsPrivateFormat((*indices)[i]->GetStorageFormat())) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Index does not support private format for indices.");
            return false;
        }
    }
    return true;
}

template <typename Indices>
bool BroadcastShape(const Indices& indices, size_t count, ShapeVector& indexShape)
{
    size_t maxRank = 0;
    for (uint64_t i = 0; i < count; ++i) {
        maxRank = std::max(maxRank, indices[i]->GetViewShape().GetDimNum());
    }
    if (maxRank > MAX_DIM_LEN) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "indices rank must be <= %zu.", MAX_DIM_LEN);
        return false;
    }
    indexShape.assign(maxRank, 1);
    for (uint64_t tensorIdx = 0; tensorIdx < count; ++tensorIdx) {
        const auto& shape = indices[tensorIdx]->GetViewShape();
        for (size_t i = 0; i < maxRank; ++i) {
            int64_t srcIdx = static_cast<int64_t>(shape.GetDimNum()) - static_cast<int64_t>(maxRank - i);
            int64_t dim = srcIdx < 0 ? 1 : shape.GetDim(static_cast<size_t>(srcIdx));
            if (dim <= 0) {
                OP_LOGE(ACLNN_ERR_PARAM_INVALID, "indices shape dimension must be positive, but got %ld.", dim);
                return false;
            }
            if (indexShape[i] != 1 && dim != 1 && indexShape[i] != dim) {
                OP_LOGE(ACLNN_ERR_PARAM_INVALID, "indices shapes can not broadcast.");
                return false;
            }
            indexShape[i] = std::max(indexShape[i], dim);
        }
    }
    return true;
}

bool InferOutputShape(const aclTensor* self, const aclTensorList* indices, Shape& outputShape)
{
    if (self->GetViewShape().GetDimNum() > MAX_DIM_LEN || indices->Size() == 0 ||
        indices->Size() > self->GetViewShape().GetDimNum()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "self rank must be <= %zu and indices size must be in [1, self rank].",
                MAX_DIM_LEN);
        return false;
    }
    ShapeVector indexShape;
    if (!BroadcastShape(*indices, indices->Size(), indexShape)) {
        return false;
    }
    ShapeVector outShape;
    for (size_t i = 0; i < indexShape.size(); ++i) {
        outShape.emplace_back(indexShape[i]);
    }
    for (size_t i = static_cast<size_t>(indices->Size()); i < self->GetViewShape().GetDimNum(); ++i) {
        outShape.emplace_back(self->GetViewShape().GetDim(i));
    }
    if (outShape.size() > MAX_DIM_LEN) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "output rank must be <= %zu, but got %zu. selfRank=%zu, indicesSize=%lu, broadcastIndexRank=%zu.",
                MAX_DIM_LEN, outShape.size(), self->GetViewShape().GetDimNum(), indices->Size(), indexShape.size());
        return false;
    }
    outputShape.SetDimNum(outShape.size());
    for (size_t i = 0; i < outShape.size(); ++i) {
        outputShape.SetDim(i, outShape[i]);
    }
    return true;
}

bool ShapeEqual(const Shape& lhs, const Shape& rhs)
{
    if (lhs.GetDimNum() != rhs.GetDimNum()) {
        return false;
    }
    for (size_t i = 0; i < lhs.GetDimNum(); ++i) {
        if (lhs.GetDim(i) != rhs.GetDim(i)) {
            return false;
        }
    }
    return true;
}

bool MakeIndexedMetadata(const aclTensor* self, const aclTensorList* indices, aclOpExecutor* executor,
                         const aclTensor** indexedSizesTensor, const aclTensor** indexedStridesTensor)
{
    std::vector<int64_t> indexedSizes(self->GetViewShape().GetDimNum(), 0);
    for (uint64_t i = 0; i < indices->Size(); ++i) {
        indexedSizes[static_cast<size_t>(i)] = 1;
    }

    std::vector<int64_t> indexedStrides(self->GetViewShape().GetDimNum(), 1);
    int64_t running = 1;
    for (int64_t i = static_cast<int64_t>(self->GetViewShape().GetDimNum()) - 1; i >= 0; --i) {
        indexedStrides[static_cast<size_t>(i)] = running;
        running *= self->GetViewShape().GetDim(static_cast<size_t>(i));
    }

    auto sizesArray = executor->AllocIntArray(indexedSizes.data(), indexedSizes.size());
    auto stridesArray = executor->AllocIntArray(indexedStrides.data(), indexedStrides.size());
    OP_CHECK(sizesArray != nullptr && stridesArray != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Index alloc metadata int arrays failed."), return false);
    *indexedSizesTensor = executor->ConvertToTensor(sizesArray, ToOpDataType(ACL_INT64));
    *indexedStridesTensor = executor->ConvertToTensor(stridesArray, ToOpDataType(ACL_INT64));
    OP_CHECK(*indexedSizesTensor != nullptr && *indexedStridesTensor != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Index convert metadata tensors failed."), return false);
    return true;
}

bool MakeMaskMetadata(const aclTensor* out, const std::vector<int64_t>& indexedSizes, aclOpExecutor* executor,
                      const aclTensor** indexedSizesTensor, const aclTensor** indexedStridesTensor)
{
    std::vector<int64_t> outputShape(out->GetViewShape().GetDimNum(), 1);
    for (size_t i = 0; i < out->GetViewShape().GetDimNum(); ++i) {
        outputShape[i] = out->GetViewShape().GetDim(i);
    }

    auto sizesArray = executor->AllocIntArray(indexedSizes.data(), indexedSizes.size());
    auto stridesArray = executor->AllocIntArray(outputShape.data(), outputShape.size());
    OP_CHECK(sizesArray != nullptr && stridesArray != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Index mask alloc metadata int arrays failed."), return false);
    *indexedSizesTensor = executor->ConvertToTensor(sizesArray, ToOpDataType(ACL_INT64));
    *indexedStridesTensor = executor->ConvertToTensor(stridesArray, ToOpDataType(ACL_INT64));
    OP_CHECK(*indexedSizesTensor != nullptr && *indexedStridesTensor != nullptr,
             OP_LOGE(ACLNN_ERR_INNER_NULLPTR, "Index mask convert metadata tensors failed."), return false);
    return true;
}

aclnnStatus CheckParams(const aclTensor* self, const aclTensorList* indices, const aclTensor* out, Shape& outputShape,
                        bool is950)
{
    CHECK_RET(CheckNotNull(self, indices, out), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckDtype(self, indices, out, is950), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckFormat(self, indices, out), ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_MAX_DIM(self, MAX_DIM_LEN, return ACLNN_ERR_PARAM_INVALID);
    if (is950) {
        OP_CHECK(self->GetViewShape().GetDimNum() != 0,
                 OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Index on Ascend 950 requires self rank >= 1, but got 0."),
                 return ACLNN_ERR_PARAM_INVALID);
        OP_CHECK_MAX_DIM(out, MAX_DIM_LEN, return ACLNN_ERR_PARAM_INVALID);
    }
    for (uint64_t i = 0; i < indices->Size(); ++i) {
        OP_CHECK_MAX_DIM((*indices)[i], MAX_DIM_LEN, return ACLNN_ERR_PARAM_INVALID);
    }
    if (self->IsEmpty() || out->IsEmpty()) {
        outputShape = out->GetViewShape();
        return ACLNN_SUCCESS;
    }
    if (IsScalarSelfWithSingleIndex(self, indices)) {
        outputShape = out->GetViewShape();
        return ACLNN_SUCCESS;
    }
    if (is950 || HasBoolIndex(indices) || HasIndicesBeyondSelfRank(self, indices)) {
        return ACLNN_SUCCESS;
    }
    CHECK_RET(InferOutputShape(self, indices, outputShape), ACLNN_ERR_PARAM_INVALID);
    if (!ShapeEqual(outputShape, out->GetViewShape())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "out shape must match inferred Index output shape.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

constexpr size_t DIM_BOUND_NON_CONTIGUOUS = 4;
const std::initializer_list<DataType> AICORE_TYPES_950 = {
    DataType::DT_FLOAT, DataType::DT_FLOAT16, DataType::DT_INT64, DataType::DT_INT32,    DataType::DT_BOOL,
    DataType::DT_INT8,  DataType::DT_UINT8,   DataType::DT_BF16,  DataType::DT_COMPLEX64};

struct IndexInputs950 {
    std::vector<int64_t> mask;
    std::vector<const aclTensor*> tensors;
    bool useAiCore = false;
    bool useViews = false;
    bool mixedIndices = false;
};

bool CheckIndexedShape950(const aclTensor* self, const IndexInputs950& inputs, const aclTensor* out)
{
    ShapeVector replacement;
    if (!BroadcastShape(inputs.tensors, inputs.tensors.size(), replacement)) {
        return false;
    }
    const auto& mask = inputs.mask;
    const auto first = std::find(mask.begin(), mask.end(), 1);
    const auto last = std::find(mask.rbegin(), mask.rend(), 1).base();
    // Separated indexed axes move the broadcast dimensions to the front.
    const size_t insertAt = std::find(first, last, 0) == last ? first - mask.begin() : 0;
    const auto& shape = out->GetViewShape();
    size_t pos = 0;
    for (size_t axis = 0; axis < self->GetViewShape().GetDimNum(); ++axis) {
        if (axis == insertAt) {
            for (auto dim : replacement) {
                if (pos >= shape.GetDimNum() || shape.GetDim(pos++) != dim) {
                    return false;
                }
            }
        }
        if (axis >= mask.size() || mask[axis] == 0) {
            if (pos >= shape.GetDimNum() || shape.GetDim(pos++) != self->GetViewShape().GetDim(axis)) {
                return false;
            }
        }
    }
    return pos == shape.GetDimNum();
}

aclnnStatus CollectIndices950(const aclTensor* self, const aclTensorList* indices, const aclTensor* out,
                              IndexInputs950& inputs)
{
    const size_t rank = self->GetViewShape().GetDimNum();
    size_t maxRank = 0;
    bool hasView = !IsContiguous(self);
    bool hasBool = false;
    inputs.mask.reserve(indices->Size());
    inputs.tensors.reserve(indices->Size());
    for (uint64_t i = 0; i < indices->Size(); ++i) {
        const auto* index = (*indices)[i];
        const bool defined = index->GetViewShape().GetShapeSize() != 0;
        inputs.mask.push_back(defined ? 1 : 0);
        if (!defined) {
            continue;
        }
        if (!inputs.tensors.empty()) {
            inputs.mixedIndices |= index->GetDataType() != inputs.tensors.front()->GetDataType();
        }
        maxRank = std::max(maxRank, index->GetViewShape().GetDimNum());
        hasBool |= index->GetDataType() == DataType::DT_BOOL;
        hasView |= !IsContiguous(index);
        inputs.tensors.push_back(index);
    }
    if (inputs.tensors.empty()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Index requires at least one non-empty index tensor.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const size_t expectedRank = maxRank + rank - inputs.tensors.size();
    if (expectedRank > MAX_DIM_LEN) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "Index output rank %zu exceeds maximum %zu (selfRank=%zu, maxIndexRank=%zu, indexCount=%zu).",
                expectedRank, MAX_DIM_LEN, rank, maxRank, inputs.tensors.size());
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!hasBool && !CheckIndexedShape950(self, inputs, out)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Index out shape does not match inferred indexed output shape.");
        return ACLNN_ERR_PARAM_INVALID;
    }
    inputs.useAiCore = !hasBool && CheckType(self->GetDataType(), AICORE_TYPES_950);
    size_t tailSize = 1;
    for (size_t i = inputs.mask.size(); i < rank; ++i) {
        const int64_t dim = self->GetViewShape().GetDim(i);
        if (dim <= 0 || tailSize > SIZE_MAX / static_cast<size_t>(dim)) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "Index trailing self dim[%zu]=%ld is non-positive or overflows tailSize=%zu.", i, dim, tailSize);
            return ACLNN_ERR_PARAM_INVALID;
        }
        tailSize *= static_cast<size_t>(dim);
    }
    // Both view kernels dispatch only index ranks one through four.
    inputs.useViews = inputs.useAiCore && hasView && inputs.tensors.size() > 1 && rank <= DIM_BOUND_NON_CONTIGUOUS &&
                      inputs.mask.size() <= DIM_BOUND_NON_CONTIGUOUS && maxRank > 0 &&
                      maxRank <= DIM_BOUND_NON_CONTIGUOUS;
    return ACLNN_SUCCESS;
}

const aclTensor* PrepareSelf950(const aclTensor* self, bool useViews, aclOpExecutor* executor)
{
    if (useViews) {
        return executor->CreateView(self, self->GetViewShape(), self->GetStorageShape(), self->GetViewStrides(),
                                    self->GetViewOffset());
    }
    auto contiguous = l0op::Contiguous(self, executor);
    CHECK_RET(contiguous != nullptr, nullptr);
    // A no-copy contiguous view may already have subtracted its offset from the storage shape.
    const auto& storageShape = contiguous->GetStorage() == self->GetStorage() ? self->GetStorageShape() :
                                                                                contiguous->GetStorageShape();
    return executor->CreateView(contiguous, contiguous->GetViewShape(), storageShape, contiguous->GetViewStrides(),
                                contiguous->GetViewOffset());
}

aclTensor* CreateEqualWidthView(const aclTensor* tensor, DataType dtype, aclOpExecutor* executor)
{
    auto view = executor->CreateView(tensor, tensor->GetViewShape(), tensor->GetStorageShape(),
                                     tensor->GetViewStrides(), tensor->GetViewOffset());
    CHECK_RET(view != nullptr, nullptr);
    view->SetDataType(dtype);
    return view;
}

const aclTensor* LaunchIndex950(const aclTensor* self, const aclTensor* out, IndexInputs950& inputs,
                                aclOpExecutor* executor)
{
    for (auto& index : inputs.tensors) {
        // The kernel uses a single DTYPE_INDICES for the dynamic input list.
        if (inputs.useAiCore && inputs.mixedIndices && index->GetDataType() == DataType::DT_INT32) {
            index = l0op::Contiguous(index, executor);
            CHECK_RET(index != nullptr, nullptr);
            index = l0op::Cast(index, DataType::DT_INT64, executor);
        } else if (inputs.useViews) {
            index = executor->CreateView(index, index->GetViewShape(), index->GetStorageShape(),
                                         index->GetViewStrides(), index->GetViewOffset());
        } else {
            index = l0op::Contiguous(index, executor);
        }
        CHECK_RET(index != nullptr, nullptr);
    }
    auto list = executor->AllocTensorList(inputs.tensors.data(), inputs.tensors.size());
    CHECK_RET(list != nullptr, nullptr);
    const aclTensor* sizes = nullptr;
    const aclTensor* strides = nullptr;
    CHECK_RET(MakeMaskMetadata(out, inputs.mask, executor, &sizes, &strides), nullptr);
    auto x = PrepareSelf950(self, inputs.useViews, executor);
    CHECK_RET(x != nullptr, nullptr);
    if (inputs.useAiCore) {
        return l0op::Index(x, sizes, strides, out->GetViewShape(), list, executor);
    }
    if (x->GetDataType() == DataType::DT_COMPLEX64) {
        // The AICPU implementation can copy each complex value as one INT64 without conversion.
        auto bits = CreateEqualWidthView(x, DataType::DT_INT64, executor);
        CHECK_RET(bits != nullptr, nullptr);
        auto result = l0op::IndexAiCpu(bits, sizes, strides, out->GetViewShape(), list, executor);
        CHECK_RET(result != nullptr, nullptr);
        return CreateEqualWidthView(result, DataType::DT_COMPLEX64, executor);
    }
    return l0op::IndexAiCpu(x, sizes, strides, out->GetViewShape(), list, executor);
}
} // namespace

extern "C" {
aclnnStatus aclnnIndexGetWorkspaceSize(const aclTensor* self, const aclTensorList* indices, aclTensor* out,
                                       uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnIndex, DFX_IN(self, indices), DFX_OUT(out));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    Shape outputShape;
    const bool is950 = GetCurrentPlatformInfo().GetCurNpuArch() == Ops::Base::DAV_3510;
    auto ret = CheckParams(self, indices, out, outputShape, is950);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    const bool hasBoolIndex = !is950 && HasBoolIndex(indices);
    const bool indicesBeyondSelfRank = HasIndicesBeyondSelfRank(self, indices);
    if (hasBoolIndex || indicesBeyondSelfRank) {
        outputShape = out->GetViewShape();
    }
    if (indicesBeyondSelfRank) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }
    if (self->IsEmpty() || out->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    if (is950) {
        IndexInputs950 inputs;
        ret = CollectIndices950(self, indices, out, inputs);
        CHECK_RET(ret == ACLNN_SUCCESS, ret);
        auto result = LaunchIndex950(self, out, inputs, uniqueExecutor.get());
        CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto viewCopyResult = l0op::ViewCopy(result, out, uniqueExecutor.get());
        CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto selfContiguous = l0op::Contiguous(self, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    std::vector<const aclTensor*> indexTensors;
    indexTensors.reserve(indices->Size());
    for (uint64_t i = 0; i < indices->Size(); ++i) {
        auto indexContiguous = l0op::Contiguous((*indices)[i], uniqueExecutor.get());
        CHECK_RET(indexContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
        indexTensors.emplace_back(indexContiguous);
    }
    auto indicesList = uniqueExecutor->AllocTensorList(indexTensors.data(), indexTensors.size());
    CHECK_RET(indicesList != nullptr, ACLNN_ERR_INNER_NULLPTR);

    if (IsScalarSelfWithSingleIndex(selfContiguous, indicesList)) {
        auto viewCopyResult = l0op::ViewCopy(selfContiguous, out, uniqueExecutor.get());
        CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    const aclTensor* indexedSizes = nullptr;
    const aclTensor* indexedStrides = nullptr;
    if (hasBoolIndex || indicesBeyondSelfRank) {
        CHECK_RET(MakeMaskMetadata(out, std::vector<int64_t>(indicesList->Size(), 1), uniqueExecutor.get(),
                                   &indexedSizes, &indexedStrides),
                  ACLNN_ERR_INNER_NULLPTR);
    } else {
        CHECK_RET(
            MakeIndexedMetadata(selfContiguous, indicesList, uniqueExecutor.get(), &indexedSizes, &indexedStrides),
            ACLNN_ERR_INNER_NULLPTR);
    }

    const aclTensor* indexOut = (hasBoolIndex || indicesBeyondSelfRank) ?
                                    l0op::IndexAiCpu(selfContiguous, indexedSizes, indexedStrides, outputShape,
                                                     indicesList, uniqueExecutor.get()) :
                                    l0op::IndexAiCore(selfContiguous, indexedSizes, indexedStrides, outputShape,
                                                      indicesList, uniqueExecutor.get());
    CHECK_RET(indexOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyResult = l0op::ViewCopy(indexOut, out, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnIndex(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, const aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnIndex);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
}
