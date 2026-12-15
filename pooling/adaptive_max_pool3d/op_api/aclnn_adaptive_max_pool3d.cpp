/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "adaptive_max_pool3d.h"
#include "pooling/common/op_api/max_pool3d_with_argmax_v2.h"
#include "level0/unsqueeze.h"
#include "level0/squeeze.h"
#include "aclnn_kernels/transdata.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/reshape.h"
#include "opdev/common_types.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "op_common/log/log.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "level0/reduce_mean.h"
#include "aclnn_kernels/transpose.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/reshape.h"
#include "aclnn_adaptive_max_pool3d.h"
#include "op_api/aclnn_util_nn.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

static const int64_t INDEX_DIM0 = 0;
static const int64_t INDEX_DIM1 = 1;
static const int64_t INDEX_DIM2 = 2;
static const int64_t INDEX_DIM3 = 3;
static const int64_t INDEX_DIM4 = 4;
static const int64_t CDHW_SHAPE_SIZE = 4;
static const int64_t NCDHW_SHAPE_SIZE = 5;
static const int64_t OUTPUT_SIZE_NONE = 0;
static const int64_t OUTPUT_SIZE_ONE = 1;
static const int64_t OUTPUT_SIZE_THREE = 3;
static const int64_t DHW_DIMS = 3;
const int64_t MAX_INT32 = 2147483647;
const int W_DIM = -1;
const int H_DIM = -2;
const int D_DIM = -3;
static const std::initializer_list<op::DataType> dtypeSupportList = {op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16,
                                                                     op::DataType::DT_BF16};
static const std::initializer_list<op::DataType> indicesSupportList = {op::DataType::DT_INT32};
static const std::initializer_list<op::DataType> indicesDavSupportList = {op::DataType::DT_INT32,
                                                                          op::DataType::DT_INT64};
static const std::initializer_list<op::DataType> nullSupportList = {};
static inline bool CheckNotNull(const aclTensor* self, const aclIntArray* outputSize, const aclTensor* out,
                                const aclTensor* indices)
{
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(outputSize, return false);
    OP_CHECK_NULL(out, return false);
    OP_CHECK_NULL(indices, return false);
    return true;
}

// 校验输入Tensor维度，AdaptiveMaxPool3d支持4维或5维
static bool CheckInputOutputDims(const aclTensor* self, const aclTensor* out, const aclTensor* indices)
{
    auto inputShape = self->GetViewShape();
    auto outputShape = out->GetViewShape();
    auto indicesShape = indices->GetViewShape();
    size_t inputDimNum = inputShape.GetDimNum();
    size_t outputDimNum = outputShape.GetDimNum();
    size_t indicesDimNum = indicesShape.GetDimNum();
    if (inputDimNum != static_cast<size_t>(NCDHW_SHAPE_SIZE) && inputDimNum != static_cast<size_t>(CDHW_SHAPE_SIZE)) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON("aclnnAdaptiveMaxPool3d", "self", std::to_string(inputDimNum).c_str(),
                                                 "self dims must be 5 or 4");
        return false;
    }
    if (outputDimNum != static_cast<size_t>(NCDHW_SHAPE_SIZE) && outputDimNum != static_cast<size_t>(CDHW_SHAPE_SIZE)) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON("aclnnAdaptiveMaxPool3d", "out", std::to_string(outputDimNum).c_str(),
                                                 "out dims must be 5 or 4");
        return false;
    }
    if (indicesDimNum != static_cast<size_t>(NCDHW_SHAPE_SIZE) &&
        indicesDimNum != static_cast<size_t>(CDHW_SHAPE_SIZE)) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON("aclnnAdaptiveMaxPool3d", "indices",
                                                 std::to_string(indicesDimNum).c_str(), "indices dims must be 5 or 4");
        return false;
    }
    return true;
}

static inline const std::initializer_list<DataType>& GetDtypeSupportList()
{
    if (GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910B ||
        GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910_93 || Ops::NN::AclnnUtil::IsRegbase()) {
        return dtypeSupportList;
    }
    return nullSupportList;
}

static inline bool CheckDtypeValid(const aclTensor* self, const aclTensor* out, const aclTensor* indices)
{
    const auto& supportList = GetDtypeSupportList();
    OP_CHECK_DTYPE_NOT_SUPPORT(self, supportList, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(out, supportList, return false);
    if (Ops::NN::AclnnUtil::IsRegbase()) {
        OP_CHECK_DTYPE_NOT_SUPPORT(indices, indicesDavSupportList, return false);
    } else {
        OP_CHECK_DTYPE_NOT_SUPPORT(indices, indicesSupportList, return false);
    }
    return true;
}

// 校验输入输出格式
static inline bool CheckFormat(const aclTensor* self, const aclTensor* out)
{
    if (Ops::NN::AclnnUtil::IsRegbase()) {
        if (self->GetStorageFormat() != ge::FORMAT_NCDHW && self->GetStorageFormat() != ge::FORMAT_NCHW &&
            self->GetStorageFormat() != ge::FORMAT_ND) {
            OP_LOGE_FOR_INVALID_FORMAT("aclnnAdaptiveMaxPool3d", "self",
                                       op::ToString(self->GetStorageFormat()).GetString(), "NCDHW, NCHW or ND");
            return false;
        }
    } else {
        if (self->GetStorageFormat() != ge::FORMAT_NCDHW && self->GetStorageFormat() != ge::FORMAT_NCHW) {
            OP_LOGE_FOR_INVALID_FORMAT("aclnnAdaptiveMaxPool3d", "self",
                                       op::ToString(self->GetStorageFormat()).GetString(), "NCDHW or NCHW");
            return false;
        }
    }

    if (self->GetStorageFormat() != out->GetStorageFormat()) {
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON("aclnnAdaptiveMaxPool3d", "self and out",
                                                (std::string(op::ToString(self->GetStorageFormat()).GetString()) +
                                                 " and " + op::ToString(out->GetStorageFormat()).GetString())
                                                    .c_str(),
                                                "format of input and out must be equal");
        return false;
    }
    return true;
}

static bool CheckOutputSize4DAV3510(uint64_t size, const aclIntArray* outputSize, const op::Shape& selfShape,
                                    const op::Shape& outputShape, size_t offset)
{
    for (size_t i = 0; i < OUTPUT_SIZE_THREE; ++i) {
        if (size == static_cast<uint64_t>(OUTPUT_SIZE_THREE)) {
            if ((*outputSize)[i] != outputShape.GetDim(i + offset)) {
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    "aclnnAdaptiveMaxPool3d", "outShape", std::to_string(outputShape.GetDim(i + offset)).c_str(),
                    ("outShape[" + std::to_string(i + offset) + "] must match outputSize[" + std::to_string(i) + "] (" +
                     std::to_string((*outputSize)[i]) + ")")
                        .c_str());
                return false;
            }
        } else if (size == static_cast<uint64_t>(OUTPUT_SIZE_ONE)) {
            if ((*outputSize)[0] != outputShape.GetDim(i + offset)) {
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    "aclnnAdaptiveMaxPool3d", "outShape", std::to_string(outputShape.GetDim(i + offset)).c_str(),
                    ("outShape[" + std::to_string(i + offset) + "] must match outputSize[" + std::to_string(i) + "] (" +
                     std::to_string((*outputSize)[i]) + ")")
                        .c_str());
                return false;
            }
        } else if (size == static_cast<uint64_t>(OUTPUT_SIZE_NONE)) {
            if (selfShape.GetDim(i + offset) != outputShape.GetDim(i + offset)) {
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    "aclnnAdaptiveMaxPool3d", "outShape", std::to_string(outputShape.GetDim(i + offset)).c_str(),
                    ("outShape[" + std::to_string(i + offset) + "] must match outputSize[0] (" +
                     std::to_string((*outputSize)[0]) + ")")
                        .c_str());
                return false;
            }
        }
    }
    return true;
}

static bool CheckOutShape(const aclTensor* self, const aclIntArray* outputSize, const aclTensor* out,
                          const aclTensor* indices)
{
    uint64_t size = outputSize->Size();
    if (Ops::NN::AclnnUtil::IsRegbase()) {
        if (size != static_cast<uint64_t>(OUTPUT_SIZE_NONE) && size != static_cast<uint64_t>(OUTPUT_SIZE_ONE) &&
            size != static_cast<uint64_t>(OUTPUT_SIZE_THREE)) {
            OP_LOGE_FOR_INVALID_LISTSIZE("aclnnAdaptiveMaxPool3d", "outputSize", std::to_string(size).c_str(),
                                         "0, 1 or 3");
            return false;
        }
    } else {
        if (size != static_cast<uint64_t>(OUTPUT_SIZE_THREE)) {
            OP_LOGE_FOR_INVALID_LISTSIZE("aclnnAdaptiveMaxPool3d", "outputSize", std::to_string(size).c_str(), "3");
            return false;
        }
    }
    auto selfShape = self->GetViewShape();
    auto outputShape = out->GetViewShape();
    auto indicesShape = indices->GetViewShape();
    size_t outputDimNum = outputShape.GetDimNum();
    size_t offset = outputDimNum == static_cast<size_t>(CDHW_SHAPE_SIZE) ? 1UL : 2UL;
    // 检查输入self shape与output shape的前2维是否一致
    for (size_t i = 0; i < offset; ++i) {
        if (selfShape.GetDim(i) != outputShape.GetDim(i)) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnAdaptiveMaxPool3d", "outShape",
                                                  std::to_string(outputShape.GetDim(i)).c_str(),
                                                  ("outShape[" + std::to_string(i) + "] must match selfShape (" +
                                                   std::to_string(selfShape.GetDim(i)) + ")")
                                                      .c_str());
            return false;
        }
    }
    // 检查输出的output size与output tensor shape是否一致
    if (Ops::NN::AclnnUtil::IsRegbase()) {
        if (!CheckOutputSize4DAV3510(size, outputSize, selfShape, outputShape, offset)) {
            return false;
        }
    } else {
        for (size_t i = 0; i < size; ++i) {
            if ((*outputSize)[i] != outputShape.GetDim(i + offset)) {
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    "aclnnAdaptiveMaxPool3d", "outShape", std::to_string(outputShape.GetDim(i + offset)).c_str(),
                    ("outShape[" + std::to_string(i + offset) + "] must match selfShape[" + std::to_string(i + offset) +
                     "] (" + std::to_string(selfShape.GetDim(i + offset)) + ")")
                        .c_str());
                return false;
            }
        }
    }
    // 检查output shape 与indices shape是否一致
    for (size_t i = 0; i < size; ++i) {
        if (indicesShape.GetDim(i) != outputShape.GetDim(i)) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnAdaptiveMaxPool3d", "outShape",
                                                  std::to_string(outputShape.GetDim(i)).c_str(),
                                                  ("outShape[" + std::to_string(i) + "] must match indicesShape (" +
                                                   std::to_string(indicesShape.GetDim(i)) + ")")
                                                      .c_str());
            return false;
        }
    }
    return true;
}

static inline bool checkDtypeSame(const aclTensor* self, const aclTensor* out)
{
    OP_CHECK_DTYPE_NOT_SAME(self, out, return false);
    return true;
}

static inline bool checkPlatformValid()
{
    return (GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910B ||
            GetCurrentPlatformInfo().GetSocVersion() == SocVersion::ASCEND910_93 || Ops::NN::AclnnUtil::IsRegbase());
}

static bool checkExceptiveValue(const aclTensor* self, const aclIntArray* outputSize, const aclTensor* indices)
{
    // self 在非第一维度上的size小于1 ?
    auto selfShape = self->GetViewShape();
    size_t selfDimNum = selfShape.GetDimNum();
    for (size_t i = INDEX_DIM1; i < selfDimNum; i++) {
        if (selfShape[i] < 1) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                "aclnnAdaptiveMaxPool3d", "selfShape", std::to_string(selfShape[i]).c_str(),
                ("selfShape[" + std::to_string(i) + "] must be greater than or equal to 1").c_str());
            return false;
        }
    }

    auto selfDimW = selfShape.GetDim(selfDimNum + W_DIM);
    auto selfDimH = selfShape.GetDim(selfDimNum + H_DIM);
    auto selfDimD = selfShape.GetDim(selfDimNum + D_DIM);

    auto selfSize = selfDimW * selfDimH * selfDimD;

    if (Ops::NN::AclnnUtil::IsRegbase()) {
        if (indices->GetDataType() == op::DataType::DT_INT32) {
            OP_CHECK((selfSize <= MAX_INT32),
                     OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnAdaptiveMaxPool3d", "self size",
                                                           std::to_string(selfSize).c_str(),
                                                           ("self size must not exceed MAX_INT32 (" +
                                                            std::to_string(MAX_INT32) + ") when indices dtype is int32")
                                                               .c_str()),
                     return false);
        }
    } else {
        OP_CHECK((selfSize <= MAX_INT32),
                 OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                     "aclnnAdaptiveMaxPool3d", "self size", std::to_string(selfSize).c_str(),
                     ("self size must be less than or equal to 2^31 - 1 (" + std::to_string(MAX_INT32) + ")").c_str()),
                 return false);
    }

    // outputSize中元素值小于0
    for (size_t i = 0; i < outputSize->Size(); i++) {
        if ((*outputSize)[i] < 1) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                "aclnnAdaptiveMaxPool3d", "outputSize", std::to_string((*outputSize)[i]).c_str(),
                ("outputSize[" + std::to_string(i) + "] must be greater than or equal to 1").c_str());
            return false;
        }
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensor* self, const aclIntArray* outputSize, const aclTensor* out,
                               const aclTensor* indices)
{
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull(self, outputSize, out, indices), ACLNN_ERR_PARAM_NULLPTR);
    // 2. 校验输入tensor维度/校验是否为空tensor
    CHECK_RET(CheckInputOutputDims(self, out, indices), ACLNN_ERR_PARAM_INVALID);
    // 3. 检查输入输出数据类型
    CHECK_RET(CheckDtypeValid(self, out, indices), ACLNN_ERR_PARAM_INVALID);
    // 4. 检查数据格式是否支持
    CHECK_RET(CheckFormat(self, out), ACLNN_ERR_PARAM_INVALID);
    // 5. 校验outputSize是否合法
    CHECK_RET(CheckOutShape(self, outputSize, out, indices), ACLNN_ERR_PARAM_INVALID);
    // 6. 检查输入输出数据类型是否一致
    CHECK_RET(checkDtypeSame(self, out), ACLNN_ERR_PARAM_INVALID);
    // 7. 检查平台
    CHECK_RET(checkPlatformValid(), ACLNN_ERR_PARAM_INVALID);
    // 8. 检查输入异常值
    CHECK_RET(checkExceptiveValue(self, outputSize, indices), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static inline const aclTensor* View4Das5D(const aclTensor* input, aclOpExecutor* executor)
{
    // CDHW -> unsqueeze -> reformat -> NCDHW
    // unsqueeze input into 5D
    const int64_t dim = 0; // Unsqueeze at dimension 0
    auto unsqueezedInput = l0op::UnsqueezeNd(input, dim, executor);
    CHECK_RET(unsqueezedInput != nullptr, nullptr);
    // reformat to NCDHW
    auto reformatInput = l0op::ReFormat(unsqueezedInput, op::Format::FORMAT_NCDHW);
    CHECK_RET(reformatInput != nullptr, nullptr);

    return reformatInput;
}

static inline const aclTensor* View5Das4D(const aclTensor* input, const op::Format& format, aclOpExecutor* executor)
{
    // NCDHW -> squeeze -> reformat -> CDHW
    // squeeze out into 4D
    const int64_t dim = 0; // Squeeze out dimension 0
    auto squeezedInput = l0op::SqueezeNd(input, dim, executor);
    CHECK_RET(squeezedInput != nullptr, nullptr);
    // reformat to CDHW
    auto reformatInput = l0op::ReFormat(squeezedInput, format);
    CHECK_RET(reformatInput != nullptr, nullptr);

    return reformatInput;
}

// execute maxpool
static aclnnStatus DoMaxPool3D(const aclTensor* self, const aclIntArray* outputSize, aclTensor* out, aclTensor* indices,
                               aclOpExecutor* executor, bool isSelf4D)
{
    size_t kernelDSize = self->GetViewShape()[INDEX_DIM2] / (*outputSize)[INDEX_DIM0];
    size_t kernelHSize = self->GetViewShape()[INDEX_DIM3] / (*outputSize)[INDEX_DIM1];
    size_t kernelWSize = self->GetViewShape()[INDEX_DIM4] / (*outputSize)[INDEX_DIM2];
    std::vector<int64_t> kernelSizeArr = {};
    kernelSizeArr.push_back(kernelDSize);
    kernelSizeArr.push_back(kernelHSize);
    kernelSizeArr.push_back(kernelWSize);
    const aclIntArray* kernelSize = executor->AllocIntArray(kernelSizeArr.data(), kernelSizeArr.size());
    CHECK_RET(kernelSize != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const aclIntArray* stride = executor->AllocIntArray(kernelSizeArr.data(), kernelSizeArr.size());
    CHECK_RET(stride != nullptr, ACLNN_ERR_INNER_NULLPTR);
    std::vector<int64_t> paddingArr = {0, 0, 0};
    const aclIntArray* padding = executor->AllocIntArray(paddingArr.data(), paddingArr.size());
    CHECK_RET(padding != nullptr, ACLNN_ERR_INNER_NULLPTR);
    std::vector<int64_t> dilationArr = {1, 1, 1};
    const aclIntArray* dilation = executor->AllocIntArray(dilationArr.data(), dilationArr.size());
    CHECK_RET(dilation != nullptr, ACLNN_ERR_INNER_NULLPTR);
    bool ceilMode = false;
    std::string dataFormat = "NCDHW";
    const aclTensor* outResult = nullptr;
    const aclTensor* indicesResult = nullptr;
    if (Ops::NN::AclnnUtil::IsRegbase()) {
        auto indicesDtype = indices->GetDataType();
        std::tie(outResult, indicesResult) = l0op::MaxPool3DWithArgmaxV2Ncdhw(
            self, kernelSize, stride, padding, dilation, ceilMode, dataFormat, executor, indicesDtype);
    } else {
        std::tie(outResult, indicesResult) = l0op::MaxPool3DWithArgmaxV2Ncdhw(self, kernelSize, stride, padding,
                                                                              dilation, ceilMode, dataFormat, executor);
    }
    CHECK_RET(outResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(indicesResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const op::Format& outFormat = out->GetStorageFormat();
    auto outResultSqueezed = isSelf4D ? View5Das4D(outResult, outFormat, executor) :
                                        l0op::ReFormat(outResult, outFormat, executor);
    CHECK_RET(outResultSqueezed != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(CheckReduceOutShape(outResultSqueezed, out), ACLNN_ERR_PARAM_INVALID);

    const op::Format& indicesFormat = indices->GetStorageFormat();
    auto indicesResultSqueezed = isSelf4D ? View5Das4D(indicesResult, indicesFormat, executor) :
                                            l0op::ReFormat(indicesResult, indicesFormat, executor);
    CHECK_RET(indicesResultSqueezed != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(CheckReduceOutShape(indicesResultSqueezed, indices), ACLNN_ERR_PARAM_INVALID);

    // If the out is a non-consecutive tensor, convert the calculated consecutive tensor to a non-consecutive tensor
    auto viewOutCopyResult = l0op::ViewCopy(outResultSqueezed, out, executor);
    CHECK_RET(viewOutCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // If the indices is a non-consecutive tensor, convert the calculated consecutive tensor to a non-consecutive tensor
    auto viewIndicesCopyResult = l0op::ViewCopy(indicesResultSqueezed, indices, executor);
    CHECK_RET(viewIndicesCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    return ACLNN_SUCCESS;
}

// input shape不能与output shape整除
static aclnnStatus DoAdaptiveMaxPool3D(const aclTensor* self, const aclIntArray* outputSize, aclTensor* out,
                                       aclTensor* indices, aclOpExecutor* executor, bool isSelf4D)
{
    auto indicesDtype = indices->GetDataType();
    auto [outResult, indicesResult] = l0op::AdaptiveMaxPool3d(self, outputSize, executor, indicesDtype);
    CHECK_RET(outResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(indicesResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const op::Format& outFormat = out->GetStorageFormat();
    auto outResultSqueezed = isSelf4D ? View5Das4D(outResult, outFormat, executor) : outResult;
    CHECK_RET(outResultSqueezed != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(CheckReduceOutShape(outResultSqueezed, out), ACLNN_ERR_PARAM_INVALID);

    const op::Format& indicesFormat = indices->GetStorageFormat();
    auto indicesResultSqueezed = isSelf4D ? View5Das4D(indicesResult, indicesFormat, executor) : indicesResult;
    CHECK_RET(indicesResultSqueezed != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(CheckReduceOutShape(indicesResultSqueezed, indices), ACLNN_ERR_PARAM_INVALID);

    // If the out is a non-consecutive tensor, convert the calculated consecutive tensor to a non-consecutive tensor
    auto viewOutCopyResult = l0op::ViewCopy(outResultSqueezed, out, executor);
    CHECK_RET(viewOutCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // If the indices is a non-consecutive tensor, convert the calculated consecutive tensor to a non-consecutive tensor
    auto viewIndicesCopyResult = l0op::ViewCopy(indicesResultSqueezed, indices, executor);
    CHECK_RET(viewIndicesCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

static aclnnStatus SelectAdaptiveMaxPool3D(const aclTensor* self, const aclIntArray* outputSize, aclTensor* out,
                                           aclTensor* indices, aclOpExecutor* executor, bool isSelf4D)
{
    if (Ops::NN::AclnnUtil::IsRegbase()) {
        auto selfShape = self->GetViewShape();
        size_t selfDimNum = selfShape.GetDimNum();
        const aclIntArray& outputRef = *outputSize;
        const int64_t outputD = (outputRef.Size() == 0) ? selfShape.GetDim(selfDimNum + D_DIM) : outputRef[0];
        const int64_t outputH = (outputRef.Size() == 0) ? selfShape.GetDim(selfDimNum + H_DIM) :
                                (outputRef.Size() == 1) ? outputD :
                                                          outputRef[1];
        const int64_t outputW = (outputRef.Size() == 0) ? selfShape.GetDim(selfDimNum + W_DIM) :
                                (outputRef.Size() == 1) ? outputD :
                                                          outputRef[2];
        FVector<int64_t> outputSizeData{outputD, outputH, outputW};
        aclIntArray* outputSize3 = executor->AllocIntArray(outputSizeData.data(), DHW_DIMS);
        CHECK_RET(outputSize3 != nullptr, ACLNN_ERR_INNER_NULLPTR);
        int64_t dValueRemainder = self->GetViewShape()[INDEX_DIM2] % (*outputSize3)[INDEX_DIM0];
        int64_t hValueRemainder = self->GetViewShape()[INDEX_DIM3] % (*outputSize3)[INDEX_DIM1];
        int64_t wValueRemainder = self->GetViewShape()[INDEX_DIM4] % (*outputSize3)[INDEX_DIM2];
        if (dValueRemainder == 0 && hValueRemainder == 0 && wValueRemainder == 0) {
            return DoMaxPool3D(self, outputSize3, out, indices, executor, isSelf4D);
        }
        return DoAdaptiveMaxPool3D(self, outputSize3, out, indices, executor, isSelf4D);
    } else {
        int64_t dValueRemainder = self->GetViewShape()[INDEX_DIM2] % (*outputSize)[INDEX_DIM0];
        int64_t hValueRemainder = self->GetViewShape()[INDEX_DIM3] % (*outputSize)[INDEX_DIM1];
        int64_t wValueRemainder = self->GetViewShape()[INDEX_DIM4] % (*outputSize)[INDEX_DIM2];
        if (dValueRemainder == 0 && hValueRemainder == 0 && wValueRemainder == 0) {
            return DoMaxPool3D(self, outputSize, out, indices, executor, isSelf4D);
        }
        return DoAdaptiveMaxPool3D(self, outputSize, out, indices, executor, isSelf4D);
    }
}

aclnnStatus aclnnAdaptiveMaxPool3dGetWorkspaceSize(const aclTensor* self, const aclIntArray* outputSize,
                                                   aclTensor* outputOut, aclTensor* indicesOut, uint64_t* workspaceSize,
                                                   aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    L2_DFX_PHASE_1(aclnnAdaptiveMaxPool3d, DFX_IN(self, outputSize), DFX_OUT(outputOut, indicesOut));
    // 固定写法，参数检查
    auto ret = CheckParams(self, outputSize, outputOut, indicesOut);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    if (Ops::NN::AclnnUtil::IsRegbase()) {
        if (self->IsEmpty() || (outputSize->Size() == OUTPUT_SIZE_NONE && self->IsEmpty()) ||
            (outputSize->Size() == OUTPUT_SIZE_ONE && (*outputSize)[INDEX_DIM0] == 0) ||
            (outputSize->Size() == OUTPUT_SIZE_THREE &&
             (*outputSize)[INDEX_DIM0] * (*outputSize)[INDEX_DIM1] * (*outputSize)[INDEX_DIM2] == 0)) {
            *workspaceSize = 0UL;
            uniqueExecutor.ReleaseTo(executor);
            return ACLNN_SUCCESS;
        }
    } else {
        if (self->IsEmpty() || (*outputSize)[INDEX_DIM0] == 0 || (*outputSize)[INDEX_DIM1] == 0 ||
            (*outputSize)[INDEX_DIM2] == 0) {
            *workspaceSize = 0UL;
            uniqueExecutor.ReleaseTo(executor);
            return ACLNN_SUCCESS;
        }
    }

    auto selfContiguous = l0op::Contiguous(self, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const bool isSelf4D = self->GetViewShape().GetDimNum() == CDHW_SHAPE_SIZE;

    auto selfUnsqueezed = isSelf4D ? View4Das5D(selfContiguous, uniqueExecutor.get()) : selfContiguous;
    CHECK_RET(selfUnsqueezed != nullptr, ACLNN_ERR_INNER_NULLPTR);

    ret = SelectAdaptiveMaxPool3D(selfUnsqueezed, outputSize, outputOut, indicesOut, uniqueExecutor.get(), isSelf4D);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnAdaptiveMaxPool3d(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnAdaptiveMaxPool3d);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
