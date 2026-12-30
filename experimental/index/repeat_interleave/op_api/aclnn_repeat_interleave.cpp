/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_repeat_interleave.h"

#include <limits>
#include "log/log.h"
#include "level0/arange.h"
#include "level0/broadcast_to.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "repeat_interleave.h"
#include "aclnn_kernels/reshape.h"
#include "aclnn_kernels/transpose.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "op_api/op_api_def_nn.h"
#include "op_api/aclnn_util_nn.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/tensor_view_utils.h"
#include "op_common/op_host/util/op_const_def.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

static const std::initializer_list<op::DataType> ASCEND_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_UINT8, op::DataType::DT_INT8, op::DataType::DT_INT16,   op::DataType::DT_INT32,
    op::DataType::DT_INT64, op::DataType::DT_BOOL, op::DataType::DT_FLOAT16, op::DataType::DT_FLOAT};

static const std::initializer_list<op::DataType> ASCEND950_DTYPE_SUPPORT_LIST_SELF = {
    op::DataType::DT_UINT8, op::DataType::DT_INT8,   op::DataType::DT_INT16,   op::DataType::DT_INT32,
    op::DataType::DT_INT64, op::DataType::DT_BOOL,   op::DataType::DT_FLOAT16, op::DataType::DT_FLOAT,
    op::DataType::DT_BF16,  op::DataType::DT_UINT16, op::DataType::DT_UINT32,  op::DataType::DT_UINT64};

static const std::initializer_list<op::DataType> ASCEND910B_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_UINT8,   op::DataType::DT_INT8,  op::DataType::DT_INT16,
    op::DataType::DT_INT32,   op::DataType::DT_INT64, op::DataType::DT_BOOL,
    op::DataType::DT_FLOAT16, op::DataType::DT_FLOAT, op::DataType::DT_BF16};

static const std::initializer_list<DataType> GetDtypeSupportList()
{
    if (Ops::NN::AclnnUtil::IsRegbase()) {
        return ASCEND950_DTYPE_SUPPORT_LIST_SELF;
    }
    if (GetCurrentPlatformInfo().GetCurNpuArch() == Ops::Base::DAV_2201) {
        return ASCEND910B_DTYPE_SUPPORT_LIST;
    }
    return ASCEND_DTYPE_SUPPORT_LIST;
}

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_REPEATS = {op::DataType::DT_INT64};
static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_REPEATS_TENSOR = {op::DataType::DT_INT64,
                                                                                      op::DataType::DT_INT32};

static const std::string STR_SELF = "self";
static const std::string STR_REPEATS = "repeats";
static const std::string STR_OUT = "out";

static const int64_t INT32_MAX_NUM = 2147483647;
static const int64_t MTE_NUM = 256;
static const int64_t REPEAT_INTERLEAVE_SIMT_MAX_DIM = 4;

static const std::initializer_list<op::DataType> AICORE910B_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_INT16,   op::DataType::DT_INT32, op::DataType::DT_INT64,
    op::DataType::DT_FLOAT16, op::DataType::DT_FLOAT, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> BIG_SHAPE_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_INT16,   op::DataType::DT_INT32, op::DataType::DT_INT64,
    op::DataType::DT_FLOAT16, op::DataType::DT_FLOAT, op::DataType::DT_BF16,
    op::DataType::DT_INT8,    op::DataType::DT_UINT8, op::DataType::DT_BOOL};

static bool IsRepeatInterleaveV2Support(const aclTensor* x, const aclTensor* repeats, int64_t axis, int64_t outputSize)
{
    if (GetCurrentPlatformInfo().GetCurNpuArch() != Ops::Base::DAV_2201) {
        return false;
    }

    auto xViewShape = x->GetViewShape();
    auto xDataType = x->GetDataType();
    int64_t xDimNum = xViewShape.GetDimNum();
    for (int64_t i = 0; i < xDimNum; i++) {
        if (xViewShape[i] > INT32_MAX_NUM && op::CheckType(xDataType, BIG_SHAPE_DTYPE_SUPPORT_LIST)) {
            return true;
        }
    }

    if (outputSize >= INT32_MAX_NUM) {
        return false;
    }

    if (xDimNum == 1 && repeats->GetViewShape().GetDimNum() == 1 &&
        repeats->GetViewShape().GetDim(0) == x->GetViewShape().GetDim(0)) {
        if (x->GetDataType() != op::DataType::DT_INT64) {
            return false;
        }
    }

    if (xDimNum == 0) {
        return false;
    }

    auto xDimSize = x->GetViewShape().GetDimNum();
    axis = axis >= 0 ? axis : axis + xDimSize;
    int64_t rows = 1;
    for (int64_t i = 0; i < axis; i++) {
        rows *= (x->GetViewShape())[i];
    }

    if (rows * outputSize < MTE_NUM) {
        return false;
    }

    return op::CheckType(x->GetDataType(), AICORE910B_DTYPE_SUPPORT_LIST);
}

// 得到tensor的维度数
static inline int64_t GetTensorDimNum(const aclTensor* self)
{
    return static_cast<int64_t>(self->GetViewShape().GetDimNum());
}

// 将dim转变为正整数
static inline int64_t WrapDim(int64_t dim, int64_t dimNum) { return (dim < 0) ? dim + dimNum : dim; }

// 取得tensor的元素个数
static inline int64_t GetTensorElementsNum(const aclTensor* self)
{
    int64_t selfSize = 1;
    op::Shape selfShape = self->GetViewShape();
    size_t selfDimNum = selfShape.GetDimNum();
    for (size_t idx = 0; idx < selfDimNum; idx++) {
        selfSize *= selfShape.GetDim(idx);
    }

    return selfSize;
}

// 取得flatten成1D以后的shape
static inline const aclIntArray* GetFlattenShape(const aclTensor* self, aclOpExecutor* executor)
{
    int64_t valuePerm[1] = {GetTensorElementsNum(self)};
    auto reshapePerm = executor->AllocIntArray(valuePerm, 1);
    return reshapePerm;
}

// 检查int repeats的取值是否为非负整数
static bool CheckIntRepeatsRange(int64_t repeats)
{
    if (repeats < 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "repeats %ld can not be negative.", repeats);
        return false;
    }
    return true;
}

static bool CheckZeroRepeatsOutput(const aclTensor* out, int64_t outputSize, const op::Shape& expectedShape,
                                   const char* apiName, const char* repeatsCondition = "repeats is 0")
{
    if (outputSize != 0) {
        const std::string reason = std::string(repeatsCondition) + ", so outputSize must be 0. Set outputSize to 0";
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(apiName, "outputSize", std::to_string(outputSize).c_str(),
                                              reason.c_str());
        return false;
    }
    if (out->GetViewShape() != expectedShape) {
        const std::string reason = std::string(repeatsCondition) + "; actual out format " +
                                   op::ToString(out->GetStorageFormat()).GetString() + "; expected ND out shape " +
                                   op::ToString(expectedShape).GetString() +
                                   ". Provide an ND output tensor with this shape";
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(apiName, "out", op::ToString(out->GetViewShape()).GetString(),
                                              reason.c_str());
        return false;
    }
    return true;
}

// 检查tensor repeats是否为0维 / 1维 tensor
static inline bool CheckRepeatsDimRange(const aclTensor* repeats)
{
    OP_CHECK_MAX_DIM(repeats, 1, return false);
    return true;
}

// dim的取值范围为 [-N, N-1]。0维场景，不允许传入dim
static bool CheckDimRange(const aclTensor* self, int64_t dim)
{
    auto selfDim = GetTensorDimNum(self);
    // self为0维的场景，不允许传入dim
    if (selfDim == 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "dimension specified as %ld but tensor has no dimensions.", dim);
        return false;
    }

    auto dimMin = std::min(selfDim - 1, -selfDim);
    auto dimMax = std::max(selfDim - 1, -selfDim);
    if (dim > dimMax || dim < dimMin) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Dimension out of range (expected to be in range of [%ld, %ld], but got %ld).",
                dimMin, dimMax, dim);
        return false;
    }

    return true;
}

// tensor维度数不能超过8维
static inline bool CheckTensorDimSize(const aclTensor* self)
{
    OP_CHECK_MAX_DIM(self, MAX_SUPPORT_DIMS_NUMS, return false);
    return true;
}

// dim已经被校验过是否处于合理的范围内, repeats已经被校验过为 0 / 1维tensor
// 校验tensor repeats的大小是否允许 有dim场景
static bool CheckRepeatsSizeDim(const aclTensor* self, const aclTensor* repeats, int64_t dim)
{
    // 维度数为0的tensor为允许的
    int64_t repeatDim = GetTensorDimNum(repeats);
    if (repeatDim == 0) {
        return true;
    }

    // 维度数为1时，repeats的size必须为1 / self的dim维度的size
    int64_t selfDimNum = GetTensorDimNum(self);
    int64_t dimPositive = WrapDim(dim, selfDimNum);
    auto selfSize = (self->GetViewShape())[dimPositive];
    int64_t repeatSize = (repeats->GetViewShape())[0];
    if (repeatSize != selfSize && repeatSize != 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "Tensor repeats must be size 1 or have the same size %ld as input along dim, but got %ld.", selfSize,
                repeatSize);
        return false;
    }
    return true;
}

// dim已经被校验过是否处于合理的范围内, repeats已经被校验过为 0 / 1维tensor
// 校验tensor repeats的大小是否允许 无dim场景
static bool CheckRepeatsSize(const aclTensor* self, const aclTensor* repeats)
{
    // 维度数为0的tensor为允许的
    int64_t repeatDim = GetTensorDimNum(repeats);
    if (repeatDim == 0) {
        return true;
    }

    // 维度数为1时，repeats的size必须为1 / self的元素个数
    int64_t selfElementsNum = GetTensorElementsNum(self);
    int64_t repeatSize = (repeats->GetViewShape())[0];
    if (repeatSize != selfElementsNum && repeatSize != 1) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "Tensor repeats size %ld must be 1 or the number of elements in tensor self %ld.", repeatSize,
                selfElementsNum);
        return false;
    }
    return true;
}

// 校验self为空tensor场景时，tensor repeats必须为empty / 0维1元素场景 / 1维1元素场景
static bool CheckEmptyTensor(const aclTensor* self, const aclTensor* repeats)
{
    if (self->IsEmpty()) {
        if (repeats->IsEmpty()) {
            return true;
        }
        int64_t repeatDimNum = GetTensorDimNum(repeats);
        if (repeatDimNum == 0) {
            return true;
        } else if (repeatDimNum == 1 && GetTensorElementsNum(repeats) == 1) {
            return true;
        }
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "When tensor self is empty, repeats should be empty / 0 dim tensor / 1 dim \
tensor with only one element, but got shape %s.",
                op::ToString(repeats->GetViewShape()).GetString());
        return false;
    }
    return true;
}

// 校验repeatInterleave算子计算后生成的tensor与out的shape一致
static bool CheckRepeatresOutShape(const aclTensor* repeatRes, aclTensor* out)
{
    OP_CHECK_SHAPE_NOT_EQUAL(repeatRes, out, return false);
    return true;
}

// 返回为[1]的intarray shape
static aclIntArray* getBaseShape(aclOpExecutor* executor)
{
    int64_t tensorShape[1] = {};
    tensorShape[0] = 1;
    auto res = executor->AllocIntArray(tensorShape, 1);
    return res;
}

// 如果self / repeats为0维tensor，那么转换为1维tensor。其余情况转成连续tensor
static const aclTensor* InitializeTensor(const aclTensor* x, aclOpExecutor* executor)
{
    auto xContiguous = l0op::Contiguous(x, executor);
    // 如果tensor为0维，则转换为1维tensor
    if (GetTensorDimNum(xContiguous) == 0) {
        auto baseShape = getBaseShape(executor);
        xContiguous = l0op::BroadcastTo(xContiguous, baseShape, executor);
    }
    return xContiguous;
}

// 将int64_t 转为为1维tensor
static const aclTensor* IntToTensor(int64_t repeats, aclOpExecutor* executor)
{
    if (!Ops::NN::AclnnUtil::IsRegbase()) {
        auto repeatsScalar = executor->AllocScalar(repeats);
        auto repeatsTensor = executor->ConvertToTensor(repeatsScalar, op::DataType::DT_INT64);
        auto baseShape = getBaseShape(executor);
        repeatsTensor = l0op::BroadcastTo(repeatsTensor, baseShape, executor);
        return repeatsTensor;
    }

    FVector<int64_t> tmpVector = {static_cast<int64_t>(repeats)};
    auto repeatsTensor = executor->ConvertToTensor(tmpVector.data(), tmpVector.size(), op::DataType::DT_INT64);
    return repeatsTensor;
}

static bool isSupportNCNonContiguousPath(const aclTensor* self)
{
    if (!Ops::NN::AclnnUtil::IsRegbase()) {
        return false;
    }
    if (op::IsContiguous(self)) {
        return false;
    }
    const int64_t dimNum = GetTensorDimNum(self);
    if (dimNum < 1 || dimNum > REPEAT_INTERLEAVE_SIMT_MAX_DIM) {
        return false;
    }
    const auto& viewShape = self->GetViewShape();
    const auto& strides = self->GetViewStrides();
    int64_t prevStride = 0;
    bool hasPrev = false;
    for (int64_t i = 0; i < dimNum; ++i) {
        if (strides[i] == 0) {
            return false;
        }
        if (viewShape.GetDim(i) == 1) {
            continue;
        }
        if (hasPrev && (prevStride < viewShape.GetDim(i) * strides[i] || prevStride % strides[i] != 0)) {
            return false;
        }
        prevStride = strides[i];
        hasPrev = true;
    }
    return true;
}

// The caller validates the input, handles empty tensors, and normalizes dim.
static bool PreferNcDirectPath(const aclTensor* self, int64_t dim, int64_t outputSize)
{
    constexpr int64_t MIN_INPUT_BYTES = 128;
    constexpr int64_t MAX_ROW_BYTES = 256 * 1024;
    constexpr int64_t MAX_ROW_COUNT = 128;
    constexpr int64_t SHORT_CONTIGUOUS_BYTES = 256;
    constexpr int64_t LARGE_OUTPUT_BYTES = 1536LL * 1024 * 1024;
    constexpr int64_t LARGE_ROW_BYTES = 64 * 1024;

    const auto& viewShape = self->GetViewShape();
    const int64_t elemBytes = static_cast<int64_t>(op::TypeSize(self->GetDataType()));
    int64_t inputBytes = elemBytes;
    int64_t rowBytes = elemBytes;
    int64_t rowCount = 1;
    for (int64_t i = 0; i < GetTensorDimNum(self); ++i) {
        const int64_t dimSize = viewShape.GetDim(i);
        if (inputBytes > std::numeric_limits<int64_t>::max() / dimSize) {
            return false;
        }
        inputBytes *= dimSize;
        if (i <= dim) {
            rowCount *= dimSize;
        } else {
            rowBytes *= dimSize;
        }
    }

    const int64_t outer = rowCount / viewShape.GetDim(dim);
    if (outputSize < 0 || outputSize > std::numeric_limits<int64_t>::max() / rowBytes / outer) {
        return false;
    }
    const int64_t outputBytes = outer * outputSize * rowBytes;

    const auto& strides = self->GetViewStrides();
    int64_t contiguousElements = 1;
    for (int64_t i = GetTensorDimNum(self) - 1; i > dim; --i) {
        const int64_t dimSize = viewShape.GetDim(i);
        if (dimSize == 1) {
            continue;
        }
        if (strides[i] != contiguousElements) {
            break;
        }
        contiguousElements *= dimSize;
    }
    const int64_t contiguousBytes = contiguousElements * elemBytes;

    if (inputBytes > MIN_INPUT_BYTES && rowBytes <= MAX_ROW_BYTES && rowCount <= MAX_ROW_COUNT) {
        return true;
    }

    if (rowBytes > SHORT_CONTIGUOUS_BYTES && contiguousBytes <= SHORT_CONTIGUOUS_BYTES) {
        return true;
    }

    if (outputBytes > LARGE_OUTPUT_BYTES && rowBytes > LARGE_ROW_BYTES) {
        return true;
    }
    return false;
}

// 无dim, tensor repeats
static aclnnStatus CheckParams(const aclTensor* self, const aclTensor* repeats, const aclTensor* out)
{
    // 1. 检查参数是否为空指针
    OP_CHECK_NULL(self, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(repeats, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(out, return ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查输入的数据类型是否在API支持的数据类型范围之内
    auto inputDtypeSupportList = GetDtypeSupportList();
    OP_CHECK_DTYPE_NOT_SUPPORT(self, inputDtypeSupportList, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(repeats, DTYPE_SUPPORT_LIST_REPEATS_TENSOR, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(out, self->GetDataType(), return ACLNN_ERR_PARAM_INVALID);

    // 3. repeats只能是 0D / 1D tensor
    CHECK_RET(CheckRepeatsDimRange(repeats), ACLNN_ERR_PARAM_INVALID);

    // 4. 检查repeats的size是否为 0维 / 1维时size为1或self的元素个数
    CHECK_RET(CheckRepeatsSize(self, repeats), ACLNN_ERR_PARAM_INVALID);

    // 5. 检查self不能超过8维
    CHECK_RET(CheckTensorDimSize(self), ACLNN_ERR_PARAM_INVALID);

    // 6. 校验self为空tensor场景时，tensor repeats必须为empty / 0维1元素场景 / 1维1元素场景
    CHECK_RET(CheckEmptyTensor(self, repeats), ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

// 有dim, tensor repeats
static aclnnStatus CheckParamsDim(const aclTensor* self, const aclTensor* repeats, int64_t dim, const aclTensor* out)
{
    // 1. 检查参数是否为空指针
    OP_CHECK_NULL(self, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(repeats, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(out, return ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查输入的数据类型是否在API支持的数据类型范围之内
    auto inputDtypeSupportList = GetDtypeSupportList();
    OP_CHECK_DTYPE_NOT_SUPPORT(self, inputDtypeSupportList, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_SUPPORT(repeats, DTYPE_SUPPORT_LIST_REPEATS_TENSOR, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(out, self->GetDataType(), return ACLNN_ERR_PARAM_INVALID);

    // 3. repeats只能是 0D / 1D tensor
    CHECK_RET(CheckRepeatsDimRange(repeats), ACLNN_ERR_PARAM_INVALID);

    // 4. 检查dims的大小必须处于 [-N, N-1] 之间。0维场景不允许传入dims
    CHECK_RET(CheckDimRange(self, dim), ACLNN_ERR_PARAM_INVALID);

    // 5. 检查repeats的size是否为 0维 / 1维时size为1或self的dim维度的size
    CHECK_RET(CheckRepeatsSizeDim(self, repeats, dim), ACLNN_ERR_PARAM_INVALID);

    // 6. 检查self不能超过8维
    CHECK_RET(CheckTensorDimSize(self), ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

// 无dim, int repeats
static aclnnStatus CheckParamsInt(const aclTensor* self, int64_t repeats, const aclTensor* out)
{
    // 1. 检查参数是否为空指针
    OP_CHECK_NULL(self, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(out, return ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查输入的数据类型是否在API支持的数据类型范围之内
    auto inputDtypeSupportList = GetDtypeSupportList();
    OP_CHECK_DTYPE_NOT_SUPPORT(self, inputDtypeSupportList, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(out, self->GetDataType(), return ACLNN_ERR_PARAM_INVALID);

    // 3. 检查repeats必须为非负整数
    CHECK_RET(CheckIntRepeatsRange(repeats), ACLNN_ERR_PARAM_INVALID);

    // 4. 检查self不能超过8维
    CHECK_RET(CheckTensorDimSize(self), ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

// 有dim, int repeats
static aclnnStatus CheckParamsDimInt(const aclTensor* self, int64_t repeats, int64_t dim, const aclTensor* out)
{
    // 1. 检查参数是否为空指针
    OP_CHECK_NULL(self, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(out, return ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查输入的数据类型是否在API支持的数据类型范围之内
    auto inputDtypeSupportList = GetDtypeSupportList();
    OP_CHECK_DTYPE_NOT_SUPPORT(self, inputDtypeSupportList, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(out, self->GetDataType(), return ACLNN_ERR_PARAM_INVALID);

    // 3. 检查repeats必须为非负整数
    CHECK_RET(CheckIntRepeatsRange(repeats), ACLNN_ERR_PARAM_INVALID);

    // 4. 检查dims的大小必须处于 [-N, N-1] 之间。0维场景不允许传入dims
    CHECK_RET(CheckDimRange(self, dim), ACLNN_ERR_PARAM_INVALID);

    // 5. 检查self不能超过8维
    CHECK_RET(CheckTensorDimSize(self), ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

// repeatinterleave.Tensor
static aclnnStatus CheckParamsTensor(const aclTensor* repeats, const aclTensor* out)
{
    // 1. 检查参数是否为空指针
    OP_CHECK_NULL(repeats, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(out, return ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查输入的数据类型是否在API支持的数据类型范围之内
    OP_CHECK_DTYPE_NOT_SUPPORT(repeats, DTYPE_SUPPORT_LIST_REPEATS_TENSOR, return ACLNN_ERR_PARAM_INVALID);
    OP_CHECK_DTYPE_NOT_MATCH(out, repeats->GetDataType(), return ACLNN_ERR_PARAM_INVALID);

    // 3. repeats只能是 空tensor / 1D tensor
    bool repeatsIsEmpty = repeats->IsEmpty();
    bool repeatsIs1D = GetTensorDimNum(repeats) == 1;
    if (!(repeatsIsEmpty || repeatsIs1D)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "repeats must be an empty tensor / 1D tensor.");
        return ACLNN_ERR_PARAM_INVALID;
    }

    return ACLNN_SUCCESS;
}

// 在需要的场景下，进行cast操作
static const aclTensor* CastIfNeeded(const aclTensor* x, bool needCast, op::DataType dtype, aclOpExecutor* executor)
{
    if (needCast) {
        x = l0op::Cast(x, dtype, executor);
        if (x == nullptr) {
            OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "Cast returned null for x");
        }
    }
    return x;
}

// 无dim, tensor repeats
aclnnStatus aclnnRepeatInterleaveGetWorkspaceSize(const aclTensor* self, const aclTensor* repeats, int64_t outputSize,
                                                  aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    L2_DFX_PHASE_1(aclnnRepeatInterleave, DFX_IN(self, repeats, outputSize), DFX_OUT(out));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParams(self, repeats, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 【self + repeats为空tensor】+ 【self为空tensor, repeats非空 1元素】 场景，直接返回空tensor
    if (self->IsEmpty() || out->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }
    // 【self非空，repeats空】-> CPU直接报错
    if (repeats->IsEmpty()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "repeats must have the same size as input along dim.");
        return ACLNN_ERR_PARAM_INVALID;
    }

    auto selfContiguous = InitializeTensor(self, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto repeatsContiguous = InitializeTensor(repeats, uniqueExecutor.get());
    CHECK_RET(repeatsContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // repeats等于1，直接返回原tensor
    if (outputSize == GetTensorElementsNum(selfContiguous) && GetTensorElementsNum(repeatsContiguous) == 1) {
        auto flattenShape = GetFlattenShape(selfContiguous, uniqueExecutor.get());
        auto flattenSelf = l0op::Reshape(selfContiguous, flattenShape, uniqueExecutor.get());
        CHECK_RET(flattenSelf != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto viewcopyResult = l0op::ViewCopy(flattenSelf, out, uniqueExecutor.get());
        CHECK_RET(viewcopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    bool needCast = selfContiguous->GetDataType() == op::DataType::DT_BOOL;
    selfContiguous = CastIfNeeded(selfContiguous, needCast, op::DataType::DT_INT8, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 因为没有dim, 将self flatten成1维
    auto flattenShape = GetFlattenShape(selfContiguous, uniqueExecutor.get());
    auto flattenSelf = l0op::Reshape(selfContiguous, flattenShape, uniqueExecutor.get());
    CHECK_RET(flattenSelf != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto repeatInterleaveOut = l0op::RepeatInterleave(flattenSelf, repeatsContiguous, 0, outputSize,
                                                      uniqueExecutor.get());
    CHECK_RET(repeatInterleaveOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(CheckRepeatresOutShape(repeatInterleaveOut, out), ACLNN_ERR_PARAM_INVALID);

    repeatInterleaveOut = CastIfNeeded(repeatInterleaveOut, needCast, op::DataType::DT_BOOL, uniqueExecutor.get());
    CHECK_RET(repeatInterleaveOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewcopyResult = l0op::ViewCopy(repeatInterleaveOut, out, uniqueExecutor.get());
    CHECK_RET(viewcopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);

    return ACLNN_SUCCESS;
}

// 有dim, tensor repeats
aclnnStatus aclnnRepeatInterleaveWithDimGetWorkspaceSize(const aclTensor* self, const aclTensor* repeats, int64_t dim,
                                                         int64_t outputSize, aclTensor* out, uint64_t* workspaceSize,
                                                         aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    L2_DFX_PHASE_1(aclnnRepeatInterleaveWithDim, DFX_IN(self, repeats, dim, outputSize), DFX_OUT(out));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParamsDim(self, repeats, dim, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 【self + repeats为空tensor】+ 【self为空tensor, repeats非空 1元素】+
    // 【self非空但是repeats为0】场景，直接返回空tensor
    if (self->IsEmpty() || outputSize == 0) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }
    // 【self非空，repeats空】-> CPU直接报错
    if (repeats->IsEmpty()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "repeats must have the same size as input along dim.");
        return ACLNN_ERR_PARAM_INVALID;
    }

    int64_t selfDimNum = GetTensorDimNum(self);
    dim = WrapDim(dim, selfDimNum); // 将负数dim转为正数dim

    const bool passView = isSupportNCNonContiguousPath(self) && PreferNcDirectPath(self, dim, outputSize);

    const aclTensor* selfInput = nullptr;
    bool needCast = false;
    if (passView) {
        selfInput = uniqueExecutor->CreateView(self, self->GetViewShape(), self->GetStorageShape(),
                                               self->GetViewStrides(), self->GetViewOffset());
        CHECK_RET(selfInput != nullptr, ACLNN_ERR_INNER_NULLPTR);
    } else {
        selfInput = InitializeTensor(self, uniqueExecutor.get());
        CHECK_RET(selfInput != nullptr, ACLNN_ERR_INNER_NULLPTR);
        needCast = !Ops::NN::AclnnUtil::IsRegbase() && selfInput->GetDataType() == op::DataType::DT_BOOL;
        selfInput = CastIfNeeded(selfInput, needCast, op::DataType::DT_INT8, uniqueExecutor.get());
        CHECK_RET(selfInput != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    auto repeatsContiguous = InitializeTensor(repeats, uniqueExecutor.get());
    CHECK_RET(repeatsContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    const aclTensor* repeatInterleaveOut = nullptr;
    if (!passView && IsRepeatInterleaveV2Support(selfInput, repeatsContiguous, dim, outputSize)) {
        repeatInterleaveOut = l0op::RepeatInterleaveV2(selfInput, repeatsContiguous, dim, outputSize,
                                                       uniqueExecutor.get());
    } else {
        repeatInterleaveOut = l0op::RepeatInterleave(selfInput, repeatsContiguous, dim, outputSize,
                                                     uniqueExecutor.get());
    }
    CHECK_RET(repeatInterleaveOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(CheckRepeatresOutShape(repeatInterleaveOut, out), ACLNN_ERR_PARAM_INVALID);

    repeatInterleaveOut = CastIfNeeded(repeatInterleaveOut, needCast, op::DataType::DT_BOOL, uniqueExecutor.get());
    CHECK_RET(repeatInterleaveOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewcopyResult = l0op::ViewCopy(repeatInterleaveOut, out, uniqueExecutor.get());
    CHECK_RET(viewcopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);

    return ACLNN_SUCCESS;
}

// 无dim, int repeats
aclnnStatus aclnnRepeatInterleaveIntGetWorkspaceSize(const aclTensor* self, int64_t repeats, int64_t outputSize,
                                                     aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    L2_DFX_PHASE_1(aclnnRepeatInterleaveInt, DFX_IN(self, repeats, outputSize), DFX_OUT(out));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParamsInt(self, repeats, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (repeats == 0) {
        const op::Shape expectedShape{0};
        CHECK_RET(CheckZeroRepeatsOutput(out, outputSize, expectedShape, "aclnnRepeatInterleaveInt"),
                  ACLNN_ERR_PARAM_INVALID);
    }

    if (repeats == 0 || self->IsEmpty() || out->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // repeats等于1，直接返回原tensor
    if (repeats == 1) {
        auto selfContiguous = l0op::Contiguous(self, uniqueExecutor.get());
        CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto flattenShape = GetFlattenShape(selfContiguous, uniqueExecutor.get());
        auto flattenSelf = l0op::Reshape(selfContiguous, flattenShape, uniqueExecutor.get());
        CHECK_RET(flattenSelf != nullptr, ACLNN_ERR_INNER_NULLPTR);
        CHECK_RET(CheckRepeatresOutShape(flattenSelf, out), ACLNN_ERR_PARAM_INVALID);
        auto viewcopyResult = l0op::ViewCopy(flattenSelf, out, uniqueExecutor.get());
        CHECK_RET(viewcopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto selfContiguous = InitializeTensor(self, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto repeatsTensor = IntToTensor(repeats, uniqueExecutor.get());
    CHECK_RET(repeatsTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);

    bool needCast = selfContiguous->GetDataType() == op::DataType::DT_BOOL;
    selfContiguous = CastIfNeeded(selfContiguous, needCast, op::DataType::DT_INT8, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 因为没有dim, 将self flatten成1维
    auto flattenShape = GetFlattenShape(selfContiguous, uniqueExecutor.get());
    auto flattenSelf = l0op::Reshape(selfContiguous, flattenShape, uniqueExecutor.get());
    CHECK_RET(flattenSelf != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto repeatInterleaveOut = l0op::RepeatInterleave(flattenSelf, repeatsTensor, 0, outputSize, uniqueExecutor.get());
    CHECK_RET(repeatInterleaveOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(CheckRepeatresOutShape(repeatInterleaveOut, out), ACLNN_ERR_PARAM_INVALID);

    repeatInterleaveOut = CastIfNeeded(repeatInterleaveOut, needCast, op::DataType::DT_BOOL, uniqueExecutor.get());
    CHECK_RET(repeatInterleaveOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewcopyResult = l0op::ViewCopy(repeatInterleaveOut, out, uniqueExecutor.get());
    CHECK_RET(viewcopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);

    return ACLNN_SUCCESS;
}

static bool IsDenseFormat(const aclTensor* tensor)
{
    const auto format = tensor->GetViewFormat();
    return format == Format::FORMAT_ND || format == Format::FORMAT_NCL || format == Format::FORMAT_NCHW ||
           format == Format::FORMAT_NHWC || format == Format::FORMAT_NCDHW || format == Format::FORMAT_NDHWC;
}

static bool CanWriteDirect(const aclTensor* self, int64_t dim, int64_t outputSize, const aclTensor* out)
{
    const auto& platform = GetCurrentPlatformInfo();
    if (platform.GetCurNpuArch() != Ops::Base::DAV_3510 || !IsDenseFormat(out) || out->GetViewOffset() != 0) {
        return false;
    }
    auto shape = self->GetViewShape();
    shape.SetDim(dim, outputSize);
    const auto& strides = out->GetViewStrides();
    if (out->GetViewShape() != shape || strides.size() != shape.GetDimNum()) {
        return false;
    }
    int64_t expected = 1;
    for (int64_t i = GetTensorDimNum(out) - 1; i >= 0; --i) {
        const int64_t size = shape.GetDim(i);
        if (size <= 0 || (size > 1 && strides[i] != expected) ||
            expected > std::numeric_limits<int64_t>::max() / size) {
            return false;
        }
        expected *= size;
    }
    return true;
}

// A [heads, channels, time] allocation viewed as [1, time, heads, channels].
static bool CanRepeatTransposed(const aclTensor* self, int64_t dim, int64_t repeats)
{
    if (repeats != 3 || self->GetDataType() != op::DataType::DT_BF16 || GetTensorDimNum(self) != 4 || dim != 2 ||
        self->GetViewOffset() != 0 || !IsDenseFormat(self)) {
        return false;
    }
    const auto& shape = self->GetViewShape();
    const auto& stride = self->GetViewStrides();
    const int64_t time = shape[1];
    return shape[0] == 1 && shape[3] == 128 && shape[2] > 0 && shape[2] <= 65535 && time >= 128 &&
           time <= INT32_MAX_NUM && stride.size() == 4 && stride[1] == 1 && stride[2] == 128 * time &&
           stride[3] == time;
}

// Describe the dense slice to tiling without changing the caller's storage metadata.
static aclTensor* CreateDenseView(const aclTensor* tensor, aclOpExecutor* executor)
{
    const auto& shape = tensor->GetViewShape();
    auto view = const_cast<aclTensor*>(executor->CreateView(tensor, shape, 0));
    if (view != nullptr) {
        view->SetStorageShape(shape);
    }
    return view;
}

// 有dim, int repeats
aclnnStatus aclnnRepeatInterleaveIntWithDimGetWorkspaceSize(const aclTensor* self, int64_t repeats, int64_t dim,
                                                            int64_t outputSize, aclTensor* out, uint64_t* workspaceSize,
                                                            aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    L2_DFX_PHASE_1(aclnnRepeatInterleaveIntWithDim, DFX_IN(self, repeats, dim, outputSize), DFX_OUT(out));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParamsDimInt(self, repeats, dim, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (repeats == 0) {
        op::Shape expectedShape = self->GetViewShape();
        expectedShape.SetDim(WrapDim(dim, GetTensorDimNum(self)), 0);
        CHECK_RET(CheckZeroRepeatsOutput(out, outputSize, expectedShape, "aclnnRepeatInterleaveIntWithDim"),
                  ACLNN_ERR_PARAM_INVALID);
    }

    if (repeats > 0 && !self->IsEmpty()) {
        const auto axisSize = self->GetViewShape().GetDim(WrapDim(dim, GetTensorDimNum(self)));
        if (axisSize > std::numeric_limits<int64_t>::max() / repeats) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                "aclnnRepeatInterleaveIntWithDim", "repeats", std::to_string(repeats).c_str(),
                ("repeats times the selected dimension size " + std::to_string(axisSize) + " exceeds INT64_MAX")
                    .c_str());
            return ACLNN_ERR_PARAM_INVALID;
        }
        const auto expectedOutputSize = axisSize * repeats;
        if (outputSize != expectedOutputSize) {
            OP_LOGE_FOR_INVALID_VALUE("aclnnRepeatInterleaveIntWithDim", "outputSize",
                                      std::to_string(outputSize).c_str(), std::to_string(expectedOutputSize).c_str());
            return ACLNN_ERR_PARAM_INVALID;
        }
    }

    if (repeats == 0 || self->IsEmpty() || outputSize == 0) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // repeats等于1，直接返回原tensor
    if (repeats == 1) {
        auto selfContiguous = l0op::Contiguous(self, uniqueExecutor.get());
        CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
        CHECK_RET(CheckRepeatresOutShape(selfContiguous, out), ACLNN_ERR_PARAM_INVALID);
        auto viewcopyResult = l0op::ViewCopy(selfContiguous, out, uniqueExecutor.get());
        CHECK_RET(viewcopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    dim = WrapDim(dim, GetTensorDimNum(self));
    const bool directOutput = CanWriteDirect(self, dim, outputSize, out);
    if (directOutput && CanRepeatTransposed(self, dim, repeats)) {
        auto input = uniqueExecutor->CreateView(self, self->GetViewShape(), self->GetStorageShape(),
                                                self->GetViewStrides(), 0);
        CHECK_RET(input != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto dst = CreateDenseView(out, uniqueExecutor.get());
        CHECK_RET(dst != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto copies = IntToTensor(repeats, uniqueExecutor.get());
        CHECK_RET(copies != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto direct = l0op::RepeatInterleaveOut(input, copies, dim, dst, uniqueExecutor.get());
        CHECK_RET(direct != nullptr, ACLNN_ERR_INNER_NULLPTR);
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto selfContiguous = InitializeTensor(self, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto repeatsTensor = IntToTensor(repeats, uniqueExecutor.get());
    CHECK_RET(repeatsTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);

    bool needCast = selfContiguous->GetDataType() == op::DataType::DT_BOOL;
    selfContiguous = CastIfNeeded(selfContiguous, needCast, op::DataType::DT_INT8, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    if (directOutput && !needCast && selfContiguous->GetViewOffset() == 0 &&
        out->GetViewFormat() == selfContiguous->GetViewFormat()) {
        const aclTensor* input = selfContiguous;
        if (input->GetStorageShape() != input->GetViewShape()) {
            input = CreateDenseView(input, uniqueExecutor.get());
        }
        aclTensor* dst = out;
        if (dst->GetStorageShape() != dst->GetViewShape()) {
            dst = CreateDenseView(dst, uniqueExecutor.get());
        }
        if (input != nullptr && dst != nullptr && input->GetStorageShape() == input->GetViewShape() &&
            dst->GetStorageShape() == dst->GetViewShape()) {
            auto direct = l0op::RepeatInterleaveOut(input, repeatsTensor, dim, dst, uniqueExecutor.get());
            CHECK_RET(direct != nullptr, ACLNN_ERR_INNER_NULLPTR);
            *workspaceSize = uniqueExecutor->GetWorkspaceSize();
            uniqueExecutor.ReleaseTo(executor);
            return ACLNN_SUCCESS;
        }
    }

    const aclTensor* repeatInterleaveOut = nullptr;
    if (IsRepeatInterleaveV2Support(selfContiguous, repeatsTensor, dim, outputSize)) {
        repeatInterleaveOut = l0op::RepeatInterleaveV2(selfContiguous, repeatsTensor, dim, outputSize,
                                                       uniqueExecutor.get());
    } else {
        repeatInterleaveOut = l0op::RepeatInterleave(selfContiguous, repeatsTensor, dim, outputSize,
                                                     uniqueExecutor.get());
    }
    CHECK_RET(repeatInterleaveOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(CheckRepeatresOutShape(repeatInterleaveOut, out), ACLNN_ERR_PARAM_INVALID);

    repeatInterleaveOut = CastIfNeeded(repeatInterleaveOut, needCast, op::DataType::DT_BOOL, uniqueExecutor.get());
    CHECK_RET(repeatInterleaveOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewcopyResult = l0op::ViewCopy(repeatInterleaveOut, out, uniqueExecutor.get());
    CHECK_RET(viewcopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);

    return ACLNN_SUCCESS;
}

// repeatInterleave.Tensor
aclnnStatus aclnnRepeatInterleaveTensorGetWorkspaceSize(const aclTensor* repeats, int64_t outputSize, aclTensor* out,
                                                        uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    L2_DFX_PHASE_1(aclnnRepeatInterleaveTensor, DFX_IN(repeats, outputSize), DFX_OUT(out));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    auto ret = CheckParamsTensor(repeats, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    const bool repeatsIsEmpty = repeats->IsEmpty();
    if (repeatsIsEmpty) {
        const op::Shape expectedShape = {0};
        CHECK_RET(CheckZeroRepeatsOutput(out, outputSize, expectedShape, "aclnnRepeatInterleaveTensor",
                                         "repeats is an empty tensor"),
                  ACLNN_ERR_PARAM_INVALID);
    }
    if (repeatsIsEmpty || out->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // repeats size转换为tensor
    int64_t repeatsSize = GetTensorElementsNum(repeats);
    op::Shape selfShape = {repeatsSize};
    const aclTensor* self = (uniqueExecutor)->AllocTensor(selfShape, repeats->GetDataType());
    auto start = (uniqueExecutor)->AllocScalar(0);
    auto end = (uniqueExecutor)->AllocScalar(repeatsSize);
    auto step = (uniqueExecutor)->AllocScalar(1);
    auto selfContiguous = l0op::Arange(start, end, step, self, false, uniqueExecutor.get());
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto repeatsContiguous = InitializeTensor(repeats, uniqueExecutor.get());
    CHECK_RET(repeatsContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    bool needCastInt32 = repeats->GetDataType() == op::DataType::DT_INT32;
    repeatsContiguous = CastIfNeeded(repeatsContiguous, needCastInt32, op::DataType::DT_INT64, uniqueExecutor.get());
    CHECK_RET(repeatsContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto repeatInterleaveOut = l0op::RepeatInterleave(selfContiguous, repeatsContiguous, 0, outputSize,
                                                      uniqueExecutor.get());
    CHECK_RET(repeatInterleaveOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(CheckRepeatresOutShape(repeatInterleaveOut, out), ACLNN_ERR_PARAM_INVALID);

    repeatInterleaveOut = CastIfNeeded(repeatInterleaveOut, needCastInt32, op::DataType::DT_INT32,
                                       uniqueExecutor.get());
    CHECK_RET(repeatInterleaveOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewcopyResult = l0op::ViewCopy(repeatInterleaveOut, out, uniqueExecutor.get());
    CHECK_RET(viewcopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);

    return ACLNN_SUCCESS;
}

// 无dim, tensor repeats
aclnnStatus aclnnRepeatInterleave(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnRepeatInterleave);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

// 有dim, tensor repeats
aclnnStatus aclnnRepeatInterleaveWithDim(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                         aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnRepeatInterleaveWithDim);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

// 无dim, int repeats
aclnnStatus aclnnRepeatInterleaveInt(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                     aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnRepeatInterleaveInt);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

// 有dim, int repeats
aclnnStatus aclnnRepeatInterleaveIntWithDim(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                            aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnRepeatInterleaveIntWithDim);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

// repeatInterleave.Tensor
aclnnStatus aclnnRepeatInterleaveTensor(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                        aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnRepeatInterleaveTensor);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
