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
 * \file aclnn_scatter.cpp
 * \brief
 */
#include <cstring>
#include "aclnn_scatter.h"
#include "aclnn_scatter_reduce.h"
#include "aclnn_scatter_add.h"
#include "level0/broadcast_to.h"
#include "aclnn_kernels/contiguous.h"
#include "scatter_elements.h"
#include "../common/scatter_elements_v2_fast.h"
#include "../common/scatter_elements_v2_low_memory_policy.h"
#include "level0/maximum.h"
#include "level0/minimum.h"
#include "level0/squeeze.h"
#include "level0/unsqueeze.h"
#include "level0/sort.h"
#include "level0/arange.h"
#include "level0/tensor_move.h"
#include "scatter_elements_launchers.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/transpose.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "op_api/op_api_def_nn.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/tensor_view_utils.h"
#include <limits>
#include "log/log.h"
#include "op_api/aclnn_util_nn.h"
#include "runtime/context.h"
#include "acl/acl_rt.h"
#include "op_common/op_host/util/op_const_def.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

static constexpr int64_t MIN_INDICES_FOR_SORTED = 32;
static constexpr int64_t MIN_UPDATES_FOR_SORTED = 512;

static const std::initializer_list<op::DataType> ASCEND910_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_UINT8,  op::DataType::DT_INT8,      op::DataType::DT_INT16,     op::DataType::DT_INT32,
    op::DataType::DT_INT64,  op::DataType::DT_BOOL,      op::DataType::DT_FLOAT16,   op::DataType::DT_FLOAT,
    op::DataType::DT_DOUBLE, op::DataType::DT_COMPLEX64, op::DataType::DT_COMPLEX128};

static const std::initializer_list<op::DataType> ASCEND910B_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_UINT8,  op::DataType::DT_INT8,      op::DataType::DT_INT16,      op::DataType::DT_INT32,
    op::DataType::DT_INT64,  op::DataType::DT_BOOL,      op::DataType::DT_FLOAT16,    op::DataType::DT_FLOAT,
    op::DataType::DT_DOUBLE, op::DataType::DT_COMPLEX64, op::DataType::DT_COMPLEX128, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> AICORE_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_INT32, op::DataType::DT_INT8,
    op::DataType::DT_UINT8};

static const std::initializer_list<op::DataType> AICORE_910B_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_INT32,
    op::DataType::DT_INT8,  op::DataType::DT_UINT8,   op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> AICORE_910B_DTYPE_FLOAT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_INDICES = {op::DataType::DT_INT64,
                                                                               op::DataType::DT_INT32};

static const std::initializer_list<op::DataType> SCATTER_ADD_AICORE_REGBASE_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16,
    op::DataType::DT_INT32, op::DataType::DT_INT8,    op::DataType::DT_UINT8};

static const std::initializer_list<op::DataType> SCATTER_ADD_WITH_SORTED_950_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static bool IsUseScatterAddWithSorted(const aclTensor* varRef, const aclTensor* indices, const aclTensor* updates)
{
    int64_t indexSize = static_cast<int64_t>(indices->Size());
    int64_t updatesSize = static_cast<int64_t>(updates->Size());
    if (indexSize <= MIN_INDICES_FOR_SORTED && updatesSize <= MIN_UPDATES_FOR_SORTED) {
        return false;
    }

    int64_t deterministicValue = 0;
    rtError_t retRts = aclrtGetSysParamOpt(ACL_OPT_DETERMINISTIC, &deterministicValue);
    if (retRts != RT_ERROR_NONE) {
        deterministicValue = 0;
    }
    bool isAscend950 = Ops::NN::AclnnUtil::IsRegbase();
    if (!(isAscend950 && deterministicValue != 0)) {
        return false;
    }
    return CheckType(varRef->GetDataType(), SCATTER_ADD_WITH_SORTED_950_DTYPE_SUPPORT_LIST);
}

static const std::initializer_list<DataType>& GetDtypeSupportList()
{
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    if (curArch == Ops::Base::DAV_2201 || Ops::NN::AclnnUtil::IsRegbase(curArch)) {
        return ASCEND910B_DTYPE_SUPPORT_LIST;
    } else {
        return ASCEND910_DTYPE_SUPPORT_LIST;
    }
}

static const int64_t REDUCE_NONE = 0;
static const int64_t REDUCE_ADD = 1;
static const int64_t REDUCE_MUL = 2;
static const int64_t REDUCE_MAX = 3;
static const int64_t REDUCE_MIN = 4;
static const int64_t REDUCE_MEAN = 5;
static const int64_t NEG_ONE = -1;
static const int64_t NEG_TWO = -2;
static const int64_t TWO_DIM = 2;
static const int64_t THREE_DIM = 3;
static const int64_t MAX_EXACT_FLOAT = 16777216;
static const std::string REDUCTION_NONE = "none";
static const std::string REDUCTION_ADD = "add";
static const std::string REDUCTION_MUL = "mul";
static const std::string REDUCTION_MAX = "max";
static const std::string REDUCTION_MIN = "min";
static const std::string REDUCTION_MEAN = "mean";

static bool IsValidScatterReduce(int64_t reduce) { return reduce >= REDUCE_NONE && reduce <= REDUCE_MEAN; }

static bool RejectUnsupported950IncludeSelf(int64_t reduce, bool includeSelf)
{
    if (!includeSelf && (reduce == REDUCE_ADD || reduce == REDUCE_MUL) &&
        GetCurrentPlatformInfo().GetCurNpuArch() == Ops::Base::DAV_3510) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Ascend 950 ScatterReduce add/mul currently requires include_self=true.");
        return true;
    }
    return false;
}

static const std::string& GetReduceStr(int64_t reduce)
{
    if (reduce == REDUCE_NONE) {
        return REDUCTION_NONE;
    } else if (reduce == REDUCE_ADD) {
        return REDUCTION_ADD;
    } else if (reduce == REDUCE_MUL) {
        return REDUCTION_MUL;
    } else if (reduce == REDUCE_MAX) {
        OP_LOGW("Maximum mode is experimental!");
        return REDUCTION_MAX;
    } else if (reduce == REDUCE_MIN) {
        OP_LOGW("Minimum mode is experimental!");
        return REDUCTION_MIN;
    } else if (reduce == REDUCE_MEAN) {
        OP_LOGW("Mean mode is experimental!");
        return REDUCTION_MEAN;
    }
    OP_LOGW("reduce must be one of {none, add, mul, max, min, mean}; will use reduce=none.");
    return REDUCTION_NONE;
}

// Compare logical shapes; zero-dimensional tensors are treated as shape [1].
static bool CompareTensorShape(const aclTensor* a, const aclTensor* b, int64_t dim = -1)
{
    const auto& aShape = a->GetViewShape();
    const auto& bShape = b->GetViewShape();
    auto aDimSize = std::max<size_t>(aShape.GetDimNum(), 1);
    auto bDimSize = std::max<size_t>(bShape.GetDimNum(), 1);
    if (aDimSize != bDimSize) {
        return false;
    }
    for (int64_t i = 0; i < static_cast<int64_t>(aDimSize); i++) {
        if (i != dim) {
            auto aDim = aShape.GetDimNum() == 0 ? 1 : aShape[i];
            auto bDim = bShape.GetDimNum() == 0 ? 1 : bShape[i];
            if (bDim < aDim) {
                return false;
            }
        }
    }
    return true;
}

static inline bool CheckNotNull(const aclTensor* self, const aclTensor* index, const aclTensor* src,
                                const aclTensor* out)
{
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(index, return false);
    OP_CHECK_NULL(src, return false);
    OP_CHECK_NULL(out, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* self, const aclTensor* index, const aclTensor* src, const aclTensor* out)
{
    auto supportList = GetDtypeSupportList();

    OP_CHECK_DTYPE_NOT_SUPPORT(self, supportList, return false);
    OP_CHECK_DTYPE_NOT_MATCH(src, self->GetDataType(), return false);
    OP_CHECK_DTYPE_NOT_MATCH(out, self->GetDataType(), return false);
    // 当index为空时，不对其dtype进行校验
    if (!index->IsEmpty()) {
        OP_CHECK_DTYPE_NOT_SUPPORT(index, DTYPE_SUPPORT_LIST_INDICES, return false);
    }
    return true;
}

// dim num: src = index = self
static bool CheckTensorDim(const aclTensor* self, const aclTensor* index, const aclTensor* src)
{
    auto selfDimSize = self->GetViewShape().GetDimNum();
    auto indexDimSize = index->GetViewShape().GetDimNum();
    auto srcDimSize = src->GetViewShape().GetDimNum();
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    OP_LOGD("aclnnScatter CheckTensorDim curArch =%u, selfDimSize:%ld, indexDimSize:%ld, srcDimSize:%ld.", curArch,
            selfDimSize, indexDimSize, srcDimSize);
    if (Ops::NN::AclnnUtil::IsRegbase(curArch)) {
        if (selfDimSize == 0) {
            selfDimSize = 1;
        }
        if (indexDimSize == 0) {
            indexDimSize = 1;
        }
        if (srcDimSize == 0) {
            srcDimSize = 1;
        }
        OP_LOGD("aclnnScatter CheckTensorDim selfDimSize:%ld, indexDimSize:%ld, srcDimSize:%ld.", selfDimSize,
                indexDimSize, srcDimSize);
    }

    if (selfDimSize != indexDimSize || selfDimSize != srcDimSize) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "self, index, and src must have the same rank, but got %zu, %zu, and %zu.",
                selfDimSize, indexDimSize, srcDimSize);
        return false;
    }

    return true;
}

static inline int64_t GetFinalDim(int64_t dim, int64_t dimSize)
{
    int64_t dimFinal = dim;
    if (dim < 0) {
        dimFinal = ((dim + dimSize) >= 0) ? (dim + dimSize) : 0;
    } else {
        dimFinal = (dim < dimSize) ? dim : (dimSize - 1);
    }

    return dimFinal;
}

static bool CheckUseAicpu(const aclTensor* data, const aclTensor* indices, const aclTensor* updates, int64_t axis,
                          const std::string& reduction)
{
    auto dataDimSize = static_cast<int64_t>(data->GetViewShape().GetDimNum());
    axis = axis >= 0 ? axis : axis + dataDimSize; // axis保证为非负数
    return (!l0op::UseScatterElementsV2(data, indices, updates, axis, dataDimSize, reduction)) &&
           (!l0op::UseScatterElements(data, indices, updates, axis, reduction));
}

static bool CheckShape(const aclTensor* self, const aclTensor* index, const aclTensor* out, int64_t dim)
{
    // 检查 self 与 out的 shape是否相同
    if (out->GetViewShape().GetDimNum() != 0) {
        OP_CHECK_SHAPE_NOT_EQUAL(self, out, return false);
    }

    int64_t dimSize = std::max<int64_t>(self->GetViewShape().GetDimNum(), 1);
    int64_t finalDim = GetFinalDim(dim, dimSize);

    // index除dim的维度长 <= self.shape
    if (!CompareTensorShape(index, self, finalDim)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "Apart from dimension %ld, index shape %s should be smaller than self shape %s in each dimension.", dim,
                op::ToString(index->GetViewShape()).GetString(), op::ToString(self->GetViewShape()).GetString());
        return false;
    }

    // 检查不超过8维
    OP_CHECK_MAX_DIM(self, MAX_SUPPORT_DIMS_NUMS, return false);

    return true;
}

static bool CheckDimRange(const aclTensor* self, int64_t dim)
{
    auto dimSize = static_cast<int64_t>(self->GetViewShape().GetDimNum());
    auto dimMax = std::max(-1 * dimSize, dimSize - 1);
    auto dimMin = std::min(-1 * dimSize, dimSize - 1);
    if (dim > dimMax || dim < dimMin) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "dim %ld must be in range [%ld, %ld].", dim, dimMin, dimMax);
        return false;
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensor* self, const aclTensor* index, const aclTensor* src,
                               const aclTensor* out)
{
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull(self, index, src, out), ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查参数的数据类型是否符合预期
    CHECK_RET(CheckDtypeValid(self, index, src, out), ACLNN_ERR_PARAM_INVALID);

    // 3. 检查参数的数据格式
    if (self->GetStorageFormat() != Format::FORMAT_ND || index->GetStorageFormat() != Format::FORMAT_ND ||
        src->GetStorageFormat() != Format::FORMAT_ND || out->GetStorageFormat() != Format::FORMAT_ND) {
        OP_LOGW("Format only supports ND.");
    }

    return ACLNN_SUCCESS;
}

static aclnnStatus CheckParams2(const aclTensor* self, const aclTensor* index, const aclTensor* src,
                                const aclTensor* out, int64_t dim)
{
    // 3. self/index/src的维度数应该一致
    CHECK_RET(CheckTensorDim(self, index, src), ACLNN_ERR_PARAM_INVALID);

    CHECK_RET(CheckDimRange(self, dim), ACLNN_ERR_PARAM_INVALID);

    // 4. Tensor updates must cover index.shape in every dimension.
    CHECK_COND(CompareTensorShape(index, src), ACLNN_ERR_PARAM_INVALID,
               "Expect index shape %s should be smaller than src shape %s in each dimension.",
               op::ToString(index->GetViewShape()).GetString(), op::ToString(src->GetViewShape()).GetString());
    CHECK_RET(CheckShape(self, index, out, dim), ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

static aclIntArray* GetTensorShape(const aclTensor* self, aclOpExecutor* executor)
{
    auto tensorSize = self->GetViewShape().GetDimNum();
    std::vector<int64_t> tensorShape(tensorSize);
    for (size_t i = 0; i < tensorSize; i++) {
        tensorShape[i] = (self->GetViewShape())[i];
    }
    auto res = executor->AllocIntArray(tensorShape.data(), tensorSize);
    return res;
}

// 如果为0维tensor，那么转换为1维tensor。其余情况转成连续tensor
static const aclTensor* InitializeTensor(const aclTensor* x, aclOpExecutor* executor)
{
    auto xContiguous = l0op::Contiguous(x, executor);
    CHECK_RET(xContiguous != nullptr, nullptr);
    // 如果tensor为0维，则转换为1维tensor
    int64_t squeezeDim = 0;
    if (xContiguous->GetViewShape().GetDimNum() == 0) {
        xContiguous = l0op::UnsqueezeNd(xContiguous, squeezeDim, executor);
    }
    return xContiguous;
}

static bool IsArch22BoolOverwrite(const aclTensor* self, int64_t reduce)
{
    return self->GetDataType() == op::DataType::DT_BOOL && reduce == REDUCE_NONE &&
           GetCurrentPlatformInfo().GetCurNpuArch() == Ops::Base::DAV_2201;
}

static const aclTensor* PrepareShortcutInput(const aclTensor* self, const aclTensor* contiguous, const aclTensor* out,
                                             aclOpExecutor* executor)
{
    if (self->GetData() == out->GetData()) {
        return contiguous;
    }
    auto copy = executor->AllocTensor(contiguous->GetViewShape(), contiguous->GetDataType());
    CHECK_RET(copy != nullptr, nullptr);
    CHECK_RET(l0op::TensorMove(contiguous, copy, executor) != nullptr, nullptr);
    return copy;
}

static aclnnStatus ExecScatterNoTranspose(const aclTensor* self, int64_t dim, const aclTensor* index,
                                          const aclTensor* src, int64_t reduce, aclTensor* out, aclOpExecutor* executor,
                                          bool includeSelf = true)
{
    auto ret = CheckParams(self, index, src, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    const bool boolOverwrite = IsArch22BoolOverwrite(self, reduce);
    if (boolOverwrite) {
        ret = CheckParams2(self, index, src, out, dim);
        CHECK_RET(ret == ACLNN_SUCCESS, ret);
    }

    auto selfContiguous = l0op::Contiguous(self, executor);
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto indexContiguous = l0op::Contiguous(index, executor);
    CHECK_RET(indexContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto srcContiguous = l0op::Contiguous(src, executor);
    CHECK_RET(srcContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto reduction = GetReduceStr(reduce);
    auto isCopy = boolOverwrite ? self != out : self->GetData() != out->GetData();
    if (isCopy) {
        auto selfCopy = executor->AllocTensor(self->GetViewShape(), self->GetDataType());
        CHECK_RET(selfCopy != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto copyResult = l0op::TensorMove(selfContiguous, selfCopy, executor);
        CHECK_RET(copyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto scatterRes = l0op::ScatterElementsNoTranspose(selfCopy, indexContiguous, srcContiguous, dim, reduction,
                                                           executor, includeSelf);
        CHECK_RET(scatterRes != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto viewCopyResult = l0op::ViewCopy(scatterRes, out, executor);
        OP_CHECK(viewCopyResult != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "viewCopy output failed!"),
                 return ACLNN_ERR_INNER_NULLPTR);
        return ACLNN_SUCCESS;
    }
    auto scatterRes = l0op::ScatterElementsNoTranspose(selfContiguous, indexContiguous, srcContiguous, dim, reduction,
                                                       executor, includeSelf);
    CHECK_RET(scatterRes != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto viewCopyResult = l0op::ViewCopy(scatterRes, out, executor);
    OP_CHECK(viewCopyResult != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "viewCopy output failed!"),
             return ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

static void ViewDataType(const aclTensor* input, const op::DataType dtype)
{
    auto tmpTensor = const_cast<aclTensor*>(input);
    tmpTensor->SetDataType(dtype);
}

// Remove the final broadcast axis without changing the input tensor metadata.
static const aclTensor* DoSliceIndex(const aclTensor* index, aclOpExecutor* executor)
{
    const auto& indexViewShape = index->GetViewShape();
    const auto& indexViewStrides = index->GetViewStrides();
    op::Shape rowShape;
    op::Strides rowStrides;
    for (size_t i = 0; i + 1 < indexViewShape.GetDimNum(); ++i) {
        rowShape.AppendDim(indexViewShape.GetDim(i));
        rowStrides.emplace_back(indexViewStrides[i]);
    }
    auto rowView = executor->CreateView(index, rowShape, index->GetStorageShape(), rowStrides, index->GetViewOffset());
    CHECK_RET(rowView != nullptr, nullptr);
    return l0op::Contiguous(rowView, executor);
}

static const aclTensor* DoScatterAddWithSorted(const aclTensor* self, const aclTensor* index, const aclTensor* src,
                                               aclTensor* out, const std::string& reduction, int64_t dim,
                                               aclOpExecutor* executor)
{
    // slice index
    auto indexSlice = DoSliceIndex(index, executor);
    CHECK_RET(indexSlice != nullptr, nullptr);

    // linear index，转换负数索引并输出int32索引，进行合轴
    auto indexLinear = l0op::LinearIndex(indexSlice, self, dim, true, executor);
    CHECK_RET(indexLinear != nullptr, nullptr);
    auto linearSize = indexLinear->GetViewShape().GetDim(0);

    const aclTensor* scatterRes = nullptr;
    // scatter_add and not in float,float16,bf16
    if (!CheckType(self->GetDataType(), AICORE_910B_DTYPE_FLOAT_LIST) && reduction == REDUCTION_ADD) {
        // scatter add index
        scatterRes = l0op::ScatterAddWithSorted(self, src, indexLinear, nullptr, reduction, executor);
    } else if (linearSize == 1) {
        // sort在元素个数为1时会走到aicpu算子，性能大幅劣化，跳过sort
        const aclTensor* posTensor = executor->ConvertToTensor(executor->AllocScalar(0), op::DataType::DT_INT32);
        CHECK_RET(posTensor != nullptr, nullptr);
        scatterRes = l0op::ScatterAddWithSorted(self, src, indexLinear, posTensor, reduction, executor);
    } else {
        // sort index
        const aclTensor* indiceViewFloat = executor->CreateView(indexLinear, {linearSize},
                                                                indexLinear->GetViewOffset());
        ViewDataType(indiceViewFloat, op::DataType::DT_FLOAT);
        auto sortResult = l0op::Sort(indiceViewFloat, -1, false, true, op::DataType::DT_INT32, executor);
        auto sortIdxOut = std::get<0>(sortResult);
        auto posIdx = std::get<1>(sortResult);
        CHECK_RET(sortIdxOut != nullptr && posIdx != nullptr, nullptr);
        auto sortIndice = executor->CreateView(sortIdxOut, {linearSize}, sortIdxOut->GetViewOffset());
        sortIndice->SetDataType(op::DataType::DT_INT32);

        // scatter add index
        scatterRes = l0op::ScatterAddWithSorted(self, src, sortIndice, posIdx, reduction, executor);
    }
    CHECK_RET(scatterRes != nullptr, nullptr);
    scatterRes = l0op::Cast(scatterRes, out->GetDataType(), executor);
    CHECK_RET(scatterRes != nullptr, nullptr);
    auto viewCopyResult = l0op::ViewCopy(scatterRes, out, executor);
    CHECK_RET(viewCopyResult != nullptr, nullptr);

    return viewCopyResult;
}

static const aclTensor* DoScatterElements(const aclTensor* self, const aclTensor* index, const aclTensor* src,
                                          int64_t dimInput, bool isCopy, const std::string& reduction,
                                          aclOpExecutor* executor, bool includeSelf = true)
{
    const aclTensor* scatterRes = nullptr;
    std::string newReduction = reduction;

    if (CheckUseAicpu(self, index, src, dimInput, reduction)) {
        // 转换BF16数据类型为FP32，因aicpu算子未升精度计算
        if (reduction != "none" && self->GetDataType() == op::DataType::DT_BF16 &&
            src->GetDataType() == op::DataType::DT_BF16) {
            self = l0op::Cast(self, op::DataType::DT_FLOAT, executor);
            src = l0op::Cast(src, op::DataType::DT_FLOAT, executor);
        }
    }
    if (self == nullptr || src == nullptr) {
        return nullptr;
    }

    // 910B走ScatterElementsV2且self 和 out 地址不同时，需要拷贝
    if (isCopy) {
        aclTensor* selfCopy = executor->AllocTensor(self->GetViewShape(), self->GetDataType());
        CHECK_RET(selfCopy != nullptr, nullptr);
        auto copyResult = l0op::TensorMove(self, selfCopy, executor);
        CHECK_RET(copyResult != nullptr, nullptr);
        scatterRes = l0op::ScatterElements(selfCopy, index, src, dimInput, newReduction, executor, includeSelf);
    } else {
        scatterRes = l0op::ScatterElements(self, index, src, dimInput, newReduction, executor, includeSelf);
    }
    CHECK_RET(scatterRes != nullptr, nullptr);

    return scatterRes;
}

static bool IsMeetUpdateShape(const op::Shape& selfShape, const op::Shape& indexShape, const op::Shape& updatesShape,
                              size_t boardCastIdx)
{
    int64_t varDimNum = static_cast<int64_t>(selfShape.GetDimNum());
    // scatterElement要求输入3个shape维度相等，scatterUpdate要求update.shape = indicesShape + varShape[1:]
    if ((static_cast<int64_t>(boardCastIdx) != 0) ||
        (static_cast<int64_t>(updatesShape.GetDim(0)) != static_cast<int64_t>(indexShape.GetDim(0)))) {
        return false;
    }

    for (int64_t i = 1; i < varDimNum; i++) {
        if (static_cast<int64_t>(updatesShape.GetDim(i)) != static_cast<int64_t>(selfShape.GetDim(i)) ||
            static_cast<int64_t>(updatesShape.GetDim(i)) != static_cast<int64_t>(indexShape.GetDim(i))) {
            return false;
        }
    }
    return true;
}

// 只有broadcast场景路由到update
static bool IsRouteToUpdate(const aclTensor* x, const op::Shape& selfShape, const op::Shape& updatesShape,
                            size_t& boardCastIdx)
{
    // update和elements shape约束限制了除第一维之外的viewStride维度都为0才brc
    auto viewShape = x->GetViewShape();
    auto viewStrides = x->GetViewStrides();
    if (op::IsContiguous(x) || viewStrides[boardCastIdx] != 0) {
        return false;
    }

    for (int i = static_cast<int>(viewStrides.size()) - 1; i >= 0; i--) {
        if (viewStrides[i] != 0) {
            boardCastIdx = i;
            break;
        }
    }

    if (!IsMeetUpdateShape(selfShape, viewShape, updatesShape, boardCastIdx) || viewStrides[0] != 1) {
        return false;
    }

    return true;
}

static bool IsMeetScatterAddShape(const op::Shape& selfShape, const op::Shape& indexShape,
                                  const op::Shape& updatesShape, int64_t dim)
{
    int64_t varDimNums = static_cast<int64_t>(selfShape.GetDimNum());
    // scatterElement要求输入3个shape维度相等，scatterAdd要求update.shape = indicesShape + varShape[1:]
    if (dim != 0 || (static_cast<int32_t>(updatesShape.GetDim(0)) != static_cast<int32_t>(indexShape.GetDim(0)))) {
        return false;
    }

    for (int64_t i = 1; i < varDimNums; i++) {
        if (static_cast<int64_t>(updatesShape.GetDim(i)) != static_cast<int64_t>(selfShape.GetDim(i)) ||
            static_cast<int64_t>(updatesShape.GetDim(i)) != static_cast<int64_t>(indexShape.GetDim(i))) {
            return false;
        }
    }
    return true;
}

static aclnnStatus ExecScatterReduceMax(const aclTensor* self, const aclTensor* index, const aclTensor* src,
                                        aclTensor* out, bool includeSelf, aclOpExecutor* executor)
{
    const auto rank = self->GetViewShape().GetDimNum();
    auto copy = executor->AllocTensor(self->GetViewShape(), self->GetDataType());
    CHECK_RET(copy != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const aclTensor* input = l0op::TensorMove(self, copy, executor);
    CHECK_RET(input != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto indices = l0op::Contiguous(index, executor);
    auto updates = l0op::Contiguous(src, executor);
    CHECK_RET(indices != nullptr && updates != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // The experimental arch22 tiler only accepts the last axis. Keep the public
    // first-axis max contract by transposing rank-two inputs around that kernel.
    if (rank == 2) {
        const int64_t permValues[] = {1, 0};
        auto perm = executor->AllocIntArray(permValues, 2);
        CHECK_RET(perm != nullptr, ACLNN_ERR_INNER_NULLPTR);
        input = l0op::Transpose(input, perm, executor);
        indices = l0op::Transpose(indices, perm, executor);
        updates = l0op::Transpose(updates, perm, executor);
        CHECK_RET(input != nullptr && indices != nullptr && updates != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto result = l0op::ScatterElementsNoTranspose(input, indices, updates, 1, REDUCTION_MAX, executor,
                                                       includeSelf);
        CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);
        result = l0op::Transpose(result, perm, executor);
        CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);
        CHECK_RET(l0op::ViewCopy(result, out, executor) != nullptr, ACLNN_ERR_INNER_NULLPTR);
        return ACLNN_SUCCESS;
    }

    auto result = l0op::ScatterElementsNoTranspose(input, indices, updates, 0, REDUCTION_MAX, executor, includeSelf);
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(l0op::ViewCopy(result, out, executor) != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckScatterReduceMaxSize(const aclTensor* tensor, const char* name)
{
    constexpr uint64_t maxElements = std::numeric_limits<uint32_t>::max();
    const auto& shape = tensor->GetViewShape();
    const uint64_t rows = shape[0];
    const uint64_t columns = shape.GetDimNum() == 1 ? 1 : shape[1];
    if (rows > maxElements || columns > maxElements) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON("ScatterReduce", name, op::ToString(shape).GetString(),
                                               "max dimensions must be at most 4294967295");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (columns != 0 && rows > maxElements / columns) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("ScatterReduce", (std::string(name) + " element count").c_str(),
                                              std::to_string(rows * columns).c_str(),
                                              "max element count must be at most 4294967295");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus CheckScatterReduceMaxParams(const aclTensor* self, const aclTensor* index, const aclTensor* src,
                                               const aclTensor* out, int64_t dim)
{
    const auto rank = self->GetViewShape().GetDimNum();
    const auto dtype = self->GetDataType();
    if (dtype != op::DataType::DT_FLOAT && dtype != op::DataType::DT_FLOAT16 && dtype != op::DataType::DT_BF16) {
        OP_LOGE_FOR_INVALID_DTYPE("ScatterReduce", "self", op::ToString(dtype).GetString(), "FLOAT32/FLOAT16/BFLOAT16");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (rank != 1 && rank != 2) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("ScatterReduce", "self rank", std::to_string(rank).c_str(),
                                              "max supports rank 1 or 2");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (dim != 0 && dim != -static_cast<int64_t>(rank)) {
        const auto reason = "max requires dim=0 or " + std::to_string(-static_cast<int64_t>(rank)) + " for rank " +
                            std::to_string(rank);
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("ScatterReduce", "dim", std::to_string(dim).c_str(), reason.c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (index->GetDataType() != op::DataType::DT_INT64) {
        OP_LOGE_FOR_INVALID_DTYPE("ScatterReduce", "index", op::ToString(index->GetDataType()).GetString(), "INT64");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (index->GetViewShape() != src->GetViewShape() || index->GetViewShape().GetDimNum() != rank ||
        (rank == 2 && self->GetViewShape()[1] != src->GetViewShape()[1])) {
        const auto shapes = std::string(op::ToString(self->GetViewShape()).GetString()) + ", " +
                            op::ToString(index->GetViewShape()).GetString() + ", " +
                            op::ToString(src->GetViewShape()).GetString();
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            "ScatterReduce", "self, index, src", shapes.c_str(),
            "max requires equal ranks, matching index/src shapes and matching self/src columns");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (self->GetViewShape() != out->GetViewShape()) {
        const auto shapes = std::string(op::ToString(self->GetViewShape()).GetString()) + ", " +
                            op::ToString(out->GetViewShape()).GetString();
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON("ScatterReduce", "self, out", shapes.c_str(),
                                               "max requires matching self/out shapes");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (!index->IsEmpty()) {
        const auto status = CheckScatterReduceMaxSize(self, "self");
        CHECK_RET(status == ACLNN_SUCCESS, status);
        return CheckScatterReduceMaxSize(src, "src");
    }
    return ACLNN_SUCCESS;
}

static aclnnStatus ExecScatterBase(const aclTensor* self, int64_t dim, const aclTensor* index, const aclTensor* src,
                                   int64_t reduce, aclTensor* out, aclOpExecutor* executor, bool includeSelf = true)
{
    const std::string& reduction = GetReduceStr(reduce);
    auto ret = CheckParams(self, index, src, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 如果是0维，需要扩维成1维进行计算
    bool needUnsqueeze = (self->GetViewShape().GetDimNum() == 0);
    int64_t squeezeDim = 0;

    auto selfContiguous = InitializeTensor(self, executor);
    OP_CHECK(selfContiguous != nullptr,
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "InitializeTensor self failed!"),
             return ACLNN_ERR_INNER_NULLPTR);
    auto srcContiguous = InitializeTensor(src, executor);
    OP_CHECK(srcContiguous != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "InitializeTensor src failed!"),
             return ACLNN_ERR_INNER_NULLPTR);

    if (index->IsEmpty()) {
        auto viewCopyResult = l0op::ViewCopy(selfContiguous, out, executor);
        OP_CHECK(viewCopyResult != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "viewCopy self failed!"),
                 return ACLNN_ERR_INNER_NULLPTR);
        return ACLNN_SUCCESS;
    }

    ret = CheckParams2(self, index, src, out, dim);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    if (GetCurrentPlatformInfo().GetCurNpuArch() == Ops::Base::DAV_2201 && reduce == REDUCE_MAX) {
        return ExecScatterReduceMax(selfContiguous, index, srcContiguous, out, includeSelf, executor);
    }

    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    bool aicoreSupport = true;
    bool scatterAddRegbaseSupport = false;
    bool flag910b = false;
    bool flagRebase = false;
    auto selfType = selfContiguous->GetDataType();
    if (curArch == Ops::Base::DAV_2201 || Ops::NN::AclnnUtil::IsRegbase(curArch)) {
        aicoreSupport = CheckType(selfType, AICORE_910B_DTYPE_SUPPORT_LIST);
        scatterAddRegbaseSupport = CheckType(selfType, SCATTER_ADD_AICORE_REGBASE_DTYPE_SUPPORT_LIST);
        flag910b = !(Ops::NN::AclnnUtil::IsRegbase(curArch));
        flagRebase = Ops::NN::AclnnUtil::IsRegbase(curArch);
    } else {
        // 转换BF16数据类型为FP32，因算子暂不支持BF16
        if (selfType == op::DataType::DT_BF16 || srcContiguous->GetDataType() == op::DataType::DT_BF16) {
            selfContiguous = l0op::Cast(selfContiguous, op::DataType::DT_FLOAT, executor);
            OP_CHECK(selfContiguous != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "cast self failed!"),
                     return ACLNN_ERR_INNER_NULLPTR);
            srcContiguous = l0op::Cast(srcContiguous, op::DataType::DT_FLOAT, executor);
            OP_CHECK(srcContiguous != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "cast src failed!"),
                     return ACLNN_ERR_INNER_NULLPTR);
        }
        aicoreSupport = CheckType(selfContiguous->GetDataType(), AICORE_DTYPE_SUPPORT_LIST);
    }

    aicoreSupport = aicoreSupport && (curArch != Ops::Base::DAV_2002);
    scatterAddRegbaseSupport = scatterAddRegbaseSupport && (reduction == REDUCTION_ADD) &&
                               Ops::NN::AclnnUtil::IsRegbase(curArch);

    int64_t selfDimNum = static_cast<int64_t>(selfContiguous->GetViewShape().GetDimNum());
    int64_t dimFinal = GetFinalDim(dim, selfDimNum);

    auto strides = index->GetViewStrides();
    auto indexShape = index->GetViewShape();
    auto shape = index->GetStorageShape();

    bool aicore910b = aicoreSupport && flag910b;
    // index的步长为[1,0]或者[x,1,0] 且x不为0，是index expand场景，走scatteraddwithsorted,
    // 超过16777216的FP32无法精准表示整数
    bool expandFlag = includeSelf && aicore910b &&
                      ((selfDimNum == TWO_DIM && indexShape[0] < MAX_EXACT_FLOAT && dimFinal != 1) ||
                       (selfDimNum == THREE_DIM && indexShape[0] * indexShape[1] < MAX_EXACT_FLOAT &&
                        dimFinal != TWO_DIM)) &&
                      strides[selfDimNum + NEG_TWO] == 1 && strides[selfDimNum + NEG_ONE] == 0 &&
                      shape.GetDimNum() == 1;
    if (selfDimNum == THREE_DIM) {
        expandFlag = expandFlag && (strides[0] != 0);
    }
    if (expandFlag) {
        if (selfType == op::DataType::DT_UINT8) {
            selfContiguous = l0op::Cast(selfContiguous, op::DataType::DT_INT32, executor);
            OP_CHECK(selfContiguous != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "cast self failed!"),
                     return ACLNN_ERR_INNER_NULLPTR);
            srcContiguous = l0op::Cast(srcContiguous, op::DataType::DT_INT32, executor);
            OP_CHECK(srcContiguous != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "cast src failed!"),
                     return ACLNN_ERR_INNER_NULLPTR);
        }
        const aclTensor* shortcutSelf = PrepareShortcutInput(self, selfContiguous, out, executor);
        CHECK_RET(shortcutSelf != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto scatterRes = DoScatterAddWithSorted(shortcutSelf, index, srcContiguous, out, reduction, dimFinal,
                                                 executor);
        OP_CHECK(scatterRes != nullptr,
                 OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "DoScatterAddWithSorted failed!"),
                 return ACLNN_ERR_INNER_NULLPTR);
        return ACLNN_SUCCESS;
    }

    bool expandFlagRegbase = scatterAddRegbaseSupport && selfDimNum == TWO_DIM && dimFinal != 1 &&
                             strides[selfDimNum + NEG_TWO] == 1 && strides[selfDimNum + NEG_ONE] == 0 &&
                             shape.GetDimNum() == 1;
    if (expandFlagRegbase &&
        IsMeetScatterAddShape(selfContiguous->GetViewShape(), indexShape, srcContiguous->GetViewShape(), dimFinal)) {
        OP_LOGD("Use AICORE for ScatterAdd.");
        op::Shape newViewShape;
        newViewShape.SetDimNum(dimFinal + 1);
        newViewShape[0] = indexShape[0];
        auto indexTmp = executor->CreateView(index, newViewShape, index->GetViewOffset());
        CHECK_RET(indexTmp != nullptr, ACLNN_ERR_INNER_NULLPTR);
        indexTmp->SetDataType(index->GetDataType());

        const aclTensor* shortcutSelf = PrepareShortcutInput(self, selfContiguous, out, executor);
        CHECK_RET(shortcutSelf != nullptr, ACLNN_ERR_INNER_NULLPTR);
        const aclTensor* scatterRes = nullptr;
        if (IsUseScatterAddWithSorted(shortcutSelf, indexTmp, srcContiguous)) {
            auto indexSize = static_cast<int64_t>(indexTmp->Size());
            if (indexSize > 1) {
                auto indicesType = indexTmp->GetDataType();
                auto sortResult = l0op::Sort(indexTmp, -1, false, true, indicesType, executor);
                auto sortIdxOut = std::get<0>(sortResult);
                auto posIdx = std::get<1>(sortResult);
                CHECK_RET(sortIdxOut != nullptr && posIdx != nullptr, ACLNN_ERR_INNER_NULLPTR);
                scatterRes = l0op::ScatterAddWithSorted(shortcutSelf, srcContiguous, sortIdxOut, posIdx, "add",
                                                        executor);
            } else {
                const aclTensor* posTensor = executor->ConvertToTensor(executor->AllocScalar(0),
                                                                       op::DataType::DT_INT32);
                CHECK_RET(posTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
                scatterRes = l0op::ScatterAddWithSorted(shortcutSelf, srcContiguous, indexTmp, posTensor, "add",
                                                        executor);
            }
        } else {
            scatterRes = l0op::ScatterAdd(shortcutSelf, indexTmp, srcContiguous, false, executor);
        }
        CHECK_RET(scatterRes != nullptr, ACLNN_ERR_INNER_NULLPTR);

        scatterRes = needUnsqueeze ? l0op::SqueezeNd(scatterRes, squeezeDim, executor) : scatterRes;
        OP_CHECK(scatterRes != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "squeeze output failed!"),
                 return ACLNN_ERR_INNER_NULLPTR);

        // 转换scatter数据类型和out保持一致
        scatterRes = l0op::Cast(scatterRes, out->GetDataType(), executor);
        OP_CHECK(scatterRes != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "cast output failed!"),
                 return ACLNN_ERR_INNER_NULLPTR);

        auto viewCopyResult = l0op::ViewCopy(scatterRes, out, executor);
        OP_CHECK(viewCopyResult != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "viewCopy output failed!"),
                 return ACLNN_ERR_INNER_NULLPTR);

        return ACLNN_SUCCESS;
    }

    bool idxNeedBoardCast = false;
    size_t boardCastIdx = strides.size() - 1;
    idxNeedBoardCast = IsRouteToUpdate(index, selfContiguous->GetViewShape(), srcContiguous->GetViewShape(),
                                       boardCastIdx);
    if (idxNeedBoardCast && aicoreSupport && Ops::NN::AclnnUtil::IsRegbase(curArch) && dim == 0 &&
        reduction == REDUCTION_NONE) {
        op::Shape newViewShape;
        newViewShape.SetDimNum(boardCastIdx + 1);
        newViewShape[0] = indexShape[0];
        auto indexTmp = executor->CreateView(index, newViewShape, index->GetViewOffset());
        CHECK_RET(indexTmp != nullptr, ACLNN_ERR_INNER_NULLPTR);
        indexTmp->SetDataType(index->GetDataType());

        const aclTensor* shortcutSelf = PrepareShortcutInput(self, selfContiguous, out, executor);
        CHECK_RET(shortcutSelf != nullptr, ACLNN_ERR_INNER_NULLPTR);
        const aclTensor* scatterRes = l0op::ScatterUpdate(shortcutSelf, indexTmp, srcContiguous, executor, false);
        CHECK_RET(scatterRes != nullptr, ACLNN_ERR_INNER_NULLPTR);

        scatterRes = needUnsqueeze ? l0op::SqueezeNd(scatterRes, squeezeDim, executor) : scatterRes;
        OP_CHECK(scatterRes != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "squeeze output failed!"),
                 return ACLNN_ERR_INNER_NULLPTR);

        // 转换scatter数据类型和out保持一致
        scatterRes = l0op::Cast(scatterRes, out->GetDataType(), executor);
        OP_CHECK(scatterRes != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "cast output failed!"),
                 return ACLNN_ERR_INNER_NULLPTR);

        auto viewCopyResult = l0op::ViewCopy(scatterRes, out, executor);
        OP_CHECK(viewCopyResult != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "viewCopy output failed!"),
                 return ACLNN_ERR_INNER_NULLPTR);

        return ACLNN_SUCCESS;
    }

    const aclTensor* indexContiguous = InitializeTensor(index, executor);
    OP_CHECK(indexContiguous != nullptr,
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "InitializeTensor index failed!"),
             return ACLNN_ERR_INNER_NULLPTR);

    CHECK_COND(selfDimNum - 1 >= 0, ACLNN_ERR_PARAM_INVALID, "self dim num must be greater than 0");
    std::vector<int64_t> perm(selfDimNum);
    for (size_t i = 0; i < static_cast<size_t>(selfDimNum); ++i) {
        perm[i] = i;
    }
    std::swap(perm[dimFinal], perm[selfDimNum - 1]);
    auto valuePerm = executor->AllocIntArray(perm.data(), selfDimNum);
    OP_CHECK(valuePerm != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "alloc intarray failed!"),
             return ACLNN_ERR_INNER_NULLPTR);

    int64_t dimInput = dimFinal;
    // 310P统一走aicpu,无需Transpose
    bool needTranspose = (dimFinal != (selfDimNum - 1)) && aicoreSupport && (!Ops::NN::AclnnUtil::IsRegbase(curArch));
    if (needTranspose) {
        selfContiguous = l0op::Transpose(selfContiguous, valuePerm, executor);
        OP_CHECK(selfContiguous != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "transpose self failed!"),
                 return ACLNN_ERR_INNER_NULLPTR);
        indexContiguous = l0op::Transpose(indexContiguous, valuePerm, executor);
        OP_CHECK(indexContiguous != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "transpose index failed!"),
                 return ACLNN_ERR_INNER_NULLPTR);
        srcContiguous = l0op::Transpose(srcContiguous, valuePerm, executor);
        OP_CHECK(srcContiguous != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "transpose src failed!"),
                 return ACLNN_ERR_INNER_NULLPTR);
        dimInput = selfDimNum - 1;
    }

    if (aicore910b && !includeSelf &&
        !l0op::UseScatterElementsV2(selfContiguous, indexContiguous, srcContiguous, dimInput, selfDimNum, reduction)) {
        const auto shapes = std::string(op::ToString(self->GetViewShape()).GetString()) + ", " +
                            op::ToString(index->GetViewShape()).GetString() + ", " +
                            op::ToString(src->GetViewShape()).GetString();
        const auto reason = "For includeSelf=false with dim=" + std::to_string(dim) + " (normalized to " +
                            std::to_string(dimFinal) + "), self/index/src sizes must match on every axis except " +
                            std::to_string(dimFinal) + " and " + std::to_string(perm[0]);
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON("ScatterReduce", "self, index, src", shapes.c_str(), reason.c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }

    if (aicore910b) {
        // linear index，转换负数索引并输出int32索引
        indexContiguous = l0op::LinearIndex(indexContiguous, selfContiguous, -1, false, executor);
        OP_CHECK(indexContiguous != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "LinearIndex failed!"),
                 return ACLNN_ERR_INNER_NULLPTR);
    }

    bool isCopy = (flagRebase || aicore910b) && self->GetData() != out->GetData();
    const aclTensor* scatterRes = DoScatterElements(selfContiguous, indexContiguous, srcContiguous, dimInput, isCopy,
                                                    reduction, executor, includeSelf);
    OP_CHECK(scatterRes != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "DoScatterElements failed!"),
             return ACLNN_ERR_INNER_NULLPTR);

    scatterRes = needTranspose ? l0op::Transpose(scatterRes, valuePerm, executor) : scatterRes;
    OP_CHECK(scatterRes != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "transpose output failed!"),
             return ACLNN_ERR_INNER_NULLPTR);

    scatterRes = needUnsqueeze ? l0op::SqueezeNd(scatterRes, squeezeDim, executor) : scatterRes;
    OP_CHECK(scatterRes != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "squeeze output failed!"),
             return ACLNN_ERR_INNER_NULLPTR);

    // 转换scatter数据类型和out保持一致
    scatterRes = l0op::Cast(scatterRes, out->GetDataType(), executor);
    OP_CHECK(scatterRes != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "cast output failed!"),
             return ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyResult = l0op::ViewCopy(scatterRes, out, executor);
    OP_CHECK(viewCopyResult != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "viewCopy output failed!"),
             return ACLNN_ERR_INNER_NULLPTR);

    return ACLNN_SUCCESS;
}

static bool isScalarComplex(const aclScalar* data)
{
    return data->GetDataType() == op::DataType::DT_COMPLEX64 || data->GetDataType() == op::DataType::DT_COMPLEX128;
}

static bool isTensorComplex(const aclTensor* data)
{
    return data->GetDataType() == op::DataType::DT_COMPLEX64 || data->GetDataType() == op::DataType::DT_COMPLEX128;
}

static aclnnStatus ExecScatterGetWorkspaceSize(const aclTensor* self, int64_t dim, const aclTensor* index,
                                               const aclTensor* src, int64_t reduce, aclTensor* out,
                                               uint64_t* workspaceSize, aclOpExecutor** executor,
                                               bool includeSelf = true)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    OP_CHECK(uniqueExecutor.get() != nullptr,
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_CREATE_EXECUTOR, "CREATE_EXECUTOR failed!"),
             return ACLNN_ERR_INNER_CREATE_EXECUTOR);
    bool supportNoTranspose = !(GetCurrentPlatformInfo().GetCurNpuArch() == Ops::Base::DAV_2201 &&
                                reduce == REDUCE_MAX) &&
                              includeSelf && l0op::SupportNoTranspose(self, index, src, dim, GetReduceStr(reduce));
    aclnnStatus ret;
    if (supportNoTranspose) {
        ret = ExecScatterNoTranspose(self, dim, index, src, reduce, out, uniqueExecutor.get(), includeSelf);
    } else {
        ret = ExecScatterBase(self, dim, index, src, reduce, out, uniqueExecutor.get(), includeSelf);
    }
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ret;
}

static bool IsBoundedLowMemoryLayout(const aclTensor* tensor)
{
    // PyTorch presents contiguous rank-three tensors as NCL. Its physical
    // layout is the same dense row-major layout consumed by the ND kernel.
    return tensor->GetStorageFormat() == ge::FORMAT_ND ||
           (tensor->GetStorageFormat() == ge::FORMAT_NCL && tensor->GetViewShape().GetDimNum() == 3);
}

static aclnnStatus ExecScatterReduceGetWorkspaceSize(const aclTensor* self, int64_t dim, const aclTensor* index,
                                                     const aclTensor* src, int64_t reduce, bool includeSelf,
                                                     aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor,
                                                     bool allowBoundedLowMemory = false)
{
    CHECK_COND(IsValidScatterReduce(reduce), ACLNN_ERR_PARAM_INVALID,
               "reduce must be one of [0(none), 1(add), 2(mul), 3(max), 4(min), 5(mean)].");
    CHECK_COND(!RejectUnsupported950IncludeSelf(reduce, includeSelf), ACLNN_ERR_PARAM_INVALID,
               "Ascend 950 ScatterReduce add/mul requires include_self=true.");

    // Tensor.scatter_reduce clones self before calling ACLNN with self == out.
    // Specialize only that bounded, contiguous FP32 sum path. Other APIs and
    // out-of-place/view cases retain their existing dispatch and copy semantics.
    if (allowBoundedLowMemory && self != nullptr && index != nullptr && src != nullptr && out != nullptr &&
        GetCurrentPlatformInfo().GetCurNpuArch() == Ops::Base::DAV_2201 && reduce == 1 && includeSelf &&
        self->GetDataType() == op::DataType::DT_FLOAT && src->GetDataType() == op::DataType::DT_FLOAT &&
        out->GetDataType() == op::DataType::DT_FLOAT && index->GetDataType() == op::DataType::DT_INT64 &&
        self->GetData() == out->GetData() && self->GetViewOffset() == out->GetViewOffset() &&
        self->GetViewShape() == out->GetViewShape() && op::IsContiguous(self) && op::IsContiguous(index) &&
        op::IsContiguous(src) && op::IsContiguous(out) && IsBoundedLowMemoryLayout(self) &&
        IsBoundedLowMemoryLayout(index) && IsBoundedLowMemoryLayout(src) && IsBoundedLowMemoryLayout(out) &&
        GetFinalDim(dim, std::max<int64_t>(self->GetViewShape().GetDimNum(), 1)) ==
            static_cast<int64_t>(std::max<size_t>(self->GetViewShape().GetDimNum(), 1)) - 1 &&
        ScatterElementsV2LowMemory::IsBoundedFirstAxisShape(self->GetViewShape(), index->GetViewShape(),
                                                            src->GetViewShape(), dim,
                                                            GetCurrentPlatformInfo().GetVectorCoreNum())) {
        auto uniqueExecutor = CREATE_EXECUTOR();
        OP_CHECK(uniqueExecutor.get() != nullptr,
                 OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_CREATE_EXECUTOR, "CREATE_EXECUTOR failed!"),
                 return ACLNN_ERR_INNER_CREATE_EXECUTOR);
        auto ret = ExecScatterNoTranspose(self, dim, index, src, reduce, out, uniqueExecutor.get(), includeSelf);
        CHECK_RET(ret == ACLNN_SUCCESS, ret);
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        OP_LOGD("ScatterReduce bounded first-axis low-memory workspace: %lu.", *workspaceSize);
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    return ExecScatterGetWorkspaceSize(self, dim, index, src, reduce, out, workspaceSize, executor, includeSelf);
}

static aclnnStatus RunScatter(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

static void CheckFormat(const aclTensor* self)
{
    ge::Format selfStorageFormat = self->GetStorageFormat();
    if (selfStorageFormat == ge::Format::FORMAT_FRACTAL_NZ) {
        OP_LOGW("aclnnScatterValue/aclnnInplaceScatterValue doesn't support format NZ.");
    }
}

// src is the single-element tensor converted from the Scalar API's value.
static aclnnStatus ExecScatterScalar(const aclTensor* self, int64_t dim, const aclTensor* index, const aclTensor* src,
                                     int64_t reduce, aclTensor* out, aclOpExecutor* executor)
{
    auto ret = CheckParams(self, index, src, out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    CHECK_RET(CheckDimRange(self, dim), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckShape(self, index, out, dim), ACLNN_ERR_PARAM_INVALID);

    auto selfContiguous = InitializeTensor(self, executor);
    CHECK_RET(selfContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto indexContiguous = InitializeTensor(index, executor);
    CHECK_RET(indexContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto srcContiguous = InitializeTensor(src, executor);
    CHECK_RET(srcContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto dimFinal = GetFinalDim(dim, selfContiguous->GetViewShape().GetDimNum());
    auto scatterRes = DoScatterElements(selfContiguous, indexContiguous, srcContiguous, dimFinal,
                                        self->GetData() != out->GetData(), GetReduceStr(reduce), executor);
    CHECK_RET(scatterRes != nullptr, ACLNN_ERR_INNER_NULLPTR);
    if (self->GetViewShape().GetDimNum() == 0) {
        scatterRes = l0op::SqueezeNd(scatterRes, int64_t{0}, executor);
        CHECK_RET(scatterRes != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    auto viewCopyResult = l0op::ViewCopy(scatterRes, out, executor);
    OP_CHECK(viewCopyResult != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "viewCopy output failed!"),
             return ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

static bool IsDenseScatterTensor(const aclTensor* tensor)
{
    const auto format = tensor->GetStorageFormat();
    const bool plain = format == ge::FORMAT_ND || format == ge::FORMAT_NCL || format == ge::FORMAT_NCHW ||
                       format == ge::FORMAT_NHWC || format == ge::FORMAT_NCDHW || format == ge::FORMAT_NDHWC;
    return plain && op::IsContiguous(tensor) && tensor->GetViewOffset() == 0;
}

// torch_npu can describe a dense tensor with a flat backing allocation.
// Preserve the caller's metadata and expose the logical dimensions to tiling.
static const aclTensor* DenseScatterView(const aclTensor* tensor, aclOpExecutor* executor)
{
    if (tensor->GetStorageShape() == tensor->GetViewShape()) {
        return tensor;
    }
    auto view = executor->CreateView(tensor, tensor->GetViewShape(), tensor->GetViewOffset());
    CHECK_RET(view != nullptr, nullptr);
    view->SetStorageShape(tensor->GetViewShape());
    return view;
}

static bool CanScatterValueFast(const aclTensor* self, const aclTensor* index, int64_t dim)
{
    const auto dtype = self->GetDataType();
    return GetCurrentPlatformInfo().GetCurNpuArch() == Ops::Base::DAV_3510 &&
           (dtype == op::DataType::DT_FLOAT || dtype == op::DataType::DT_BF16) &&
           index->GetDataType() == op::DataType::DT_INT64 && IsDenseScatterTensor(self) &&
           IsDenseScatterTensor(index) &&
           ScatterElementsFast::CanFlatten(self->GetViewShape(), index->GetViewShape(), dim);
}

static aclnnStatus ExecScatterValueGetWorkspaceSize(const aclTensor* self, int64_t dim, const aclTensor* index,
                                                    const aclScalar* value, int64_t reduce, aclTensor* out,
                                                    uint64_t* workspaceSize, aclOpExecutor** executor)
{
    auto uniqueExecutor = CREATE_EXECUTOR();
    OP_CHECK(uniqueExecutor.get() != nullptr,
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_CREATE_EXECUTOR, "CREATE_EXECUTOR failed!"),
             return ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // index为nullptr直接报错返回
    CHECK_COND(((self != nullptr) && (index != nullptr) && (value != nullptr) && (out != nullptr)),
               ACLNN_ERR_PARAM_NULLPTR, "self, index, value, out cannot be nullptr!");

    CHECK_COND(isTensorComplex(self) || !isScalarComplex(value), ACLNN_ERR_PARAM_INVALID,
               "When value is COMPLEX, the data type of self must be COMPLEX.");

    // 检查格式
    CheckFormat(self);

    if (index->IsEmpty()) {
        auto selfContiguous = InitializeTensor(self, uniqueExecutor.get());
        OP_CHECK(selfContiguous != nullptr,
                 OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "InitializeTensor self failed!"),
                 return ACLNN_ERR_INNER_NULLPTR);

        auto viewCopyResult = l0op::ViewCopy(selfContiguous, out, uniqueExecutor.get());
        OP_CHECK(viewCopyResult != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "viewCopy self failed!"),
                 return ACLNN_ERR_INNER_NULLPTR);

        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    if (self == out && reduce == REDUCE_NONE && CanScatterValueFast(self, index, dim)) {
        const int64_t axis = GetFinalDim(dim, self->GetViewShape().GetDimNum());
        auto dataView = DenseScatterView(self, uniqueExecutor.get());
        auto indexView = DenseScatterView(index, uniqueExecutor.get());
        OP_CHECK(dataView != nullptr && indexView != nullptr,
                 OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "Failed to create dense scatter views."),
                 return ACLNN_ERR_INNER_NULLPTR);
        // Keep the destination bit pattern, including signed zero, in the launch
        // attributes. No executor tensor or device workspace is needed for it.
        uint32_t bits;
        if (self->GetDataType() == op::DataType::DT_BF16) {
            bits = value->ToBf16().value;
        } else {
            const float converted = value->ToFloat();
            std::memcpy(&bits, &converted, sizeof(bits));
        }
        auto result = l0op::ScatterValueFast(dataView, indexView, axis, bits, uniqueExecutor.get());
        CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto src = uniqueExecutor.get()->ConvertToTensor(value, self->GetDataType());
    OP_CHECK(src != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "ConvertToTensor value failed!"),
             return ACLNN_ERR_INNER_NULLPTR);
    aclnnStatus res;
    if (Ops::NN::AclnnUtil::IsRegbase() &&
        l0op::UseScatterElementsV2(self, index, src, dim, self->GetViewShape().GetDimNum(), GetReduceStr(reduce))) {
        res = ExecScatterScalar(self, dim, index, src, reduce, out, uniqueExecutor.get());
        CHECK_RET(res == ACLNN_SUCCESS, res);
    } else {
        bool supportNoTranspose = l0op::SupportNoTranspose(self, index, src, dim, GetReduceStr(reduce));
        // Arch22 BOOL overwrite uses the tensor-update kernel, which reads one update per index.
        if (self->GetViewShape().GetDimNum() != 0 && (!supportNoTranspose || IsArch22BoolOverwrite(self, reduce))) {
            auto indexShape = GetTensorShape(index, uniqueExecutor.get());
            OP_CHECK(indexShape != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "get indexShape failed!"),
                     return ACLNN_ERR_INNER_NULLPTR);
            src = l0op::BroadcastTo(src, indexShape, uniqueExecutor.get());
            OP_CHECK(src != nullptr, OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_NULLPTR, "value broadcast failed!"),
                     return ACLNN_ERR_INNER_NULLPTR);
        }

        if (supportNoTranspose) {
            res = ExecScatterNoTranspose(self, dim, index, src, reduce, out, uniqueExecutor.get());
        } else {
            res = ExecScatterBase(self, dim, index, src, reduce, out, uniqueExecutor.get());
        }
    }
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return res;
}

// 非inplace
aclnnStatus aclnnScatterGetWorkspaceSize(const aclTensor* self, int64_t dim, const aclTensor* index,
                                         const aclTensor* src, int64_t reduce, aclTensor* out, uint64_t* workspaceSize,
                                         aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    L2_DFX_PHASE_1(aclnnScatter, DFX_IN(self, dim, index, src, reduce), DFX_OUT(out));
    return ExecScatterGetWorkspaceSize(self, dim, index, src, reduce, out, workspaceSize, executor);
}

aclnnStatus aclnnScatterValueGetWorkspaceSize(const aclTensor* self, int64_t dim, const aclTensor* index,
                                              const aclScalar* value, int64_t reduce, aclTensor* out,
                                              uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    L2_DFX_PHASE_1(aclnnScatterValue, DFX_IN(self, dim, index, value, reduce), DFX_OUT(out));
    return ExecScatterValueGetWorkspaceSize(self, dim, index, value, reduce, out, workspaceSize, executor);
}

aclnnStatus aclnnScatterReduceGetWorkspaceSize(const aclTensor* self, int64_t dim, const aclTensor* index,
                                               const aclTensor* src, int64_t reduce, bool includeSelf, aclTensor* out,
                                               uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    L2_DFX_PHASE_1(aclnnScatterReduce, DFX_IN(self, dim, index, src, reduce, includeSelf), DFX_OUT(out));
    CHECK_COND(!RejectUnsupported950IncludeSelf(reduce, includeSelf), ACLNN_ERR_PARAM_INVALID,
               "Ascend 950 ScatterReduce add/mul requires include_self=true.");

    // A2/A3 support FP32 sum and first-axis FP32/FP16/BF16 max.
    // Each path validates its AI Core shape constraints before dispatch.
    // 310P (Ops::Base::DAV_2002) is not affected.
    if (reduce == REDUCE_MAX && GetCurrentPlatformInfo().GetCurNpuArch() == Ops::Base::DAV_2201) {
        auto status = CheckParams(self, index, src, out);
        CHECK_RET(status == ACLNN_SUCCESS, status);
        status = CheckScatterReduceMaxParams(self, index, src, out, dim);
        CHECK_RET(status == ACLNN_SUCCESS, status);
    }
    if (self != nullptr) {
        auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
        if (curArch == Ops::Base::DAV_2201) {
            const std::string& reduction = GetReduceStr(reduce);
            if (!(self->GetDataType() == op::DataType::DT_FLOAT && reduction == REDUCTION_ADD) &&
                reduce != REDUCE_MAX) {
                OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                        "scatter_reduce supports FP32 sum and first-axis FP32/FP16/BF16 max with INT64 index. "
                        "Got dtype=%s, reduce=%s, include_self=%d.",
                        op::ToString(self->GetDataType()).GetString(), reduction.c_str(), includeSelf ? 1 : 0);
                return ACLNN_ERR_PARAM_INVALID;
            }
        }
    }

    return ExecScatterReduceGetWorkspaceSize(self, dim, index, src, reduce, includeSelf, out, workspaceSize, executor,
                                             true);
}

aclnnStatus aclnnScatterAddGetWorkspaceSize(const aclTensor* self, int64_t dim, const aclTensor* index,
                                            const aclTensor* src, aclTensor* out, uint64_t* workspaceSize,
                                            aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    constexpr bool includeSelf = true;

    L2_DFX_PHASE_1(aclnnScatterAdd, DFX_IN(self, dim, index, src), DFX_OUT(out));
    return ExecScatterReduceGetWorkspaceSize(self, dim, index, src, REDUCE_ADD, includeSelf, out, workspaceSize,
                                             executor);
}

aclnnStatus aclnnScatter(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnScatter);
    return RunScatter(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnScatterValue(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnScatterValue);
    return RunScatter(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnScatterReduce(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnScatterReduce);
    return RunScatter(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnScatterAdd(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnScatterAdd);
    return RunScatter(workspace, workspaceSize, executor, stream);
}

// inplace
aclnnStatus aclnnInplaceScatterGetWorkspaceSize(aclTensor* selfRef, int64_t dim, const aclTensor* index,
                                                const aclTensor* src, int64_t reduce, uint64_t* workspaceSize,
                                                aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    L2_DFX_PHASE_1(aclnnInplaceScatter, DFX_IN(selfRef, dim, index, src, reduce), DFX_OUT(selfRef));
    auto out = const_cast<aclTensor*>(selfRef);
    return ExecScatterGetWorkspaceSize(selfRef, dim, index, src, reduce, out, workspaceSize, executor);
}

aclnnStatus aclnnInplaceScatterReduceGetWorkspaceSize(aclTensor* selfRef, int64_t dim, const aclTensor* index,
                                                      const aclTensor* src, int64_t reduce, bool includeSelf,
                                                      uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    L2_DFX_PHASE_1(aclnnInplaceScatterReduce, DFX_IN(selfRef, dim, index, src, reduce, includeSelf), DFX_OUT(selfRef));
    CHECK_COND(!RejectUnsupported950IncludeSelf(reduce, includeSelf), ACLNN_ERR_PARAM_INVALID,
               "Ascend 950 ScatterReduce add/mul requires include_self=true.");

    // A2/A3 support FP32 sum and first-axis FP32/FP16/BF16 max.
    // Each path validates its AI Core shape constraints before dispatch.
    // 310P (Ops::Base::DAV_2002) is not affected.
    if (reduce == REDUCE_MAX && GetCurrentPlatformInfo().GetCurNpuArch() == Ops::Base::DAV_2201) {
        auto status = CheckParams(selfRef, index, src, selfRef);
        CHECK_RET(status == ACLNN_SUCCESS, status);
        status = CheckScatterReduceMaxParams(selfRef, index, src, selfRef, dim);
        CHECK_RET(status == ACLNN_SUCCESS, status);
    }
    if (selfRef != nullptr) {
        auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
        if (curArch == Ops::Base::DAV_2201) {
            const std::string& reduction = GetReduceStr(reduce);
            if (!(selfRef->GetDataType() == op::DataType::DT_FLOAT && reduction == REDUCTION_ADD) &&
                reduce != REDUCE_MAX) {
                OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                        "scatter_reduce supports FP32 sum and first-axis FP32/FP16/BF16 max with INT64 index. "
                        "Got dtype=%s, reduce=%s, include_self=%d.",
                        op::ToString(selfRef->GetDataType()).GetString(), reduction.c_str(), includeSelf ? 1 : 0);
                return ACLNN_ERR_PARAM_INVALID;
            }
        }
    }

    auto out = const_cast<aclTensor*>(selfRef);
    return ExecScatterReduceGetWorkspaceSize(selfRef, dim, index, src, reduce, includeSelf, out, workspaceSize,
                                             executor, true);
}

aclnnStatus aclnnInplaceScatterValueGetWorkspaceSize(aclTensor* selfRef, int64_t dim, const aclTensor* index,
                                                     const aclScalar* value, int64_t reduce, uint64_t* workspaceSize,
                                                     aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);

    L2_DFX_PHASE_1(aclnnInplaceScatterValue, DFX_IN(selfRef, dim, index, value, reduce), DFX_OUT(selfRef));
    auto out = const_cast<aclTensor*>(selfRef);
    return ExecScatterValueGetWorkspaceSize(selfRef, dim, index, value, reduce, out, workspaceSize, executor);
}

aclnnStatus aclnnInplaceScatter(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnInplaceScatter);
    return RunScatter(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnInplaceScatterReduce(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                      aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnInplaceScatterReduce);
    return RunScatter(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnInplaceScatterValue(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                     aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnInplaceScatterValue);
    return RunScatter(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
