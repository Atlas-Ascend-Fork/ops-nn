/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "norm/norm_common/op_host/op_api/norm_tensor_util.h"
#include "batch_norm.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/reshape.h"
#include "level0/squeeze.h"
#include "level0/fill.h"
#include "aclnn_kernels/transdata.h"
#include "aclnn_kernels/transpose.h"
#include "level0/unsqueeze.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/tensor_view_utils.h"
#include "op_api/aclnn_util_nn.h"
#include "aclnn_batch_norm.h"
#include "op_common/op_host/util/op_const_def.h"
#include "log/log.h"

#include "batch_norm_graph.h"

using Ops::NN::BN2D_INPUT_DIMS;
using Ops::NN::GetBatchNormDimC;
using Ops::NN::MAX_BN_DIMS;
using namespace op;
#ifdef __cplusplus
extern "C" {
#endif
namespace {
constexpr size_t MIN_BN_DIMS = 2;

// 根据API定义，需要列出所能支持的所有dtype
static const std::initializer_list<op::DataType>& GetSupportDtypeList(NpuArch npuArch)
{
    static const std::initializer_list<op::DataType> emptyDtypes = {};
    static const std::initializer_list<op::DataType> DTYPE_SUPPORT_910BCD_LIST = {
        op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};
    static const std::initializer_list<op::DataType> DTYPE_SUPPORT_310P_910_LIST = {op::DataType::DT_FLOAT,
                                                                                    op::DataType::DT_FLOAT16};
    static const std::map<NpuArch, std::initializer_list<op::DataType>> dataTypeSupportedMap = {
        {Ops::Base::DAV_2002, DTYPE_SUPPORT_310P_910_LIST}, {Ops::Base::DAV_1001, DTYPE_SUPPORT_310P_910_LIST},
        {Ops::Base::DAV_2201, DTYPE_SUPPORT_910BCD_LIST},   {Ops::Base::DAV_3510, DTYPE_SUPPORT_910BCD_LIST},
        {Ops::Base::DAV_9201, DTYPE_SUPPORT_910BCD_LIST},   {Ops::Base::DAV_9202, DTYPE_SUPPORT_910BCD_LIST}};

    auto found = dataTypeSupportedMap.find(npuArch);
    if (found == dataTypeSupportedMap.end()) {
        return emptyDtypes;
    }
    return found->second;
}

static bool CheckNotNull(const aclTensor* input, const aclTensor* out, const aclTensor* saveMean,
                         const aclTensor* saveInvstd, bool training)
{
    OP_CHECK_NULL(input, return false);
    OP_CHECK_NULL(out, return false);

    if (training) {
        OP_CHECK_NULL(saveMean, return false);
        OP_CHECK_NULL(saveInvstd, return false);
    }
    return true;
}

static bool CheckDtypeValid(const aclTensor* input, const aclTensor* out, const aclTensor* saveMean,
                            const aclTensor* saveInvstd, bool training)
{
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    const auto& DTYPE_SUPPORT_LIST_CURRENT = GetSupportDtypeList(curArch);
    if (DTYPE_SUPPORT_LIST_CURRENT.size() == 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "support for npuArch %u is not implemented", static_cast<uint32_t>(curArch));
        return false;
    }

    OP_CHECK_DTYPE_NOT_SUPPORT(input, DTYPE_SUPPORT_LIST_CURRENT, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(out, DTYPE_SUPPORT_LIST_CURRENT, return false);

    if (training) {
        OP_CHECK_DTYPE_NOT_SUPPORT(saveMean, DTYPE_SUPPORT_LIST_CURRENT, return false);
        OP_CHECK_DTYPE_NOT_SUPPORT(saveInvstd, DTYPE_SUPPORT_LIST_CURRENT, return false);
    }
    return true;
}

static bool CheckOtherDtypeValid(const aclTensor* weight, const aclTensor* bias, const aclTensor* runningMean,
                                 const aclTensor* runningVar)
{
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    const auto& DTYPE_SUPPORT_LIST_CURRENT = GetSupportDtypeList(curArch);
    if (weight != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(weight, DTYPE_SUPPORT_LIST_CURRENT, return false);
    }
    if (bias != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(bias, DTYPE_SUPPORT_LIST_CURRENT, return false);
    }
    if (runningMean != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(runningMean, DTYPE_SUPPORT_LIST_CURRENT, return false);
    }
    if (runningVar != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(runningVar, DTYPE_SUPPORT_LIST_CURRENT, return false);
    }
    return true;
}

static bool CheckFormat(const aclTensor* input, const aclTensor* out)
{
    auto inputFormat = input->GetStorageFormat();
    auto outputFormat = out->GetStorageFormat();
    if (inputFormat != outputFormat) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Format of input and output should be equal, input [%s], output [%s].",
                op::ToString(inputFormat).GetString(), op::ToString(outputFormat).GetString());
        return false;
    }

    if (Ops::NN::AclnnUtil::IsRegbase()) {
        if ((input->GetViewShape().GetDimNum() == MAX_BN_DIMS) &&
            ((inputFormat != Format::FORMAT_NCDHW) && (inputFormat != Format::FORMAT_NDHWC))) {
            OP_LOGE_FOR_INVALID_FORMAT("aclnnBatchNorm", "input", op::ToString(inputFormat).GetString(),
                                       "NCDHW or NDHWC when input dim is 5");
            return false;
        }

        if ((out->GetViewShape().GetDimNum() == MAX_BN_DIMS) &&
            ((outputFormat != Format::FORMAT_NCDHW) && (outputFormat != Format::FORMAT_NDHWC))) {
            OP_LOGE_FOR_INVALID_FORMAT("aclnnBatchNorm", "output", op::ToString(outputFormat).GetString(),
                                       "NCDHW or NDHWC when output dim is 5");
            return false;
        }
    } else {
        // 5维ND放行，由主流程ReFormat为NCDHW自动处理（issue#7146）；其余非NCDHW格式维持原有校验
        if ((input->GetViewShape().GetDimNum() == MAX_BN_DIMS) && (inputFormat != Format::FORMAT_NCDHW) &&
            (inputFormat != Format::FORMAT_ND)) {
            OP_LOGE_FOR_INVALID_FORMAT("aclnnBatchNorm", "input", op::ToString(inputFormat).GetString(),
                                       "NCDHW or ND when input dim is 5");
            return false;
        }

        if ((out->GetViewShape().GetDimNum() == MAX_BN_DIMS) && (outputFormat != Format::FORMAT_NCDHW) &&
            (outputFormat != Format::FORMAT_ND)) {
            OP_LOGE_FOR_INVALID_FORMAT("aclnnBatchNorm", "output", op::ToString(outputFormat).GetString(),
                                       "NCDHW or ND when output dim is 5");
            return false;
        }
    }

    if (op::IsPrivateFormat(input->GetStorageFormat())) {
        OP_LOGE_FOR_INVALID_FORMAT("aclnnBatchNorm", "input", op::ToString(inputFormat).GetString(),
                                   "ND, NCL, NCHW or NCDHW");
        return false;
    }
    return true;
}

static bool CheckShape(const aclTensor* input, const aclTensor* out)
{
    const int max_check_nums = 8;
    OP_CHECK_MAX_DIM(input, max_check_nums, return false);
    OP_CHECK_MIN_DIM(input, MIN_BN_DIMS, return false);
    OP_CHECK_MAX_DIM(out, max_check_nums, return false);
    OP_CHECK_MIN_DIM(out, MIN_BN_DIMS, return false);

    OP_CHECK_SHAPE_NOT_EQUAL(out, input, return false);
    return true;
}

static bool CheckOtherShape(const aclTensor* input, int64_t dimC, const aclTensor* weight, const aclTensor* bias,
                            const aclTensor* runningMean, const aclTensor* runningVar)
{
    if (weight != nullptr && (weight->GetViewShape().GetDimNum() != 1 || weight->GetViewShape()[0] != dimC)) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            "aclnnBatchNorm", "weight", op::ToString(weight->GetViewShape()).GetString(),
            (std::string("dim should be one and shape should be [") + std::to_string(dimC) +
             "] (channel size of input, input shape is " + op::ToString(input->GetViewShape()).GetString() + ")")
                .c_str());
        return false;
    }
    if (bias != nullptr && (bias->GetViewShape().GetDimNum() != 1 || bias->GetViewShape()[0] != dimC)) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            "aclnnBatchNorm", "bias", op::ToString(bias->GetViewShape()).GetString(),
            (std::string("dim should be one and shape should be [") + std::to_string(dimC) +
             "] (channel size of input, input shape is " + op::ToString(input->GetViewShape()).GetString() + ")")
                .c_str());
        return false;
    }
    if (runningMean != nullptr &&
        (runningMean->GetViewShape().GetDimNum() != 1 || runningMean->GetViewShape()[0] != dimC)) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            "aclnnBatchNorm", "runningMean", op::ToString(runningMean->GetViewShape()).GetString(),
            (std::string("dim should be one and shape should be [") + std::to_string(dimC) +
             "] (channel size of input, input shape is " + op::ToString(input->GetViewShape()).GetString() + ")")
                .c_str());
        return false;
    }
    if (runningVar != nullptr &&
        (runningVar->GetViewShape().GetDimNum() != 1 || runningVar->GetViewShape()[0] != dimC)) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            "aclnnBatchNorm", "runningVar", op::ToString(runningVar->GetViewShape()).GetString(),
            (std::string("dim should be one and shape should be [") + std::to_string(dimC) +
             "] (channel size of input, input shape is " + op::ToString(input->GetViewShape()).GetString() + ")")
                .c_str());
        return false;
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensor* input, const aclTensor* weight, const aclTensor* bias,
                               const aclTensor* runningMean, const aclTensor* runningVar, const aclTensor* output,
                               const aclTensor* saveMean, const aclTensor* saveInvstd, bool training)
{
    CHECK_RET(CheckDtypeValid(input, output, saveMean, saveInvstd, training), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckOtherDtypeValid(weight, bias, runningMean, runningVar), ACLNN_ERR_PARAM_INVALID);

    CHECK_RET(CheckFormat(input, output), ACLNN_ERR_PARAM_INVALID);

    CHECK_RET(CheckShape(input, output), ACLNN_ERR_PARAM_INVALID);
    int64_t dimC = GetBatchNormDimC(input);
    CHECK_RET(CheckOtherShape(input, dimC, weight, bias, runningMean, runningVar), ACLNN_ERR_PARAM_INVALID);

    if (training) {
        const op::Shape expectWeightShape = op::Shape{dimC};
        OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(saveMean, expectWeightShape, return ACLNN_ERR_PARAM_INVALID);
        OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(saveInvstd, expectWeightShape, return ACLNN_ERR_PARAM_INVALID);
    }
    return ACLNN_SUCCESS;
}

}; // namespace

static aclnnStatus HandleBatchNormEmptyTensor(const aclTensor* input, aclTensor* saveMean, aclTensor* saveInvstd,
                                              aclOpExecutor* executor, bool& emptyHandled)
{
    emptyHandled = false;
    if (!input->IsEmpty()) {
        return ACLNN_SUCCESS;
    }
    if (saveMean != nullptr) {
        auto ret = op::ProcessEmptyTensorWithValue(saveMean, 0, executor);
        CHECK_RET(ret == ACLNN_SUCCESS, ret);
    }
    if (saveInvstd != nullptr) {
        auto ret = op::ProcessEmptyTensorWithValue(saveInvstd, std::numeric_limits<float>::quiet_NaN(), executor);
        CHECK_RET(ret == ACLNN_SUCCESS, ret);
    }
    emptyHandled = true;
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnBatchNormGetWorkspaceSize(const aclTensor* input, const aclTensor* weight, const aclTensor* bias,
                                           aclTensor* runningMean, aclTensor* runningVar, bool training,
                                           double momentum, double eps, aclTensor* output, aclTensor* saveMean,
                                           aclTensor* saveInvstd, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnBatchNorm, DFX_IN(input, weight, bias, runningMean, runningVar, training, momentum, eps),
                   DFX_OUT(output, saveMean, saveInvstd));
    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    CHECK_RET(CheckNotNull(input, output, saveMean, saveInvstd, training), ACLNN_ERR_PARAM_NULLPTR);

    bool emptyHandled = false;
    auto emptyRet = HandleBatchNormEmptyTensor(input, saveMean, saveInvstd, uniqueExecutor.get(), emptyHandled);
    CHECK_RET(emptyRet == ACLNN_SUCCESS, emptyRet);
    if (emptyHandled) {
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    auto ret = CheckParams(input, weight, bias, runningMean, runningVar, output, saveMean, saveInvstd, training);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    auto inputContiguous = l0op::Contiguous(input, uniqueExecutor.get());
    CHECK_RET(inputContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto inputShape = input->GetViewShape();
    auto inputDims = inputShape.GetDimNum();
    if (inputDims > MAX_BN_DIMS) {
        const int64_t shapes[5] = {inputShape[0], inputShape[1], inputShape[2], inputShape[3], -1};
        aclIntArray* shapeArray = uniqueExecutor.get()->AllocIntArray(shapes, 5);
        inputContiguous = l0op::Reshape(inputContiguous, shapeArray, uniqueExecutor.get());
        CHECK_RET(inputContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
        inputContiguous = l0op::ReFormat(inputContiguous, Format::FORMAT_NCDHW);
        CHECK_RET(inputContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    } else if ((inputDims == BN2D_INPUT_DIMS) && (input->GetStorageFormat() == Format::FORMAT_ND)) {
        // 4D ND与NCHW布局等价，ReFormat为物理格式，避免ND流入内置tiling崩溃（issue#7146）
        inputContiguous = l0op::ReFormat(inputContiguous, Format::FORMAT_NCHW);
        CHECK_RET(inputContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    } else if ((inputDims == MAX_BN_DIMS) && (input->GetStorageFormat() == Format::FORMAT_ND)) {
        // 5D ND与NCDHW布局等价，ReFormat为物理格式统一走NCDHW路径
        inputContiguous = l0op::ReFormat(inputContiguous, Format::FORMAT_NCDHW);
        CHECK_RET(inputContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    aclTensor* bnOutput = nullptr;
    auto bnResult = BatchNorm(inputContiguous, weight, bias, runningMean, runningVar, training, momentum, eps,
                              &bnOutput, saveMean, saveInvstd, uniqueExecutor.get());
    CHECK_RET(bnResult == ACLNN_SUCCESS, bnResult);

    if (inputDims > MAX_BN_DIMS) {
        int64_t originShapesBn[inputDims];
        for (size_t idxBn = 0; idxBn < inputDims; ++idxBn) {
            originShapesBn[idxBn] = inputShape[idxBn];
        }
        aclIntArray* originShapeArrayBn = uniqueExecutor.get()->AllocIntArray(originShapesBn, inputDims);
        auto bnOutputReshape = l0op::Reshape(bnOutput, originShapeArrayBn, uniqueExecutor.get());
        auto bnOutputReformat = l0op::ReFormat(bnOutputReshape, Format::FORMAT_ND);
        auto viewCopyResult = l0op::ViewCopy(bnOutputReformat, output, uniqueExecutor.get());
        CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    } else {
        // 4D/5D ND输入经ReFormat为NCHW/NCDHW计算后，写回前需对齐回用户的原始格式，
        // ViewCopy要求源与目标格式一致（issue#7146）
        auto bnOutputAligned = static_cast<const aclTensor*>(bnOutput);
        if (bnOutput->GetStorageFormat() != output->GetStorageFormat()) {
            bnOutputAligned = l0op::ReFormat(bnOutput, output->GetStorageFormat());
            CHECK_RET(bnOutputAligned != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
        auto viewCopyResult = l0op::ViewCopy(bnOutputAligned, output, uniqueExecutor.get());
        CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnBatchNorm(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnBatchNorm);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
