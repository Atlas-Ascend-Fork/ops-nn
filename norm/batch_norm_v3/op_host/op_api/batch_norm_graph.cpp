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
#include "op_common/op_host/util/op_const_def.h"

#include "batch_norm_graph.h"

using Ops::NN::BN2D_INPUT_DIMS;
using Ops::NN::GetBatchNormDimC;
using Ops::NN::MAX_BN_DIMS;
using namespace op;
#ifdef __cplusplus
extern "C" {
#endif
namespace {
constexpr size_t VAR_INDEX = 2;
constexpr size_t MEAN_INDEX = 1;
constexpr size_t REDUCE_RESULT_CNT = 2;
constexpr size_t UPDATE_RESULT_CNT = 3;
constexpr size_t DIM_C_IDX = 1;
constexpr int64_t PATTERN_A_MIN = 64;
constexpr int64_t PATTERN_R_MIN = 8192;

static inline bool isBatchNormSupportNcdhw(void)
{
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    return ((curArch == Ops::Base::DAV_2201) || (curArch == Ops::Base::DAV_2002));
}

static bool isBNV3Supported(const aclTensor* input)
{
    auto inputShape = input->GetViewShape();
    auto inputFormat = input->GetStorageFormat();
    const size_t inputDim = inputShape.GetDimNum();
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    bool isSocSupport = curArch == Ops::Base::DAV_2201;
    bool isFormatSupport = ((inputFormat == Format::FORMAT_NCDHW) || (inputFormat == Format::FORMAT_NCHW));
    int64_t patternR1 = 1;
    int64_t patternA = 1;
    int64_t patternR0 = 1;
    for (size_t i = 0; i < inputDim; i++) {
        int64_t nowDim = inputShape.GetDim(i);
        if (i < DIM_C_IDX) {
            patternR1 = patternR1 * nowDim;
        } else if (i == DIM_C_IDX) {
            patternA = nowDim;
        } else {
            patternR0 = patternR0 * nowDim;
        }
    }
    bool isShapeSupport = (patternA >= PATTERN_A_MIN);
    OP_LOGD("isBNV3Supported, isSocSupport: %d, isFormatSupport: %d, isShapeSupport: %d", isSocSupport, isFormatSupport,
            isShapeSupport);

    return (isSocSupport && isFormatSupport && isShapeSupport);
}

static bool isEvalAndNotSupportNcdhw(bool training, size_t dimNum)
{
    if (Ops::NN::AclnnUtil::IsRegbase()) {
        return false;
    }

    return (!training && dimNum == MAX_BN_DIMS && !isBatchNormSupportNcdhw());
}
}; // namespace

aclnnStatus DoBatchNormProc(const aclTensor* input, const aclTensor* weightResize, const aclTensor* biasResize,
                            aclTensor* runningMeanOut, aclTensor* runningVarOut, float momentum, float eps,
                            aclTensor** output, aclTensor* saveMean, aclTensor* saveInvstd, aclOpExecutor* executor)
{
    size_t dimNum = input->GetViewShape().GetDimNum();
    std::array<aclTensor*, UPDATE_RESULT_CNT> outTensor;
    bool isSupportNcdhw = isBatchNormSupportNcdhw();
    if (dimNum == MAX_BN_DIMS && !isSupportNcdhw) {
        auto input6hd = l0op::TransDataSpecial(input, Format::FORMAT_NDC1HWC0, 0, executor);
        CHECK_RET(input6hd != nullptr, ACLNN_ERR_INNER_NULLPTR);

        std::array<aclTensor*, REDUCE_RESULT_CNT> sumTensor = l0op::BN3DTrainingReduce(
            input6hd, weightResize->GetStorageShape(), executor);
        outTensor = l0op::BN3DTrainingUpdate(input6hd, sumTensor[0], sumTensor[1], weightResize, biasResize,
                                             runningMeanOut, runningVarOut, momentum, eps, executor);
        CHECK_RET(outTensor[0] != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto resultNcdhw = l0op::TransDataSpecial(outTensor[0], Format::FORMAT_NCDHW, 0, executor);
        CHECK_RET(resultNcdhw != nullptr, ACLNN_ERR_INNER_NULLPTR);

        *output = const_cast<aclTensor*>(resultNcdhw);
    } else if (dimNum == MAX_BN_DIMS) {
        std::array<aclTensor*, REDUCE_RESULT_CNT> sumTensor = l0op::BN3DTrainingReduce(
            input, weightResize->GetStorageShape(), executor);
        outTensor = l0op::BN3DTrainingUpdate(input, sumTensor[0], sumTensor[1], weightResize, biasResize,
                                             runningMeanOut, runningVarOut, momentum, eps, executor);
        CHECK_RET(outTensor[0] != nullptr, ACLNN_ERR_INNER_NULLPTR);
        *output = const_cast<aclTensor*>(outTensor[0]);
    } else {
        std::array<aclTensor*, REDUCE_RESULT_CNT> sumTensor = l0op::BNTrainingReduce(
            input, weightResize->GetViewShape(), executor);
        outTensor = l0op::BNTrainingUpdate(input, sumTensor[0], sumTensor[1], weightResize, biasResize, runningMeanOut,
                                           runningVarOut, momentum, eps, executor);
        CHECK_RET(outTensor[0] != nullptr, ACLNN_ERR_INNER_NULLPTR);
        *output = outTensor[0];
    }

    auto viewCopyMean = op::ResizeTo1D(outTensor[MEAN_INDEX], saveMean, isSupportNcdhw, executor);
    CHECK_RET(viewCopyMean != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto viewCopyVar = op::ResizeTo1D(outTensor[VAR_INDEX], saveInvstd, isSupportNcdhw, executor);
    CHECK_RET(viewCopyVar != nullptr, ACLNN_ERR_INNER_NULLPTR);

    return ACLNN_SUCCESS;
}

aclnnStatus BatchNormProc(const aclTensor* input, const aclTensor* weight, const aclTensor* bias,
                          aclTensor* runningMean, aclTensor* runningVar, bool training, float momentum, float eps,
                          aclTensor** output, aclTensor* saveMean, aclTensor* saveInvstd, aclOpExecutor* executor)
{
    bool isSupportNcdhw = isBatchNormSupportNcdhw();
    auto weightResize = op::ResizeFrom1D(weight, input, isSupportNcdhw, executor);
    CHECK_RET(weightResize != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto biasResize = op::ResizeFrom1D(bias, input, isSupportNcdhw, executor);
    CHECK_RET(biasResize != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto runningMeanResize = op::ResizeFrom1D(runningMean, input, isSupportNcdhw, executor);
    CHECK_RET(runningMeanResize != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto runningVarResize = op::ResizeFrom1D(runningVar, input, isSupportNcdhw, executor);
    CHECK_RET(runningVarResize != nullptr, ACLNN_ERR_INNER_NULLPTR);

    if (!training) {
        auto inferResult = l0op::BNInfer(input, weightResize, biasResize, runningMeanResize, runningVarResize, eps,
                                         executor);
        CHECK_RET(inferResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

        *output = const_cast<aclTensor*>(inferResult);
    } else {
        auto runningMeanOut = const_cast<aclTensor*>(runningMeanResize);
        auto runningVarOut = const_cast<aclTensor*>(runningVarResize);

        CHECK_RET(DoBatchNormProc(input, weightResize, biasResize, runningMeanOut, runningVarOut, momentum, eps, output,
                                  saveMean, saveInvstd, executor) == ACLNN_SUCCESS,
                  ACLNN_ERR_INNER_NULLPTR);

        if (!runningMean->IsFromWorkspace()) {
            auto viewCopyRunningMean = op::ResizeTo1D(runningMeanOut, runningMean, isSupportNcdhw, executor);
            CHECK_RET(viewCopyRunningMean != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }

        if (!runningVar->IsFromWorkspace()) {
            auto viewCopyRunningVar = op::ResizeTo1D(runningVarOut, runningVar, isSupportNcdhw, executor);
            CHECK_RET(viewCopyRunningVar != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
    }
    return ACLNN_SUCCESS;
}

aclnnStatus BatchNormV3Proc(const aclTensor* input, const aclTensor* weight, const aclTensor* bias,
                            aclTensor* runningMean, aclTensor* runningVar, float momentum, float eps,
                            aclTensor** output, aclTensor* saveMean, aclTensor* saveInvstd, aclOpExecutor* executor)
{
    op::DataType weightBiasPromoteType = op::PromoteType(weight->GetDataType(), bias->GetDataType());
    op::DataType weightBiasDstType = (weightBiasPromoteType == input->GetDataType()) ? input->GetDataType() :
                                                                                       DataType::DT_FLOAT;

    auto weightContiguous = l0op::Contiguous(weight, executor);
    CHECK_RET(weightContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto weightCast = l0op::Cast(weightContiguous, weightBiasDstType, executor);
    CHECK_RET(weightCast != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto biasContiguous = l0op::Contiguous(bias, executor);
    CHECK_RET(biasContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto biasCast = l0op::Cast(biasContiguous, weightBiasDstType, executor);
    CHECK_RET(biasCast != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto runningMeanContiguous = l0op::Contiguous(runningMean, executor);
    CHECK_RET(runningMeanContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto runningMeanCast = l0op::Cast(runningMeanContiguous, DataType::DT_FLOAT, executor);
    CHECK_RET(runningMeanCast != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto runningVarContiguous = l0op::Contiguous(runningVar, executor);
    CHECK_RET(runningVarContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto runningVarCast = l0op::Cast(runningVarContiguous, DataType::DT_FLOAT, executor);
    CHECK_RET(runningVarCast != nullptr, ACLNN_ERR_INNER_NULLPTR);

    std::array<aclTensor*, UPDATE_RESULT_CNT> outTensor = l0op::BatchNormV3(
        input, weightCast, biasCast, runningMeanCast, runningVarCast, momentum, eps, executor);
    *output = outTensor[0];
    CHECK_RET(outTensor[MEAN_INDEX] != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(outTensor[VAR_INDEX] != nullptr, ACLNN_ERR_INNER_NULLPTR);

    if (!runningMean->IsFromWorkspace()) {
        auto runningMeanResCast = l0op::Cast(runningMeanCast, runningMean->GetDataType(), executor);
        CHECK_RET(runningMeanResCast != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto runningMeanResViewCopy = l0op::ViewCopy(runningMeanResCast, runningMean, executor);
        CHECK_RET(runningMeanResViewCopy != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    if (!runningVar->IsFromWorkspace()) {
        auto runningVarResCast = l0op::Cast(runningVarCast, runningVar->GetDataType(), executor);
        CHECK_RET(runningVarResCast != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto runningVarResViewCopy = l0op::ViewCopy(runningVarResCast, runningVar, executor);
        CHECK_RET(runningVarResViewCopy != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    auto saveMeanResCast = l0op::Cast(outTensor[MEAN_INDEX], saveMean->GetDataType(), executor);
    CHECK_RET(saveMeanResCast != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto saveMeanResViewCopy = l0op::ViewCopy(saveMeanResCast, saveMean, executor);
    CHECK_RET(saveMeanResViewCopy != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto saveInvstdResCast = l0op::Cast(outTensor[VAR_INDEX], saveInvstd->GetDataType(), executor);
    CHECK_RET(saveInvstdResCast != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto saveInvstdResViewCopy = l0op::ViewCopy(saveInvstdResCast, saveInvstd, executor);
    CHECK_RET(saveInvstdResViewCopy != nullptr, ACLNN_ERR_INNER_NULLPTR);

    return ACLNN_SUCCESS;
}

static aclnnStatus PrepareRegbaseCasts(const aclTensor* input, const aclTensor* weight, const aclTensor* bias,
                                       aclTensor* runningMean, aclTensor* runningVar, aclOpExecutor* executor,
                                       const aclTensor*& weightCast, const aclTensor*& biasCast,
                                       const aclTensor*& inputContiguous, const aclTensor*& runningMeanCast,
                                       const aclTensor*& runningVarCast)
{
    op::DataType weigthBiasPromoteDType = op::PromoteType(weight->GetDataType(), bias->GetDataType());
    CHECK_RET(weigthBiasPromoteDType != op::DataType::DT_UNDEFINED, ACLNN_ERR_PARAM_INVALID);
    if (weigthBiasPromoteDType != input->GetDataType()) {
        weigthBiasPromoteDType = op::DataType::DT_FLOAT;
    }

    auto weightContiguous = l0op::Contiguous(weight, executor);
    CHECK_RET(weightContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    weightCast = l0op::Cast(weightContiguous, weigthBiasPromoteDType, executor);
    CHECK_RET(weightCast != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto biasContiguous = l0op::Contiguous(bias, executor);
    CHECK_RET(biasContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    biasCast = l0op::Cast(biasContiguous, weigthBiasPromoteDType, executor);
    CHECK_RET(biasCast != nullptr, ACLNN_ERR_INNER_NULLPTR);

    inputContiguous = l0op::Contiguous(input, executor);
    CHECK_RET(inputContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    op::DataType runningDtype = op::PromoteType(runningMean->GetDataType(), runningVar->GetDataType());
    if ((runningDtype != weigthBiasPromoteDType) || (runningDtype != input->GetDataType())) {
        runningDtype = DataType::DT_FLOAT;
    }
    auto runningMeanContiguous = l0op::Contiguous(runningMean, executor);
    CHECK_RET(runningMeanContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    runningMeanCast = l0op::Cast(runningMeanContiguous, runningDtype, executor);
    CHECK_RET(runningMeanCast != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto runningVarContiguous = l0op::Contiguous(runningVar, executor);
    CHECK_RET(runningVarContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    runningVarCast = l0op::Cast(runningVarContiguous, runningDtype, executor);
    CHECK_RET(runningVarCast != nullptr, ACLNN_ERR_INNER_NULLPTR);

    return ACLNN_SUCCESS;
}

aclnnStatus BatchNormProcRegbase(const aclTensor* input, const aclTensor* weight, const aclTensor* bias,
                                 aclTensor* runningMean, aclTensor* runningVar, float momentum, float eps,
                                 bool training, aclTensor** output, aclTensor* saveMean, aclTensor* saveInvstd,
                                 aclOpExecutor* executor)
{
    const aclTensor* weightCast = nullptr;
    const aclTensor* biasCast = nullptr;
    const aclTensor* inputContiguous = nullptr;
    const aclTensor* runningMeanCast = nullptr;
    const aclTensor* runningVarCast = nullptr;
    auto prepRet = PrepareRegbaseCasts(input, weight, bias, runningMean, runningVar, executor, weightCast, biasCast,
                                       inputContiguous, runningMeanCast, runningVarCast);
    CHECK_RET(prepRet == ACLNN_SUCCESS, prepRet);
    std::array<aclTensor*, UPDATE_RESULT_CNT> outTensor = l0op::BatchNormV3(
        inputContiguous, weightCast, biasCast, runningMeanCast, runningVarCast, momentum, eps, training, executor);

    CHECK_RET(outTensor[0] != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(outTensor[MEAN_INDEX] != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(outTensor[VAR_INDEX] != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto outputCast = l0op::Cast(outTensor[0], input->GetDataType(), executor);
    CHECK_RET(outputCast != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto outputView = executor->CreateView(outputCast, outputCast->GetViewShape(), outputCast->GetViewOffset());
    CHECK_RET(outputView != nullptr, ACLNN_ERR_INNER_NULLPTR);
    *output = outputView;

    if (training) {
        if (!runningMean->IsFromWorkspace()) {
            auto bnRunningMeanCast = l0op::Cast(runningMeanCast, runningMean->GetDataType(), executor);
            CHECK_RET(bnRunningMeanCast != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto bnRunningMeanViewCopy = l0op::ViewCopy(bnRunningMeanCast, runningMean, executor);
            CHECK_RET(bnRunningMeanViewCopy != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }

        if (!runningVar->IsFromWorkspace()) {
            auto bnRunningVarCast = l0op::Cast(runningVarCast, runningVar->GetDataType(), executor);
            CHECK_RET(bnRunningVarCast != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto bnRunningVarViewCopy = l0op::ViewCopy(bnRunningVarCast, runningVar, executor);
            CHECK_RET(bnRunningVarViewCopy != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }

        // training 时 kernel 产出有效 batch 统计量,才拷进可选输出 saveMean/saveInvstd。
        // 推理(training=false)走 infer kernel,不计算 batch 均值/方差,outTensor[MEAN/VAR]
        // 指向未被 kernel 写入的 workspace,拷出会是垃圾值,故推理时跳过(与非 950 的
        // BNInfer 路径及空 tensor 分支保持语义一致:推理不向可选输出写入无效内容)。
        if (saveMean != nullptr && !saveMean->IsEmpty()) {
            auto saveMeanResCast = l0op::Cast(outTensor[MEAN_INDEX], saveMean->GetDataType(), executor);
            CHECK_RET(saveMeanResCast != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto saveMeanResViewCopy = l0op::ViewCopy(saveMeanResCast, saveMean, executor);
            CHECK_RET(saveMeanResViewCopy != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }

        if (saveInvstd != nullptr && !saveInvstd->IsEmpty()) {
            auto saveInvstdResCast = l0op::Cast(outTensor[VAR_INDEX], saveInvstd->GetDataType(), executor);
            CHECK_RET(saveInvstdResCast != nullptr, ACLNN_ERR_INNER_NULLPTR);
            auto saveInvstdResViewCopy = l0op::ViewCopy(saveInvstdResCast, saveInvstd, executor);
            CHECK_RET(saveInvstdResViewCopy != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
    }
    return ACLNN_SUCCESS;
}
aclTensor* BNFillScalar(int64_t dim, int value, aclOpExecutor* executor, op::DataType fillDtype)
{
    const aclScalar* dimScalar = executor->AllocScalar(dim);
    const aclTensor* dimTensor = executor->ConvertToTensor(dimScalar, op::DataType::DT_INT32);
    aclIntArray* outShape = executor->AllocIntArray(&dim, 1);

    const aclScalar* valueScalar = executor->AllocScalar(value);
    const aclTensor* valueTensor = executor->ConvertToTensor(valueScalar, fillDtype);

    auto fillTensor = l0op::Fill(dimTensor, valueTensor, outShape, executor);
    if (fillTensor == nullptr) {
        return nullptr;
    }

    return const_cast<aclTensor*>(fillTensor);
}

static aclnnStatus PrepareDefaultParams(const aclTensor* input, const aclTensor*& weight, const aclTensor*& bias,
                                        aclTensor*& runningMean, aclTensor*& runningVar, aclOpExecutor* executor)
{
    size_t dimC = GetBatchNormDimC(input);
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    if (runningMean == nullptr) {
        runningMean = ((Ops::NN::AclnnUtil::IsRegbase(curArch)) ?
                           BNFillScalar(dimC, 0, executor, input->GetDataType()) :
                           op::FillScalar(dimC, 0, executor));
        CHECK_RET(runningMean != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    if (runningVar == nullptr) {
        runningVar = ((Ops::NN::AclnnUtil::IsRegbase(curArch)) ? BNFillScalar(dimC, 1, executor, input->GetDataType()) :
                                                                 op::FillScalar(dimC, 1, executor));
        CHECK_RET(runningVar != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    if (weight == nullptr) {
        weight = ((Ops::NN::AclnnUtil::IsRegbase(curArch)) ? BNFillScalar(dimC, 1, executor, input->GetDataType()) :
                                                             op::FillScalar(dimC, 1, executor));
        CHECK_RET(weight != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    if (bias == nullptr) {
        bias = ((Ops::NN::AclnnUtil::IsRegbase(curArch)) ? BNFillScalar(dimC, 0, executor, input->GetDataType()) :
                                                           op::FillScalar(dimC, 0, executor));
        CHECK_RET(bias != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    return ACLNN_SUCCESS;
}

aclnnStatus BatchNorm(const aclTensor* input, const aclTensor* weight, const aclTensor* bias, aclTensor* runningMean,
                      aclTensor* runningVar, bool training, float momentum, float eps, aclTensor** output,
                      aclTensor* saveMean, aclTensor* saveInvstd, aclOpExecutor* executor)
{
    auto prepRet = PrepareDefaultParams(input, weight, bias, runningMean, runningVar, executor);
    CHECK_RET(prepRet == ACLNN_SUCCESS, prepRet);
    size_t dimNum = input->GetViewShape().GetDimNum();
    auto inputPre = input;
    if (dimNum < BN2D_INPUT_DIMS) {
        inputPre = op::ResizeFromND(input, executor);
    } else if (isEvalAndNotSupportNcdhw(training, dimNum)) {
        inputPre = op::ResizeFrom5D(input, executor);
    }
    CHECK_RET(inputPre != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    aclTensor* result = nullptr;
    if (Ops::NN::AclnnUtil::IsRegbase(curArch)) {
        CHECK_RET(BatchNormProcRegbase(inputPre, weight, bias, runningMean, runningVar, momentum, eps, training,
                                       &result, saveMean, saveInvstd, executor) == ACLNN_SUCCESS,
                  ACLNN_ERR_INNER_NULLPTR);
    } else if (isBNV3Supported(inputPre) && training) {
        CHECK_RET(BatchNormV3Proc(inputPre, weight, bias, runningMean, runningVar, momentum, eps, &result, saveMean,
                                  saveInvstd, executor) == ACLNN_SUCCESS,
                  ACLNN_ERR_INNER_NULLPTR);
    } else {
        CHECK_RET(BatchNormProc(inputPre, weight, bias, runningMean, runningVar, training, momentum, eps, &result,
                                saveMean, saveInvstd, executor) == ACLNN_SUCCESS,
                  ACLNN_ERR_INNER_NULLPTR);
    }

    *output = result;
    if (dimNum < BN2D_INPUT_DIMS) {
        auto outputFormat = op::ResizeToND(result, input, executor);
        CHECK_RET(outputFormat != nullptr, ACLNN_ERR_INNER_NULLPTR);

        *output = const_cast<aclTensor*>(outputFormat);
    } else if (isEvalAndNotSupportNcdhw(training, dimNum)) {
        auto outputTranspose = op::ResizeTo5D(result, input, executor);
        CHECK_RET(outputTranspose != nullptr, ACLNN_ERR_INNER_NULLPTR);

        *output = const_cast<aclTensor*>(outputTranspose);
    }
    return ACLNN_SUCCESS;
}

#ifdef __cplusplus
}
#endif
