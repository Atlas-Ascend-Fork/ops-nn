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
 * \file aclnn_situ_glu_group_quant_v2.cpp
 * \brief aclnnSituGluGroupQuantV2: aclnnSituGluGroupQuant plus the reserved attribute scaleAlg.
 *
 *        HIFLOAT4 quantization (quantMode = 1) is served by this interface only; aclnnSituGluGroupQuant
 *        accepts quantMode = 0 only. The MX quantization path (quantMode = 0) behaves the same in both.
 *        Both interfaces call the same aclnnInner interface, i.e. the same operator: the operator has no
 *        scale_alg attribute yet. scaleAlg is therefore validated and then dropped here; it is not passed
 *        down to the operator.
 */

#include "aclnn_situ_glu_group_quant_v2.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn/aclnn_base.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/shape_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "op_api/aclnn_util_nn.h"
#include "aclnnInner_situ_glu_group_quant.h"
#include "../../../../common/inc/op_host/op_const_def_nn.h"
#include <cmath>
#include <string>
#include <vector>
#include "base/err_msg.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

namespace {
constexpr size_t MIN_DIM_NUM = 1;
constexpr int64_t SPLIT_NUM = 2;
// MXFP8 group size; y_scale last axis interleave factor
constexpr int64_t MX_BLOCK_SIZE = 32;
constexpr int64_t SCALE_ALIGN_NUM = 2;
constexpr int64_t SCALE_GROUP_SIZE = MX_BLOCK_SIZE * SCALE_ALIGN_NUM;
// quant_mode = 1 (hifloat4 quant): y_scale has one scale group of 64 elements per entry and a
// trailing dim of 1.
constexpr int64_t QUANT_MODE_HIFLOAT4 = 1;
constexpr int64_t HIF4_SCALE_ALIGN_NUM = 1;
// whole-row chunk cap (tiling fail-fasts beyond it)
static const std::initializer_list<op::DataType> X_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT16,
                                                                         op::DataType::DT_BF16};
static const std::initializer_list<op::DataType> GROUP_INDEX_DTYPE_SUPPORT_LIST = {op::DataType::DT_INT64};
static const std::initializer_list<op::DataType> Y_DTYPE_SUPPORT_LIST = {op::DataType::DT_FLOAT8_E4M3FN,
                                                                         op::DataType(Ops::NN::DT_HIFLOAT4)};
static const std::initializer_list<op::DataType> MXSCALE_DTYPE_SUPPORT_LIST = {
    op::DataType::DT_FLOAT8_E8M0, op::DataType(Ops::NN::DT_HIFLOAT4_SCALE)};

static bool CheckNotNull(const aclTensor* x, const aclTensor* weight, const aclTensor* groupIndex,
                         const aclTensor* yOut, const aclTensor* yScaleOut)
{
    // groupIndex / weight are OPTIONAL: nullptr = whole-tensor mode / no scaling
    OP_CHECK_NULL(x, return false);
    OP_CHECK_NULL(yOut, return false);
    OP_CHECK_NULL(yScaleOut, return false);
    return true;
}

static bool CheckScalarParams(double beta)
{
    if (!(beta > 0.0 && std::isfinite(beta))) {
        const std::string reason = (("beta must be a finite number greater than 0, but got " + std::to_string(beta) +
                                     "."));
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
        REPORT_PREDEFINED_ERR_MSG("EZ0026",
                                  (std::vector<const char*>{"param_name", "op_name", "incorrect_value", "reason"}),
                                  (std::vector<const char*>{"beta", "aclnnSituGluGroupQuantV2",
                                                            (std::to_string(beta)).c_str(), reason.c_str()}));
        return false;
    }
    // linear_beta: <= 0 disables the up-branch tanh soft-clamp (up
    // passthrough, TPL dimension); > 0 enables it — any value is legal.
    return true;
}

// scaleAlg is a reserved attribute: it takes no effect yet and is not passed to the operator. Its value
// is validated for quantMode = 1 (HIFLOAT4 quantization) only, where it will select the quantization
// algorithm later; it is neither validated nor used for quantMode = 0.
static bool CheckScaleAlg(int64_t quantMode, int64_t scaleAlg)
{
    if (quantMode != QUANT_MODE_HIFLOAT4) {
        return true;
    }
    if (scaleAlg != 0 && scaleAlg != 1) {
        const std::string reason = (("scaleAlg is reserved and must be 0 or 1 when quantMode=1, but got " +
                                     std::to_string(scaleAlg) + "."));
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
        REPORT_PREDEFINED_ERR_MSG("EZ0026",
                                  (std::vector<const char*>{"param_name", "op_name", "incorrect_value", "reason"}),
                                  (std::vector<const char*>{"scaleAlg", "aclnnSituGluGroupQuantV2",
                                                            (std::to_string(scaleAlg)).c_str(), reason.c_str()}));
        return false;
    }
    return true;
}

static bool CheckDtypeValid(const aclTensor* x, const aclTensor* weight, const aclTensor* groupIndex,
                            const aclTensor* yOut, const aclTensor* yScaleOut)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(x, X_DTYPE_SUPPORT_LIST, return false);
    if (groupIndex != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(groupIndex, GROUP_INDEX_DTYPE_SUPPORT_LIST, return false);
    }
    if (weight != nullptr) {
        OP_CHECK_DTYPE_NOT_MATCH(weight, op::DataType::DT_FLOAT, return false);
    }
    // Output dtypes follow quant_mode: 0 = e4m3fn / e8m0, 1 = hifloat4 / hifloat4_scale. The pairing
    // with quant_mode is validated by the host tiling and the op definition.
    OP_CHECK_DTYPE_NOT_SUPPORT(yOut, Y_DTYPE_SUPPORT_LIST, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(yScaleOut, MXSCALE_DTYPE_SUPPORT_LIST, return false);
    return true;
}

static bool CheckFormat(const aclTensor* x, const aclTensor* weight, const aclTensor* groupIndex, const aclTensor* yOut,
                        const aclTensor* yScaleOut)
{
    // torch_npu对3/4/5维连续Tensor会推导NCL/NCHW/NCDHW格式标签，其连续存储与ND字节布局一致，
    // 属于等效线性格式，均需放行；分形等非线性存储格式仍拦截
    const auto isLinearFormat = [](op::Format format) {
        return format == op::Format::FORMAT_ND || format == op::Format::FORMAT_NCL ||
               format == op::Format::FORMAT_NCHW || format == op::Format::FORMAT_NCDHW;
    };
    if (!isLinearFormat(x->GetStorageFormat()) || !isLinearFormat(yOut->GetStorageFormat()) ||
        !isLinearFormat(yScaleOut->GetStorageFormat()) ||
        (groupIndex != nullptr && !isLinearFormat(groupIndex->GetStorageFormat())) ||
        (weight != nullptr && !isLinearFormat(weight->GetStorageFormat()))) {
        const std::string reason = ((
            "x, weight, groupIndex, yOut and yScaleOut only support linear formats (ND/NCL/NCHW/NCDHW), but got x: " +
            std::string(op::ToString(x->GetStorageFormat()).GetString()) +
            ", yOut: " + std::string(op::ToString(yOut->GetStorageFormat()).GetString()) +
            ", yScaleOut: " + std::string(op::ToString(yScaleOut->GetStorageFormat()).GetString()) +
            (weight != nullptr ? ", weight: " + std::string(op::ToString(weight->GetStorageFormat()).GetString()) :
                                 "") +
            (groupIndex != nullptr ?
                 ", groupIndex: " + std::string(op::ToString(groupIndex->GetStorageFormat()).GetString()) :
                 "") +
            "."));
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
        const std::string paramNames = std::string("x,yOut,yScaleOut") + (weight != nullptr ? ",weight" : "") +
                                       (groupIndex != nullptr ? ",groupIndex" : "");
        const std::string incorrectFormats = std::string(op::ToString(x->GetStorageFormat()).GetString()) + "," +
                                             op::ToString(yOut->GetStorageFormat()).GetString() + "," +
                                             op::ToString(yScaleOut->GetStorageFormat()).GetString() +
                                             (weight != nullptr ?
                                                  "," + std::string(
                                                            op::ToString(weight->GetStorageFormat()).GetString()) :
                                                  "") +
                                             (groupIndex != nullptr ?
                                                  "," + std::string(
                                                            op::ToString(groupIndex->GetStorageFormat()).GetString()) :
                                                  "");
        REPORT_PREDEFINED_ERR_MSG("EZ0018",
                                  (std::vector<const char*>{"param_names", "op_name", "incorrect_formats", "reason"}),
                                  (std::vector<const char*>{paramNames.c_str(), "aclnnSituGluGroupQuantV2",
                                                            incorrectFormats.c_str(), reason.c_str()}));
        return false;
    }
    return true;
}

static bool HasUnknownDim(const op::Shape& shape)
{
    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        if (shape.GetDim(i) < 0) {
            return true;
        }
    }
    return false;
}

static bool CheckShape(const aclTensor* x, const aclTensor* groupIndex, const aclTensor* yOut,
                       const aclTensor* yScaleOut, int64_t quantMode)
{
    // recipes caliber: no empty-tensor rejection (a zero-size leading dim
    // degenerates to blockDim/validRows of 0, exactly like the recipes op);
    // rank >= 1 without the 8-dim cap
    OP_CHECK_MIN_DIM(x, MIN_DIM_NUM, return false);

    // recipes caliber: last dim must be positive and even
    const op::Shape& xShape = x->GetViewShape();
    const int64_t lastDim = xShape.GetDim(xShape.GetDimNum() - 1);
    if (lastDim <= 0 || lastDim % SPLIT_NUM != 0) {
        const std::string reason = (("The last dimension of x must be positive and divisible by 2, but got " +
                                     std::to_string(lastDim) + "."));
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "%s", reason.c_str());
        REPORT_PREDEFINED_ERR_MSG("EZ0015",
                                  (std::vector<const char*>{"param_name", "op_name", "incorrect_size", "reason"}),
                                  (std::vector<const char*>{"x", "aclnnSituGluGroupQuantV2",
                                                            (std::to_string(lastDim)).c_str(), reason.c_str()}));
        return false;
    }
    const int64_t epr = lastDim / SPLIT_NUM;
    // recipes caliber: no EPR upper bound (the whole-row chunk cap is an
    // upstream-caller assumption of the recipes op, not an enforced limit)

    op::Shape expectedYShape;
    for (size_t i = 0; i < xShape.GetDimNum() - 1; i++) {
        expectedYShape.AppendDim(xShape.GetDim(i));
    }
    expectedYShape.AppendDim(epr);

    op::Shape expectedYScaleShape = expectedYShape;
    // scale groups: ceil(EPR/64) for both modes (32-element groups interleaved by 2, or
    // 64-element groups); only the trailing dim differs
    const int64_t scaleNum = (epr + SCALE_GROUP_SIZE - 1) / SCALE_GROUP_SIZE;
    expectedYScaleShape.SetDim(expectedYScaleShape.GetDimNum() - 1, scaleNum);
    expectedYScaleShape.AppendDim(quantMode == QUANT_MODE_HIFLOAT4 ? HIF4_SCALE_ALIGN_NUM : SCALE_ALIGN_NUM);

    // 含未知维(-1/-2)的动态shape无法精确比较，交由执行阶段推导校验
    if (!HasUnknownDim(xShape)) {
        OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(yOut, expectedYShape, return false);
        OP_CHECK_SHAPE_NOT_EQUAL_WITH_EXPECTED_SIZE(yScaleOut, expectedYScaleShape, return false);
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensor* x, const aclTensor* weight, const aclTensor* groupIndex, double beta,
                               double linearBeta, int64_t axis, int64_t quantMode, int64_t scaleAlg, int64_t dstType,
                               double dstTypeMax, const char* roundModeOptional, int64_t groupListType,
                               const aclTensor* yOut, const aclTensor* yScaleOut)
{
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull(x, weight, groupIndex, yOut, yScaleOut), ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查host侧标量参数：beta/linearBeta
    CHECK_RET(CheckScalarParams(beta), ACLNN_ERR_PARAM_INVALID);

    // scaleAlg（预留参数）：仅在quantMode=1时校验取值为0或1；校验后不向下传递（算子暂无scale_alg属性）
    CHECK_RET(CheckScaleAlg(quantMode, scaleAlg), ACLNN_ERR_PARAM_INVALID);

    // 3. 检查扩展属性参数（situ_mx_quant caliber，当前均为单一支持值；
    //    完整语义校验在host tiling ParseAttrs 中做，这里仅做空指针/符号防护）
    if (roundModeOptional == nullptr) {
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_NULLPTR, "roundModeOptional must not be null.");
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    // dst_type_max has no effect on the hifloat4 path (quant_mode = 1), so it is not checked there
    if (quantMode != QUANT_MODE_HIFLOAT4 && dstTypeMax < 0.0) {
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID, "dstTypeMax must be >= 0, but got %f.", dstTypeMax);
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (groupListType != 0 && groupListType != 1) {
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID,
                               "groupListType must be 0 (cumsum mode) or 1 (count mode), but got %ld.", groupListType);
        return ACLNN_ERR_PARAM_INVALID;
    }
    // The hifloat4 quantization path (quantMode = 1) derives the valid row count as the sum of
    // groupIndexOptional, i.e. count mode only; cumsum mode is supported by the MX quantization path only.
    if (quantMode == QUANT_MODE_HIFLOAT4 && groupListType != 1) {
        OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_PARAM_INVALID,
                               "groupListType must be 1 (count mode) when quantMode=1, but got %ld.", groupListType);
        return ACLNN_ERR_PARAM_INVALID;
    }
    (void)axis;
    (void)quantMode;
    // scaleAlg is validated above and deliberately not forwarded to the operator (reserved attribute)
    (void)scaleAlg;
    (void)dstType;
    // linear_beta: <= 0 disables the up-branch soft-clamp (up passthrough);
    // > 0 enables it. No sign/range rejection — the split is a TPL dimension.
    (void)linearBeta;

    // 4. 检查输入/输出的数据类型是否在API支持的数据类型范围之内
    CHECK_RET(CheckDtypeValid(x, weight, groupIndex, yOut, yScaleOut), ACLNN_ERR_PARAM_INVALID);

    // 5. 检查format是否符合要求
    CHECK_RET(CheckFormat(x, weight, groupIndex, yOut, yScaleOut), ACLNN_ERR_PARAM_INVALID);

    // 6. 检查shape/空tensor是否符合约束
    CHECK_RET(CheckShape(x, groupIndex, yOut, yScaleOut, quantMode), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}
} // namespace

aclnnStatus aclnnSituGluGroupQuantV2GetWorkspaceSize(
    const aclTensor* x, const aclTensor* weightOptional, const aclTensor* groupIndexOptional, double beta,
    double linearBeta, bool activateLeft, int64_t axis, int64_t quantMode, int64_t scaleAlg, int64_t dstType,
    double dstTypeMax, const char* roundModeOptional, int64_t groupListType, const aclTensor* yOut,
    const aclTensor* yScaleOut, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    auto ret = CheckParams(x, weightOptional, groupIndexOptional, beta, linearBeta, axis, quantMode, scaleAlg, dstType,
                           dstTypeMax, roundModeOptional, groupListType, yOut, yScaleOut);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    // scaleAlg is not forwarded: the operator has no scale_alg attribute yet (reserved for later use).
    return aclnnInnerSituGluGroupQuantGetWorkspaceSize(
        x, weightOptional, groupIndexOptional, beta, linearBeta, activateLeft, axis, quantMode, dstType, dstTypeMax,
        const_cast<char*>(roundModeOptional), groupListType, yOut, yScaleOut, workspaceSize, executor);
}

aclnnStatus aclnnSituGluGroupQuantV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                     aclrtStream stream)
{
    return aclnnInnerSituGluGroupQuant(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
