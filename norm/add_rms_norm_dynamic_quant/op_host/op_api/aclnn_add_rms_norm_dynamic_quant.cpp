/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn/aclnn_base.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#ifndef OP_LOG_LIBOPAPI_ONLY
#define OP_LOG_LIBOPAPI_ONLY
#endif
#include "log/log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/platform.h"
#include "op_api/aclnn_util_nn.h"

#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"

#include "add_rms_norm_dynamic_quant.h"
#include "aclnn_add_rms_norm_dynamic_quant.h"

using namespace op;
#ifdef __cplusplus
template <typename ExecutorPtr>
static void SetWorkspaceAndRelease(ExecutorPtr& uniqueExecutor, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
}

extern "C" {
#endif

constexpr int IDX_INT8 = 2;
constexpr int IDX_HIFLOAT8 = 34;
constexpr int IDX_FLOAT8_E5M2 = 35;
constexpr int IDX_FLOAT8_E4M3FN = 36;
static std::map<op::DataType, int> dstTypeMap = {{op::DataType::DT_INT8, IDX_INT8},
                                                 {op::DataType::DT_HIFLOAT8, IDX_HIFLOAT8},
                                                 {op::DataType::DT_FLOAT8_E5M2, IDX_FLOAT8_E5M2},
                                                 {op::DataType::DT_FLOAT8_E4M3FN, IDX_FLOAT8_E4M3FN}};

namespace AddRmsNormDynamicQuantACLNN {
constexpr int IDX_0 = 0;
constexpr int IDX_1 = 1;
constexpr int IDX_2 = 2;
constexpr int IDX_3 = 3;
constexpr int IDX_4 = 4;
constexpr size_t MIN_X_DIM_NUM = 2;
constexpr size_t MAX_X_DIM_NUM = 8;

static const std::initializer_list<op::DataType> ASCEND910B_DTYPE_SUPPORT_LIST_X_SCALE = {op::DataType::DT_FLOAT16,
                                                                                          op::DataType::DT_BF16};
static const std::initializer_list<op::DataType> ASCEND910B_DTYPE_SUPPORT_LIST_Y = {op::DataType::DT_INT8};
static const std::initializer_list<op::DataType> REGBASE_DTYPE_SUPPORT_LIST_Y = {
    op::DataType::DT_FLOAT8_E4M3FN, op::DataType::DT_FLOAT8_E5M2, op::DataType::DT_HIFLOAT8, op::DataType::DT_INT8};
static bool CheckNotNull(const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, aclTensor* y1Out,
                         aclTensor* y2Out, const aclTensor* xOut, const aclTensor* scale1Out,
                         const aclTensor* scale2Out)
{
    OP_CHECK_NULL(x1, return false);
    OP_CHECK_NULL(x2, return false);
    OP_CHECK_NULL(gamma, return false);
    OP_CHECK_NULL(y1Out, return false);
    OP_CHECK_NULL(y2Out, return false);
    OP_CHECK_NULL(xOut, return false);
    OP_CHECK_NULL(scale1Out, return false);
    OP_CHECK_NULL(scale2Out, return false);
    return true;
}

static bool CheckDtypeValid(const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma,
                            const aclTensor* smoothScale1Optional, const aclTensor* smoothScale2Optional,
                            const aclTensor* y1Out, const aclTensor* y2Out, const aclTensor* xOut,
                            const aclTensor* scale1Out, const aclTensor* scale2Out)
{
    OP_CHECK_DTYPE_NOT_SUPPORT(x1, ASCEND910B_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(x2, ASCEND910B_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(gamma, ASCEND910B_DTYPE_SUPPORT_LIST_X_SCALE, return false);

    if (nullptr != smoothScale1Optional) {
        OP_CHECK_DTYPE_NOT_SUPPORT(smoothScale1Optional, ASCEND910B_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    }
    if (nullptr != smoothScale2Optional) {
        OP_CHECK_DTYPE_NOT_SUPPORT(smoothScale2Optional, ASCEND910B_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    }

    const bool isRegbase = Ops::NN::AclnnUtil::IsRegbase();
    const auto& ySupportList = isRegbase ? REGBASE_DTYPE_SUPPORT_LIST_Y : ASCEND910B_DTYPE_SUPPORT_LIST_Y;
    OP_CHECK_DTYPE_NOT_SUPPORT(y1Out, ySupportList, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(y2Out, ySupportList, return false); // Mandatory output
    OP_CHECK_DTYPE_NOT_SAME(y1Out, y2Out, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(xOut, ASCEND910B_DTYPE_SUPPORT_LIST_X_SCALE, return false);

    OP_CHECK_DTYPE_NOT_MATCH(scale1Out, op::DataType::DT_FLOAT, return false);
    OP_CHECK_DTYPE_NOT_MATCH(scale2Out, op::DataType::DT_FLOAT, return false);

    // 资料对 x 族一致性为无条件约束（md :157 x2「shape和数据类型需要与x1保持一致」、
    // :166 gamma「数据类型需要与x1保持一致」、:228 xOut，错误码表 :309 声明违约束返回 161002）。
    // 修复前整段被 IsRegbase 门控：A2（910B）混配 dtype 首段放行、执行段以资料外内部码
    // 561000 失败，与同函数内 y1Out/y2Out 的无条件同款检查不对称（issue #8695）。
    OP_CHECK_DTYPE_NOT_SAME(x1, x2, return false);
    OP_CHECK_DTYPE_NOT_SAME(x1, gamma, return false);
    if (smoothScale1Optional != nullptr) {
        OP_CHECK_DTYPE_NOT_SAME(x1, smoothScale1Optional, return false);
    }
    if (smoothScale2Optional != nullptr) {
        OP_CHECK_DTYPE_NOT_SAME(x1, smoothScale2Optional, return false);
    }
    OP_CHECK_DTYPE_NOT_SAME(x1, xOut, return false);

    return true;
}

static bool CheckShapeValid(const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma,
                            const aclTensor* smoothScale1Optional, const aclTensor* smoothScale2Optional)
{
    // 检查 x1 和 x2 shape 是否一致
    auto x1Shape = x1->GetViewShape();
    auto x2Shape = x2->GetViewShape();
    if (x1Shape != x2Shape) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            "aclnnAddRmsNormDynamicQuant", "x1,x2",
            std::string(op::ToString(x1Shape).GetString()) + ", " + op::ToString(x2Shape).GetString(),
            "x1 and x2 must have identical shapes");
        return false;
    }

    auto x1DimNum = x1Shape.GetDimNum();
    OP_CHECK(x1DimNum >= MIN_X_DIM_NUM && x1DimNum <= MAX_X_DIM_NUM,
             OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                 "aclnnAddRmsNormDynamicQuant", "x1", std::to_string(x1DimNum) + "D",
                 "The rank must be between " + std::to_string(MIN_X_DIM_NUM) + " and " + std::to_string(MAX_X_DIM_NUM)),
             return false);

    // 检查 gamma shape 是否为1维
    auto gammaShape = gamma->GetViewShape();
    if (gammaShape.GetDimNum() != 1) {
        OP_LOGE_FOR_INVALID_SHAPEDIM("aclnnAddRmsNormDynamicQuant", "gamma",
                                     std::to_string(gammaShape.GetDimNum()) + "D", "1D");
        return false;
    }

    // 检查 gammaShape 是否与 x1 最后一维一致
    if (x1Shape.GetDim(x1DimNum - 1) != gammaShape.GetDim(0)) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            "aclnnAddRmsNormDynamicQuant", "x1,gamma",
            std::string(op::ToString(x1Shape).GetString()) + ", " + op::ToString(gammaShape).GetString(),
            "The length of gamma must equal the last dimension of x1");
        return false;
    }

    // 检查 smoothScale shape 是否与 gamma 一致
    if (smoothScale1Optional != nullptr) {
        auto smooth1Shape = smoothScale1Optional->GetViewShape();
        if (smooth1Shape != gammaShape) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                "aclnnAddRmsNormDynamicQuant", "smoothScale1Optional,gamma",
                std::string(op::ToString(smooth1Shape).GetString()) + ", " + op::ToString(gammaShape).GetString(),
                "smoothScale1Optional must have the same shape as gamma");
            return false;
        }
    }
    if (smoothScale2Optional != nullptr) {
        auto smooth2Shape = smoothScale2Optional->GetViewShape();
        if (smooth2Shape != gammaShape) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                "aclnnAddRmsNormDynamicQuant", "smoothScale2Optional,gamma",
                std::string(op::ToString(smooth2Shape).GetString()) + ", " + op::ToString(gammaShape).GetString(),
                "smoothScale2Optional must have the same shape as gamma");
            return false;
        }
    }

    return true;
}

static bool CheckScaleShape(const aclTensor* scaleOut, const char* name, const aclTensor* x1)
{
    auto xShape = x1->GetViewShape();
    // 尾轴为 0 即 x1 为空 tensor（走 HandleEmptyTensor 早退），跳过校验避免除零
    int64_t xLastDim = xShape.GetDim(xShape.GetDimNum() - 1);
    if (xLastDim == 0) {
        return true;
    }
    // 有效输出的 scale 元素数须等于按 x1 推导的行数（x1 元素数 / 尾轴），否则 kernel 按行数
    // 回写会越出声明缓冲；与 V2 CheckScaleShapeValid 及 #11789 口径一致，不额外收紧 shape 枚举
    int64_t numRow = xShape.GetShapeSize() / xLastDim;
    auto scaleShape = scaleOut->GetViewShape();
    if (scaleShape.GetShapeSize() == numRow) {
        return true;
    }
    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
        "aclnnAddRmsNormDynamicQuant", name,
        std::string(op::ToString(scaleShape).GetString()) + ", x1 " + op::ToString(xShape).GetString(),
        "scale output shape size must be equal to the product of x1 dims except the last one");
    return false;
}

static aclnnStatus CheckParams(const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma,
                               const aclTensor* smoothScale1Optional, const aclTensor* smoothScale2Optional,
                               aclTensor* y1Out, aclTensor* y2Out, aclTensor* xOut, aclTensor* scale1Out,
                               aclTensor* scale2Out)
{
    // 1. 检查必选输入/输出是否为空指针
    CHECK_RET(CheckNotNull(x1, x2, gamma, y1Out, y2Out, xOut, scale1Out, scale2Out), ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查输入/输出的数据类型是否合法
    CHECK_RET(CheckDtypeValid(x1, x2, gamma, smoothScale1Optional, smoothScale2Optional, y1Out, y2Out, xOut, scale1Out,
                              scale2Out),
              ACLNN_ERR_PARAM_INVALID);

    // 3. smoothScale2Optional 必须与 smoothScale1Optional 配套使用（资料 :188「必须与
    //    smoothScale1Optional配套使用」）。修复前首段无配套检查，s2-only 放行到 tiling
    //    （arch22 :402-407）才失败，错误以资料外内部码 561103 透出（issue #8696）
    if (smoothScale2Optional != nullptr && smoothScale1Optional == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "smoothScale2Optional must be used together with smoothScale1Optional.");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // 4. 检查输入 shape 是否合法
    CHECK_RET(CheckShapeValid(x1, x2, gamma, smoothScale1Optional, smoothScale2Optional), ACLNN_ERR_INNER_TILING_ERROR);

    // 5. 检查有效 scale 输出 shape：元素数须等于 x1 除末维外各维乘积。
    //    修复前该形状不校验，scaleOut 小于行数时 kernel 仍按行数整块写出（issue #11799）。
    //    scale2Out 仅在 smoothScale2Optional 非空时有效；未启用第二路时 kernel 输出占位
    //    [1] 且不会回写 scale2Out，不能按行数校验（否则单路多行场景无合法 shape 可用）。
    //    形状约束错误按资料 :308 返回 ACLNN_ERR_INNER_TILING_ERROR（561002），与同函数
    //    CheckShapeValid / CheckOutputMatchesInput 的 shape 出口一致。
    bool scaleShapeValid = CheckScaleShape(scale1Out, "scale1Out", x1);
    if (scaleShapeValid && smoothScale2Optional != nullptr) {
        scaleShapeValid = CheckScaleShape(scale2Out, "scale2Out", x1);
    }
    CHECK_RET(scaleShapeValid, ACLNN_ERR_INNER_TILING_ERROR);

    return ACLNN_SUCCESS;
}
} // namespace AddRmsNormDynamicQuantACLNN

static bool CheckOutputMatchesInput(const aclTensor* output, const char* name, const aclTensor* x1)
{
    const auto& actual = output->GetViewShape();
    const auto& expected = x1->GetViewShape();
    if (actual == expected) {
        return true;
    }
    // The error-report macro keeps const char* arguments; pass named strings, never a temporary's pointer.
    const std::string actualStr = op::ToString(actual).GetString();
    const std::string expectedStr = std::string("Expected x1 shape ") + op::ToString(expected).GetString();
    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON("aclnnAddRmsNormDynamicQuant", name, actualStr.c_str(), expectedStr.c_str());
    return false;
}

static aclnnStatus ComputeAddRmsNormDynamicQuant(const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma,
                                                 const aclTensor* smoothScale1Optional,
                                                 const aclTensor* smoothScale2Optional, double epsilon,
                                                 aclTensor* y1Out, aclTensor* y2Out, aclTensor* xOut,
                                                 aclTensor* scale1Out, aclTensor* scale2Out, aclOpExecutor* executor)
{
    aclTensor* y1ComputeOut = nullptr;
    aclTensor* y2ComputeOut = nullptr;
    aclTensor* xComputeOut = nullptr;

    int dstType = dstTypeMap[y1Out->GetDataType()];

    auto addRmsNormQuantOuts = l0op::AddRmsNormDynamicQuant(x1, x2, gamma, smoothScale1Optional, smoothScale2Optional,
                                                            nullptr, epsilon, nullptr, dstType, xOut, scale1Out,
                                                            scale2Out, executor);
    y1ComputeOut = std::get<AddRmsNormDynamicQuantACLNN::IDX_0>(addRmsNormQuantOuts);
    y2ComputeOut = std::get<AddRmsNormDynamicQuantACLNN::IDX_1>(addRmsNormQuantOuts);
    xComputeOut = std::get<AddRmsNormDynamicQuantACLNN::IDX_2>(addRmsNormQuantOuts);
    aclTensor* scale1ComputeOut = std::get<AddRmsNormDynamicQuantACLNN::IDX_3>(addRmsNormQuantOuts);
    aclTensor* scale2ComputeOut = std::get<AddRmsNormDynamicQuantACLNN::IDX_4>(addRmsNormQuantOuts);

    // 不支持空Tensor
    CHECK_RET(y1ComputeOut != nullptr && y2ComputeOut != nullptr && xComputeOut != nullptr &&
                  scale1ComputeOut != nullptr && scale2ComputeOut != nullptr,
              ACLNN_ERR_INNER_NULLPTR);

    // 将 y1ComputeOut 结果拷贝到 y1 上
    auto viewCopyY1Result = l0op::ViewCopy(y1ComputeOut, y1Out, executor);
    CHECK_RET(viewCopyY1Result != nullptr, ACLNN_ERR_INNER_NULLPTR);
    // 将 xComputeOut 结果拷贝到 x 上
    auto viewCopyXResult = l0op::ViewCopy(xComputeOut, xOut, executor);
    CHECK_RET(viewCopyXResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // scale1/scale2 output logic
    auto viewCopyScale1Result = l0op::ViewCopy(scale1ComputeOut, scale1Out, executor);
    CHECK_RET(viewCopyScale1Result != nullptr, ACLNN_ERR_INNER_NULLPTR);
    // 未启用第二路时 kernel 输出占位 [1]，不得向无效的 y2Out 和 scale2Out 执行 ViewCopy
    if (smoothScale2Optional != nullptr) {
        auto viewCopyY2Result = l0op::ViewCopy(y2ComputeOut, y2Out, executor);
        CHECK_RET(viewCopyY2Result != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto viewCopyScale2Result = l0op::ViewCopy(scale2ComputeOut, scale2Out, executor);
        CHECK_RET(viewCopyScale2Result != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    return ACLNN_SUCCESS;
}

static const aclTensor* ContiguousX(const aclTensor* opt, aclOpExecutor* executor)
{
    if (nullptr == opt) {
        return nullptr;
    }
    return l0op::Contiguous(opt, executor);
}

static bool HandleEmptyTensor(bool hasEmptyTensor, uint64_t* workspaceSize)
{
    if (!hasEmptyTensor) {
        return false;
    }
    OP_LOGW("Got empty tensor in aclnnAddRmsNormQuant!");
    *workspaceSize = 0;
    return true;
}

static aclnnStatus ToContiguousInputs(const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma,
                                      aclOpExecutor* executor, const aclTensor*& x1Cont, const aclTensor*& x2Cont,
                                      const aclTensor*& gammaCont)
{
    x1Cont = l0op::Contiguous(x1, executor);
    x2Cont = l0op::Contiguous(x2, executor);
    gammaCont = l0op::Contiguous(gamma, executor);
    CHECK_RET(gammaCont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(x2Cont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(x1Cont != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnAddRmsNormDynamicQuantGetWorkspaceSize(const aclTensor* x1, const aclTensor* x2,
                                                        const aclTensor* gamma, const aclTensor* smoothScale1Optional,
                                                        const aclTensor* smoothScale2Optional, double epsilon,
                                                        aclTensor* y1Out, aclTensor* y2Out, aclTensor* xOut,
                                                        aclTensor* scale1Out, aclTensor* scale2Out,
                                                        uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    OP_LOGD("Enter aclnnAddRmsNormDynamicQuantGetWorkspaceSize.");
    L2_DFX_PHASE_1(aclnnAddRmsNormDynamicQuant,
                   DFX_IN(x1, x2, gamma, smoothScale1Optional, smoothScale2Optional, epsilon),
                   DFX_OUT(y1Out, y2Out, xOut, scale1Out, scale2Out));

    // 创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 参数检查
    auto ret = AddRmsNormDynamicQuantACLNN::CheckParams(x1, x2, gamma, smoothScale1Optional, smoothScale2Optional,
                                                        y1Out, y2Out, xOut, scale1Out, scale2Out);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 输出形状校验需先于空tensor早退；仅在 RegBase 场景（Ascend 950）校验，错误输出形状按约定返回561002。
    // 非 RegBase 平台保持既有行为，不新增首段拒绝。
    if (Ops::NN::AclnnUtil::IsRegbase()) {
        CHECK_RET(CheckOutputMatchesInput(y1Out, "y1Out", x1) && CheckOutputMatchesInput(xOut, "xOut", x1) &&
                      (smoothScale2Optional == nullptr || CheckOutputMatchesInput(y2Out, "y2Out", x1)),
                  ACLNN_ERR_INNER_TILING_ERROR);
    }

    // 支持空tensor
    bool hasEmptyTensor = x1->IsEmpty() || gamma->IsEmpty() || (smoothScale2Optional != nullptr && y2Out->IsEmpty());
    bool hasReduceEmptyTensor = gamma->IsEmpty();
    // 非reduce轴为0处理
    if (HandleEmptyTensor(hasEmptyTensor, workspaceSize)) {
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 固定写法，将输入转换成连续的tensor，可选输入不做判空校验
    const aclTensor* x1Cont = nullptr;
    const aclTensor* x2Cont = nullptr;
    const aclTensor* gammaCont = nullptr;
    auto contRet = ToContiguousInputs(x1, x2, gamma, uniqueExecutor.get(), x1Cont, x2Cont, gammaCont);
    CHECK_RET(contRet == ACLNN_SUCCESS, contRet);

    auto s1Cont = ContiguousX(smoothScale1Optional, uniqueExecutor.get());
    auto s2Cont = ContiguousX(smoothScale2Optional, uniqueExecutor.get());

    if (Ops::NN::AclnnUtil::IsRegbase() && hasReduceEmptyTensor) {
        int dstType = dstTypeMap[y1Out->GetDataType()];
        auto addRmsNormQuantOuts = l0op::AddRmsNormDynamicQuant(
            x1, x2, gamma, smoothScale1Optional, smoothScale2Optional, nullptr, epsilon, nullptr, dstType, xOut,
            scale1Out, scale2Out, uniqueExecutor.get());
        aclTensor* y1ComputeOut = std::get<AddRmsNormDynamicQuantACLNN::IDX_0>(addRmsNormQuantOuts);
        aclTensor* y2ComputeOut = std::get<AddRmsNormDynamicQuantACLNN::IDX_1>(addRmsNormQuantOuts);
        aclTensor* xComputeOut = std::get<AddRmsNormDynamicQuantACLNN::IDX_2>(addRmsNormQuantOuts);
        aclTensor* scale1ComputeOut = std::get<AddRmsNormDynamicQuantACLNN::IDX_3>(addRmsNormQuantOuts);
        aclTensor* scale2ComputeOut = std::get<AddRmsNormDynamicQuantACLNN::IDX_4>(addRmsNormQuantOuts);
        CHECK_RET(y1ComputeOut != nullptr && y2ComputeOut != nullptr && xComputeOut != nullptr,
                  ACLNN_ERR_INNER_NULLPTR);
        // scale1/scale2 output logic for empty tensor
        auto viewCopyScale1Result = l0op::ViewCopy(scale1ComputeOut, scale1Out, uniqueExecutor.get());
        CHECK_RET(viewCopyScale1Result != nullptr, ACLNN_ERR_INNER_NULLPTR);
        if (smoothScale2Optional != nullptr) {
            auto viewCopyScale2Result = l0op::ViewCopy(scale2ComputeOut, scale2Out, uniqueExecutor.get());
            CHECK_RET(viewCopyScale2Result != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }

        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        OP_LOGD("Finish empty tensor aclnnAddRmsNormQuantGetWorkspaceSize.");
        return ACLNN_SUCCESS;
    }

    ret = ComputeAddRmsNormDynamicQuant(x1Cont, x2Cont, gammaCont, s1Cont, s2Cont, epsilon, y1Out, y2Out, xOut,
                                        scale1Out, scale2Out, uniqueExecutor.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 获取计算过程中需要使用的workspace大小
    SetWorkspaceAndRelease(uniqueExecutor, workspaceSize, executor);
    OP_LOGD("Finish aclnnAddRmsNormQuantGetWorkspaceSize.");
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnAddRmsNormDynamicQuant(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                        aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnAddRmsNormDynamicQuant);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
