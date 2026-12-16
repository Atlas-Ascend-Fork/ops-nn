/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn/aclnn_base.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "op_api/aclnn_util_nn.h"
#include "norm/norm_common/op_host/op_api/norm_tensor_util.h"
#include "level0/fill.h"
#include "layer_norm_v3.h"
#include "layer_norm_v4.h"
#include "aclnn_layer_norm.h"
#include "log/log.h"

using namespace op;

namespace {
// aclnn op_api层空指针失败出口统一上报EZ1011(nnopbase注册码, Arglist={functionName,paraName})。
// op_api编译单元带-DOP_LOG_LIBOPAPI_ONLY, log/log.h内OP_LOGE_WITHOUT_REPORT(opName版)不可见,
// 日志走始终可见的OP_LOGE_LIBOPAPI_REPORT。
void ReportNullPointerError(const char* functionName, const char* paraName)
{
    std::string funcName = functionName;
    std::string paramName = paraName;
    std::string msg = funcName + " failed because " + paramName + " cannot be a NULL pointer.";
    OP_LOGE_LIBOPAPI_REPORT(funcName.c_str(), "%s", msg.c_str());
    const std::vector<const char*> msgKey = {"functionName", "paraName"};
    const std::vector<const char*> msgValue = {funcName.c_str(), paramName.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1011", msgKey, msgValue);
}
} // namespace
#ifdef __cplusplus
extern "C" {
#endif

constexpr size_t MAX_DIM_LEN = 8;
constexpr size_t LEAST_NORMALIZED_SHAPE_LEN = 1;
constexpr size_t LAYER_NORM_OUT_NUM = 3;
constexpr size_t Y_INDEX = 0;
constexpr size_t MEAN_INDEX = 1;
constexpr size_t RSTD_INDEX = 2;
constexpr int32_t HIGH_PRECISION = 0;
constexpr int32_t HIGH_PERFORMANCE = 1;
constexpr int32_t KEEP_FP16 = 2;
constexpr int64_t MIN_V4_REDUCE_AXIS = 1024;
constexpr int64_t MAX_V4_REDUCE_AXIS = 4096;
constexpr int64_t B16_BLOCK_ALIGN_NUM = 16;
constexpr int64_t B32_BLOCK_ALIGN_NUM = 8;
constexpr int64_t V4_TRANSPOSE_REDUCE_AXIS_LIMIT = 64;
constexpr int64_t V4_TRANSPOSE_310P_REDUCE_AXIS_MAX = 40;
constexpr int64_t V4_TRANSPOSE_310P_REDUCE_AXIS_MIN = 20;
constexpr int64_t LN_DIM_ONE = 1;

// 根据API定义，需要列出所能支持的所有dtype
static const std::initializer_list<DataType> ASCEND910_DTYPE_DTYPE_SUPPORT_LIST = {DataType::DT_FLOAT16,
                                                                                   DataType::DT_FLOAT};

static const std::initializer_list<DataType> ASCEND910B_DTYPE_DTYPE_SUPPORT_LIST = {
    DataType::DT_FLOAT16, DataType::DT_FLOAT, DataType::DT_BF16};

static const std::initializer_list<DataType>& GetDtypeSupportList()
{
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    if (curArch == NpuArch::DAV_2201 || Ops::NN::AclnnUtil::IsRegbase(curArch)) {
        return ASCEND910B_DTYPE_DTYPE_SUPPORT_LIST;
    } else {
        return ASCEND910_DTYPE_DTYPE_SUPPORT_LIST;
    }
}

inline static bool CheckNotNull(const aclTensor* input, const aclIntArray* normalizedShape, const aclTensor* out)
{
    OP_CHECK(input != nullptr, ReportNullPointerError(__func__, "input"), return false);
    OP_CHECK(normalizedShape != nullptr, ReportNullPointerError(__func__, "normalizedShape"), return false);
    OP_CHECK(out != nullptr, ReportNullPointerError(__func__, "out"), return false);
    return true;
}

static bool CheckMeanRstdOutputShape(const aclTensor* input, const aclIntArray* normalizedShape,
                                     const aclTensor* meanOrRstdOptional, const char* tensorName)
{
    if (meanOrRstdOptional == nullptr || meanOrRstdOptional->IsEmpty()) {
        return true;
    }

    auto inputShape = input->GetViewShape();
    auto meanRstdShape = meanOrRstdOptional->GetViewShape();
    const size_t inputDimNum = inputShape.GetDimNum();
    const size_t meanRstdDimNum = meanRstdShape.GetDimNum();
    const size_t j = normalizedShape->Size();
    const size_t i = inputDimNum - j;

    if (meanRstdDimNum != inputDimNum) {
        OP_LOGE_FOR_INVALID_SHAPEDIM("aclnnLayerNorm", tensorName, std::to_string(meanRstdDimNum).c_str(),
                                     std::to_string(inputDimNum).c_str());
        return false;
    }

    for (size_t index = 0; index < i; index++) {
        int64_t meanRstdDim = meanRstdShape.GetDim(index);
        int64_t inputDim = inputShape.GetDim(index);
        if (meanRstdDim != inputDim) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON("aclnnLayerNorm", tensorName, std::to_string(meanRstdDim).c_str(),
                                                     "dims of mean/rstd should match the corresponding dims of input");
            return false;
        }
    }

    for (size_t index = i; index < meanRstdDimNum; index++) {
        int64_t meanRstdDim = meanRstdShape.GetDim(index);
        if (meanRstdDim != 1) {
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON("aclnnLayerNorm", tensorName, std::to_string(meanRstdDim).c_str(),
                                                     "trailing dims on normalizedShape axes should all be 1");
            return false;
        }
    }

    return true;
}

static bool IsArch3510() { return Ops::NN::AclnnUtil::IsRegbase(); }

// EZ码细化：dtype 非支持列表由泛化 EZ1001 细化为 EZ0020，dtype 不一致由泛化 EZ1001 细化为 EZ0021，校验条件保持不变
static bool CheckDtypeInSupportList(const aclTensor* tensor, const char* tensorName)
{
    const auto& supportList = GetDtypeSupportList();
    if (!CheckType(tensor->GetDataType(), supportList)) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            "aclnnLayerNorm", tensorName, op::ToString(tensor->GetDataType()).GetString(),
            ("dtype should be in support list " + std::string(op::ToString(supportList).GetString())).c_str());
        return false;
    }
    return true;
}

static bool CheckDtypeSame(const aclTensor* tensor1, const aclTensor* tensor2, const char* name1, const char* name2)
{
    if (tensor1->GetDataType() != tensor2->GetDataType()) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            "aclnnLayerNorm", (std::string(name1) + "," + name2).c_str(),
            (std::string(op::ToString(tensor1->GetDataType()).GetString()) + ", " +
             op::ToString(tensor2->GetDataType()).GetString())
                .c_str(),
            (std::string("dtype of ") + name1 + " should be the same as " + name2).c_str());
        return false;
    }
    return true;
}

static bool CheckInputDtype(const aclTensor* input, const aclTensor* weightOptional, const aclTensor* biasOptional)
{
    if (!CheckDtypeInSupportList(input, "input")) {
        return false;
    }
    if (weightOptional) {
        if (!CheckDtypeInSupportList(weightOptional, "weightOptional")) {
            return false;
        }
        if (weightOptional->GetDataType() != DataType::DT_FLOAT) {
            if (!CheckDtypeSame(weightOptional, input, "weightOptional", "input")) {
                return false;
            }
        }
    }
    if (biasOptional) {
        if (!CheckDtypeInSupportList(biasOptional, "biasOptional")) {
            return false;
        }
        if (biasOptional->GetDataType() != DataType::DT_FLOAT) {
            if (!CheckDtypeSame(biasOptional, input, "biasOptional", "input")) {
                return false;
            }
        }
    }
    if (weightOptional && biasOptional) {
        if (!CheckDtypeSame(weightOptional, biasOptional, "weightOptional", "biasOptional")) {
            return false;
        }
    }
    return true;
}

static bool CheckOutputDtype(const aclTensor* out, const aclTensor* meanOutOptional, const aclTensor* rstdOutOptional)
{
    if (!CheckDtypeInSupportList(out, "out")) {
        return false;
    }
    if (meanOutOptional && !CheckDtypeInSupportList(meanOutOptional, "meanOutOptional")) {
        return false;
    }
    if (rstdOutOptional && !CheckDtypeInSupportList(rstdOutOptional, "rstdOutOptional")) {
        return false;
    }
    return true;
}

inline static bool CheckArrayLen(const aclIntArray* normalizedShape)
{
    if (normalizedShape->Size() > MAX_DIM_LEN) {
        OP_LOGE_FOR_INVALID_LISTSIZE("aclnnLayerNorm", "normalizedShape",
                                     std::to_string(normalizedShape->Size()).c_str(),
                                     std::to_string(MAX_DIM_LEN).c_str());
        return false;
    }
    return true;
}

// EZ码细化：rank 超 8 维由泛化 EZ1001 细化为 EZ0012，校验条件保持不变
static bool CheckDimNumNotExceed(const aclTensor* tensor, const char* tensorName)
{
    if (tensor->GetViewShape().GetDimNum() > MAX_DIM_LEN) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON("aclnnLayerNorm", tensorName,
                                                 (std::to_string(tensor->GetViewShape().GetDimNum()) + "D").c_str(),
                                                 "the number of dims cannot exceed 8");
        return false;
    }
    return true;
}

static bool CheckLen(const aclTensor* input, const aclIntArray* normalizedShape, const aclTensor* weightOptional,
                     const aclTensor* biasOptional, const aclTensor* out, const aclTensor* meanOutOptional,
                     const aclTensor* rstdOutOptional)
{
    if (!CheckDimNumNotExceed(input, "input")) {
        return false;
    }
    if (!CheckDimNumNotExceed(out, "out")) {
        return false;
    }
    if (weightOptional && !CheckDimNumNotExceed(weightOptional, "weightOptional")) {
        return false;
    }
    if (biasOptional && !CheckDimNumNotExceed(biasOptional, "biasOptional")) {
        return false;
    }
    if (meanOutOptional && !CheckDimNumNotExceed(meanOutOptional, "meanOutOptional")) {
        return false;
    }
    if (rstdOutOptional && !CheckDimNumNotExceed(rstdOutOptional, "rstdOutOptional")) {
        return false;
    }
    return CheckArrayLen(normalizedShape);
}

// EZ码细化：input/weight/bias 与 normalizedShape 的 shape 关系校验由单参 EZ0012 细化为多参 EZ0010，校验条件保持不变
static bool CheckNormalizedShapeMatch(const aclTensor* input, const aclIntArray* normalizedShape,
                                      const aclTensor* weightOptional, const aclTensor* biasOptional)
{
    auto inputShape = input->GetViewShape();
    const size_t beginAxis = inputShape.GetDimNum() - normalizedShape->Size();
    for (size_t index = 0; index < normalizedShape->Size(); index++) {
        // 6.1 校验input与normalizedShape间shape是否满足右对齐相等
        int64_t normDim = *(normalizedShape->GetData() + index);
        int64_t inputDim = inputShape.GetDim(index + beginAxis);
        if (normDim != inputDim) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                "aclnnLayerNorm", "input,normalizedShape",
                (std::to_string(inputDim) + ", " + std::to_string(normDim)).c_str(),
                ("normalizedShape[" + std::to_string(index) + "] with value " + std::to_string(normDim) +
                 " must match input dim[" + std::to_string(index + beginAxis) + "]")
                    .c_str());
            return false;
        }
        // 6.2 校验weight存在时与normalizedShape是否相等
        if (weightOptional) {
            int64_t weightDim = weightOptional->GetViewShape().GetDim(index);
            if (normDim != weightDim) {
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    "aclnnLayerNorm", "weightOptional,normalizedShape",
                    (std::to_string(weightDim) + ", " + std::to_string(normDim)).c_str(),
                    "dims of weight should match normalizedShape");
                return false;
            }
        }
        // 6.3 校验bias存在时与normalizedShape是否相等
        if (biasOptional) {
            int64_t biasDim = biasOptional->GetViewShape().GetDim(index);
            if (normDim != biasDim) {
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    "aclnnLayerNorm", "biasOptional,normalizedShape",
                    (std::to_string(biasDim) + ", " + std::to_string(normDim)).c_str(),
                    ("normalizedShape[" + std::to_string(index) + "] with value " + std::to_string(normDim) +
                     " must match biasOptional dim[" + std::to_string(index) + "]")
                        .c_str());
                return false;
            }
        }
    }
    return true;
}

static bool CheckShape(const aclTensor* input, const aclIntArray* normalizedShape, const aclTensor* weightOptional,
                       const aclTensor* biasOptional, const aclTensor* out, const aclTensor* meanOutOptional,
                       const aclTensor* rstdOutOptional)
{
    // 1.检查入参维度是否小于8维
    if (!CheckLen(input, normalizedShape, weightOptional, biasOptional, out, meanOutOptional, rstdOutOptional)) {
        return false;
    }
    // 2.检查normalizedShape的长度是否大于等于1
    if (normalizedShape->Size() < LEAST_NORMALIZED_SHAPE_LEN) {
        OP_LOGE_FOR_INVALID_LISTSIZE("aclnnLayerNorm", "normalizedShape",
                                     std::to_string(normalizedShape->Size()).c_str(),
                                     std::to_string(LEAST_NORMALIZED_SHAPE_LEN).c_str());
        return false;
    }
    // 3.检查input维度是否不小于normalizedShape的长度
    // EZ码细化：input 维度数下界校验由泛化 EZ1001 细化为 EZ0012，校验条件保持不变
    if (input->GetViewShape().GetDimNum() < normalizedShape->Size()) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            "aclnnLayerNorm", "input", (std::to_string(input->GetViewShape().GetDimNum()) + "D").c_str(),
            "the number of dims of input cannot be less than the size of normalizedShape");
        return false;
    }
    // 4.校验weight存在时与normalizedShape长度是否相同
    // EZ码细化：维度数精确匹配校验由泛化 EZ1001 细化为 EZ0011，校验条件保持不变
    if (weightOptional && weightOptional->GetViewShape().GetDimNum() != normalizedShape->Size()) {
        OP_LOGE_FOR_INVALID_SHAPEDIM("aclnnLayerNorm", "weightOptional",
                                     (std::to_string(weightOptional->GetViewShape().GetDimNum()) + "D").c_str(),
                                     (std::to_string(normalizedShape->Size()) + "D").c_str());
        return false;
    }
    // 5.校验bias存在时与normalizedShape长度是否相同
    if (biasOptional && biasOptional->GetViewShape().GetDimNum() != normalizedShape->Size()) {
        OP_LOGE_FOR_INVALID_SHAPEDIM("aclnnLayerNorm", "biasOptional",
                                     (std::to_string(biasOptional->GetViewShape().GetDimNum()) + "D").c_str(),
                                     (std::to_string(normalizedShape->Size()) + "D").c_str());
        return false;
    }

    // 6.检查输入与normalizedShape间的关系
    if (!CheckNormalizedShapeMatch(input, normalizedShape, weightOptional, biasOptional)) {
        return false;
    }

    // 7.校验三个输出的shape
    OP_CHECK(input->GetViewShape() == out->GetViewShape(),
             OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON("aclnnLayerNorm", "input,out",
                                                    (std::string(op::ToString(input->GetViewShape()).GetString()) +
                                                     ", " + op::ToString(out->GetViewShape()).GetString())
                                                        .c_str(),
                                                    "shapes of input and out should be the same"),
             return false);
    return true;
}

static bool CheckImplMode(const aclTensor* input, const aclTensor* weightOptional, const aclTensor* biasOptional,
                          int32_t implMode)
{
    if (implMode != HIGH_PRECISION && implMode != HIGH_PERFORMANCE && implMode != KEEP_FP16) {
        // EZ码细化：implMode 值域校验由 EZ0024（带正确值）调整为 EZ0026（带 reason），值域信息移入
        // reason，校验条件保持不变
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            "aclnnLayerNorm", "implMode", std::to_string(implMode).c_str(),
            "implMode should be 0 (high precision), 1 (high performance) or 2 (keep fp16)");
        return false;
    }
    if (implMode == KEEP_FP16) {
        if (input->GetDataType() != DataType::DT_FLOAT16 ||
            (weightOptional && weightOptional->GetDataType() != DataType::DT_FLOAT16) ||
            (biasOptional && biasOptional->GetDataType() != DataType::DT_FLOAT16)) {
            OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON("aclnnLayerNorm", "input/weight/bias",
                                                   op::ToString(input->GetDataType()).GetString(),
                                                   "KEEP_FP16 only supports float16 for all inputs");
            return false;
        }
    }
    return true;
}

inline static bool IsV4SocCheck(const aclTensor* input, const aclTensor* weight, int64_t reduceAxis)
{
    if (Ops::NN::AclnnUtil::IsRegbase()) {
        return true;
    }
    auto curArch = GetCurrentPlatformInfo().GetCurNpuArch();
    bool v4SingleReadTemplateSup = input->GetDataType() == weight->GetDataType() &&
                                   input->GetDataType() == DataType::DT_BF16 &&
                                   (reduceAxis == MIN_V4_REDUCE_AXIS || reduceAxis == MAX_V4_REDUCE_AXIS) &&
                                   (curArch == NpuArch::DAV_2201);
    bool v4TransposeTemplate310pSup = (input->GetDataType() == DataType::DT_FLOAT16) &&
                                      (reduceAxis == V4_TRANSPOSE_310P_REDUCE_AXIS_MIN ||
                                       reduceAxis == V4_TRANSPOSE_310P_REDUCE_AXIS_MAX) &&
                                      (curArch == NpuArch::DAV_2002);
    int64_t inputBlockAlign = (input->GetDataType() == DataType::DT_FLOAT ? B32_BLOCK_ALIGN_NUM : B16_BLOCK_ALIGN_NUM);
    bool v4TransposeTemplate910bSup = ((reduceAxis % inputBlockAlign) != 0) &&
                                      (reduceAxis < V4_TRANSPOSE_REDUCE_AXIS_LIMIT) && (curArch == NpuArch::DAV_2201);
    return (v4SingleReadTemplateSup || v4TransposeTemplate310pSup || v4TransposeTemplate910bSup);
}

static aclnnStatus CheckParamsWithImplMode(const aclTensor* input, const aclIntArray* normalizedShape,
                                           const aclTensor* weightOptional, const aclTensor* biasOptional,
                                           const aclTensor* out, const aclTensor* meanOutOptional,
                                           const aclTensor* rstdOutOptional, int32_t implMode)
{
    // 1. 检查输入的数据类型是否在API支持的数据类型范围之内
    CHECK_RET(CheckInputDtype(input, weightOptional, biasOptional), ACLNN_ERR_PARAM_INVALID);
    // 2. 检查输出的数据类型是否在API支持的数据类型范围之内
    CHECK_RET(CheckOutputDtype(out, meanOutOptional, rstdOutOptional), ACLNN_ERR_PARAM_INVALID);
    // 3. 检查input, weight，bias与normalizedShape间的shape关系
    CHECK_RET(CheckShape(input, normalizedShape, weightOptional, biasOptional, out, meanOutOptional, rstdOutOptional),
              ACLNN_ERR_PARAM_INVALID);
    // 4. arch3510下检查meanOutOptional和rstdOutOptional的shape
    if (IsArch3510()) {
        if (!CheckMeanRstdOutputShape(input, normalizedShape, meanOutOptional, "meanOutOptional")) {
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (!CheckMeanRstdOutputShape(input, normalizedShape, rstdOutOptional, "rstdOutOptional")) {
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (meanOutOptional != nullptr && rstdOutOptional != nullptr &&
            meanOutOptional->GetViewShape() != rstdOutOptional->GetViewShape()) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                "aclnnLayerNorm", "meanOutOptional,rstdOutOptional",
                (std::string(op::ToString(meanOutOptional->GetViewShape()).GetString()) + ", " +
                 op::ToString(rstdOutOptional->GetViewShape()).GetString())
                    .c_str(),
                "shapes of meanOutOptional and rstdOutOptional should be the same");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    // 5. 检查implMode是否合法
    CHECK_RET(CheckImplMode(input, weightOptional, biasOptional, implMode), ACLNN_ERR_PARAM_INVALID);
    return ACLNN_SUCCESS;
}

static aclnnStatus ExecLayerNormWithImplModeGetWorkspaceSize(const aclTensor* input, const aclIntArray* normalizedShape,
                                                             const aclTensor* weightOptional,
                                                             const aclTensor* biasOptional, double eps, aclTensor* out,
                                                             aclTensor* meanOutOptional, aclTensor* rstdOutOptional,
                                                             int32_t implMode, uint64_t* workspaceSize,
                                                             aclOpExecutor** executor)
{
    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 检查参数是否为空指针
    CHECK_RET(CheckNotNull(input, normalizedShape, out), ACLNN_ERR_PARAM_NULLPTR);

    // 固定写法，参数检查
    auto ret = CheckParamsWithImplMode(input, normalizedShape, weightOptional, biasOptional, out, meanOutOptional,
                                       rstdOutOptional, implMode);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 根据input_shape和normalizedShape的关系获取非reduce轴和reduce轴的shape
    auto inputShape = input->GetViewShape();
    const size_t inputDim = inputShape.GetDimNum();
    const size_t normDim = normalizedShape->Size();
    const size_t beginAxis = inputDim - normDim;
    int64_t M = 1;
    int64_t N = 1;
    for (size_t index = 0; index < beginAxis; index++) {
        M *= inputShape.GetDim(index);
    }
    for (size_t index = beginAxis; index < inputDim; index++) {
        N *= inputShape.GetDim(index);
    }

    // 空tensor场景处理，区分reduce轴是否为0
    if (M == 0) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }
    if (N == 0) {
        if (meanOutOptional) {
            ret = op::ProcessEmptyTensorWithValue(meanOutOptional, 0, uniqueExecutor.get());
            CHECK_RET(ret == ACLNN_SUCCESS, ACLNN_ERR_INNER_NULLPTR);
        }
        if (rstdOutOptional) {
            ret = op::ProcessEmptyTensorWithValue(rstdOutOptional, std::numeric_limits<float>::quiet_NaN(),
                                                  uniqueExecutor.get());
            CHECK_RET(ret == ACLNN_SUCCESS, ACLNN_ERR_INNER_NULLPTR);
        }
        *workspaceSize = uniqueExecutor->GetWorkspaceSize();
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }
    // 固定写法，将输入转换成连续的tensor
    auto inputContiguous = l0op::Contiguous(input, uniqueExecutor.get());
    CHECK_RET(inputContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 判定设备类型，后续做不同处理
    bool forwardV4Compute = Ops::NN::AclnnUtil::IsRegbase();

    // 构造新的weightContiguous
    const aclTensor* weightContiguous = nullptr;
    if (weightOptional) {
        weightContiguous = l0op::Contiguous(weightOptional, uniqueExecutor.get());
        CHECK_RET(weightContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    } else {
        if (!forwardV4Compute) {
            // 非目标设备按照原逻辑执行
            auto weightTensor = uniqueExecutor.get()->ConvertToTensor(normalizedShape, DataType::DT_INT64);
            aclScalar* scalarOne = uniqueExecutor.get()->AllocScalar(1);
            auto weightOptionalDtype = biasOptional ? biasOptional->GetDataType() : inputContiguous->GetDataType();
            auto oneTensor = uniqueExecutor.get()->ConvertToTensor(scalarOne, weightOptionalDtype);
            weightContiguous = l0op::Fill(weightTensor, oneTensor, normalizedShape, uniqueExecutor.get());
            CHECK_RET(weightContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
    }

    // 构造新的biasContiguous
    const aclTensor* biasContiguous = nullptr;
    if (biasOptional) {
        biasContiguous = l0op::Contiguous(biasOptional, uniqueExecutor.get());
        CHECK_RET(biasContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
    } else {
        if (!forwardV4Compute) {
            // 非目标设备按照原逻辑执行
            auto biasTensor = uniqueExecutor.get()->ConvertToTensor(normalizedShape, DataType::DT_INT64);
            aclScalar* scalarZero = uniqueExecutor.get()->AllocScalar(0);
            auto biasOptionalDtype = weightOptional ? weightOptional->GetDataType() : inputContiguous->GetDataType();
            auto zeroTensor = uniqueExecutor.get()->ConvertToTensor(scalarZero, biasOptionalDtype);
            biasContiguous = l0op::Fill(biasTensor, zeroTensor, normalizedShape, uniqueExecutor.get());
            CHECK_RET(biasContiguous != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
    }

    // 进行LayerNorm计算，根据规格决定使用LayerNormV4或LayerNormV3算子
    if (!forwardV4Compute) {
        forwardV4Compute = IsV4SocCheck(inputContiguous, weightContiguous, N);
    }
    std::array<aclTensor*, LAYER_NORM_OUT_NUM> layerNormOut = {nullptr, nullptr, nullptr};

    if (forwardV4Compute) {
        l0op::LayerNormV4Params V4_params;
        V4_params.input = inputContiguous;
        V4_params.normalizedShape = normalizedShape;
        V4_params.weight = weightContiguous;
        V4_params.bias = biasContiguous;

        layerNormOut = l0op::LayerNormV4(V4_params, eps, uniqueExecutor.get());
    } else {
        l0op::LayerNormV3WithImplModeparams V3_params;
        V3_params.input = inputContiguous;
        V3_params.weight = weightContiguous;
        V3_params.bias = biasContiguous;
        V3_params.eps = eps;
        V3_params.implMode = implMode;
        V3_params.beginAxis = static_cast<int64_t>(beginAxis);
        layerNormOut = l0op::LayerNormV3WithImplMode(V3_params, uniqueExecutor.get());
    }

    // 处理第一个输出
    auto outRes = layerNormOut[Y_INDEX];
    CHECK_RET(outRes != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto outCast = l0op::Cast(outRes, out->GetDataType(), uniqueExecutor.get());
    CHECK_RET(outCast != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto outViewCopy = l0op::ViewCopy(outCast, out, uniqueExecutor.get());
    CHECK_RET(outViewCopy != nullptr, ACLNN_ERR_INNER_NULLPTR);
    // 处理第二个输出
    if (meanOutOptional) {
        auto meanRes = layerNormOut[MEAN_INDEX];
        CHECK_RET(meanRes != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto meanCast = l0op::Cast(meanRes, meanOutOptional->GetDataType(), uniqueExecutor.get());
        CHECK_RET(meanCast != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto meanViewCopy = l0op::ViewCopy(meanCast, meanOutOptional, uniqueExecutor.get());
        CHECK_RET(meanViewCopy != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    // 处理第三个输出
    if (rstdOutOptional) {
        auto rstdRes = layerNormOut[RSTD_INDEX];
        CHECK_RET(rstdRes != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto rstdCast = l0op::Cast(rstdRes, rstdOutOptional->GetDataType(), uniqueExecutor.get());
        CHECK_RET(rstdCast != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto rstdViewCopy = l0op::ViewCopy(rstdCast, rstdOutOptional, uniqueExecutor.get());
        CHECK_RET(rstdViewCopy != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor); // 需要把 uniqueExecutor持有executor转移给executor
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnLayerNormWithImplModeGetWorkspaceSize(const aclTensor* input, const aclIntArray* normalizedShape,
                                                       const aclTensor* weightOptional, const aclTensor* biasOptional,
                                                       double eps, aclTensor* out, aclTensor* meanOutOptional,
                                                       aclTensor* rstdOutOptional, int32_t implMode,
                                                       uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    L2_DFX_PHASE_1(aclnnLayerNormWithImplMode,
                   DFX_IN(input, normalizedShape, weightOptional, biasOptional, eps, implMode),
                   DFX_OUT(out, meanOutOptional, rstdOutOptional));
    return ExecLayerNormWithImplModeGetWorkspaceSize(input, normalizedShape, weightOptional, biasOptional, eps, out,
                                                     meanOutOptional, rstdOutOptional, implMode, workspaceSize,
                                                     executor);
}

aclnnStatus aclnnLayerNormGetWorkspaceSize(const aclTensor* input, const aclIntArray* normalizedShape,
                                           const aclTensor* weightOptional, const aclTensor* biasOptional, double eps,
                                           aclTensor* out, aclTensor* meanOutOptional, aclTensor* rstdOutOptional,
                                           uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    int32_t implMode = HIGH_PRECISION;
    L2_DFX_PHASE_1(aclnnLayerNorm, DFX_IN(input, normalizedShape, weightOptional, biasOptional, eps),
                   DFX_OUT(out, meanOutOptional, rstdOutOptional));
    return ExecLayerNormWithImplModeGetWorkspaceSize(input, normalizedShape, weightOptional, biasOptional, eps, out,
                                                     meanOutOptional, rstdOutOptional, implMode, workspaceSize,
                                                     executor);
}

aclnnStatus aclnnLayerNormWithImplMode(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                       aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnLayerNormWithImplMode);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnLayerNorm(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnLayerNorm);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
