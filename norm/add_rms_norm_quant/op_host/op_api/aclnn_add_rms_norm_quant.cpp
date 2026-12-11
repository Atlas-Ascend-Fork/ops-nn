/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include <cmath>

#include "aclnn/aclnn_base.h"
#include "op_api/op_api_def_nn.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"
#include "opdev/platform.h"

#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"

#include "add_rms_norm_quant.h"
#include "aclnn_add_rms_norm_quant.h"
#include "op_api/aclnn_util_nn.h"

using namespace op;
#ifdef __cplusplus
extern "C" {
#endif

constexpr int IDX_INT8_QUANT = 2;
constexpr int IDX_HIFLOAT8_QUANT = 34;
constexpr int IDX_FLOAT8_E5M2_QUANT = 35;
constexpr int IDX_FLOAT8_E4M3FN_QUANT = 36;
static std::map<op::DataType, int> dstTypeMapQuant = {{op::DataType::DT_INT8, IDX_INT8_QUANT},
                                                      {op::DataType::DT_HIFLOAT8, IDX_HIFLOAT8_QUANT},
                                                      {op::DataType::DT_FLOAT8_E5M2, IDX_FLOAT8_E5M2_QUANT},
                                                      {op::DataType::DT_FLOAT8_E4M3FN, IDX_FLOAT8_E4M3FN_QUANT}};
namespace AddRmsNormQuantACLNN {
constexpr int IDX_0 = 0;
constexpr int IDX_1 = 1;
constexpr int IDX_2 = 2;
const size_t MIN_SUPPORT_DIMS_NUMS = 1;

static const std::initializer_list<op::DataType> REGBASE_DTYPE_SUPPORT_LIST_X_SCALE = {
    op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> REGBASE_DTYPE_SUPPORT_LIST_ZEROPOINT = {
    op::DataType::DT_INT32, op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16, op::DataType::DT_BF16};

static const std::initializer_list<op::DataType> REGBASE_DTYPE_SUPPORT_LIST_Y = {
    op::DataType::DT_FLOAT8_E4M3FN, op::DataType::DT_FLOAT8_E5M2, op::DataType::DT_HIFLOAT8, op::DataType::DT_INT8};

// 非 RegBase（A2/A3/310P）资料约束：入参 x1/x2/gamma 与出参 xOut 仅支持 FLOAT16、BFLOAT16
// （md「入参x1、x2、gamma和出参xOut仅支持FLOAT16、BFLOAT16」）；RegBase 白名单含 FLOAT 供 Ascend 950 使用
static const std::initializer_list<op::DataType> NON_REGBASE_DTYPE_SUPPORT_LIST_X_SCALE = {op::DataType::DT_FLOAT16,
                                                                                           op::DataType::DT_BF16};

static bool CheckNotNull(const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* scales1,
                         aclTensor* y1Out, aclTensor* y2Out, const aclTensor* xOut)
{
    OP_CHECK_NULL(x1, return false);
    OP_CHECK_NULL(x2, return false);
    OP_CHECK_NULL(gamma, return false);
    OP_CHECK_NULL(scales1, return false);
    OP_CHECK_NULL(y1Out, return false);
    OP_CHECK_NULL(y2Out, return false);
    OP_CHECK_NULL(xOut, return false);
    return true;
}

static bool CheckCommonDtypeRelation(const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma,
                                     const aclTensor* scales1, const aclTensor* scales2Optional,
                                     const aclTensor* zeroPoints1Optional, const aclTensor* zeroPoints2Optional,
                                     const aclTensor* y1Out, const aclTensor* y2Out, const aclTensor* xOut)
{
    OP_CHECK_DTYPE_NOT_SAME(x1, x2, return false);
    OP_CHECK_DTYPE_NOT_SAME(x1, gamma, return false);
    OP_CHECK_DTYPE_NOT_SAME(x1, xOut, return false);
    OP_CHECK_DTYPE_NOT_SAME(y1Out, y2Out, return false);
    if (scales2Optional != nullptr) {
        OP_CHECK_DTYPE_NOT_SAME(scales1, scales2Optional, return false);
    }
    if (zeroPoints1Optional != nullptr && zeroPoints2Optional != nullptr) {
        OP_CHECK_DTYPE_NOT_SAME(zeroPoints1Optional, zeroPoints2Optional, return false);
    }
    return true;
}

static bool CheckRegbaseDtypeCombination(const aclTensor* x1, const aclTensor* scales1,
                                         const aclTensor* zeroPoints1Optional, const aclTensor* zeroPoints2Optional)
{
    const op::DataType xDtype = x1->GetDataType();
    const op::DataType scalesDtype = scales1->GetDataType();
    const aclTensor* zeroPoints = zeroPoints1Optional != nullptr ? zeroPoints1Optional : zeroPoints2Optional;

    if (xDtype == op::DataType::DT_FLOAT) {
        OP_CHECK_DTYPE_NOT_MATCH(scales1, op::DataType::DT_FLOAT, return false);
        if (zeroPoints != nullptr) {
            OP_CHECK_DTYPE_NOT_MATCH(zeroPoints, op::DataType::DT_FLOAT, return false);
        }
        return true;
    }

    OP_CHECK(scalesDtype == xDtype || scalesDtype == op::DataType::DT_FLOAT,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "When x1 is FLOAT16 or BFLOAT16, scales1 must have the same dtype as x1 or be FLOAT32."),
             return false);
    if (zeroPoints == nullptr) {
        return true;
    }
    if (scalesDtype == op::DataType::DT_FLOAT) {
        const op::DataType zeroPointsDtype = zeroPoints->GetDataType();
        OP_CHECK(zeroPointsDtype == op::DataType::DT_FLOAT || zeroPointsDtype == op::DataType::DT_INT32,
                 OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                         "When scales1 is FLOAT32, zeroPoints must be FLOAT32 or INT32 on Ascend 950."),
                 return false);
    } else {
        OP_CHECK_DTYPE_NOT_MATCH(zeroPoints, xDtype, return false);
    }
    return true;
}

static bool CheckDtypeValid(const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* scales1,
                            const aclTensor* scales2Optional, const aclTensor* zeroPoints1Optional,
                            const aclTensor* zeroPoints2Optional, const aclTensor* y1Out, const aclTensor* y2Out,
                            const aclTensor* xOut)
{
    // 保留 master 的逐 Tensor dtype 范围检查，确保非 Ascend 950 产品行为不变。
    OP_CHECK_DTYPE_NOT_SUPPORT(x1, REGBASE_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(x2, REGBASE_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(gamma, REGBASE_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(scales1, REGBASE_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    if (scales2Optional != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(scales2Optional, REGBASE_DTYPE_SUPPORT_LIST_X_SCALE, return false);
    }
    if (zeroPoints1Optional != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(zeroPoints1Optional, REGBASE_DTYPE_SUPPORT_LIST_ZEROPOINT, return false);
    }
    if (zeroPoints2Optional != nullptr) {
        OP_CHECK_DTYPE_NOT_SUPPORT(zeroPoints2Optional, REGBASE_DTYPE_SUPPORT_LIST_ZEROPOINT, return false);
    }
    OP_CHECK_DTYPE_NOT_SUPPORT(y1Out, REGBASE_DTYPE_SUPPORT_LIST_Y, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(y2Out, REGBASE_DTYPE_SUPPORT_LIST_Y, return false);
    OP_CHECK_DTYPE_NOT_SAME(y1Out, y2Out, return false);
    OP_CHECK_DTYPE_NOT_SUPPORT(xOut, REGBASE_DTYPE_SUPPORT_LIST_X_SCALE, return false);

    if (!Ops::NN::AclnnUtil::IsRegbase()) {
        // 非 RegBase（A2/A3/310P）：除跨参数一致性外，x 侧逐 Tensor 白名单按资料收窄——
        // 修复前 x1/x2/gamma/xOut 全 FLOAT32 组合因沿用 RegBase 白名单（含 FLOAT）在首段放行，
        // 执行段以资料外内部码 561000 失败，须按资料白名单在首段以 161002 拒绝（issue #8379）；
        // RegBase（A5）沿用原有校验路径，行为保持不变
        OP_CHECK_DTYPE_NOT_SUPPORT(x1, NON_REGBASE_DTYPE_SUPPORT_LIST_X_SCALE, return false);
        OP_CHECK_DTYPE_NOT_SUPPORT(x2, NON_REGBASE_DTYPE_SUPPORT_LIST_X_SCALE, return false);
        OP_CHECK_DTYPE_NOT_SUPPORT(gamma, NON_REGBASE_DTYPE_SUPPORT_LIST_X_SCALE, return false);
        OP_CHECK_DTYPE_NOT_SUPPORT(xOut, NON_REGBASE_DTYPE_SUPPORT_LIST_X_SCALE, return false);
        OP_CHECK_DTYPE_NOT_SAME(x1, x2, return false);
        OP_CHECK_DTYPE_NOT_SAME(x1, gamma, return false);
        OP_CHECK_DTYPE_NOT_SAME(x1, xOut, return false);
        return true;
    }

    // RegBase（当前为 Ascend 950）继续匹配跨参数关系和完整 dtype 组合。
    CHECK_RET(CheckCommonDtypeRelation(x1, x2, gamma, scales1, scales2Optional, zeroPoints1Optional,
                                       zeroPoints2Optional, y1Out, y2Out, xOut),
              false);
    return CheckRegbaseDtypeCombination(x1, scales1, zeroPoints1Optional, zeroPoints2Optional);
}

static bool CheckShapeDim(const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* scales1,
                          const aclTensor* scales2Optional, const aclTensor* zeroPoints1Optional,
                          const aclTensor* zeroPoints2Optional, aclTensor* y1Out, aclTensor* y2Out, aclTensor* xOut)
{
    OP_CHECK_MAX_DIM(x1, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(x2, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(gamma, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(scales1, MAX_SUPPORT_DIMS_NUMS, return false);

    OP_CHECK_MIN_DIM(x1, MIN_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MIN_DIM(x2, MIN_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MIN_DIM(gamma, MIN_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MIN_DIM(scales1, MIN_SUPPORT_DIMS_NUMS, return false);

    CHECK_RET(CheckDims(x1), false);
    CHECK_RET(CheckDims(x2), false);
    CHECK_RET(CheckDims(gamma), false);
    CHECK_RET(CheckDims(scales1), false);

    if (nullptr != scales2Optional) {
        OP_CHECK_MAX_DIM(scales2Optional, MAX_SUPPORT_DIMS_NUMS, return false);
        OP_CHECK_MIN_DIM(scales2Optional, MIN_SUPPORT_DIMS_NUMS, return false);
        CHECK_RET(CheckDims(scales2Optional), false);
    }
    if (nullptr != zeroPoints1Optional) {
        OP_CHECK_MAX_DIM(zeroPoints1Optional, MAX_SUPPORT_DIMS_NUMS, return false);
        OP_CHECK_MIN_DIM(zeroPoints1Optional, MIN_SUPPORT_DIMS_NUMS, return false);
        CHECK_RET(CheckDims(zeroPoints1Optional), false);
    }
    if (nullptr != zeroPoints2Optional) {
        OP_CHECK_MAX_DIM(zeroPoints2Optional, MAX_SUPPORT_DIMS_NUMS, return false);
        OP_CHECK_MIN_DIM(zeroPoints2Optional, MIN_SUPPORT_DIMS_NUMS, return false);
        CHECK_RET(CheckDims(zeroPoints2Optional), false);
    }
    OP_CHECK_MAX_DIM(y1Out, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(y2Out, MAX_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MAX_DIM(xOut, MAX_SUPPORT_DIMS_NUMS, return false);

    OP_CHECK_MIN_DIM(y1Out, MIN_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MIN_DIM(y2Out, MIN_SUPPORT_DIMS_NUMS, return false);
    OP_CHECK_MIN_DIM(xOut, MIN_SUPPORT_DIMS_NUMS, return false);

    CHECK_RET(CheckDims(y1Out), false);
    CHECK_RET(CheckDims(y2Out), false);
    CHECK_RET(CheckDims(xOut), false);
    return true;
}

static bool CheckOutputShapeRelation(const aclTensor* x1, const aclTensor* y1Out, const aclTensor* y2Out,
                                     const aclTensor* xOut, bool hasSecondQuant)
{
    OP_CHECK_SHAPE_NOT_EQUAL(x1, y1Out, return false);
    // 第二路量化未启用时 y2Out 不参与计算也不回写，仅作占位，不校验其 shape
    if (hasSecondQuant) {
        OP_CHECK_SHAPE_NOT_EQUAL(y1Out, y2Out, return false);
    }
    OP_CHECK_SHAPE_NOT_EQUAL(x1, xOut, return false);
    return true;
}

static bool CheckShapeRelation(const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma, const aclTensor* y1Out,
                               const aclTensor* y2Out, const aclTensor* xOut)
{
    // 资料约束：x2/y1Out/y2Out/xOut 的 shape 须与 x1 一致，
    // 否则 kernel 按 x1 布局扁平读 x2 静默出错、ViewCopy 因输出 shape 不匹配返回空指针（561103）
    OP_CHECK_SHAPE_NOT_EQUAL(x1, x2, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(x1, y1Out, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(y1Out, y2Out, return false);
    OP_CHECK_SHAPE_NOT_EQUAL(x1, xOut, return false);

    // gamma 的各维须与 x1 尾部 gammaRank 维一致；gammaRank 大于 x1 rank 会导致 tiling 无符号下溢
    auto x1Shape = x1->GetViewShape();
    auto gammaShape = gamma->GetViewShape();
    size_t x1DimNum = x1Shape.GetDimNum();
    size_t gammaDimNum = gammaShape.GetDimNum();
    OP_CHECK(gammaDimNum <= x1DimNum,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The dim num of gamma(%zu) should not be greater than x1(%zu).",
                     gammaDimNum, x1DimNum),
             return false);
    for (size_t i = 0; i < gammaDimNum; ++i) {
        OP_CHECK(gammaShape.GetDim(i) == x1Shape.GetDim(x1DimNum - gammaDimNum + i),
                 OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                         "The dim(%zu) of gamma should be %ld to match the normed dims of x1, but got %ld.", i,
                         x1Shape.GetDim(x1DimNum - gammaDimNum + i), gammaShape.GetDim(i)),
                 return false);
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma,
                               const aclTensor* scales1, const aclTensor* scales2Optional,
                               const aclTensor* zeroPoints1Optional, const aclTensor* zeroPoints2Optional,
                               aclTensor* y1Out, aclTensor* y2Out, aclTensor* xOut)
{
    // 1. 检查必选输入/输出是否为空指针
    CHECK_RET(CheckNotNull(x1, x2, gamma, scales1, y1Out, y2Out, xOut), ACLNN_ERR_PARAM_NULLPTR);

    // A2/A3/310P 不支持仅传入 zeroPoints2Optional 而不传入 scales2Optional。
    // Ascend 950 支持该组合，故仅在非 RegBase 路径拒绝。
    if (!Ops::NN::AclnnUtil::IsRegbase() && zeroPoints2Optional != nullptr && scales2Optional == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "zeroPoints2Optional cannot be set when scales2Optional is null on non-RegBase products.");
        return ACLNN_ERR_PARAM_INVALID;
    }

    // 2. 检查输入/输出的数据类型是否合法
    CHECK_RET(CheckDtypeValid(x1, x2, gamma, scales1, scales2Optional, zeroPoints1Optional, zeroPoints2Optional, y1Out,
                              y2Out, xOut),
              ACLNN_ERR_PARAM_INVALID);

    // 3. 检查输入/输出的shape大小
    CHECK_RET(CheckShapeDim(x1, x2, gamma, scales1, scales2Optional, zeroPoints1Optional, zeroPoints2Optional, y1Out,
                            y2Out, xOut),
              ACLNN_ERR_PARAM_INVALID);

    // 4. RegBase平台在空Tensor早退前校验调用方输出，L0内部tiling无法校验这些外部输出。
    if (Ops::NN::AclnnUtil::IsRegbase()) {
        const bool hasSecondQuant = (nullptr != scales2Optional) || (nullptr != zeroPoints2Optional);
        CHECK_RET(CheckOutputShapeRelation(x1, y1Out, y2Out, xOut, hasSecondQuant), ACLNN_ERR_PARAM_INVALID);
    } else {
        CHECK_RET(CheckShapeRelation(x1, x2, gamma, y1Out, y2Out, xOut), ACLNN_ERR_PARAM_INVALID);
    }

    return ACLNN_SUCCESS;
}
} // namespace AddRmsNormQuantACLNN

aclnnStatus ComputeAddRmsNormQuant(const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma,
                                   const aclTensor* scales1, const aclTensor* scales2Optional,
                                   const aclTensor* zeroPoints1Optional, const aclTensor* zeroPoints2Optional,
                                   int64_t axis, double epsilon, bool divMode, aclTensor* y1Out, aclTensor* y2Out,
                                   aclTensor* xOut, aclOpExecutor* executor)
{
    aclTensor* y1ComputeOut = nullptr;
    aclTensor* y2ComputeOut = nullptr;
    aclTensor* xComputeOut = nullptr;
    const bool isRegbase = Ops::NN::AclnnUtil::IsRegbase();
    const bool isDual = (nullptr != scales2Optional) || (isRegbase && nullptr != zeroPoints2Optional);

    int dstType = dstTypeMapQuant[y1Out->GetDataType()];

    auto addRmsNormQuantOuts = l0op::AddRmsNormQuant(x1, x2, gamma, scales1, scales2Optional, zeroPoints1Optional,
                                                     zeroPoints2Optional, nullptr, axis, epsilon, divMode, dstType,
                                                     executor);
    y1ComputeOut = std::get<AddRmsNormQuantACLNN::IDX_0>(addRmsNormQuantOuts);
    y2ComputeOut = std::get<AddRmsNormQuantACLNN::IDX_1>(addRmsNormQuantOuts);
    xComputeOut = std::get<AddRmsNormQuantACLNN::IDX_2>(addRmsNormQuantOuts);

    // 不支持空Tensor
    CHECK_RET(y1ComputeOut != nullptr && y2ComputeOut != nullptr && xComputeOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 将 y1ComputeOut 结果拷贝到 y1 上
    auto viewCopyY1Result = l0op::ViewCopy(y1ComputeOut, y1Out, executor);
    CHECK_RET(viewCopyY1Result != nullptr, ACLNN_ERR_INNER_NULLPTR);

    if (isDual) {
        // 将 y2ComputeOut 结果拷贝到 y2 上
        auto viewCopyY2Result = l0op::ViewCopy(y2ComputeOut, y2Out, executor);
        CHECK_RET(viewCopyY2Result != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }

    // 将 xComputeOut 结果拷贝到 x 上
    auto viewCopyXResult = l0op::ViewCopy(xComputeOut, xOut, executor);
    CHECK_RET(viewCopyXResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

const aclTensor* GetTensorContiguous(const aclTensor* opt, aclOpExecutor* executor)
{
    if (nullptr == opt) {
        return nullptr;
    }
    return l0op::Contiguous(opt, executor);
}

aclnnStatus aclnnAddRmsNormQuantGetWorkspaceSize(const aclTensor* x1, const aclTensor* x2, const aclTensor* gamma,
                                                 const aclTensor* scales1, const aclTensor* scales2Optional,
                                                 const aclTensor* zeroPoints1Optional,
                                                 const aclTensor* zeroPoints2Optional, int64_t axis, double epsilon,
                                                 bool divMode, aclTensor* y1Out, aclTensor* y2Out, aclTensor* xOut,
                                                 uint64_t* workspaceSize, aclOpExecutor** executor)
{
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    OP_LOGD("Enter aclnnAddRmsNormQuantGetWorkspaceSize.");
    L2_DFX_PHASE_1(aclnnAddRmsNormQuant,
                   DFX_IN(x1, x2, gamma, scales1, scales2Optional, zeroPoints1Optional, zeroPoints2Optional, axis,
                          epsilon, divMode),
                   DFX_OUT(y1Out, y2Out, xOut));

    // 创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);

    // 参数检查
    auto ret = AddRmsNormQuantACLNN::CheckParams(x1, x2, gamma, scales1, scales2Optional, zeroPoints1Optional,
                                                 zeroPoints2Optional, y1Out, y2Out, xOut);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // epsilon 值域校验：接口入参为 double，但经 l0op（add_rms_norm_quant.cpp:46/:110）与 tiling
    // （add_rms_norm_quant_tiling.h:35/:56）按 float32 承载，校验必须在窄化后的值上判定——
    // 直接判 double 会留下可达窗口：1e300 → float +Inf、1e-300 → float 0.0，均绕过校验后
    // 使 kernel 静默清零/等价 eps=0（issue #9032 及检视意见）。IEEE-754 下 NaN 的任何比较恒为假，
    // `eps < 0` 类写法无法拦截；资料约束「建议传较小的正数」⇒ 负值/0/非有限值均按 161002 拒绝
    // （同族先例：GroupNorm `!(*epsilon > 0.0F)` → 161002、add_rms_norm #7397 的 isfinite 范式）。
    const float epsilonF32 = static_cast<float>(epsilon);
    OP_CHECK(std::isfinite(epsilonF32) && epsilonF32 > 0.0f,
             OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                     "epsilon must be a finite positive number at float32 precision, but got %lf.", epsilon),
             return ACLNN_ERR_PARAM_INVALID);

    // 支持空tensor。y2Out 不再参与判断：非 RegBase 与 RegBase 双路场景下 y2Out 与 x1 同 shape，
    // y2Out 为空时 x1 必为空；RegBase 单路场景下 y2Out 仅为占位，为空不应跳过计算
    bool hasEmptyTensor = x1->IsEmpty() || gamma->IsEmpty();
    if (hasEmptyTensor) {
        OP_LOGW("Got empty tensor in aclnnAddRmsNormQuant!");
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 固定写法，将输入转换成连续的tensor，可选输入不做判空校验
    auto x1ContQuant = l0op::Contiguous(x1, uniqueExecutor.get());
    auto x2ContQuant = l0op::Contiguous(x2, uniqueExecutor.get());
    auto gammaContQuant = l0op::Contiguous(gamma, uniqueExecutor.get());

    CHECK_RET(x1ContQuant != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(x2ContQuant != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(gammaContQuant != nullptr, ACLNN_ERR_INNER_NULLPTR);

    auto s1Cont = GetTensorContiguous(scales1, uniqueExecutor.get());
    auto s2Cont = GetTensorContiguous(scales2Optional, uniqueExecutor.get());
    auto z1Cont = GetTensorContiguous(zeroPoints1Optional, uniqueExecutor.get());
    auto z2Cont = GetTensorContiguous(zeroPoints2Optional, uniqueExecutor.get());

    ret = ComputeAddRmsNormQuant(x1ContQuant, x2ContQuant, gammaContQuant, s1Cont, s2Cont, z1Cont, z2Cont, axis,
                                 epsilon, divMode, y1Out, y2Out, xOut, uniqueExecutor.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    OP_LOGD("Finish aclnnAddRmsNormQuantGetWorkspaceSize.");
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnAddRmsNormQuant(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnAddRmsNormQuant);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
