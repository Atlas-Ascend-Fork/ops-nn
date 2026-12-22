/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "aclnn_baddbmm.h"

#include "aclnn_kernels/common/op_error_check.h"
#include "opdev/common_types.h"
#include "opdev/data_type_utils.h"
#include "opdev/format_utils.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/platform.h"
#include "opdev/shape_utils.h"
#include "opdev/tensor_view_utils.h"

#include "level0/add.h"
#include "level0/axpy.h"
#include "matmul/common/op_host/op_api/batch_matmul.h"
#include "level0/broadcast_to.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/transdata.h"
#include "level0/fill.h"
#include "level0/muls.h"

#include "matmul/common/op_host/op_api/cube_util.h"
#include "matmul/common/op_host/op_api/matmul_util.h"
#include "matmul/common/op_host/op_api/batch_matmul_util.h"
#include "matmul/common/op_host/op_api/fused_mat_mul.h"

using namespace Ops::NN;
using namespace op;
namespace {
static const int32_t SHAPE_LIMIT = 3;
static const int32_t FIRST_DIM = 0;
static const int32_t PENULTIMATE_DIM = 2;
static const int32_t LAST_DIM = 1;

static inline bool CheckInputNotNull(const aclTensor* self, const aclTensor* batch1, const aclTensor* batch2,
                                     const aclScalar* beta, const aclScalar* alpha)
{
    OP_CHECK_NULL(self, return false);
    OP_CHECK_NULL(batch1, return false);
    OP_CHECK_NULL(batch2, return false);
    OP_CHECK_NULL(beta, return false);
    OP_CHECK_NULL(alpha, return false);
    return true;
}

static inline bool CheckOutputNotNull(const aclTensor* out)
{
    OP_CHECK_NULL(out, return false);
    return true;
}

// 根据API定义，需要列出所能支持的所有dtype
static const std::initializer_list<op::DataType> dtypeSupportList = {op::DataType::DT_FLOAT, op::DataType::DT_FLOAT16,
                                                                     op::DataType::DT_BF16};
static const std::initializer_list<op::DataType> dtypeSupportListWithoutBf16 = {op::DataType::DT_FLOAT,
                                                                                op::DataType::DT_FLOAT16};

static inline bool CheckSocVersionIsSupportBf16(void)
{
    auto npuArch = op::GetCurrentPlatformInfo().GetCurNpuArch();
    return (npuArch == NpuArch::DAV_2201) || IsNpuArch3510Series();
}

static bool CheckShape(const aclTensor* selfTensor, const aclTensor* batch1Tensor, const aclTensor* batch2Tensor)
{
    // check bmm shape
    OP_CHECK_WRONG_DIMENSION(batch1Tensor, SHAPE_LIMIT, return false);
    OP_CHECK_WRONG_DIMENSION(batch2Tensor, SHAPE_LIMIT, return false);

    auto batch1DimNum = batch1Tensor->GetViewShape().GetDimNum();
    auto batch2DimNum = batch2Tensor->GetViewShape().GetDimNum();
    const op::Shape batch1 = batch1Tensor->GetViewShape();
    const op::Shape batch2 = batch2Tensor->GetViewShape();
    // batch1DimNum - LAST_DIM means the last element, batch2DimNum - PENULTIMATE_DIM means the penultimate element
    if (batch1[batch1DimNum - LAST_DIM] != batch2[batch2DimNum - PENULTIMATE_DIM]) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "batch1's last dim and batch2's penultimate dim should be same, batch1 [%ld], batch2 [%ld].",
                batch1[batch1DimNum - LAST_DIM], batch2[batch2DimNum - PENULTIMATE_DIM]);
        return false;
    }

    if (!CheckBatchDimBroadcast(batch1DimNum, batch2DimNum, batch1, batch2)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Cannot broadcast batch dimensions of batch1 [%ld] and batch2 [%ld].",
                batch1[FIRST_DIM], batch2[FIRST_DIM]);
        return false;
    }

    // check self is empty or not
    bool selfIsEmpty = selfTensor->IsEmpty();
    // check batch1@batch2 is empty or not
    bool matIsEmpty = (batch1[FIRST_DIM] == 0 || batch1[SHAPE_LIMIT - PENULTIMATE_DIM] == 0 ||
                       batch2[SHAPE_LIMIT - LAST_DIM] == 0) ?
                          true :
                          false;

    if ((selfIsEmpty && !matIsEmpty) || (!selfIsEmpty && matIsEmpty)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "self and batch1@batch2 should be both empty tensors, or not, self is [%d], batch1@batch2 is [%d].",
                selfIsEmpty, matIsEmpty);
        return false;
    }

    return true;
}

static bool CheckBroadCast(const aclTensor* self, const aclTensor* batch1, const aclTensor* batch2,
                           const aclTensor* out)
{
    op::Shape broadcastShape;
    op::Shape bmmShape = {(batch1->GetViewShape())[0], (batch1->GetViewShape())[1], (batch2->GetViewShape())[2]};
    if (!BroadcastInferShape(self->GetViewShape(), bmmShape, broadcastShape)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Shape of self [%s] and batch1@batch2 [%s] can't broadcast.",
                op::ToString(self->GetViewShape()).GetString(), op::ToString(bmmShape).GetString());
        return false;
    }

    if (!BroadcastInferShape(self->GetViewShape(), broadcastShape, broadcastShape)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Shape of self and other can't broadcast.");
        return false;
    }

    if (broadcastShape != out->GetViewShape()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Shape of out should be %s, but current is %s.",
                op::ToString(broadcastShape).GetString(), op::ToString(out->GetViewShape()).GetString());
        return false;
    }

    if ((broadcastShape[FIRST_DIM] != 1 && (batch1->GetViewShape())[FIRST_DIM] == 1) ||
        (broadcastShape[SHAPE_LIMIT - PENULTIMATE_DIM] != 1 &&
         (batch1->GetViewShape())[SHAPE_LIMIT - PENULTIMATE_DIM] == 1) ||
        (broadcastShape[SHAPE_LIMIT - LAST_DIM] != 1 && (batch2->GetViewShape())[SHAPE_LIMIT - LAST_DIM] == 1)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "batch1@batch2's shape should be same with broadcastShape, broadcastShape [%s], bmmShape [%s]",
                op::ToString(broadcastShape).GetString(), op::ToString(bmmShape).GetString());
        return false;
    }

    return true;
}

static inline bool CheckFormat(const aclTensor* batch1, const aclTensor* batch2, const aclTensor* out)
{
    if (batch1->GetViewFormat() != batch2->GetViewFormat() || batch1->GetViewFormat() != out->GetViewFormat()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "Format of all input and output should be equal, batch1 [%s], batch2 [%s], out [%s].",
                op::ToString(batch1->GetViewFormat()).GetString(), op::ToString(batch2->GetViewFormat()).GetString(),
                op::ToString(out->GetViewFormat()).GetString());
        return false;
    }
    return true;
}

static inline bool CheckMathType(const aclTensor* self, const aclTensor* mat2, int8_t cubeMathType)
{
    bool selfFloat = self->GetDataType() == DataType::DT_FLOAT;
    bool mat2Float = mat2->GetDataType() == DataType::DT_FLOAT;
    auto promoteType = selfFloat || mat2Float ? DataType::DT_FLOAT : self->GetDataType();
    return CheckCubeMathTypeForMm(promoteType, cubeMathType);
}

static aclnnStatus CheckInputParams(const aclTensor* self, const aclTensor* batch1, const aclTensor* batch2,
                                    const aclScalar* beta, const aclScalar* alpha, const aclTensor* out,
                                    int8_t cubeMathType)
{
    // 1. 检查输入、输出参数是否为空指针
    CHECK_RET(CheckInputNotNull(self, batch1, batch2, beta, alpha), ACLNN_ERR_PARAM_NULLPTR);
    CHECK_RET(CheckOutputNotNull(out), ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查输入的数据类型是否在API支持的数据类型范围之内，需要根据api定义校验
    auto archRule = BuildRule();
    CHECK_RET(archRule != nullptr, ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(archRule->CheckInput(batch1, batch2, self, out, cubeMathType), ACLNN_ERR_PARAM_INVALID);

    // 3. 检查batch1和batch2是否满足Shape、广播、Empty条件
    CHECK_RET(CheckShape(self, batch1, batch2), ACLNN_ERR_PARAM_INVALID);

    // 4. 检查self和batch1@batch2是否能广播
    CHECK_RET(CheckBroadCast(self, batch1, batch2, out), ACLNN_ERR_PARAM_INVALID);

    // 5. 检查batch1, batch2和out的format是否一致，self存在与其他输入format不一样的情况
    CHECK_RET(CheckFormat(batch1, batch2, out), ACLNN_ERR_PARAM_INVALID);

    // 6. 检查cubeMathType是否支持
    CHECK_RET(CheckCubeMathTypeForAddMm(cubeMathType), ACLNN_ERR_PARAM_INVALID);

    return ACLNN_SUCCESS;
}

// 对于一个 [B, M, N] 的 batch，batch1 的 B 或 M 为 0；或者 batch2 的 N 为 0
static inline bool isProcessEmptyTensor(const aclTensor* batch1, const aclTensor* batch2)
{
    return (batch1->GetViewShape())[FIRST_DIM] == 0 || (batch1->GetViewShape())[SHAPE_LIMIT - PENULTIMATE_DIM] == 0 ||
           (batch2->GetViewShape())[SHAPE_LIMIT - LAST_DIM] == 0;
}

static const aclTensor* bmmProcessEmptyTensor(const aclTensor* self, const aclTensor* mat2, aclOpExecutor* executor)
{
    // 获取shape信息
    op::Shape selfShape = self->GetViewShape();
    op::Shape mat2Shape = mat2->GetViewShape();
    // 获取self的第1维度、第2维度和mat2的最后1维度作为输出shape
    op::Shape outShape = {selfShape.GetDim(0), selfShape.GetDim(1), mat2Shape.GetDim(2)};
    auto out = executor->AllocTensor(outShape, self->GetDataType());
    OP_CHECK_NULL(out, return nullptr);
    OP_LOGI("Returning an empty tensor without actually doing calculation");
    return out;
}

// alpha == 0时self(bias) * beta的计算，跳过matmul避免NaN
static const aclTensor* BaddbmmSelfMulsBeta(const aclTensor* self, const aclScalar* beta, aclOpExecutor* executor)
{
    const aclTensor* selfContiguous = l0op::Contiguous(self, executor);
    OP_CHECK_NULL(selfContiguous, return nullptr);
    if (IsUnitCoefficient(beta)) {
        return selfContiguous;
    }
    if (self != nullptr && self->GetDataType() == op::DataType::DT_BF16) {
        selfContiguous = l0op::Cast(selfContiguous, op::DataType::DT_FLOAT, executor);
        OP_CHECK_NULL(selfContiguous, return nullptr);
    }
    const aclTensor* mulOut = l0op::Muls(selfContiguous, beta->ToFloat(), executor);
    OP_CHECK_NULL(mulOut, return nullptr);
    return mulOut;
}

// 将self广播到output的shape [B, M, N]
static const aclTensor* BaddbmmBroadcastSelf(const aclTensor* self, const aclTensor* output, aclOpExecutor* executor)
{
    const op::Shape& outShape = output->GetViewShape();
    std::vector<int64_t> tensorShape{outShape[FIRST_DIM], outShape[SHAPE_LIMIT - PENULTIMATE_DIM],
                                     outShape[SHAPE_LIMIT - LAST_DIM]};
    auto outShapeArray = executor->AllocIntArray(tensorShape.data(), tensorShape.size());
    OP_CHECK_NULL(outShapeArray, return nullptr);
    auto out = l0op::BroadcastTo(self, outShapeArray, executor);
    OP_CHECK_NULL(out, return nullptr);
    return out;
}

// alpha == 0 && beta == 0: 输出全0，跳过matmul计算
class BaddbmmAlpha0Beta0Graph : public Ops::NN::MatmulGraphImpl {
public:
    using MatmulGraphImpl::MatmulGraphImpl;

    aclnnStatus PreProcess() override { return ACLNN_SUCCESS; };

    aclnnStatus Impl() override
    {
        const op::Shape& outShape = output->GetViewShape();
        std::vector<int64_t> fillShape = {outShape[FIRST_DIM], outShape[SHAPE_LIMIT - PENULTIMATE_DIM],
                                          outShape[SHAPE_LIMIT - LAST_DIM]};
        const aclTensor* dims = executor->ConvertToTensor(fillShape.data(), fillShape.size(), op::DataType::DT_INT64);
        CHECK_RET(dims != nullptr, ACLNN_ERR_INNER_NULLPTR);
        aclIntArray* shapeArray = executor->AllocIntArray(fillShape.data(), fillShape.size());
        CHECK_RET(shapeArray != nullptr, ACLNN_ERR_INNER_NULLPTR);
        const aclScalar* valueScalar = executor->AllocScalar(0);
        CHECK_RET(valueScalar != nullptr, ACLNN_ERR_INNER_NULLPTR);
        const aclTensor* valueTensor = executor->ConvertToTensor(valueScalar, output->GetDataType());
        CHECK_RET(valueTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
        const aclTensor* fillTensor = l0op::Fill(dims, valueTensor, shapeArray, executor);
        CHECK_RET(fillTensor != nullptr, ACLNN_ERR_INNER_NULLPTR);
        convOut = fillTensor;
        return ACLNN_SUCCESS;
    };

    aclnnStatus PostProcess() override
    {
        auto viewCopyResult = l0op::ViewCopy(convOut, output, executor);
        CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
        return ACLNN_SUCCESS;
    };

    ~BaddbmmAlpha0Beta0Graph() override = default;
};

// alpha == 0 && beta != 0: 仅计算 beta * self，跳过matmul计算
class BaddbmmAlpha0Graph : public Ops::NN::MatmulGraphImpl {
public:
    using MatmulGraphImpl::MatmulGraphImpl;

    aclnnStatus PreProcess() override { return ACLNN_SUCCESS; };

    aclnnStatus Impl() override
    {
        const aclTensor* mulOut = BaddbmmSelfMulsBeta(bias, beta, executor);
        CHECK_RET(mulOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
        mulOut = BaddbmmBroadcastSelf(mulOut, output, executor);
        CHECK_RET(mulOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
        convOut = mulOut;
        return ACLNN_SUCCESS;
    };

    aclnnStatus PostProcess() override
    {
        convOut = l0op::Cast(convOut, output->GetDataType(), executor);
        CHECK_RET(convOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto viewCopyResult = l0op::ViewCopy(convOut, output, executor);
        CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
        return ACLNN_SUCCESS;
    };

    ~BaddbmmAlpha0Graph() override = default;
};

class BaddbmmBeta0Graph : public Ops::NN::MatmulGraphImpl {
public:
    using MatmulGraphImpl::MatmulGraphImpl;

    aclnnStatus PreProcess() override { return ACLNN_SUCCESS; };

    aclnnStatus Impl() override
    {
        auto npuArch = op::GetCurrentPlatformInfo().GetCurNpuArch();
        bool isSupportNpuArch = (npuArch == NpuArch::DAV_2201);
        if (CheckGemmV3WithAlphaBeta(bias, matA, matB, cubeMathType) && isSupportNpuArch) {
            bool enableGemm16In32Out = NeedEnableFp32Output(matA->GetDataType(), matB->GetDataType(),
                                                            output->GetDataType(), cubeMathType);
            const aclTensor* bmmOut = ExecGemmV3WithAlphaBetaOp(bias, matA, matB, alpha, beta, executor,
                                                                enableGemm16In32Out);
            CHECK_RET(bmmOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
            convOut = bmmOut;
            return ACLNN_SUCCESS;
        }
        // bmmOut = batch1(matA) @ batch2(matB)
        bool isBaddbmm = true;
        const aclTensor* bmmOut = ExecBmmOpV2(matA, matB, output, cubeMathType, executor, isBaddbmm);
        CHECK_RET(bmmOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
        if (IsUnitCoefficient(alpha)) {
            convOut = bmmOut;
            return ACLNN_SUCCESS;
        }
        // mulOut = bmmOut * alpha
        const aclTensor* mulOut = reinterpret_cast<void*>(l0op::MulsInplace) != nullptr ?
                                      l0op::MulsInplace(bmmOut, alpha->ToFloat(), executor) :
                                      l0op::Muls(bmmOut, alpha->ToFloat(), executor);
        CHECK_RET(mulOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
        convOut = mulOut;
        return ACLNN_SUCCESS;
    };

    aclnnStatus PostProcess() override
    {
        // 固定写法，将计算结果转换成输出output的数据类型
        convOut = l0op::Cast(convOut, output->GetDataType(), executor);
        CHECK_RET(convOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
        // 固定写法，将计算结果拷贝到输出output上，output可能是非连续的tensor
        auto viewCopyResult = l0op::ViewCopy(convOut, output, executor);
        CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
        return ACLNN_SUCCESS;
    };

    ~BaddbmmBeta0Graph() override = default;
};

// ================================================================================================
// baddbmm → fmm 两级路由 (详见 baddbmm_fmm路由场景约束全量分析.md):
//   一级: α=β=1 + 门禁 → fmm BMM+add (CMCT kernel, 单kernel融合)
//   二级: α/β 任意 + scale_add 门禁 → fmm scale_add (Blaze kernel, y=α·mm+β·x3 语义精确匹配)
//   不满足 → 落回拼接路径
// ================================================================================================
constexpr int64_t FMM_INNER_PRECISE_HIGH_PRECISION = 0;
constexpr int64_t FMM_INNER_PRECISE_HIGH_PERFORMANCE = 1;
constexpr size_t FMM_MM_DIM = 2;      // self 的二维矩阵形态维度数
constexpr size_t FMM_BMM_DIM = 3;     // batch1/batch2 的三维批次矩阵维度数
constexpr size_t FMM_BMM_COL_IDX = 2; // 三维(B,M,K)/(B,K,N)/(B,M,N) 的第三维索引

constexpr size_t FMM_BMM_MID_IDX = 1; // 三维(B,M,K)/(B,K,N)/(B,M,N) 的中间维索引

// 命中静态图 bias 形态：bias 为 (N,) 或 (B,1,N)；输出 batch 为 1 时还可以是 (1,N)、(1,1,N)。
static bool CheckBaddbmmBiasShape(const aclTensor* self, int64_t outBatch, int64_t n)
{
    const auto& shape = self->GetViewShape();
    const size_t dimNum = shape.GetDimNum();
    return (dimNum == 1 && shape.GetDim(0) == n) ||
           (dimNum == 2 && outBatch == 1 && shape.GetDim(0) == 1 && shape.GetDim(1) == n) ||
           (dimNum == FMM_BMM_DIM && shape.GetDim(0) == outBatch && shape.GetDim(FMM_BMM_MID_IDX) == 1 &&
            shape.GetDim(FMM_BMM_COL_IDX) == n);
}

static bool CheckBaddbmmBiasFusionSupport(const aclTensor* self, const aclTensor* batch1, const aclTensor* batch2,
                                          const aclTensor* out, const aclScalar* alpha, const aclScalar* beta,
                                          int8_t cubeMathType)
{
    // 仅 DAV_3510 系列（含 DAV_920x）支持。
    if (!IsNpuArch3510Series()) {
        return false;
    }
    // batch1/batch2 的形状与格式已由入口 CheckInputParams 校验。
    const op::Shape& b2Shape = batch2->GetViewShape();
    const int64_t batch2Dim = b2Shape.GetDim(0);
    const int64_t n = b2Shape.GetDim(FMM_BMM_COL_IDX);
    const int64_t outBatch = out->GetViewShape().GetDim(0);
    const int64_t k = batch1->GetViewShape().GetDim(FMM_BMM_COL_IDX);
    // K=0 时融合结果错误，回退。
    if (k <= 0) {
        OP_LOGD("baddbmm bias fusion: K=%ld, fall back.", k);
        return false;
    }
    // bias 入口无缩放语义，要求 α=β=1。
    if (!IsUnitCoefficient(alpha) || !IsUnitCoefficient(beta)) {
        return false;
    }
    // batch2 单批、输出多批时融合结果错误，回退。
    if (outBatch > 1 && batch2Dim <= 1) {
        OP_LOGD("baddbmm bias fusion: batch2 single batch with out batch %ld, fall back.", outBatch);
        return false;
    }
    // self 与 out 同址（inplace）时不能复用为 bias。
    const bool isInplace = self->GetData() != nullptr && out->GetData() != nullptr && self->GetData() == out->GetData();
    if (isInplace) {
        OP_LOGD("baddbmm bias fusion: self and out share the same address (inplace), fall back.");
        return false;
    }
    // USE_FP16 + FLOAT/混 dtype 会降到 FP16 计算，与既有路径不一致。
    const bool isUseFp16MixedOrFloat = cubeMathType == USE_FP16 && (batch1->GetDataType() == op::DataType::DT_FLOAT ||
                                                                    batch2->GetDataType() == op::DataType::DT_FLOAT ||
                                                                    batch1->GetDataType() != batch2->GetDataType());
    if (isUseFp16MixedOrFloat) {
        OP_LOGD("baddbmm bias fusion: cubeMathType=USE_FP16 with FLOAT/mixed dtype, fall back.");
        return false;
    }
    // fp32 + 逐 batch bias 会落到 asw_basic 广播 kernel（不做切 K），
    // fp32 累加朝零截断误差 ∝ K²，K 大时放大明显，回退既有路径。
    const bool isFp32 = batch1->GetDataType() == op::DataType::DT_FLOAT &&
                        batch2->GetDataType() == op::DataType::DT_FLOAT;
    const bool isPerBatchBias = self->GetViewShape().GetDimNum() == FMM_BMM_DIM && self->GetViewShape().GetDim(0) > 1;
    if (isFp32 && isPerBatchBias) {
        OP_LOGD("baddbmm bias fusion: fp32 with per-batch bias, fall back.");
        return false;
    }
    const bool isBiasShapeMatch = CheckBaddbmmBiasShape(self, outBatch, n);
    OP_LOGD("baddbmm bias fusion: isBiasShapeMatch=%d", static_cast<int>(isBiasShapeMatch));
    return isBiasShapeMatch;
}

// 一级门禁: fmm BMM+add 的可覆盖子集
static bool CheckFmmBaddbmmSupport(const aclTensor* self, const aclTensor* batch1, const aclTensor* batch2,
                                   const aclTensor* out, const aclScalar* alpha, const aclScalar* beta,
                                   int8_t cubeMathType)
{
    // 平台准入: 仅3510系列(950/920x)支持fmm add/mul, 其余平台回退拼接路径
    if (!IsNpuArch3510Series()) {
        return false;
    }
    // fmm add 无缩放语义: 仅覆盖 α=β=1 (缩放场景由二级 scale_add 承接)
    if (!IsUnitCoefficient(alpha) || !IsUnitCoefficient(beta)) {
        return false;
    }
    const op::Shape& b1Shape = batch1->GetViewShape();
    const op::Shape& b2Shape = batch2->GetViewShape();
    const op::Shape& selfShape = self->GetViewShape();
    // 3D 且 batch 维一致(fmm BMM 不支持 batch 互播, 含 batch2 权重共享场景 → 回退)
    if (b1Shape.GetDimNum() != FMM_BMM_DIM || b2Shape.GetDimNum() != FMM_BMM_DIM) {
        return false;
    }
    if (b1Shape.GetDim(0) != b2Shape.GetDim(0) || b1Shape.GetDim(FMM_BMM_COL_IDX) != b2Shape.GetDim(1)) {
        return false;
    }
    const int64_t mDim = b1Shape.GetDim(1);
    const int64_t nDim = b2Shape.GetDim(FMM_BMM_COL_IDX);
    // fmm x3 形状约束: (b,m,n)/(1,m,n)/(m,n) 三形, 末两维严格 (M,N), 无一维/标量
    const int64_t selfDimNum = selfShape.GetDimNum();
    if (selfDimNum == FMM_BMM_DIM) {
        if ((selfShape.GetDim(0) != b1Shape.GetDim(0) && selfShape.GetDim(0) != 1) || selfShape.GetDim(1) != mDim ||
            selfShape.GetDim(FMM_BMM_COL_IDX) != nDim) {
            return false;
        }
    } else if (selfDimNum == FMM_MM_DIM) {
        if (selfShape.GetDim(0) != mDim || selfShape.GetDim(1) != nDim) {
            return false;
        }
    } else {
        return false;
    }
    // fmm dtype 约束: 四方同 dtype ∈ {FP16, BF16, FP32} (baddbmm 合同本身四方一致, 此处为零回退项)
    const op::DataType matDtype = batch1->GetDataType();
    if (matDtype != op::DataType::DT_FLOAT16 && matDtype != op::DataType::DT_BF16 &&
        matDtype != op::DataType::DT_FLOAT) {
        return false;
    }
    if (batch2->GetDataType() != matDtype || self->GetDataType() != matDtype || out->GetDataType() != matDtype) {
        return false;
    }
    if (matDtype == op::DataType::DT_FLOAT && cubeMathType != USE_HF32) {
        return false;
    }
    // storage format: 对齐fmm直调链CheckFormat语义——任一输入为FRACTAL_NZ即回退(其余格式由fmm侧校验)
    if (batch1->GetStorageFormat() == op::Format::FORMAT_FRACTAL_NZ ||
        batch2->GetStorageFormat() == op::Format::FORMAT_FRACTAL_NZ ||
        self->GetStorageFormat() == op::Format::FORMAT_FRACTAL_NZ) {
        return false;
    }
    // 输入布局: 仅接受连续或标准末两维转置(ContiguousAndCast 零拷贝), 其余非连续布局回退拼接路径
    if ((!op::IsContiguous(batch1) && !Ops::NN::IsTransposeLastTwoDims(batch1)) ||
        (!op::IsContiguous(batch2) && !Ops::NN::IsTransposeLastTwoDims(batch2))) {
        return false;
    }
    // K>0 (对齐 addmm 侧求稳决策)
    if (b1Shape.GetDim(FMM_BMM_COL_IDX) == 0) {
        return false;
    }
    return true;
}

// 一级执行: 对齐 fmm 3D 直调链(BuildDirectFusedMatMulGraph)的预处理与调用
static const aclTensor* ExecBaddbmmFmmOp(const aclTensor* bias, const aclTensor* matA, const aclTensor* matB,
                                         int8_t cubeMathType, aclOpExecutor* executor)
{
    MmOpInfo mmOpInfo = GetMatmulOpInfo(matA, matB, nullptr, nullptr, cubeMathType);
    auto selfCastOut = matA;
    bool selfCastRes = ContiguousAndCast(matA, selfCastOut, mmOpInfo.shapeInfo.transposeX1,
                                         mmOpInfo.support_info.self_dtype, executor);
    CHECK_RET(selfCastRes, nullptr);
    auto mat2CastOut = matB;
    bool mat2CastRes = ContiguousAndCast(matB, mat2CastOut, mmOpInfo.shapeInfo.transposeX2,
                                         mmOpInfo.support_info.mat2_dtype, executor);
    CHECK_RET(mat2CastRes, nullptr);
    auto selfContiguous = l0op::Contiguous(bias, executor);
    CHECK_RET(selfContiguous != nullptr, nullptr);
    selfContiguous = l0op::ReFormat(selfContiguous, op::Format::FORMAT_ND);
    CHECK_RET(selfContiguous != nullptr, nullptr);
    auto& shape = mmOpInfo.shapeInfo;
    CHECK_RET(ProcessMNEqual1(selfCastOut, mat2CastOut, mmOpInfo.support_info, shape.transposeX1, shape.transposeX2,
                              executor) == ACLNN_SUCCESS,
              nullptr);
    auto selfNd = l0op::ReFormat(selfCastOut, op::Format::FORMAT_ND);
    CHECK_RET(selfNd != nullptr, nullptr);
    auto mat2Nd = l0op::ReFormat(mat2CastOut, op::Format::FORMAT_ND);
    CHECK_RET(mat2Nd != nullptr, nullptr);
    const int64_t innerPrecise = cubeMathType == USE_FP32_ADD ? FMM_INNER_PRECISE_HIGH_PRECISION :
                                                                FMM_INNER_PRECISE_HIGH_PERFORMANCE;
    return l0op::FusedMatMulNd(selfNd, mat2Nd, nullptr, selfContiguous, shape.transposeX1, shape.transposeX2,
                               mmOpInfo.enableHf32, "add", innerPrecise, executor);
}

class BaddbmmMatmulGraph : public Ops::NN::MatmulGraphImpl {
public:
    using MatmulGraphImpl::MatmulGraphImpl;

    aclnnStatus PreProcess() override { return ACLNN_SUCCESS; };

    aclnnStatus Impl() override
    {
        if (CheckBaddbmmBiasFusionSupport(bias, matA, matB, output, alpha, beta, cubeMathType)) {
            OP_LOGI("baddbmm run in BatchMatMulV3 bias fusion branch");
            const aclTensor* biasFusedOut = ExecBmmOpWithBiasV2(matA, matB, bias, output, cubeMathType, executor, true);
            CHECK_RET(biasFusedOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
            convOut = biasFusedOut;
            return ACLNN_SUCCESS;
        }
        // check iterBatch with add -> fusedMatmul
        bool isNeedSwapInnerTwoDim = false;
        if (checkFusedmm(bias, matA, matB, alpha, beta, cubeMathType, isNeedSwapInnerTwoDim)) {
            const aclTensor* bmmOut = ExecFusedmmOp(bias, matA, matB, cubeMathType, isNeedSwapInnerTwoDim, executor);
            CHECK_RET(bmmOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
            convOut = bmmOut;
            return ACLNN_SUCCESS;
        }
        // fmm 一级路由: α=β=1 + 门禁 → fmm BMM+add 单kernel融合(CMCT kernel, 消除 Muls+BMM+Add 拼接的中间tensor往返)
        // fmm 一级路由(α=β=1): 门禁(含平台准入)通过时走 fmm BMM+add 单kernel融合
        if (CheckFmmBaddbmmSupport(bias, matA, matB, output, alpha, beta, cubeMathType)) {
            OP_LOGI("baddbmm run in fmm add branch (single fused kernel)");
            const aclTensor* fmmOut = ExecBaddbmmFmmOp(bias, matA, matB, cubeMathType, executor);
            CHECK_RET(fmmOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
            convOut = fmmOut;
            return ACLNN_SUCCESS;
        }
        // fmm 二级路由: α/β 任意缩放 + scale_add 门禁 → fmm scale_add(Blaze kernel, y=α·mm+β·x3 语义精确匹配)
        if (CheckScaleAddSupport(bias, matA, matB, output)) {
            OP_LOGI("baddbmm run in fmm scale_add branch (Blaze kernel)");
            const aclTensor* scaleOut = ExecScaleAddOp(bias, matA, matB, alpha, beta, cubeMathType, executor);
            CHECK_RET(scaleOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
            convOut = scaleOut;
            return ACLNN_SUCCESS;
        }
        bool enable16In32Out = NeedEnableFp32Output(matA->GetDataType(), matB->GetDataType(), output->GetDataType(),
                                                    cubeMathType);
        bool isSupportNpuArch = GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_2201;
        op::DataType biasDtype = bias->GetDataType();
        bool biasDtypeValid = biasDtype == matA->GetDataType() || biasDtype == op::DataType::DT_FLOAT;
        bool needBroadcast = CheckAddmmTensorShapeNeedBroadcast(matA, matB, bias);
        bool useGemm16In32Out = enable16In32Out && !needBroadcast && biasDtypeValid && isSupportNpuArch;
        bool useGemmFp32Add = CheckGemmV3WithAlphaBeta(bias, matA, matB, cubeMathType) ||
                              (enable16In32Out && cubeMathType == USE_FP32_ADD && biasDtypeValid && isSupportNpuArch);
        // USE_FP32_ADD（包括broadcast及16in32out），或无需broadcast的普通16in32out场景走GemmV3
        if (useGemmFp32Add || useGemm16In32Out) {
            const aclTensor* bmmOut = ExecGemmV3WithAlphaBetaOp(bias, matA, matB, alpha, beta, executor,
                                                                enable16In32Out);
            CHECK_RET(bmmOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
            convOut = bmmOut;
            return ACLNN_SUCCESS;
        }

        // self(bias) * beta
        const aclTensor* mulOut = BuildSelfMulBeta(enable16In32Out);
        CHECK_RET(mulOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

        // bmmOut = batch1(matA) @ batch2(matB)
        bool isBaddbmm = true;
        const aclTensor* bmmOut = ExecBmmOpV2(matA, matB, output, cubeMathType, executor, isBaddbmm);
        CHECK_RET(bmmOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

        const aclTensor* addOut = BuildAddOut(mulOut, bmmOut);
        CHECK_RET(addOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
        convOut = addOut;
        return ACLNN_SUCCESS;
    };

    aclnnStatus PostProcess() override
    {
        // 固定写法，将计算结果转换成输出output的数据类型
        convOut = l0op::Cast(convOut, output->GetDataType(), executor);
        CHECK_RET(convOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
        // 固定写法，将计算结果拷贝到输出output上，output可能是非连续的tensor
        auto result = l0op::ViewCopy(convOut, output, executor);
        CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);
        return ACLNN_SUCCESS;
    };

    ~BaddbmmMatmulGraph() override = default;

private:
    const aclTensor* BuildSelfMulBeta(bool enable16In32Out) const
    {
        const aclTensor* selfContiguous = l0op::Contiguous(bias, executor);
        CHECK_RET(selfContiguous != nullptr, nullptr);
        const aclTensor* selfContiguousCast = selfContiguous;
        if (enable16In32Out) {
            selfContiguousCast = l0op::Cast(selfContiguous, output->GetDataType(), executor);
            CHECK_RET(selfContiguousCast != nullptr, nullptr);
        }
        if (IsUnitCoefficient(beta)) {
            return selfContiguousCast;
        }
        const aclTensor* mulOut = l0op::Muls(selfContiguousCast, beta->ToFloat(), executor);
        CHECK_RET(mulOut != nullptr, nullptr);
        return mulOut;
    }

    const aclTensor* BuildAddOut(const aclTensor* mulOut, const aclTensor* bmmOut) const
    {
        // Add算子需要对两个输入做隐式数据类型转换，根据具体算子语义按需调用
        auto promoteTypeAdd = op::PromoteType(mulOut->GetDataType(), bmmOut->GetDataType());
        // 将输入的数据类型转换成隐式数据类型，根据具体算子语义按需调用
        const aclTensor* mulOutCasted = l0op::Cast(mulOut, promoteTypeAdd, executor);
        CHECK_RET(mulOutCasted != nullptr, nullptr);
        // 将bmmOut的数据类型转换成隐式数据类型，根据具体算子语义按需调用
        const aclTensor* bmmOutCasted = l0op::Cast(bmmOut, promoteTypeAdd, executor);
        CHECK_RET(bmmOutCasted != nullptr, nullptr);

        // 进行Add或Axpy计算
        bool isInplace = bias->GetData() == output->GetData();
        // The inplace add/axpy writes its second input, the temporary BMM result.
        bool canUseInplace = !isInplace && output->GetViewShape() == bmmOutCasted->GetViewShape();
        if (IsUnitCoefficient(alpha)) {
            // alpha == 1, addOut = mulOutCasted + bmmOutCasted
            const auto addInplace = &l0op::AddInplace;
            return addInplace != nullptr && canUseInplace ? addInplace(mulOutCasted, bmmOutCasted, executor) :
                                                            l0op::Add(mulOutCasted, bmmOutCasted, executor);
        }
        // alpha != 1, addOut = mulOutCasted + bmmOutCasted * alpha
        const auto axpyInplace = &l0op::AxpyInplace;
        return axpyInplace != nullptr && canUseInplace ?
                   axpyInplace(mulOutCasted, bmmOutCasted, alpha->ToFloat(), executor) :
                   l0op::Axpy(mulOutCasted, bmmOutCasted, alpha->ToFloat(), executor);
    }
};

// 创建计算图
std::shared_ptr<MatmulGraphImpl> CreateBaddbmmGraphImpl(const aclTensor* self, const aclTensor* batch1,
                                                        const aclTensor* batch2, const aclScalar* beta,
                                                        const aclScalar* alpha, aclTensor* out, int8_t cubeMathType,
                                                        aclOpExecutor* executor)
{
    std::shared_ptr<MatmulGraphImpl> matmulGraph = nullptr;

    // alpha == 0: batch1和batch2不参与计算，避免matmul结果中的Inf/NaN导致0*Inf=NaN
    if (IsZeroCoefficient(alpha)) {
        // beta == 0: self也不参与计算，输出全0
        if (IsZeroCoefficient(beta)) {
            matmulGraph = std::make_shared<BaddbmmAlpha0Beta0Graph>(batch1, batch2, self, out, alpha, beta,
                                                                    cubeMathType, executor);
            return matmulGraph;
        }
        // beta != 0: 仅计算 beta * self
        matmulGraph = std::make_shared<BaddbmmAlpha0Graph>(batch1, batch2, self, out, alpha, beta, cubeMathType,
                                                           executor);
        return matmulGraph;
    }

    // alpha != 0 && beta == 0
    if (IsZeroCoefficient(beta)) {
        matmulGraph = std::make_shared<BaddbmmBeta0Graph>(batch1, batch2, self, out, alpha, beta, cubeMathType,
                                                          executor);
        return matmulGraph;
    }

    // alpha != 0 && beta != 0
    matmulGraph = std::make_shared<BaddbmmMatmulGraph>(batch1, batch2, self, out, alpha, beta, cubeMathType, executor);
    return matmulGraph;
}
} // namespace

static aclnnStatus ExecBaddbmmGetWorkspaceSize(const aclTensor* self, const aclTensor* batch1, const aclTensor* batch2,
                                               const aclScalar* beta, const aclScalar* alpha, aclTensor* out,
                                               int8_t cubeMathType, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    // 参数检查
    auto ret = CheckInputParams(self, batch1, batch2, beta, alpha, out, cubeMathType);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    OP_CHECK(uniqueExecutor.get() != nullptr,
             OP_LOGE_WITHOUT_REPORT(ACLNN_ERR_INNER_CREATE_EXECUTOR, "Failed to create executor."),
             return ACLNN_ERR_INNER_CREATE_EXECUTOR);

    const aclTensor* castOut = nullptr;
    // 输入空Tensor处理方法，直接返回了一个空 Tensor，未做计算
    if (isProcessEmptyTensor(batch1, batch2)) {
        auto emptyOut = bmmProcessEmptyTensor(batch1, batch2, uniqueExecutor.get());
        CHECK_RET(emptyOut != nullptr, ACLNN_ERR_INNER_NULLPTR);

        castOut = l0op::Cast(emptyOut, out->GetDataType(), uniqueExecutor.get());
        CHECK_RET(castOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
        auto viewCopyResult = l0op::ViewCopy(castOut, out, uniqueExecutor.get());
        CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);

        // 固定写法，获取计算过程中需要使用的workspace大小
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }

    // 根据不同的输入选择不同的计算图
    std::shared_ptr<MatmulGraphImpl> matmulGraph = CreateBaddbmmGraphImpl(self, batch1, batch2, beta, alpha, out,
                                                                          cubeMathType, uniqueExecutor.get());
    CHECK_RET(matmulGraph != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // 执行计算图
    auto executeStatus = matmulGraph->Execute();
    CHECK_RET(executeStatus == ACLNN_SUCCESS, executeStatus);

    // 固定写法，获取计算过程中需要使用的workspace大小
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor); // 需要把uniqueExecutor持有executor转移给executor

    return ACLNN_SUCCESS;
}

aclnnStatus aclnnBaddbmmGetWorkspaceSize(const aclTensor* self, const aclTensor* batch1, const aclTensor* batch2,
                                         const aclScalar* beta, const aclScalar* alpha, aclTensor* out,
                                         int8_t cubeMathType, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnBaddbmm, DFX_IN(self, batch1, batch2, beta, alpha, cubeMathType), DFX_OUT(out));
    return ExecBaddbmmGetWorkspaceSize(self, batch1, batch2, beta, alpha, out, cubeMathType, workspaceSize, executor);
}

aclnnStatus aclnnBaddbmm(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnBaddbmm);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnInplaceBaddbmmGetWorkspaceSize(const aclTensor* selfRef, const aclTensor* batch1,
                                                const aclTensor* batch2, const aclScalar* beta, const aclScalar* alpha,
                                                int8_t cubeMathType, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    auto out = const_cast<aclTensor*>(selfRef);
    L2_DFX_PHASE_1(aclnnInplaceBaddbmm, DFX_IN(selfRef, batch1, batch2, beta, alpha, cubeMathType), DFX_OUT(out));
    return ExecBaddbmmGetWorkspaceSize(selfRef, batch1, batch2, beta, alpha, out, cubeMathType, workspaceSize,
                                       executor);
}

aclnnStatus aclnnInplaceBaddbmm(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnInplaceBaddbmm);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
