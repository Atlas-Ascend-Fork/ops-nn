/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_fused_matmul.h"
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include "matmul/common/op_host/op_api/fused_mat_mul.h"
#include "aclnn_kernels/cast.h"
#include "aclnn_kernels/contiguous.h"
#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/transdata.h"
#include "opdev/common_types.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "opdev/shape_utils.h"
#include "log/log.h"

#include "aclnn_kernels/reshape.h"
#include "matmul/common/op_host/log_format_util.h"
#include "matmul/common/op_host/op_api/matmul_util.h"
#include "matmul/common/op_host/op_api/cube_util.h"
#include "matmul/common/op_host/op_api/batch_matmul.h"
#include "matmul/common/op_host/op_api/batch_matmul_util.h"
#include "matmul/common/op_host/op_api/matmul.h"
#include "common/stub/op_api/level0/add.h"
#include "common/stub/op_api/level0/mul.h"
#include "common/stub/op_api/level0/muls.h"
#include "common/stub/op_api/level0/fill.h"

using namespace op;
using namespace Ops::NN;
namespace {
const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST = {op::DataType::DT_BF16, op::DataType::DT_FLOAT16};
const std::initializer_list<op::DataType> DTYPE_SUPPORT_LIST_BUILT_IN = {
    op::DataType::DT_BF16, op::DataType::DT_FLOAT16, op::DataType::DT_FLOAT};
static constexpr size_t DIM_LEN_MIN = 2;
static constexpr size_t DIM_LEN_MAX = 3;
static constexpr size_t DIM_LEN_MAX_RELU = 6;
static constexpr size_t DIM_LEN_MAX_RELU_8D = 8;
static constexpr float FUSED_MATMUL_DEFAULT_SCALE_VALUE = 1.0F;
// 空Tensor场景校验y元素数时乘积的种子值
static constexpr int64_t NUMEL_PRODUCT_SEED = 1;

static const std::vector<const char*> kAllSupportedOpTypes = {"",         "16cast32",  "add",  "mul",
                                                              "gelu_erf", "gelu_tanh", "relu", "sigmoid"};
static const std::vector<const char*> kSupportedBiasOpTypes = {"",    "16cast32", "relu",      "add",
                                                               "mul", "gelu_erf", "gelu_tanh", "sigmoid"};
static const std::vector<const char*> kSupportedFp32OpTypes = {"", "relu", "add", "mul"};
static const std::vector<const char*> kSupportedX3OpTypes = {"add", "mul"};
static const std::vector<const char*> kSupportedIn16CastOut32OpTypes = {"16cast32"};
static const std::vector<const char*> kSupportedEmptyTensorOpTypes = {"",          "relu", "gelu_erf",
                                                                      "gelu_tanh", "add",  "mul"};
static constexpr int64_t INNER_PRECISE_HIGH_PRECISION = 0;
static constexpr int64_t INNER_PRECISE_HIGH_PERFORMANCE = 1;

bool IsInSupportedOpTypes(const char* fusedOpType, const std::vector<const char*>& types)
{
    if (fusedOpType == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "fusedOpType is nullptr");
        return false;
    }
    for (const auto& type : types) {
        if (type && fusedOpType && strcmp(fusedOpType, type) == 0) {
            return true;
        }
    }
    return false;
}

// inner_precise默认为1；2D MatMul和3D BatchMatMul在cubeMathType为USE_FP32_ADD，且fusedOpType为add/mul，
// x1/x2/x3均为同一种fp16或bf16类型时，inner_precise取0。
static int64_t GetInnerPrecise(const aclTensor* x1, const aclTensor* x2, const aclTensor* x3, const char* fusedOpType,
                               int8_t cubeMathType)
{
    int64_t xDimNum = x1->GetViewShape().GetDimNum();
    int64_t x2DimNum = x2->GetViewShape().GetDimNum();
    bool isMatmulOrBatchMatmul = (xDimNum == DIM_LEN_MIN && x2DimNum == DIM_LEN_MIN) ||
                                 (xDimNum == DIM_LEN_MAX && x2DimNum == DIM_LEN_MAX);
    if (isMatmulOrBatchMatmul && cubeMathType == USE_FP32_ADD &&
        IsInSupportedOpTypes(fusedOpType, kSupportedX3OpTypes) &&
        (x1->GetDataType() == DataType::DT_FLOAT16 || x1->GetDataType() == DataType::DT_BF16) &&
        x1->GetDataType() == x2->GetDataType() && x3 != nullptr && x3->GetDataType() == x1->GetDataType()) {
        return INNER_PRECISE_HIGH_PRECISION;
    }
    return INNER_PRECISE_HIGH_PERFORMANCE;
}

// 校验fusedOpType是否合法
bool CheckFusedOpType(const char* fusedOpType)
{
    if (!IsInSupportedOpTypes(fusedOpType, kAllSupportedOpTypes)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "fusedOpType must be in the type of ''/16cast32/add/mul/gelu_erf/gelu_tanh/relu/sigmoid");
        return false;
    }
    // A2/A3 reuse this interface for MatMulV3/BatchMatMulV3 + FixPipe ReLU only.
    if (GetCurrentPlatformInfo().GetCurNpuArch() == NpuArch::DAV_2201 && std::strcmp(fusedOpType, "relu") != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Atlas A2/A3 FusedMatmul only supports fusedOpType relu.");
        return false;
    }
    return true;
}

// 校验是否为空指针
bool CheckNotNull(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias, const aclTensor* x3,
                  const char* fusedOpType, const aclTensor* y)
{
    OP_CHECK_NULL(x1, return false);
    OP_CHECK_NULL(x2, return false);
    if (bias != nullptr && !IsInSupportedOpTypes(fusedOpType, kSupportedBiasOpTypes)) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "bias is not supported for the current fusedOpType");
        return false;
    }
    if (IsInSupportedOpTypes(fusedOpType, kSupportedX3OpTypes)) {
        OP_CHECK_NULL(x3, return false);
    } else if (x3 != nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_NULLPTR, "x3 must be null unless fusedOpType is add or mul");
        return false;
    }
    OP_CHECK_NULL(y, return false);
    return true;
}

static inline bool CheckMathType(const aclTensor* self, const aclTensor* mat2, int8_t cubeMathType)
{
    if (cubeMathType < KEEP_DTYPE || cubeMathType > USE_FP32_ADD) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "cubeMathType only supports 0~4, but got %d.", cubeMathType);
        return false;
    }
    bool selfFloat = self->GetDataType() == DataType::DT_FLOAT;
    bool mat2Float = mat2->GetDataType() == DataType::DT_FLOAT;
    auto promoteType = selfFloat || mat2Float ? DataType::DT_FLOAT : self->GetDataType();
    // A5 keeps the HF32-only float32 policy. Only A2/A3 (DAV_2201) allows KEEP_DTYPE FP32.
    if (cubeMathType != USE_HF32 && promoteType == DataType::DT_FLOAT &&
        GetCurrentPlatformInfo().GetCurNpuArch() != NpuArch::DAV_2201) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "fusedmatmul only supports bf16/fp16/hf32, does not support fp32.");
        return false;
    }
    return CheckCubeMathTypeForMm(promoteType, cubeMathType);
}

// 校验是否包含不支持的FRACTAL_NZ格式
static bool CheckFormat(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias, const aclTensor* x3,
                        const aclTensor* y)
{
    if (x1->GetStorageFormat() == Format::FORMAT_FRACTAL_NZ || x2->GetStorageFormat() == Format::FORMAT_FRACTAL_NZ ||
        y->GetStorageFormat() == Format::FORMAT_FRACTAL_NZ) {
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(
            "aclnnFusedMatmul", "x1, x2, y", "FRACTAL_NZ",
            "The storage formats of x1, x2 and y must be ND; FRACTAL_NZ is not supported");
        return false;
    }

    if (bias != nullptr) {
        if (bias->GetStorageFormat() == Format::FORMAT_FRACTAL_NZ) {
            OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON("aclnnFusedMatmul", "bias", "FRACTAL_NZ",
                                                   "The format of bias must be ND; FRACTAL_NZ is not supported");
            return false;
        }
    }

    if (x3 != nullptr) {
        if (x3->GetStorageFormat() == Format::FORMAT_FRACTAL_NZ) {
            OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON("aclnnFusedMatmul", "x3", "FRACTAL_NZ",
                                                   "The format of x3 must be ND; FRACTAL_NZ is not supported");
            return false;
        }
    }
    return true;
}
// 校验数据类型是否合法
static bool CheckDtypeValid(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias, const aclTensor* x3,
                            const char* fusedOpType, const aclTensor* y)
{
    auto dtypeSupportList = IsInSupportedOpTypes(fusedOpType, kSupportedFp32OpTypes) ? DTYPE_SUPPORT_LIST_BUILT_IN :
                                                                                       DTYPE_SUPPORT_LIST;
    // 检查x的数据类型是否在fusedmatmul算子的支持列表内
    OP_CHECK_DTYPE_NOT_SUPPORT(x1, dtypeSupportList, return false);
    // 检查x2的数据类型是否在fusedmatmul算子的支持列表内
    OP_CHECK_DTYPE_NOT_SUPPORT(x2, dtypeSupportList, return false);
    // x和x2数据类型必须一样
    OP_CHECK_DTYPE_NOT_MATCH(x2, x1->GetDataType(), return false);
    if (IsInSupportedOpTypes(fusedOpType, kSupportedIn16CastOut32OpTypes)) {
        // y fp32 x1=x2=fp16|bf16
        std::initializer_list<op::DataType> yDtypeSupportList{op::DataType::DT_FLOAT};
        OP_CHECK_DTYPE_NOT_SUPPORT(y, yDtypeSupportList, return false);
    } else {
        // 检查y的数据类型是否在fusedmatmul算子的支持列表内
        OP_CHECK_DTYPE_NOT_SUPPORT(y, dtypeSupportList, return false);
        // x和y数据类型必须一样
        OP_CHECK_DTYPE_NOT_MATCH(y, x1->GetDataType(), return false);
    }
    if (bias != nullptr) {
        std::initializer_list<op::DataType> biasDtypeSupportList{x1->GetDataType(), op::DataType::DT_FLOAT};
        OP_CHECK_DTYPE_NOT_SUPPORT(bias, biasDtypeSupportList, return false);
    }
    if (x3 != nullptr) {
        // 检查x3的数据类型是否在fusedmatmul算子的支持列表内
        OP_CHECK_DTYPE_NOT_SUPPORT(x3, dtypeSupportList, return false);
        OP_CHECK_DTYPE_NOT_MATCH(x3, x1->GetDataType(), return false);
    }
    return true;
}

static bool CheckNoBroadcastBatchShape(const aclTensor* x1, const aclTensor* x2, const aclTensor* y,
                                       const char* fusedOpType)
{
    const auto& xShape = x1->GetViewShape();
    const auto& x2Shape = x2->GetViewShape();
    const auto& yShape = y->GetViewShape();
    const char* opTypeForLog = strcmp(fusedOpType, "") == 0 ? "empty" : fusedOpType;
    size_t batchDimNum = xShape.GetDimNum() - DIM_LEN_MIN;
    for (size_t i = 0; i < batchDimNum; ++i) {
        if (xShape[i] != x2Shape[i] || xShape[i] != yShape[i]) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "%s op type only supports no-broadcast batch shape, but x1 batch dim[%zu] is %ld, "
                    "x2 batch dim[%zu] is %ld, y batch dim[%zu] is %ld.",
                    opTypeForLog, i, xShape[i], i, x2Shape[i], i, yShape[i]);
            return false;
        }
    }
    return true;
}

static bool CanReluMergeBatchAndMAxis(const aclTensor* x1, const aclTensor* x2, const char* fusedOpType)
{
    if (strcmp(fusedOpType, "relu") != 0 || IsTransposeLastTwoDims(x1)) {
        return false;
    }
    const auto& xShape = x1->GetViewShape();
    const auto& x2Shape = x2->GetViewShape();
    const size_t xDimNum = xShape.GetDimNum();
    const size_t x2DimNum = x2Shape.GetDimNum();
    if (xDimNum <= DIM_LEN_MIN || x2DimNum < DIM_LEN_MIN) {
        return false;
    }
    for (size_t i = 0; i + DIM_LEN_MIN < x2DimNum; ++i) {
        if (x2Shape[i] != 1) {
            return false;
        }
    }

    const int64_t m = xShape[xDimNum - DIM_LEN_MIN];
    if (m <= 0) {
        return false;
    }
    uint64_t mergedM = static_cast<uint64_t>(m);
    const uint64_t maxMergedM = static_cast<uint64_t>(INT32_MAX);
    for (size_t i = 0; i + DIM_LEN_MIN < xDimNum; ++i) {
        const int64_t batchDim = xShape[i];
        if (batchDim <= 0 || static_cast<uint64_t>(batchDim) > maxMergedM / mergedM) {
            return false;
        }
        mergedM *= static_cast<uint64_t>(batchDim);
    }
    return true;
}

static bool CheckGeluBatchShape(const aclTensor* x)
{
    const auto& xShape = x->GetViewShape();
    if (xShape.GetDimNum() == DIM_LEN_MIN) {
        return true;
    }
    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
        "aclnnFusedMatmul", "x", FormatString("%zuD", xShape.GetDimNum()).c_str(),
        FormatString("The shape dim of %s must be %zuD for gelu op type", "x", DIM_LEN_MIN).c_str());
    return false;
}

static inline bool CheckX3Shape(const aclTensor* x3, const aclTensor* y)
{
    // check x3 dims number is 2 or 3(bmm)
    OP_CHECK_MAX_DIM(x3, DIM_LEN_MAX, return false);
    OP_CHECK_MIN_DIM(x3, DIM_LEN_MIN, return false);

    // mm or bmm
    if (y->GetViewShape().GetDimNum() == DIM_LEN_MIN && x3->GetViewShape() != y->GetViewShape()) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON("aclnnFusedMatmul", "x3, y",
                                               FormatString("%s, %s", op::ToString(x3->GetViewShape()).GetString(),
                                                            op::ToString(y->GetViewShape()).GetString())
                                                   .c_str(),
                                               "The shape of x3 and y must be the same when y is 2D");
        return false;
    }

    if (x3->GetViewShape().GetDimNum() == DIM_LEN_MAX && x3->GetViewShape()[0] != 1 &&
        x3->GetViewShape()[0] != y->GetViewShape()[0]) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            "aclnnFusedMatmul", "x3 batch, y batch",
            FormatString("%ld, %ld", x3->GetViewShape()[0], y->GetViewShape()[0]).c_str(),
            "The batch of x3 must be 1 or same as the batch of y");
        return false;
    }

    if (y->GetViewShape().GetDimNum() == DIM_LEN_MAX) {
        int64_t yM = y->GetViewShape()[1];
        int64_t yN = y->GetViewShape()[2];
        int64_t x3DimNum = x3->GetViewShape().GetDimNum();
        int64_t x3M = x3->GetViewShape()[x3DimNum - 2];
        int64_t x3N = x3->GetViewShape()[x3DimNum - 1];
        if (x3M != yM || x3N != yN) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON("aclnnFusedMatmul", "x3 M/N, y M/N",
                                                   FormatString("[%ld,%ld], [%ld,%ld]", x3M, x3N, yM, yN).c_str(),
                                                   "The last two dimensions of x3 must match the M/N dimensions of y");
            return false;
        }
    }
    return true;
}

static bool CheckBiasShape(const aclTensor* bias, const aclTensor* x2)
{
    if (bias == nullptr) {
        return true;
    }
    const auto& biasShape = bias->GetViewShape();
    const size_t biasDimNum = biasShape.GetDimNum();
    if (biasDimNum != 1 && biasDimNum != DIM_LEN_MIN) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The dimension of bias must be 1 or 2, but got %zu.", biasDimNum);
        return false;
    }
    const auto& x2Shape = x2->GetViewShape();
    const int64_t n = x2Shape[x2Shape.GetDimNum() - 1];
    if (biasShape[biasDimNum - 1] != n || (biasDimNum == DIM_LEN_MIN && biasShape[0] != 1)) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            "aclnnFusedMatmul", "bias", op::ToString(biasShape).GetString(),
            FormatString("The shape of bias must be [%ld] or [1, %ld]", n, n).c_str());
        return false;
    }
    return true;
}

static bool CheckKZeroBias(const aclTensor* x1, const aclTensor* bias)
{
    if (bias == nullptr) {
        return true;
    }
    const auto& xShape = x1->GetViewShape();
    const size_t xDimNum = xShape.GetDimNum();
    if (xDimNum == 0 || xShape[xDimNum - 1] != 0) {
        return true;
    }
    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
        "aclnnFusedMatmul", "x1", op::ToString(xShape).GetString(),
        "When optional parameter bias exists, the K-axis of x1 must be a positive number");
    return false;
}

static bool CheckNonEmptyOutputShape(const op::Shape& xShape, const op::Shape& x2Shape, const op::Shape& yShape,
                                     bool canMergeBatch)
{
    const size_t yDimNum = yShape.GetDimNum();
    if (yDimNum != std::max(xShape.GetDimNum(), x2Shape.GetDimNum())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The dimension of y must be the maximum of x1 and x2 dimensions.");
        return false;
    }
    const int64_t m = xShape[xShape.GetDimNum() - DIM_LEN_MIN];
    const int64_t n = x2Shape[x2Shape.GetDimNum() - 1];
    if (yShape[yDimNum - DIM_LEN_MIN] != m || yShape[yDimNum - 1] != n) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            "aclnnFusedMatmul", "y", op::ToString(yShape).GetString(),
            FormatString("The last two dimensions of y must be [%ld, %ld]", m, n).c_str());
        return false;
    }
    if (canMergeBatch) {
        // A higher-rank shared x2 only adds leading size-1 axes to the batch shape of x1.
        const size_t offset = yDimNum - xShape.GetDimNum();
        for (size_t i = 0; i < yDimNum - DIM_LEN_MIN; ++i) {
            const int64_t expected = i < offset ? 1 : xShape[i - offset];
            if (yShape[i] != expected) {
                OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Expected y batch dim[%zu] to be %ld, got %ld.", i, expected,
                        yShape[i]);
                return false;
            }
        }
    }
    return true;
}

static bool Is8DSupportedArch()
{
    const auto& platformInfo = GetCurrentPlatformInfo();
    const auto arch = platformInfo.GetCurNpuArch();
    const std::string socLongVersion = platformInfo.GetSocLongVersion();
    if (arch == NpuArch::DAV_3510 || arch == NpuArch::DAV_9201 || arch == NpuArch::DAV_9202) {
        return true;
    }
    // 取不到 NpuArch 时按 SoC 名兜底，与图模式 InferShape 判定保持一致；未知 SoC 返回 6 维
    return arch == NpuArch::DAV_RESV &&
           (socLongVersion.find("950") != std::string::npos || socLongVersion.find("960") != std::string::npos ||
            socLongVersion.find("3510") != std::string::npos);
}

static inline bool CheckShape(const aclTensor* x1, const aclTensor* x2, const aclTensor* x3, const char* fusedOpType,
                              const aclTensor* y)
{
    bool isReluOrEmpty = (strcmp(fusedOpType, "relu") == 0 || strcmp(fusedOpType, "") == 0);
    bool isGelu = (strcmp(fusedOpType, "gelu_erf") == 0 || strcmp(fusedOpType, "gelu_tanh") == 0);
    // 仅 Ascend 950/960（DAV_3510/DAV_9201/DAV_9202）放开 8 维，Atlas A2/A3 等产品保持 6 维
    bool is8DArch = Is8DSupportedArch();
    size_t dimLenMax = isReluOrEmpty ? (is8DArch ? DIM_LEN_MAX_RELU_8D : DIM_LEN_MAX_RELU) : DIM_LEN_MAX;
    // check x1 dims number
    OP_CHECK_MAX_DIM(x1, dimLenMax, return false);
    OP_CHECK_MIN_DIM(x1, DIM_LEN_MIN, return false);

    // check x2 dims number
    OP_CHECK_MAX_DIM(x2, dimLenMax, return false);
    OP_CHECK_MIN_DIM(x2, DIM_LEN_MIN, return false);

    const bool canMergeBatch = IsNpuArch3510Series() && CanReluMergeBatchAndMAxis(x1, x2, fusedOpType);
    // Relu can use a shared x2 by merging all x1 batch axes into M; other rank mismatches remain unsupported.
    if (x2->GetViewShape().GetDimNum() != x1->GetViewShape().GetDimNum() && !canMergeBatch) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "x1 dimension and x2 dimension should be the same, but x1 dimension is %zu, x2 dimension is %zu.",
                x1->GetViewShape().GetDimNum(), x2->GetViewShape().GetDimNum());
        return false;
    }

    const auto& xShape = x1->GetViewShape();
    const auto& x2Shape = x2->GetViewShape();
    const int64_t xDimNum = xShape.GetDimNum();
    const int64_t x2DimNum = x2Shape.GetDimNum();
    const int64_t xKDim = xShape[xDimNum - 1];
    const int64_t x2KDim = x2Shape[x2DimNum - DIM_LEN_MIN];
    if (xKDim < 0 || xKDim != x2KDim) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The K dimensions must be equal and non-negative, x1 Kdim[%ld], x2 Kdim[%ld].",
                xKDim, x2KDim);
        return false;
    }
    if (xShape[xDimNum - DIM_LEN_MIN] < 0 || x2Shape[x2DimNum - 1] < 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "M and N must be non-negative.");
        return false;
    }
    // Empty inputs have separate output rules, including a merged [B*M, N] for K=0 ReLU.
    const bool hasEmptyInput = x1->IsEmpty() || x2->IsEmpty();
    if (!hasEmptyInput) {
        CHECK_RET(CheckNonEmptyOutputShape(xShape, x2Shape, y->GetViewShape(), canMergeBatch), false);
    } else if (!canMergeBatch && y->GetViewShape().GetDimNum() != xShape.GetDimNum()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "x1 and y must have the same rank for non-broadcast inputs.");
        return false;
    }

    // 空Tensor仅准入列表内的fusedOpType支持；sigmoid/16cast32等类型配空输入属参数非法，
    // 须在第一段拦截返回161002，不能依赖构图返回nullptr（会被映射为561103内部错误）
    if (hasEmptyInput && !IsInSupportedOpTypes(fusedOpType, kSupportedEmptyTensorOpTypes)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "FusedMatmul does not support empty tensor for fusedOpType: %s.", fusedOpType);
        return false;
    }

    // 空Tensor且y非空时，仅 K=0 且 M/N 非 0 才有全零语义；否则 y 与 x1/x2 形状不自洽，
    // 属非法调用，须在第一段拦截，不能按 y 的 shape 静默写零
    if (hasEmptyInput && !y->IsEmpty() &&
        (xKDim != 0 || xShape[xDimNum - DIM_LEN_MIN] == 0 || x2Shape[x2DimNum - 1] == 0)) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "FusedMatmul: non-empty y with empty x1/x2 requires K=0 and positive M/N, "
                "but x1 shape is %s, x2 shape is %s, y shape is %s.",
                op::ToString(xShape).GetString(), op::ToString(x2Shape).GetString(),
                op::ToString(y->GetViewShape()).GetString());
        return false;
    }

    // K=0早退按y的shape写零，绕过下游tiling的形状校验，y须与x1/x2推导的输出形状一致，
    // 否则属非法调用，须在此拦截，不能静默向错误形状的输出写零
    if (hasEmptyInput && !y->IsEmpty()) {
        const auto& yShape = y->GetViewShape();
        const int64_t yDimNum = yShape.GetDimNum();
        const int64_t nDim = x2Shape[x2DimNum - 1];
        bool yMatched = false;
        if (canMergeBatch) {
            // relu合并batch场景y可为[B,M,N]/[B*M,N]或带前置1批轴，要求末维为N且总元素数为mergedM*N
            int64_t mergedM = NUMEL_PRODUCT_SEED;
            for (int64_t i = 0; i < xDimNum - 1; ++i) {
                mergedM *= xShape[i];
            }
            int64_t yNumel = NUMEL_PRODUCT_SEED;
            bool numelOverflow = false;
            for (int64_t i = 0; i < yDimNum; ++i) {
                if (yShape[i] > INT64_MAX / yNumel) {
                    numelOverflow = true;
                    break;
                }
                yNumel *= yShape[i];
            }
            yMatched = !numelOverflow && yDimNum >= static_cast<int64_t>(DIM_LEN_MIN) && yShape[yDimNum - 1] == nDim &&
                       yNumel % nDim == 0 && yNumel / nDim == mergedM;
        } else {
            yMatched = yShape[yDimNum - DIM_LEN_MIN] == xShape[xDimNum - DIM_LEN_MIN] && yShape[yDimNum - 1] == nDim;
        }
        if (!yMatched) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "FusedMatmul: y shape must match the matmul output shape derived from x1/x2 when K=0, "
                    "but x1 shape is %s, x2 shape is %s, y shape is %s.",
                    op::ToString(xShape).GetString(), op::ToString(x2Shape).GetString(),
                    op::ToString(yShape).GetString());
            return false;
        }
    }

    if (!canMergeBatch) {
        CHECK_RET(CheckNoBroadcastBatchShape(x1, x2, y, fusedOpType), false);
    }
    if (xDimNum == DIM_LEN_MAX && IsInSupportedOpTypes(fusedOpType, kSupportedIn16CastOut32OpTypes) && xShape[0] != 1) {
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON("aclnnFusedMatmul", "x1", op::ToString(xShape).GetString(),
                                              "The batch dimension must be 1 for 3D 16cast32 inputs");
        return false;
    }
    if (isGelu) {
        CHECK_RET(CheckGeluBatchShape(x1), false);
    }
    if (strcmp(fusedOpType, "sigmoid") == 0 && xDimNum != DIM_LEN_MIN) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            "aclnnFusedMatmul", "x", FormatString("%zuD", xShape.GetDimNum()).c_str(),
            FormatString("The shape dim of %s must be %zuD for sigmoid op type", "x", DIM_LEN_MIN).c_str());
        return false;
    }
    if (x3 != nullptr) {
        CHECK_RET(CheckX3Shape(x3, y), false);
    }
    return true;
}

static bool HasNonDefaultScale(const aclScalar* scaleOptional)
{
    return scaleOptional != nullptr && scaleOptional->ToFloat() != FUSED_MATMUL_DEFAULT_SCALE_VALUE;
}

static bool CheckScaleParam(const aclScalar* scaleOptional, const char* name)
{
    if (scaleOptional == nullptr) {
        return true;
    }
    const auto scaleType = scaleOptional->GetDataType();
    if (scaleType != DataType::DT_FLOAT && scaleType != DataType::DT_FLOAT16 && scaleType != DataType::DT_BF16) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "%s only supports float32, float16 or bfloat16.", name);
        return false;
    }
    return true;
}

static bool CheckScaleParams(const aclScalar* alphaOptional, const aclScalar* betaOptional)
{
    return CheckScaleParam(alphaOptional, "alphaOptional") && CheckScaleParam(betaOptional, "betaOptional");
}

static bool CheckFmmWithScaleAddScenario(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias,
                                         const aclTensor* x3, const char* fusedOpType, int8_t cubeMathType,
                                         const aclTensor* y)
{
    if (std::strcmp(fusedOpType, "add") != 0) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Alpha or beta scale is only supported when fusedOpType is add.");
        return false;
    }
    if (!IsNpuArch3510Series()) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "Alpha or beta scale is only supported on Ascend 950.");
        return false;
    }
    if (bias != nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The scale_add scenario does not support bias.");
        return false;
    }
    if (x3 == nullptr) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID, "The scale_add scenario requires x3.");
        return false;
    }
    auto dataType = x1->GetDataType();
    if ((dataType != DataType::DT_FLOAT16 && dataType != DataType::DT_BF16 && dataType != DataType::DT_FLOAT) ||
        x2->GetDataType() != dataType || x3->GetDataType() != dataType || y->GetDataType() != dataType) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "The scale_add scenario requires x1, x2, x3 and y to have the same FP16, BF16 or FP32(HF32) dtype.");
        return false;
    }
    if (cubeMathType != USE_HF32 && dataType == DataType::DT_FLOAT) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "The scale_add scenario only supports cubeMathType USE_HF32 when dtype is FP32.");
        return false;
    }
    const auto& x1Shape = x1->GetViewShape();
    const size_t rank = x1Shape.GetDimNum();
    const bool kIsZero = (rank == DIM_LEN_MIN || rank == DIM_LEN_MAX) && x1Shape[rank - 1] == 0;
    if (kIsZero) {
        // K=0空Tensor场景：matmul贡献为0，早退按 y = beta*x3 写回；M/N（三维时B）仍须大于0
        const auto& x2Shape = x2->GetViewShape();
        const auto& x3Shape = x3->GetViewShape();
        const auto& yShape = y->GetViewShape();
        bool shapeMatched = x2Shape.GetDimNum() == rank && x3Shape.GetDimNum() == rank && x3Shape == yShape &&
                            x1Shape[rank - DIM_LEN_MIN] > 0 && x2Shape[rank - 1] > 0 &&
                            x2Shape[rank - DIM_LEN_MIN] == 0 &&
                            x1Shape[rank - DIM_LEN_MIN] == x3Shape[rank - DIM_LEN_MIN] &&
                            x2Shape[rank - 1] == x3Shape[rank - 1];
        bool batchMatched = rank != DIM_LEN_MAX ||
                            (x1Shape[0] > 0 && x1Shape[0] == x2Shape[0] && x1Shape[0] == x3Shape[0]);
        if (!shapeMatched || !batchMatched) {
            OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                    "The scale_add scenario with K=0 requires matching [B,M,0] * [B,0,N] + [B,M,N] -> [B,M,N] "
                    "shapes (batch axis optional), and M, N (and B if present) must be greater than 0.");
            return false;
        }
        return true;
    }
    if (!CheckScaleAddShape(x1->GetViewShape(), x2->GetViewShape(), x3->GetViewShape(), y->GetViewShape())) {
        OP_LOGE(ACLNN_ERR_PARAM_INVALID,
                "scale_add requires [M,K] * [K,N] + [M,N] -> [M,N], optionally with a matching batch axis, "
                "and positive dimensions, but got x1 %s, x2 %s, x3 %s, y %s.",
                op::ToString(x1->GetViewShape()).GetString(), op::ToString(x2->GetViewShape()).GetString(),
                op::ToString(x3->GetViewShape()).GetString(), op::ToString(y->GetViewShape()).GetString());
        return false;
    }
    return true;
}

static aclnnStatus CheckParams(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias, const aclTensor* x3,
                               const aclScalar* alphaOptional, const aclScalar* betaOptional, const char* fusedOpType,
                               int8_t cubeMathType, const aclTensor* y)
{
    // 检验fusedOpType类型是否合法
    CHECK_RET(CheckFusedOpType(fusedOpType), ACLNN_ERR_PARAM_INVALID);
    // 1. 检查参数是否为空指针
    CHECK_RET(CheckNotNull(x1, x2, bias, x3, fusedOpType, y), ACLNN_ERR_PARAM_NULLPTR);

    // 2. 检查A和B是否为2维，且是否满足matmul shape MN 与传入的x3 shape Mn相同
    CHECK_RET(CheckShape(x1, x2, x3, fusedOpType, y), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckKZeroBias(x1, bias), ACLNN_ERR_PARAM_INVALID);
    CHECK_RET(CheckBiasShape(bias, x2), ACLNN_ERR_PARAM_INVALID);

    // 3. 检查输入的数据类型是否在支持的数据类型之内
    CHECK_RET(CheckDtypeValid(x1, x2, bias, x3, fusedOpType, y), ACLNN_ERR_PARAM_INVALID);

    // 4. 检查Format是否支持
    CHECK_RET(CheckFormat(x1, x2, bias, x3, y), ACLNN_ERR_PARAM_INVALID);

    // 5. 检查cubeMathType
    CHECK_RET(CheckMathType(x1, x2, cubeMathType), ACLNN_ERR_PARAM_INVALID);

    CHECK_RET(CheckScaleParams(alphaOptional, betaOptional), ACLNN_ERR_PARAM_INVALID);
    if (HasNonDefaultScale(alphaOptional) || HasNonDefaultScale(betaOptional)) {
        CHECK_RET(CheckFmmWithScaleAddScenario(x1, x2, bias, x3, fusedOpType, cubeMathType, y),
                  ACLNN_ERR_PARAM_INVALID);
    }

    return ACLNN_SUCCESS;
}

static constexpr int64_t SMALL_THRESHOLD = 16;
static bool IsX3NoBatch(const aclTensor* x1, const aclTensor* x2, const aclTensor* x3)
{
    if (x3 == nullptr) {
        return false;
    }
    if (x1->GetViewShape().GetDimNum() != static_cast<int64_t>(DIM_LEN_MAX) ||
        x2->GetViewShape().GetDimNum() != static_cast<int64_t>(DIM_LEN_MAX)) {
        return false;
    }
    int64_t dimNum = x3->GetViewShape().GetDimNum();
    if (dimNum == static_cast<int64_t>(DIM_LEN_MIN)) {
        return true;
    }
    if (dimNum == static_cast<int64_t>(DIM_LEN_MAX) && x3->GetViewShape()[0] == 1) {
        return true;
    }
    return false;
}

static const aclTensor* BuildSplitMatmulOp(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias,
                                           const aclTensor* y, bool is2D, int8_t cubeMathType, aclOpExecutor* executor)
{
    if (is2D) {
        OP_LOGI("split to MatmulCommonProcess.");
        MmOpInfo splitMmOpInfo;
        return MatmulCommonProcess(x1, x2, bias, y, cubeMathType, splitMmOpInfo, executor, false, true);
    }
    OP_LOGI("split to ExecBmmOpWithBiasV2.");
    return ExecBmmOpWithBiasV2(x1, x2, bias, y, cubeMathType, executor);
}

static const aclTensor* BuildSplitEpilogueOp(const aclTensor* splitMmOut, const aclTensor* contiguousX3,
                                             const aclTensor* y, const MmOpInfo& mmOpInfo, const char* fusedOpType,
                                             aclOpExecutor* executor)
{
    auto contiguousMmOut = l0op::Contiguous(splitMmOut, executor);
    CHECK_RET(contiguousMmOut != nullptr, nullptr);
    const aclTensor* fusionOut = nullptr;
    if (contiguousX3 != nullptr) {
        if (contiguousMmOut->GetDataType() == DataType::DT_FLOAT && contiguousX3->GetDataType() != DataType::DT_FLOAT) {
            contiguousX3 = l0op::Cast(contiguousX3, DataType::DT_FLOAT, executor);
            CHECK_RET(contiguousX3 != nullptr, nullptr);
        }
        int64_t x3Numel = contiguousX3->GetViewShape().GetShapeSize();
        int64_t mmOutNumel = contiguousMmOut->GetViewShape().GetShapeSize();
        if (x3Numel <= 0 || mmOutNumel % x3Numel != 0) {
            OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
                "aclnnFusedMatmul", "mmOutNumel, x3Numel", FormatString("%ld, %ld", mmOutNumel, x3Numel).c_str(),
                "mmOutNumel must be divisible by x3Numel in FusedMatMul split epilogue");
            return nullptr;
        }
        int64_t batchDim = mmOutNumel / x3Numel;
        auto flatMmOut = l0op::Reshape(contiguousMmOut, {batchDim, x3Numel}, executor);
        CHECK_RET(flatMmOut != nullptr, nullptr);
        auto flatX3 = l0op::Reshape(contiguousX3, {x3Numel}, executor);
        CHECK_RET(flatX3 != nullptr, nullptr);
        if (std::strcmp(fusedOpType, "add") == 0) {
            fusionOut = l0op::Add(flatMmOut, flatX3, executor);
        } else {
            fusionOut = l0op::Mul(flatMmOut, flatX3, executor);
        }
        CHECK_RET(fusionOut != nullptr, nullptr);
    } else {
        fusionOut = contiguousMmOut;
    }
    auto castOut = l0op::Cast(fusionOut, mmOpInfo.ori_info.output_dtype, executor);
    CHECK_RET(castOut != nullptr, nullptr);
    auto matReshape = l0op::Reshape(castOut, y->GetViewShape(), executor);
    CHECK_RET(matReshape != nullptr, nullptr);
    return matReshape;
}

/*
                 x1               x2
                 |               |
            contiguous       contiguous
                 |               |
               cast             cast
                 |               |
                  \              /
                    fusedmatmul_op - add/mul/gelu_erf/gelu_tanh/sigmoid - contiguous - mat3
                          |
                        cast
                          |
                       output
*/
static const aclTensor* BuildSplitFusedMatMulGraph(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias,
                                                   const aclTensor* x3, const aclTensor* y, const MmOpInfo& mmOpInfo,
                                                   const char* fusedOpType, int8_t cubeMathType, bool isHighPrecision,
                                                   aclOpExecutor* executor)
{
    bool is2D = (x1->GetViewShape().GetDimNum() == static_cast<int64_t>(DIM_LEN_MIN) &&
                 x2->GetViewShape().GetDimNum() == static_cast<int64_t>(DIM_LEN_MIN));
    const aclTensor* splitMmDesc = y;
    if (isHighPrecision) {
        splitMmDesc = executor->AllocTensor(y->GetViewShape(), DataType::DT_FLOAT, Format::FORMAT_ND);
        CHECK_RET(splitMmDesc != nullptr, nullptr);
    }
    auto splitMmOut = BuildSplitMatmulOp(x1, x2, bias, splitMmDesc, is2D, cubeMathType, executor);
    CHECK_RET(splitMmOut != nullptr, nullptr);
    auto contiguousX3 = x3;
    if (contiguousX3 != nullptr) {
        contiguousX3 = l0op::Contiguous(x3, executor);
        CHECK_RET(contiguousX3 != nullptr, nullptr);
        contiguousX3 = l0op::ReFormat(contiguousX3, op::Format::FORMAT_ND);
        CHECK_RET(contiguousX3 != nullptr, nullptr);
    }
    return BuildSplitEpilogueOp(splitMmOut, contiguousX3, y, mmOpInfo, fusedOpType, executor);
}

static const aclTensor* BuildDirectFusedMatMulOutput(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias,
                                                     const aclTensor* x3, float alpha, float beta, const aclTensor* y,
                                                     const MmOpInfo& mmOpInfo, const char* fusedOpType,
                                                     int64_t innerPrecise, aclOpExecutor* executor)
{
    const aclTensor* mmOut = nullptr;
    if (std::strcmp(fusedOpType, "scale_add") == 0) {
        mmOut = l0op::FusedMatMulWithScaleAddNd(x1, x2, bias, x3, alpha, beta, mmOpInfo.shapeInfo.transposeX1,
                                                mmOpInfo.shapeInfo.transposeX2, mmOpInfo.enableHf32, innerPrecise,
                                                executor);
    } else if (std::strcmp(fusedOpType, "16cast32") == 0) {
        mmOut = l0op::FusedMatMul16Cast32(x1, x2, bias, x3, mmOpInfo.shapeInfo.transposeX1,
                                          mmOpInfo.shapeInfo.transposeX2, mmOpInfo.enableHf32, fusedOpType,
                                          innerPrecise, executor);
    } else {
        mmOut = l0op::FusedMatMulNd(x1, x2, bias, x3, mmOpInfo.shapeInfo.transposeX1, mmOpInfo.shapeInfo.transposeX2,
                                    mmOpInfo.enableHf32, fusedOpType, innerPrecise, executor);
    }
    CHECK_RET(mmOut != nullptr, nullptr);
    // output cast
    auto castOut = l0op::Cast(mmOut, mmOpInfo.ori_info.output_dtype, executor);
    CHECK_RET(castOut != nullptr, nullptr);
    // Reshape to out shape
    auto matReshape = l0op::Reshape(castOut, y->GetViewShape(), executor);
    CHECK_RET(matReshape != nullptr, nullptr);
    return matReshape;
}

static const aclTensor* BuildDirectFusedMatMulGraph(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias,
                                                    const aclTensor* x3, float alpha, float beta, const aclTensor* y,
                                                    MmOpInfo mmOpInfo, const char* fusedOpType, int8_t cubeMathType,
                                                    bool hasScaleInput, aclOpExecutor* executor)
{
    auto selfCastOut = x1;
    bool selfCastRes = ContiguousAndCast(x1, selfCastOut, mmOpInfo.shapeInfo.transposeX1,
                                         mmOpInfo.support_info.self_dtype, executor);
    CHECK_RET(selfCastRes, nullptr);
    // 右输入非连续转连续
    auto mat2CastOut = x2;
    bool mat2CastRes = ContiguousAndCast(x2, mat2CastOut, mmOpInfo.shapeInfo.transposeX2,
                                         mmOpInfo.support_info.mat2_dtype, executor);
    CHECK_RET(mat2CastRes, nullptr);
    // bias非连续转连续以及转换dtype
    auto contiguousBias = bias;
    if (contiguousBias != nullptr) {
        contiguousBias = ContiguousBias(x1, bias, executor);
        CHECK_RET(contiguousBias != nullptr, nullptr);
    }
    auto& shape = mmOpInfo.shapeInfo;
    CHECK_RET(ProcessMNEqual1(selfCastOut, mat2CastOut, mmOpInfo.support_info, shape.transposeX1, shape.transposeX2,
                              executor) == ACLNN_SUCCESS,
              nullptr);
    // 全部转成ND
    selfCastOut = l0op::ReFormat(selfCastOut, op::Format::FORMAT_ND);
    CHECK_RET(selfCastOut != nullptr, nullptr);
    mat2CastOut = l0op::ReFormat(mat2CastOut, op::Format::FORMAT_ND);
    CHECK_RET(mat2CastOut != nullptr, nullptr);
    // x3非连续转连续
    auto contiguousX3 = x3;
    if (contiguousX3 != nullptr) {
        contiguousX3 = l0op::Contiguous(x3, executor);
        CHECK_RET(contiguousX3 != nullptr, nullptr);
        contiguousX3 = l0op::ReFormat(contiguousX3, op::Format::FORMAT_ND);
        CHECK_RET(contiguousX3 != nullptr, nullptr);
    }
    int64_t innerPrecise = GetInnerPrecise(x1, x2, x3, fusedOpType, cubeMathType);
    const char* internalFusedOpType = hasScaleInput ? "scale_add" : fusedOpType;
    return BuildDirectFusedMatMulOutput(selfCastOut, mat2CastOut, contiguousBias, contiguousX3, alpha, beta, y,
                                        mmOpInfo, internalFusedOpType, innerPrecise, executor);
}

// 空Tensor语义早退：K=0且输出非空时matmul结果为全0，不再下发MatMulV3/BatchMatMulV3 tiling（正维度校验会拒绝K=0）
static const aclTensor* BuildEmptyTensorGraph(const aclTensor* x3, const aclTensor* y, const char* fusedOpType,
                                              float beta, aclOpExecutor* executor)
{
    op::FVector<int64_t> fillShape = GetShape(y);
    const aclTensor* dims = executor->ConvertToTensor(fillShape.data(), fillShape.size(), op::DataType::DT_INT64);
    CHECK_RET(dims != nullptr, nullptr);
    aclIntArray* shapeArray = executor->AllocIntArray(fillShape.data(), fillShape.size());
    CHECK_RET(shapeArray != nullptr, nullptr);
    const aclScalar* valueScalar = executor->AllocScalar(0);
    CHECK_RET(valueScalar != nullptr, nullptr);
    const aclTensor* valueTensor = executor->ConvertToTensor(valueScalar, y->GetDataType());
    CHECK_RET(valueTensor != nullptr, nullptr);
    auto zeroOut = l0op::Fill(dims, valueTensor, shapeArray, executor);
    CHECK_RET(zeroOut != nullptr, nullptr);
    if (std::strcmp(fusedOpType, "add") != 0 && std::strcmp(fusedOpType, "mul") != 0) {
        // ""/relu/gelu_erf/gelu_tanh: f(0)=0，直接清零即可；
        // sigmoid/16cast32 等 f(0)!=0 的类型不在 kSupportedEmptyTensorOpTypes 准入列表，不会进入此分支
        return zeroOut;
    }
    // add: y = 0 + beta*x3；mul: y = 0 * x3，须保留乘法以传播 x3 中的 NaN/Inf（0*NaN=NaN），不能直接清零
    // x3与y同dtype（CheckDtypeValid保证），batch广播由Add/Mul处理
    auto contiguousX3 = l0op::Contiguous(x3, executor);
    CHECK_RET(contiguousX3 != nullptr, nullptr);
    contiguousX3 = l0op::ReFormat(contiguousX3, op::Format::FORMAT_ND);
    CHECK_RET(contiguousX3 != nullptr, nullptr);
    const aclTensor* binaryOut = nullptr;
    if (std::strcmp(fusedOpType, "add") == 0) {
        // K=0时matmul贡献为0，alpha不影响结果；beta须生效（scale仅add准入，mul恒为默认值1）
        const aclTensor* addend = contiguousX3;
        if (beta != FUSED_MATMUL_DEFAULT_SCALE_VALUE) {
            addend = l0op::Muls(contiguousX3, beta, executor);
            CHECK_RET(addend != nullptr, nullptr);
        }
        binaryOut = l0op::Add(zeroOut, addend, executor);
    } else {
        binaryOut = l0op::Mul(zeroOut, contiguousX3, executor);
    }
    CHECK_RET(binaryOut != nullptr, nullptr);
    return l0op::Reshape(binaryOut, y->GetViewShape(), executor);
}

static const aclTensor* BuildFusedMatMulGraph(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias,
                                              const aclTensor* x3, float alpha, float beta, const aclTensor* y,
                                              const char* fusedOpType, int8_t cubeMathType, bool hasScaleInput,
                                              aclOpExecutor* executor)
{
    // 空tensor处理：仅准入列表内的类型走早退；非准入类型（sigmoid/16cast32）配空输入已在第一段CheckShape拦截
    if (IsInSupportedOpTypes(fusedOpType, kSupportedEmptyTensorOpTypes) && (x1->IsEmpty() || x2->IsEmpty())) {
        if (y->IsEmpty()) {
            // M=0/N=0/batch=0：输出为空tensor，GetWorkspaceSize走已有IsEmpty ws=0早退，不下发kernel
            return y;
        }
        // K=0且输出非空（CheckShape已校验K=0且M/N非0），此时必无bias（CheckKZeroBias已拦截K=0+bias）
        return BuildEmptyTensorGraph(x3, y, fusedOpType, beta, executor);
    }
    // 解析当前规格matmulop支持的dtype、format能力
    MmOpInfo mmOpInfo = GetMatmulOpInfo(x1, x2, nullptr, nullptr, cubeMathType);
    // 输出fp32
    if (IsInSupportedOpTypes(fusedOpType, kSupportedIn16CastOut32OpTypes)) {
        mmOpInfo.ori_info.output_dtype = DataType::DT_FLOAT;
    }
    int64_t innerPrecise = GetInnerPrecise(x1, x2, x3, fusedOpType, cubeMathType);
    // Split small cases through common MatMul/BMM graph builders.
    int64_t selfDimNum = x1->GetViewShape().GetDimNum();
    int64_t mat2DimNum = x2->GetViewShape().GetDimNum();
    bool isHighPrecisionBmm = innerPrecise == INNER_PRECISE_HIGH_PRECISION && selfDimNum == DIM_LEN_MAX &&
                              mat2DimNum == DIM_LEN_MAX;
    if (!hasScaleInput && IsNpuArch3510Series() && IsInSupportedOpTypes(fusedOpType, kSupportedX3OpTypes) &&
        (innerPrecise == INNER_PRECISE_HIGH_PERFORMANCE || isHighPrecisionBmm)) {
        const auto& selfShape = x1->GetViewShape();
        const auto& mat2Shape = x2->GetViewShape();
        int64_t realM = selfShape[selfDimNum - 2];
        int64_t realK = selfShape[selfDimNum - 1];
        int64_t realN = mat2Shape[mat2DimNum - 1];
        bool needSplit = (realK == 1) || (realN < SMALL_THRESHOLD || realM < SMALL_THRESHOLD) ||
                         IsX3NoBatch(x1, x2, x3);
        if (needSplit) {
            return BuildSplitFusedMatMulGraph(x1, x2, bias, x3, y, mmOpInfo, fusedOpType, cubeMathType,
                                              isHighPrecisionBmm, executor);
        }
    }
    return BuildDirectFusedMatMulGraph(x1, x2, bias, x3, alpha, beta, y, mmOpInfo, fusedOpType, cubeMathType,
                                       hasScaleInput, executor);
}

} // namespace

aclnnStatus aclnnFusedMatmulGetWorkspaceSize(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias,
                                             const aclTensor* x3, const char* fusedOpType, int8_t cubeMathType,
                                             const aclTensor* y, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnFusedMatmul, DFX_IN(x1, x2, bias, x3, fusedOpType, cubeMathType), DFX_OUT(y));
    OP_LOGW("aclnnFusedMatmul is being phased out. Use the fused_matmul Torch API or "
            "aclnnFusedMatmulV2 instead.");
    // 固定写法，创建OpExecutor
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    // 固定写法，参数检查
    auto ret = CheckParams(x1, x2, bias, x3, nullptr, nullptr, fusedOpType, cubeMathType, y);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    // 构造fusedmatmul计算器
    auto matmulOut = BuildFusedMatMulGraph(x1, x2, bias, x3, FUSED_MATMUL_DEFAULT_SCALE_VALUE,
                                           FUSED_MATMUL_DEFAULT_SCALE_VALUE, y, fusedOpType, cubeMathType, false,
                                           uniqueExecutor.get());
    CHECK_RET(matmulOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    if (matmulOut->IsEmpty()) {
        // 当输出为空tensor的场景，空tensor处理
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }
    auto viewCopyResult = l0op::ViewCopy(matmulOut, y, uniqueExecutor.get());
    CHECK_RET(viewCopyResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    // 获取workspace
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFusedMatmul(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnFusedMatmul);
    // 固定写法，调用框架能力，完成计算
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

aclnnStatus aclnnFusedMatmulV2GetWorkspaceSize(const aclTensor* x1, const aclTensor* x2, const aclTensor* bias,
                                               const aclTensor* x3, const aclScalar* alphaOptional,
                                               const aclScalar* betaOptional, const char* fusedOpType,
                                               int8_t cubeMathType, const aclTensor* y, uint64_t* workspaceSize,
                                               aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnFusedMatmulV2, DFX_IN(x1, x2, bias, x3, alphaOptional, betaOptional, fusedOpType, cubeMathType),
                   DFX_OUT(y));
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    auto ret = CheckParams(x1, x2, bias, x3, alphaOptional, betaOptional, fusedOpType, cubeMathType, y);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);

    const float alphaValue = alphaOptional == nullptr ? FUSED_MATMUL_DEFAULT_SCALE_VALUE : alphaOptional->ToFloat();
    const float betaValue = betaOptional == nullptr ? FUSED_MATMUL_DEFAULT_SCALE_VALUE : betaOptional->ToFloat();
    const bool hasScaleInput = HasNonDefaultScale(alphaOptional) || HasNonDefaultScale(betaOptional);
    auto matmulOut = BuildFusedMatMulGraph(x1, x2, bias, x3, alphaValue, betaValue, y, fusedOpType, cubeMathType,
                                           hasScaleInput, uniqueExecutor.get());
    CHECK_RET(matmulOut != nullptr, ACLNN_ERR_INNER_NULLPTR);
    if (matmulOut->IsEmpty()) {
        *workspaceSize = 0;
        uniqueExecutor.ReleaseTo(executor);
        return ACLNN_SUCCESS;
    }
    CHECK_RET(l0op::ViewCopy(matmulOut, y, uniqueExecutor.get()) != nullptr, ACLNN_ERR_INNER_NULLPTR);
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnFusedMatmulV2(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnFusedMatmulV2);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}
