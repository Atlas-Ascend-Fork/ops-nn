/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "aclnn_gemm_symm.h"

#include <cstdint>
#include <cstring>
#include <string>

#include "aclnn_kernels/common/op_error_check.h"
#include "aclnn_kernels/contiguous.h"
#include "level0/muls.h"
#include "level0/zero_op.h"
#include "gemm_symm.h"
#include "matmul/inplace_gemm_symm/op_api/inplace_gemm_symm.h"
#include "opdev/common_types.h"
#include "opdev/make_op_executor.h"
#include "opdev/op_dfx.h"
#include "opdev/op_executor.h"
#include "opdev/op_log.h"
#include "op_common/op_host/util/op_const_def.h"
#include "opdev/platform.h"
#include "log/log.h"

using namespace op;

namespace {
constexpr float kDefaultScale = 1.0F;
constexpr size_t kMinRank = 2;
constexpr size_t kMaxRank = 6;
constexpr size_t kNonInplaceMaxRank = 3;

enum class SymmMode {
    NON_INPLACE, // Y = alpha * (A @ B) + beta * C, output symmetric [..., m, m].
    INPLACE,     // C = alpha * (A_sym @ B) + beta * C, symmetric input, dense output.
};

const char* const kFillModeFull = "full";
const char* const kFillModeUp = "up";
const char* const kFillModeLow = "low";
const char* const kSideOut = "out";
const char* const kSideLeft = "left";

struct GemmSymmParams {
    const aclTensor* a{nullptr};
    const aclTensor* b{nullptr};
    const aclTensor* c{nullptr};
    aclTensor* y{nullptr};
    const aclScalar* alphaOptional{nullptr};
    const aclScalar* betaOptional{nullptr};
    bool transposeA{false};
    bool transposeB{false};
    bool isInplace{true};
    const char* fillMode{nullptr};
    const char* side{nullptr};
    int8_t cubeMathType{0};
};

float ReadScale(const aclScalar* scalar, float fallback) { return scalar == nullptr ? fallback : scalar->ToFloat(); }

const char* ResolveFillMode(const char* fillMode, bool isInplace)
{
    if (fillMode != nullptr) {
        return fillMode;
    }
    return isInplace ? kFillModeUp : kFillModeFull;
}

const char* ResolveSide(const char* side, bool isInplace)
{
    if (side != nullptr) {
        return side;
    }
    return isInplace ? kSideLeft : kSideOut;
}

int64_t LogicalM(const aclTensor* tensor, bool transposed)
{
    const auto& shape = tensor->GetViewShape();
    const int64_t rank = shape.GetDimNum();
    return transposed ? shape.GetDim(rank - 1) : shape.GetDim(rank - 2);
}

int64_t LogicalK(const aclTensor* tensor, bool transposed)
{
    const auto& shape = tensor->GetViewShape();
    const int64_t rank = shape.GetDimNum();
    return transposed ? shape.GetDim(rank - 2) : shape.GetDim(rank - 1);
}

aclnnStatus CheckCommon(const GemmSymmParams& params)
{
    OP_CHECK_NULL(params.a, return ACLNN_ERR_PARAM_NULLPTR);
    OP_CHECK_NULL(params.b, return ACLNN_ERR_PARAM_NULLPTR);
    // y may be nullptr for isInplace=true (the result is written back into c); the non-null
    // requirement for isInplace=false is enforced in CheckNonInplaceParams.
    const auto dtype = params.a->GetDataType();
    if ((dtype != DataType::DT_FLOAT16 && dtype != DataType::DT_BF16 && dtype != DataType::DT_FLOAT) ||
        params.b->GetDataType() != dtype || (params.y != nullptr && params.y->GetDataType() != dtype)) {
        const std::string actual = std::string("a=") + op::ToString(dtype).GetString() +
                                   ", b=" + op::ToString(params.b->GetDataType()).GetString() + ", y=" +
                                   (params.y != nullptr ? op::ToString(params.y->GetDataType()).GetString() :
                                                          "nullptr");
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            "aclnnGemmSymm", "a,b,y", actual.c_str(),
            "a, b and y must use the same dtype (FLOAT16/BFLOAT16, or FLOAT32 when isInplace is true)");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t rank = params.a->GetViewShape().GetDimNum();
    if (rank < static_cast<int64_t>(kMinRank) || rank > static_cast<int64_t>(kMaxRank) ||
        params.b->GetViewShape().GetDimNum() != rank ||
        (params.y != nullptr && params.y->GetViewShape().GetDimNum() != rank)) {
        const std::string actual = std::string("a=") + std::to_string(rank) + "D, b=" +
                                   std::to_string(static_cast<int64_t>(params.b->GetViewShape().GetDimNum())) +
                                   "D, y=" +
                                   (params.y != nullptr ?
                                        std::to_string(static_cast<int64_t>(params.y->GetViewShape().GetDimNum())) +
                                            "D" :
                                        "nullptr");
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON("aclnnGemmSymm", "a,b,y", actual.c_str(),
                                                  "a, b and y must have the same rank in [2, 6]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const float beta = ReadScale(params.betaOptional, kDefaultScale);
    if (beta != 0.0F && params.c == nullptr) {
        const std::string reason = "c is required when beta is not 0, got beta " + std::to_string(beta);
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("aclnnGemmSymm", "c", reason.c_str());
        return ACLNN_ERR_PARAM_NULLPTR;
    }
    if (params.c != nullptr && (params.c->GetDataType() != dtype || params.c->GetViewShape().GetDimNum() != rank)) {
        const std::string reason = std::string("c must match a in dtype and rank, got a dtype ") +
                                   op::ToString(dtype).GetString() + ", c dtype " +
                                   op::ToString(params.c->GetDataType()).GetString() + ", a rank " +
                                   std::to_string(rank) + ", c rank " +
                                   std::to_string(static_cast<int64_t>(params.c->GetViewShape().GetDimNum()));
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("aclnnGemmSymm", "c", reason.c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (params.cubeMathType < 0 || params.cubeMathType > 4) {
        OP_LOGE_FOR_INVALID_VALUE("aclnnGemmSymm", "cubeMathType",
                                  std::to_string(static_cast<int>(params.cubeMathType)).c_str(), "[0, 4]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto npuArch = GetCurrentPlatformInfo().GetCurNpuArch();
    const bool isDav3510 = (npuArch == Ops::Base::DAV_3510);
    const bool isDav920x = (npuArch == Ops::Base::DAV_9201 || npuArch == Ops::Base::DAV_9202);
    if (!isDav3510 && !isDav920x) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnGemmSymm", "platform",
                                              std::to_string(static_cast<int32_t>(npuArch)).c_str(),
                                              "GemmSymm only supports DAV_3510/DAV_9201/DAV_9202");
        return ACLNN_ERR_RUNTIME_ERROR;
    }
    // DAV_3510 supports both modes; DAV_9201/9202 carries only the input-symmetric
    // (inplace) mode, so the non-inplace (output-symmetric) mode is rejected there.
    if (isDav920x && !params.isInplace) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnGemmSymm", "isInplace", "false",
                                              "DAV_9201/DAV_9202 supports only inplace mode (isInplace=true)");
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckNonInplaceParams(const GemmSymmParams& params)
{
    OP_CHECK_NULL(params.y, return ACLNN_ERR_PARAM_NULLPTR);
    if (params.a->GetDataType() == DataType::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            "aclnnGemmSymm", "a", op::ToString(params.a->GetDataType()).GetString(),
            "isInplace=false supports FLOAT16 and BFLOAT16 only; FLOAT32 is supported only when isInplace is true");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const char* side = ResolveSide(params.side, false);
    if (std::strcmp(side, kSideOut) != 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnGemmSymm", "side", side,
                                              "side must be \"out\" when isInplace is false");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const char* fillMode = ResolveFillMode(params.fillMode, false);
    if (std::strcmp(fillMode, kFillModeFull) != 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnGemmSymm", "fillMode", fillMode,
                                              "fillMode must be \"full\" when isInplace is false");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t rank = params.a->GetViewShape().GetDimNum();
    if (rank > static_cast<int64_t>(kNonInplaceMaxRank)) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON("aclnnGemmSymm", "a", (std::to_string(rank) + "D").c_str(),
                                                 "isInplace=false supports rank 2 or 3 only");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const int64_t m = LogicalM(params.a, params.transposeA);
    const int64_t k = LogicalK(params.a, params.transposeA);
    const int64_t batch = rank == 3 ? params.a->GetViewShape().GetDim(0) : 1;
    if (m <= 0 || m > INT32_MAX || k < 0 || k > INT32_MAX || batch < 0 || batch > INT32_MAX) {
        const std::string reason = "m must be in [1, " + std::to_string(INT32_MAX) + "], k and batch must be in [0, " +
                                   std::to_string(INT32_MAX) + "], got m=" + std::to_string(m) +
                                   ", k=" + std::to_string(k) + ", batch=" + std::to_string(batch);
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON("aclnnGemmSymm", "a", op::ToString(params.a->GetViewShape()).GetString(),
                                              reason.c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (LogicalK(params.b, !params.transposeB) != k || LogicalM(params.b, !params.transposeB) != m ||
        LogicalM(params.y, false) != m || LogicalK(params.y, false) != m ||
        (rank == 3 && (params.b->GetViewShape().GetDim(0) != batch || params.y->GetViewShape().GetDim(0) != batch))) {
        const std::string shapes = std::string("a") + op::ToString(params.a->GetViewShape()).GetString() + ", b" +
                                   op::ToString(params.b->GetViewShape()).GetString() + ", y" +
                                   op::ToString(params.y->GetViewShape()).GetString();
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON("aclnnGemmSymm", "a,b,y", shapes.c_str(),
                                               "b or y shape does not match a");
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (params.c != nullptr && (LogicalM(params.c, false) != m || LogicalK(params.c, false) != m ||
                                (rank == 3 && params.c->GetViewShape().GetDim(0) != batch))) {
        const std::string reason = std::string("c must be [..., m, m] and match the batch of a, got a shape ") +
                                   op::ToString(params.a->GetViewShape()).GetString();
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON("aclnnGemmSymm", "c", op::ToString(params.c->GetViewShape()).GetString(),
                                              reason.c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckInplaceBatchAxes(const aclTensor* a, const aclTensor* b, const aclTensor* c, int64_t& batchProd)
{
    const auto& aShape = a->GetViewShape();
    const auto& bShape = b->GetViewShape();
    const auto& cShape = c->GetViewShape();
    const int64_t rank = aShape.GetDimNum();
    batchProd = 1;
    for (int64_t i = 0; i + static_cast<int64_t>(kMinRank) < rank; ++i) {
        if (bShape.GetDim(i) != aShape.GetDim(i) || cShape.GetDim(i) != aShape.GetDim(i)) {
            const std::string shapes = std::string("a") + op::ToString(aShape).GetString() + ", b" +
                                       op::ToString(bShape).GetString() + ", c" + op::ToString(cShape).GetString();
            const std::string reason = "the leading axes of a, b and c must be the same, got axis " +
                                       std::to_string(i) + ": a=" + std::to_string(aShape.GetDim(i)) +
                                       ", b=" + std::to_string(bShape.GetDim(i)) +
                                       ", c=" + std::to_string(cShape.GetDim(i));
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON("aclnnGemmSymm", "a,b,c", shapes.c_str(), reason.c_str());
            return ACLNN_ERR_PARAM_INVALID;
        }
        const int64_t dim = aShape.GetDim(i);
        if (dim < 0) {
            const std::string reason = "the batch axes must not be negative, got " + std::to_string(dim) + " at axis " +
                                       std::to_string(i);
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnGemmSymm", "batch", std::to_string(dim).c_str(),
                                                  reason.c_str());
            return ACLNN_ERR_PARAM_INVALID;
        }
        if (dim != 0 && batchProd > static_cast<int64_t>(INT32_MAX) / dim) {
            const std::string reason = "the product of the batch axes exceeds INT32_MAX (" + std::to_string(INT32_MAX) +
                                       "), got batchProd " + std::to_string(batchProd) + ", axis " + std::to_string(i) +
                                       " dim " + std::to_string(dim);
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnGemmSymm", "batch", std::to_string(dim).c_str(),
                                                  reason.c_str());
            return ACLNN_ERR_PARAM_INVALID;
        }
        batchProd *= dim;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus CheckInplaceParams(const GemmSymmParams& params, int64_t* batchOut = nullptr)
{
    if (params.a->GetDataType() == DataType::DT_FLOAT && params.cubeMathType != 1 && params.cubeMathType != 3) {
        const std::string reason = std::string("float32 inplace supports only the HF32 cube mode: cubeMathType must be "
                                               "1 or 3, got dtype ") +
                                   op::ToString(params.a->GetDataType()).GetString() + ", cubeMathType " +
                                   std::to_string(static_cast<int32_t>(params.cubeMathType));
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnGemmSymm", "cubeMathType",
                                              std::to_string(static_cast<int32_t>(params.cubeMathType)).c_str(),
                                              reason.c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (params.y != nullptr) {
        const std::string reason = std::string("isInplace=true requires the output y to be nullptr; the result is "
                                               "written back into c, got y shape ") +
                                   op::ToString(params.y->GetViewShape()).GetString();
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON("aclnnGemmSymm", "y", reason.c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (params.c == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            "aclnnGemmSymm", "c", "isInplace=true requires c, which is the in-place output buffer, got c nullptr");
        return ACLNN_ERR_PARAM_INVALID;
    }
    // Inplace reads/writes ND (linear, non-FRACTAL_NZ) storage only.
    const aclTensor* formatTensors[] = {params.a, params.b, params.c};
    const char* formatNames[] = {"a", "b", "c"};
    for (size_t i = 0; i < sizeof(formatTensors) / sizeof(formatTensors[0]); ++i) {
        if (formatTensors[i]->GetStorageFormat() == Format::FORMAT_FRACTAL_NZ) {
            OP_LOGE_FOR_INVALID_FORMAT("aclnnGemmSymm", formatNames[i],
                                       op::ToString(formatTensors[i]->GetStorageFormat()).GetString(), "ND");
            return ACLNN_ERR_PARAM_INVALID;
        }
    }
    const char* side = ResolveSide(params.side, true);
    if (std::strcmp(side, kSideLeft) != 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            "aclnnGemmSymm", "side", side,
            "side must be \"left\" when isInplace is true; \"right\" is temporarily not supported");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const char* fillMode = ResolveFillMode(params.fillMode, true);
    if (std::strcmp(fillMode, kFillModeUp) != 0 && std::strcmp(fillMode, kFillModeLow) != 0) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnGemmSymm", "fillMode", fillMode,
                                              "fillMode must be \"up\" or \"low\" when isInplace is true");
        return ACLNN_ERR_PARAM_INVALID;
    }
    const auto& aShape = params.a->GetViewShape();
    const auto& bShape = params.b->GetViewShape();
    const auto& cShape = params.c->GetViewShape();
    const int64_t rank = aShape.GetDimNum();
    const int64_t m = aShape.GetDim(rank - 2);
    const int64_t n = cShape.GetDim(rank - 1);
    const bool transB = params.transposeB;
    const bool bOk = transB ? (bShape.GetDim(rank - 2) == n && bShape.GetDim(rank - 1) == m) :
                              (bShape.GetDim(rank - 2) == m && bShape.GetDim(rank - 1) == n);
    if (aShape.GetDim(rank - 1) != m || !bOk || cShape.GetDim(rank - 2) != m || cShape.GetDim(rank - 1) != n) {
        const std::string shapes = std::string("a") + op::ToString(aShape).GetString() + ", b" +
                                   op::ToString(bShape).GetString() + ", c" + op::ToString(cShape).GetString();
        const std::string reason = std::string("isInplace=true requires a [..., m, m], b [..., m, n] "
                                               "(or [..., n, m] when transposeB), and c [..., m, n], got m=") +
                                   std::to_string(m) + ", n=" + std::to_string(n) +
                                   ", transposeB=" + std::to_string(static_cast<int>(transB));
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON("aclnnGemmSymm", "a,b,c", shapes.c_str(), reason.c_str());
        return ACLNN_ERR_PARAM_INVALID;
    }
    if (m < 0 || m > INT32_MAX || n < 0 || n > INT32_MAX) {
        const std::string actual = "m=" + std::to_string(m) + ", n=" + std::to_string(n);
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON("aclnnGemmSymm", "m,n", actual.c_str(),
                                              "m and n must be in [0, INT32_MAX]");
        return ACLNN_ERR_PARAM_INVALID;
    }
    int64_t batchProd = 1;
    const aclnnStatus status = CheckInplaceBatchAxes(params.a, params.b, params.c, batchProd);
    if (status == ACLNN_SUCCESS && batchOut != nullptr) {
        *batchOut = batchProd;
    }
    return status;
}

aclnnStatus CheckParams(const GemmSymmParams& params, SymmMode mode, int64_t* inplaceBatch = nullptr)
{
    auto ret = CheckCommon(params);
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    if (mode == SymmMode::NON_INPLACE) {
        ret = CheckNonInplaceParams(params);
    } else {
        ret = CheckInplaceParams(params, inplaceBatch);
    }
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }
    return ACLNN_SUCCESS;
}

aclnnStatus BuildNonInplaceGraph(const GemmSymmParams& params, float alpha, float beta, aclOpExecutor* executor)
{
    auto aContig = l0op::Contiguous(params.a, executor);
    auto bContig = l0op::Contiguous(params.b, executor);
    CHECK_RET(aContig != nullptr && bContig != nullptr, ACLNN_ERR_INNER_NULLPTR);
    const aclTensor* cContig = nullptr;
    if (params.c != nullptr) {
        cContig = l0op::Contiguous(params.c, executor);
        CHECK_RET(cContig != nullptr, ACLNN_ERR_INNER_NULLPTR);
    }
    auto yContig = l0op::Contiguous(params.y, executor);
    CHECK_RET(yContig != nullptr, ACLNN_ERR_INNER_NULLPTR);
    auto result = l0op::GemmSymm(aContig, bContig, cContig, yContig, alpha, beta, params.transposeA, params.transposeB,
                                 ResolveFillMode(params.fillMode, false), params.cubeMathType, executor);
    CHECK_RET(result != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(l0op::ViewCopy(result, params.y, executor) != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

aclnnStatus BuildInplaceGraph(const GemmSymmParams& params, float alpha, float beta, int64_t batch,
                              aclOpExecutor* executor)
{
    // inplace: y is nullptr (validated); the result is written back into c, which is the in/out buffer.
    auto aContig = l0op::Contiguous(params.a, executor);
    auto bContig = l0op::Contiguous(params.b, executor);
    auto cContig = l0op::Contiguous(params.c, executor);
    CHECK_RET(aContig != nullptr && bContig != nullptr && cContig != nullptr, ACLNN_ERR_INNER_NULLPTR);

    // Empty tensor: the output [..., m, n] has no element, nothing to do.
    const auto& aShape = params.a->GetViewShape();
    const auto& bShape = params.b->GetViewShape();
    const int64_t rank = aShape.GetDimNum();
    const int64_t m = aShape.GetDim(rank - 2);
    const int64_t n = params.transposeB ? bShape.GetDim(rank - 2) : bShape.GetDim(rank - 1);
    if (m == 0 || n == 0 || batch == 0) {
        return ACLNN_SUCCESS;
    }

    if (alpha == 0.0F) {
        // A_sym @ B is the zero matrix: the result is beta * C (written back into c).
        if (beta != 0.0F) {
            auto scaled = l0op::Muls(cContig, beta, executor);
            CHECK_RET(scaled != nullptr, ACLNN_ERR_INNER_NULLPTR);
            CHECK_RET(l0op::ViewCopy(scaled, params.c, executor) != nullptr, ACLNN_ERR_INNER_NULLPTR);
        } else {
            // beta == 0: C is not read (NaN/Inf in C must not propagate).
            auto zeros = l0op::ZerosLike(cContig, executor);
            CHECK_RET(zeros != nullptr, ACLNN_ERR_INNER_NULLPTR);
            CHECK_RET(l0op::ViewCopy(zeros, params.c, executor) != nullptr, ACLNN_ERR_INNER_NULLPTR);
        }
        return ACLNN_SUCCESS;
    }

    // fp32 inplace runs HF32 (cubeMathType 1/3); 16-bit keeps the original keep-dtype (0) path.
    const int8_t inplaceCubeMath = (params.a->GetDataType() == DataType::DT_FLOAT) ? params.cubeMathType : 0;
    // isInplace=true routes to the InplaceGemmSymm op; the result is written back into C in place.
    auto inplaceResult = l0op::InplaceGemmSymm(aContig, bContig, cContig, cContig, alpha, beta, params.transposeA,
                                               params.transposeB, ResolveFillMode(params.fillMode, true),
                                               ResolveSide(params.side, true), inplaceCubeMath, executor);
    CHECK_RET(inplaceResult != nullptr, ACLNN_ERR_INNER_NULLPTR);
    CHECK_RET(l0op::ViewCopy(inplaceResult, params.c, executor) != nullptr, ACLNN_ERR_INNER_NULLPTR);
    return ACLNN_SUCCESS;
}

aclnnStatus BuildGraph(const GemmSymmParams& params, aclOpExecutor* executor)
{
    SymmMode mode = params.isInplace ? SymmMode::INPLACE : SymmMode::NON_INPLACE;
    int64_t inplaceBatch = 1;
    auto ret = CheckParams(params, mode, &inplaceBatch);
    if (ret != ACLNN_SUCCESS) {
        return ret;
    }
    const float alpha = ReadScale(params.alphaOptional, kDefaultScale);
    const float beta = ReadScale(params.betaOptional, kDefaultScale);
    if (mode == SymmMode::INPLACE) {
        return BuildInplaceGraph(params, alpha, beta, inplaceBatch, executor);
    }
    return BuildNonInplaceGraph(params, alpha, beta, executor);
}
} // namespace

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnGemmSymmGetWorkspaceSize(const aclTensor* a, const aclTensor* b, const aclTensor* c, aclTensor* y,
                                          const aclScalar* alphaOptional, const aclScalar* betaOptional,
                                          bool transposeA, bool transposeB, bool isInplace, const char* fillMode,
                                          const char* side, int8_t cubeMathType, uint64_t* workspaceSize,
                                          aclOpExecutor** executor)
{
    L2_DFX_PHASE_1(aclnnGemmSymm, DFX_IN(a, b, c, alphaOptional, betaOptional, cubeMathType), DFX_OUT(y));
    OP_CHECK_COMM_INPUT(workspaceSize, executor);
    auto uniqueExecutor = CREATE_EXECUTOR();
    CHECK_RET(uniqueExecutor.get() != nullptr, ACLNN_ERR_INNER_CREATE_EXECUTOR);
    auto ret = BuildGraph(GemmSymmParams{a, b, c, y, alphaOptional, betaOptional, transposeA, transposeB, isInplace,
                                         fillMode, side, cubeMathType},
                          uniqueExecutor.get());
    CHECK_RET(ret == ACLNN_SUCCESS, ret);
    *workspaceSize = uniqueExecutor->GetWorkspaceSize();
    uniqueExecutor.ReleaseTo(executor);
    return ACLNN_SUCCESS;
}

aclnnStatus aclnnGemmSymm(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor, aclrtStream stream)
{
    L2_DFX_PHASE_2(aclnnGemmSymm);
    return CommonOpExecutorRun(workspace, workspaceSize, executor, stream);
}

#ifdef __cplusplus
}
#endif
