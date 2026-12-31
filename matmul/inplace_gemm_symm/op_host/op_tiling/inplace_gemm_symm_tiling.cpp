/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "inplace_gemm_symm_tiling.h"

#include "register/op_impl_registry.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include "matmul/inplace_gemm_symm/op_kernel/arch35/inplace_gemm_symm_tiling_key.h"
#include "error_util.h"
#include "log/log.h"
#include "tiling/platform/platform_ascendc.h"
#include "matmul/common/op_host/math_util_nn.h"
#include "arch35/inplace_gemm_symm_tiling_strategy.h"
#include "arch35/inplace_gemm_symm_host_tiling_key.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_cfg.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_tiling_registry.h"
#include "matmul/mat_mul_v3/op_host/op_tiling/arch35/matmul_v3_tiling_helper.h"

namespace {
static constexpr uint32_t INDEX_A = 0;
static constexpr uint32_t INDEX_B = 1;
static constexpr uint32_t INDEX_C = 2;
static constexpr uint32_t INDEX_ATTR_ALPHA = 0;
static constexpr uint32_t INDEX_ATTR_BETA = 1;
static constexpr uint32_t INDEX_ATTR_TRANS_A = 2;
static constexpr uint32_t INDEX_ATTR_TRANS_B = 3;
static constexpr uint32_t INDEX_ATTR_SIDE = 5;
static constexpr uint32_t INDEX_ATTR_FILL_MODE = 6;
// Required attribute count: alpha..fill_mode are read by fixed index 0..6.
static constexpr size_t MIN_ATTR_NUM = static_cast<size_t>(INDEX_ATTR_FILL_MODE) + 1U;
static constexpr size_t MATRIX_RANK = 2;
static const char* SYMM_OP_NAME = "InplaceGemmSymm";
static constexpr uint64_t INT32_MAX_LIMIT = static_cast<uint64_t>(INT32_MAX);
static constexpr size_t MIN_SHAPE_DIM = 2;
static constexpr size_t MAX_SHAPE_DIM = 6;
// Keep the block edge fractal friendly for the dual-AIV fixpipe split.
static constexpr uint64_t SYMM_BLOCK_MIN = 32UL;
static const char* SIDE_LEFT = "left";
static const char* FILL_MODE_UP = "up";
static const char* FILL_MODE_LOW = "low";
} // namespace

namespace optiling {
namespace inplace_gemm_symm {

// ====== Extract phases ======

ge::graphStatus GemmSymmInplaceTiling::ExtractAttrs()
{
    auto attrs = context_->GetAttrs();
    OP_TILING_CHECK(attrs == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "attrs is null."),
                    return ge::GRAPH_FAILED);
    // Judge the attribute count before fetching them by fixed index.
    const std::string attrReason = "expected at least " + std::to_string(MIN_ATTR_NUM) + " attributes but got " +
                                   std::to_string(attrs->GetAttrNum());
    OP_TILING_CHECK(attrs->GetAttrNum() < MIN_ATTR_NUM,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "attrs", attrReason.c_str()),
                    return ge::GRAPH_FAILED);

    const auto* inDescA = context_->GetInputDesc(INDEX_A);
    OP_TILING_CHECK(inDescA == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "a input desc is null."),
                    return ge::GRAPH_FAILED);

    const auto* alpha = attrs->GetAttrPointer<float>(INDEX_ATTR_ALPHA);
    alpha_ = (alpha != nullptr) ? *alpha : 1.0F;
    const auto* beta = attrs->GetAttrPointer<float>(INDEX_ATTR_BETA);
    beta_ = (beta != nullptr) ? *beta : 1.0F;

    const bool* transA = attrs->GetAttrPointer<bool>(INDEX_ATTR_TRANS_A);
    transA_ = (transA != nullptr) ? *transA : false;
    const bool* transB = attrs->GetAttrPointer<bool>(INDEX_ATTR_TRANS_B);
    transB_ = (transB != nullptr) ? *transB : false;

    const char* side = attrs->GetAttrPointer<char>(INDEX_ATTR_SIDE);
    side_ = (side != nullptr) ? std::string(side) : std::string(SIDE_LEFT);

    const char* fillMode = attrs->GetAttrPointer<char>(INDEX_ATTR_FILL_MODE);
    fillMode_ = (fillMode != nullptr) ? std::string(fillMode) : std::string(FILL_MODE_UP);

    aType_ = inDescA->GetDataType();
    dtypeSize_ = ge::GetSizeByDataType(aType_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemmSymmInplaceTiling::ExtractShape()
{
    const auto* aTensorShape = context_->GetInputShape(INDEX_A);
    const auto* bTensorShape = context_->GetInputShape(INDEX_B);
    const auto* cTensorShape = context_->GetInputShape(INDEX_C);
    OP_TILING_CHECK(aTensorShape == nullptr || bTensorShape == nullptr || cTensorShape == nullptr,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "a/b/c input shape is null."),
                    return ge::GRAPH_FAILED);
    const gert::Shape& aShape = aTensorShape->GetOriginShape();
    const gert::Shape& bShape = bTensorShape->GetOriginShape();
    const gert::Shape& cShape = cTensorShape->GetOriginShape();
    const size_t aDimNum = aShape.GetDimNum();
    const size_t bDimNum = bShape.GetDimNum();
    const size_t cDimNum = cShape.GetDimNum();
    const std::string dimsAC = "a=" + std::to_string(aDimNum) + "D, c=" + std::to_string(cDimNum) + "D";
    OP_TILING_CHECK(aDimNum != cDimNum,
                    OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(context_->GetNodeName(), "a,c", dimsAC.c_str(),
                                                              "the shape dims of a and c must be the same"),
                    return ge::GRAPH_FAILED);
    const std::string dimsAB = "a=" + std::to_string(aDimNum) + "D, b=" + std::to_string(bDimNum) + "D";
    OP_TILING_CHECK(aDimNum < MIN_SHAPE_DIM || aDimNum > MAX_SHAPE_DIM || aDimNum != bDimNum,
                    OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
                        context_->GetNodeName(), "a,b", dimsAB.c_str(),
                        "the shape dims of a and b must be the same and within the range [2, 6]"),
                    return ge::GRAPH_FAILED);
    // side = "left": a is [..., m, m] (symmetric), b is [..., m, n], c/y is
    // the dense [..., m, n].
    const int64_t mDim = aShape.GetDim(aDimNum - MATRIX_RANK);
    const int64_t nDim = transB_ ? bShape.GetDim(bDimNum - MATRIX_RANK) : bShape.GetDim(bDimNum - 1);
    const std::string mn = "m=" + std::to_string(mDim) + ", n=" + std::to_string(nDim);
    OP_TILING_CHECK(mDim < 0 || nDim < 0,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "m,n", mn.c_str(),
                                                          "the m/n axes must be non-negative"),
                    return ge::GRAPH_FAILED);
    m_ = static_cast<uint64_t>(mDim);
    n_ = static_cast<uint64_t>(nDim);
    batch_ = 1UL;
    for (size_t i = 0; i + MATRIX_RANK < aDimNum; ++i) {
        const int64_t batchDim = aShape.GetDim(i);
        const std::string axis = "axis " + std::to_string(i) + " = " + std::to_string(batchDim);
        const std::string axisReason = "the batch axes of a must be non-negative and within [0, INT32_MAX], got " +
                                       axis;
        OP_TILING_CHECK(batchDim < 0 || static_cast<uint64_t>(batchDim) > INT32_MAX_LIMIT,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "a",
                                                              Ops::Base::ToString(aShape).c_str(), axisReason.c_str()),
                        return ge::GRAPH_FAILED);
        const uint64_t dimValue = static_cast<uint64_t>(batchDim);
        const std::string prodReason = "the product of the batch axes must be within [0, INT32_MAX], got " + axis;
        OP_TILING_CHECK(dimValue != 0UL && batch_ > INT32_MAX_LIMIT / dimValue,
                        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "a",
                                                              Ops::Base::ToString(aShape).c_str(), prodReason.c_str()),
                        return ge::GRAPH_FAILED);
        batch_ *= dimValue;
    }
    return ge::GRAPH_SUCCESS;
}

// ====== Validate phases ======

ge::graphStatus GemmSymmInplaceTiling::ValidateDtype() const
{
    const auto* bDesc = context_->GetInputDesc(INDEX_B);
    const auto* cDesc = context_->GetInputDesc(INDEX_C);
    const auto* yDesc = context_->GetOutputDesc(0);
    OP_TILING_CHECK(bDesc == nullptr || cDesc == nullptr || yDesc == nullptr,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "b/c/y desc is null."), return ge::GRAPH_FAILED);
    const ge::DataType bType = bDesc->GetDataType();
    const ge::DataType cType = cDesc->GetDataType();
    const ge::DataType outType = yDesc->GetDataType();
    const std::string actual = "a=" + Ops::Base::ToString(aType_) + ", b=" + Ops::Base::ToString(bType) +
                               ", c=" + Ops::Base::ToString(cType) + ", out=" + Ops::Base::ToString(outType);
    OP_TILING_CHECK(
        (aType_ != ge::DT_FLOAT16 && aType_ != ge::DT_BF16 && aType_ != ge::DT_FLOAT) || bType != aType_ ||
            outType != aType_ || cType != aType_,
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), "a,b,c,y", actual.c_str(),
                                               "a, b, c and y must use the same dtype (FLOAT16/BF16/FLOAT)"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemmSymmInplaceTiling::ValidateFormat() const
{
    const auto* aDesc = context_->GetInputDesc(INDEX_A);
    const auto* bDesc = context_->GetInputDesc(INDEX_B);
    const auto* cDesc = context_->GetInputDesc(INDEX_C);
    const auto* yDesc = context_->GetOutputDesc(0);
    OP_TILING_CHECK(aDesc == nullptr || bDesc == nullptr || cDesc == nullptr || yDesc == nullptr,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "a/b/c/y desc is null."), return ge::GRAPH_FAILED);
    const auto aFormat = ge::GetPrimaryFormat(aDesc->GetStorageFormat());
    const auto bFormat = ge::GetPrimaryFormat(bDesc->GetStorageFormat());
    const auto cFormat = ge::GetPrimaryFormat(cDesc->GetStorageFormat());
    const auto outFormat = ge::GetPrimaryFormat(yDesc->GetStorageFormat());
    const std::string actual = "a=" + std::to_string(static_cast<int32_t>(aFormat)) +
                               ", b=" + std::to_string(static_cast<int32_t>(bFormat)) +
                               ", c=" + std::to_string(static_cast<int32_t>(cFormat)) +
                               ", out=" + std::to_string(static_cast<int32_t>(outFormat));
    OP_TILING_CHECK(
        aFormat != ge::FORMAT_ND || bFormat != ge::FORMAT_ND || cFormat != ge::FORMAT_ND || outFormat != ge::FORMAT_ND,
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(context_->GetNodeName(), "a,b,c,y", actual.c_str(),
                                                "a, b, c and y only support ND format"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemmSymmInplaceTiling::ValidateShape() const
{
    const auto* aTensorShape = context_->GetInputShape(INDEX_A);
    const auto* bTensorShape = context_->GetInputShape(INDEX_B);
    const auto* cTensorShape = context_->GetInputShape(INDEX_C);
    const auto* yTensorShape = context_->GetOutputShape(0);
    OP_TILING_CHECK(
        aTensorShape == nullptr || bTensorShape == nullptr || cTensorShape == nullptr || yTensorShape == nullptr,
        CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "a/b/c/y shape is null."), return ge::GRAPH_FAILED);
    const gert::Shape& aShape = aTensorShape->GetOriginShape();
    const gert::Shape& bShape = bTensorShape->GetOriginShape();
    const gert::Shape& cShape = cTensorShape->GetOriginShape();
    const gert::Shape& yShape = yTensorShape->GetOriginShape();
    const size_t aDimNum = aShape.GetDimNum();
    const size_t yDimNum = yShape.GetDimNum();
    const std::string dimsAY = "a=" + std::to_string(aDimNum) + "D, y=" + std::to_string(yDimNum) + "D";
    OP_TILING_CHECK(yDimNum != aDimNum,
                    OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(context_->GetNodeName(), "a,y", dimsAY.c_str(),
                                                              "the shape dims of a and y must be the same"),
                    return ge::GRAPH_FAILED);
    // a must be the square [..., m, m]; b, c and y must be [..., m, n] with the
    // batch axes matching a (the dense update does not support broadcast).
    const std::string aShapeStr = Ops::Base::ToString(aShape);
    const std::string bShapeStr = Ops::Base::ToString(bShape);
    const std::string cShapeStr = Ops::Base::ToString(cShape);
    const std::string yShapeStr = Ops::Base::ToString(yShape);
    OP_TILING_CHECK(static_cast<uint64_t>(aShape[aDimNum - 1]) != m_,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        context_->GetNodeName(), "a", aShapeStr.c_str(),
                        ("a must be the square matrix [..., m, m], got m=" + std::to_string(m_)).c_str()),
                    return ge::GRAPH_FAILED);
    const uint64_t bRow = static_cast<uint64_t>(bShape[aDimNum - MATRIX_RANK]);
    const uint64_t bCol = static_cast<uint64_t>(bShape[aDimNum - 1]);
    const bool bOk = transB_ ? (bRow == n_ && bCol == m_) : (bRow == m_ && bCol == n_);
    const std::string byShapes = "b=" + bShapeStr + ", y=" + yShapeStr;
    OP_TILING_CHECK(!bOk || static_cast<uint64_t>(yShape[aDimNum - MATRIX_RANK]) != m_ ||
                        static_cast<uint64_t>(yShape[aDimNum - 1]) != n_,
                    OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                        context_->GetNodeName(), "b,y", byShapes.c_str(),
                        ("b must be [..., m, n] (or [..., n, m] when transposeB) and y [..., m, n], got m=" +
                         std::to_string(m_) + ", n=" + std::to_string(n_))
                            .c_str()),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(
        static_cast<uint64_t>(cShape[aDimNum - MATRIX_RANK]) != m_ || static_cast<uint64_t>(cShape[aDimNum - 1]) != n_,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
            context_->GetNodeName(), "c", cShapeStr.c_str(),
            ("c must be [..., m, n], got m=" + std::to_string(m_) + ", n=" + std::to_string(n_)).c_str()),
        return ge::GRAPH_FAILED);
    for (size_t i = 0; i + MATRIX_RANK < aDimNum; ++i) {
        const std::string batchShapes = "a=" + aShapeStr + ", b=" + bShapeStr + ", c=" + cShapeStr + ", y=" + yShapeStr;
        OP_TILING_CHECK(aShape.GetDim(i) != bShape.GetDim(i) || aShape.GetDim(i) != yShape.GetDim(i) ||
                            aShape.GetDim(i) != cShape.GetDim(i),
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                            context_->GetNodeName(), "a,b,c,y", batchShapes.c_str(),
                            "the leading axes of a, b, c and y must be the same, the dense update does not "
                            "support broadcast"),
                        return ge::GRAPH_FAILED);
    }
    auto isValidDimValue = [](uint64_t dim) -> bool { return dim <= INT32_MAX_LIMIT; };
    const std::string allShapes = "a=" + aShapeStr + ", b=" + bShapeStr + ", c=" + cShapeStr + ", y=" + yShapeStr;
    OP_TILING_CHECK(!isValidDimValue(m_) || !isValidDimValue(n_) || !isValidDimValue(batch_),
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                        context_->GetNodeName(), "a,b,c,y", allShapes.c_str(),
                        ("m, n and the product of the batch axes must be within the range [0, INT32_MAX], got m=" +
                         std::to_string(m_) + ", n=" + std::to_string(n_) + ", batch=" + std::to_string(batch_))
                            .c_str()),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemmSymmInplaceTiling::ValidateAttrs() const
{
    // side: only the cublas symm side = 'L' composition (A_sym @ B) is
    // implemented; side = 'R' (B @ A_sym) is reserved.
    OP_TILING_CHECK(side_ != SIDE_LEFT,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "side", side_.c_str(),
                                                          "side only supports \"left\" currently; \"right\" is "
                                                          "temporarily not supported"),
                    return ge::GRAPH_FAILED);
    // fill_mode: which triangle of a carries the valid data (cublas uplo).
    OP_TILING_CHECK(fillMode_ != FILL_MODE_UP && fillMode_ != FILL_MODE_LOW,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "fill_mode", fillMode_.c_str(),
                                                          "fill_mode must be one of \"up\"/\"low\""),
                    return ge::GRAPH_FAILED);
    // transpose_a is a no-op here (A symmetric); transpose_b is honored via the
    // tiling-key TRANS_B and the B LayoutB (DN) view. No rejection.
    return ge::GRAPH_SUCCESS;
}

// ====== GetShapeAttrsInfo: orchestrates extract + validate phases ======

ge::graphStatus GemmSymmInplaceTiling::GetShapeAttrsInfo()
{
    OP_TILING_CHECK(ExtractAttrs() != ge::GRAPH_SUCCESS,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "extract attrs failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(ExtractShape() != ge::GRAPH_SUCCESS,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "extract shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(ValidateDtype() != ge::GRAPH_SUCCESS,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "validate dtype failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(ValidateFormat() != ge::GRAPH_SUCCESS,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "validate format failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(ValidateShape() != ge::GRAPH_SUCCESS,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "validate shape failed."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(ValidateAttrs() != ge::GRAPH_SUCCESS,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "validate attrs failed."), return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

namespace {
class GemmSymmTilingResultCfg : public optiling::MatMulTilingCfg {
public:
    GemmSymmTilingResultCfg(const void* compileInfo, const void* args) : MatMulTilingCfg(true, compileInfo, args) {}
    ge::graphStatus Update(const optiling::TilingResult& result) override
    {
        result_ = result;
        return ge::GRAPH_SUCCESS;
    }
    const optiling::TilingResult& GetResult() const { return result_; }

private:
    optiling::TilingResult result_{};
};
} // namespace

ge::graphStatus GemmSymmInplaceTiling::BuildMatmulArgs()
{
    const auto* yDesc = context_->GetOutputDesc(0);
    const auto* cDesc = context_->GetInputDesc(INDEX_C);
    OP_TILING_CHECK(yDesc == nullptr || cDesc == nullptr,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "y/c desc is null."), return ge::GRAPH_FAILED);
    // Map symm (C = A_sym(m,m) @ B(m,n)) onto the matmul arg model: M=m, K=m, N=n.
    mmArgs_ = {};
    mmArgs_.opName = SYMM_OP_NAME;
    mmArgs_.aType = aType_;
    mmArgs_.bType = aType_;
    mmArgs_.cType = yDesc->GetDataType();
    mmArgs_.x3Type = cDesc->GetDataType();
    mmArgs_.aDtypeSize = dtypeSize_;
    mmArgs_.bDtypeSize = dtypeSize_;
    mmArgs_.mValue = m_;
    mmArgs_.kValue = m_; // reduction axis == A's symmetric axis
    mmArgs_.nValue = n_;
    mmArgs_.isATrans = false;
    mmArgs_.isBTrans = false;
    mmArgs_.hasBias = false;
    mmArgs_.batchX3 = batch_;
    mmBatchInfo_ = {};
    mmBatchInfo_.batchA3 = batch_;
    mmBatchInfo_.batchB3 = batch_;
    mmBatchInfo_.batchC3 = batch_;
    mmBatchInfo_.batchA = batch_;
    mmBatchInfo_.batchB = batch_;
    mmBatchInfo_.batchC = batch_;
    mmArgs_.batchInfo = &mmBatchInfo_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemmSymmInplaceTiling::RunBasicTilingByStrategy()
{
    GemmSymmTilingResultCfg cfg(&mmCompileInfo_, &mmArgs_);
    MMRegisterCfg registerCfg{SYMM_OP_NAME, mmCompileInfo_.npuArch,
                              strategy::GetGemmSymmPriorities(mmCompileInfo_.npuArch)};
    const ge::graphStatus ret = MMTilingRegistry::GetInstance().DoTilingImpl(context_, cfg, registerCfg);
    OP_TILING_CHECK(ret != ge::GRAPH_SUCCESS,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "the GemmSymm basic tiling strategy failed, ret=%d.",
                                          static_cast<int32_t>(ret)),
                    return ge::GRAPH_FAILED);
    const TilingResult& result = cfg.GetResult();
    OP_TILING_CHECK(result.tilingData == nullptr || result.tilingDataSize != sizeof(BatchMatMulV3BasicTilingData),
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "unexpected basic tiling data size."),
                    return ge::GRAPH_FAILED);
    bmmTiling_ = *static_cast<const BatchMatMulV3BasicTilingData*>(result.tilingData.get());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemmSymmInplaceTiling::InitPlatformInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_TILING_CHECK(platformInfo == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "platformInfo is null."),
                    return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    // Gate on the npu arch (not the soc string): DAV_3510 and DAV_9201/9202 only.
    const auto npuArch = ascendcPlatform.GetCurNpuArch();
    const bool isDav3510 = (npuArch == NpuArch::DAV_3510);
    const bool isDav920x = (npuArch == NpuArch::DAV_9201 || npuArch == NpuArch::DAV_9202);
    OP_TILING_CHECK(!isDav3510 && !isDav920x,
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "platform",
                                                          std::to_string(static_cast<int32_t>(npuArch)).c_str(),
                                                          "GemmSymm inplace only supports DAV_3510/DAV_9201/DAV_9202"),
                    return ge::GRAPH_FAILED);
    aicNum_ = ascendcPlatform.GetCoreNumAic();
    aivNum_ = ascendcPlatform.GetCoreNumAiv();
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, l1Size_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, l0aSize_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, l0bSize_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, l0cSize_);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);

    mmCompileInfo_ = {};
    mmCompileInfo_.aicNum = aicNum_;
    mmCompileInfo_.aivNum = aivNum_;
    mmCompileInfo_.npuArch = npuArch;
    mmCompileInfo_.socVersion = ascendcPlatform.GetSocVersion();
    mmCompileInfo_.l1Size = l1Size_;
    mmCompileInfo_.l0ASize = l0aSize_;
    mmCompileInfo_.l0BSize = l0bSize_;
    mmCompileInfo_.l0CSize = l0cSize_;
    mmCompileInfo_.ubSize = ubSize_;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, mmCompileInfo_.l2Size);
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::BT, mmCompileInfo_.btSize);

    const uint64_t aivPerAic = matmul_v3_advanced::MatMulV3TilingHelper::GetAivToAicRatio(mmCompileInfo_);
    OP_TILING_CHECK(aicNum_ == 0UL || aivNum_ != aicNum_ * aivPerAic,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(),
                                          "GemmSymm requires aicNum:aivNum = 1:%lu (MIX), aicNum=%lu, aivNum=%lu.",
                                          aivPerAic, aicNum_, aivNum_),
                    return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemmSymmInplaceTiling::SelectBaseBlock(uint64_t& baseM, uint64_t& baseN, uint64_t& baseK)
{
    baseM = SYMM_BLOCK_MIN;
    baseN = SYMM_BLOCK_MIN;
    baseK = SYMM_BLOCK_MIN;
    if (m_ == 0UL || n_ == 0UL || batch_ == 0UL) {
        return ge::GRAPH_SUCCESS;
    }
    // Reuse the BatchMatMulV3 ASW basic tiling (M=m, K=m, N=n). The A-side L1
    // image stays square (mL1 == kL1 == baseM == block) for the symmetric
    // reconstruction, but the L0 baseK is independent: large M uses a thin
    // baseK (baseK < baseM, inner kL0 split) while small/medium M keeps
    // baseK == block. baseN / nL1 keep the dense output N chunk, so the N grid
    // is ceil(n / baseN), not ceil(n / block).
    OP_TILING_CHECK(BuildMatmulArgs() != ge::GRAPH_SUCCESS,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "build matmul args failed."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(RunBasicTilingByStrategy() != ge::GRAPH_SUCCESS,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "run basic tiling by strategy failed."),
                    return ge::GRAPH_FAILED);
    baseM = bmmTiling_.matMulTilingData.baseM;
    baseN = bmmTiling_.matMulTilingData.baseN;
    baseK = bmmTiling_.matMulTilingData.baseK;
    return ge::GRAPH_SUCCESS;
}

uint64_t GemmSymmInplaceTiling::ComputePairsPerCore(uint64_t slots, uint64_t usedCoreNum, uint64_t nBlocks,
                                                    uint64_t tpc) const
{
    uint64_t pairsPerCore = 1UL;
    for (uint64_t c = 0; c < usedCoreNum; ++c) {
        const uint64_t s = c * tpc;
        if (s >= slots) {
            break;
        }
        const uint64_t e = std::min(s + tpc, slots) - 1UL;
        const uint64_t cnt = (e / nBlocks) - (s / nBlocks) + 1UL;
        pairsPerCore = std::max(pairsPerCore, cnt);
    }
    return pairsPerCore;
}

ge::graphStatus GemmSymmInplaceTiling::FillTilingData(uint64_t baseM, uint64_t baseN, uint64_t baseK)
{
    const uint64_t block = baseM;
    const uint64_t mBlocks = ops::CeilDiv(m_, baseM);
    const uint64_t nBlocks = ops::CeilDiv(n_, baseN);
    const uint64_t slotsPerBatch = mBlocks * nBlocks;
    const uint64_t batchFactor = std::max<uint64_t>(batch_, 1UL);
    OP_TILING_CHECK(slotsPerBatch > std::numeric_limits<uint64_t>::max() / batchFactor,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(),
                                          "the work item count overflows uint64: mBlocks=%lu, nBlocks=%lu, "
                                          "batch=%lu.",
                                          mBlocks, nBlocks, batch_),
                    return ge::GRAPH_FAILED);
    const uint64_t slots = slotsPerBatch * batchFactor;
    const uint64_t usedCoreNum = std::min(slots, aicNum_);
    // Contiguous work-item chunking: core c owns blockIdx in
    // [c * tpc, min((c + 1) * tpc, slots)). Because the linear index is
    // (batch * mBlocks + mBlock) * nBlocks + nBlock, one core then only needs
    // the diagonal images of the (batch, mBlock) pairs inside its own chunk,
    // which is what makes the core-local diagonal scheme workspace-bounded.
    const uint64_t tpc = usedCoreNum == 0UL ? 0UL : (slots + usedCoreNum - 1UL) / usedCoreNum;
    const uint64_t pairsPerCore = ComputePairsPerCore(slots, usedCoreNum, nBlocks, tpc);
    OP_LOGI("GemmSymm",
            "inplace tiling: m=%lu n=%lu batch=%lu block=%lu -> mBlocks=%lu nBlocks=%lu slots=%lu usedCoreNum=%lu "
            "tpc=%lu pairsPerCore=%lu.",
            m_, n_, batch_, block, mBlocks, nBlocks, slots, usedCoreNum, tpc, pairsPerCore);

    // 空张量 no-op：n == 0 或 batch == 0 时输出无元素（与 aclnnGemmSymm 的空张量
    // 路径一致），工作项数为 0，kernel 各核在访问任何 GM 前直接返回。
    tilingData_ = {};
    tilingData_.usedCoreNum = static_cast<uint32_t>(std::max<uint64_t>(usedCoreNum, 1UL));
    tilingData_.m = static_cast<uint32_t>(m_);
    tilingData_.k = static_cast<uint32_t>(m_); // reduction axis == a's symmetric axis
    tilingData_.n = static_cast<uint32_t>(n_);
    tilingData_.batch = static_cast<uint32_t>(batch_);
    tilingData_.baseM = static_cast<uint32_t>(n_ == 0UL || batch_ == 0UL ? SYMM_BLOCK_MIN : block);
    tilingData_.baseN = static_cast<uint32_t>(baseN);
    tilingData_.baseK = static_cast<uint32_t>(baseK);
    pairsPerCore_ = pairsPerCore;
    tilingData_.alpha = alpha_;
    tilingData_.beta = beta_;
    // pairsPerCore is computed on host and forwarded to the kernel (it sizes the
    // core-local diagonal workspace slot stride; the kernel no longer recomputes it).
    tilingData_.pairsPerCore = static_cast<uint32_t>(pairsPerCore);
    // fp32 inplace is supported only in the HF32 cube mode (fp32 accumulate).
    tilingData_.isHf32 = (aType_ == ge::DT_FLOAT) ? 1U : 0U;
    const uint32_t fillCode = (fillMode_ == FILL_MODE_LOW) ? SYMM_TPL_FILL_MODE_LOW : SYMM_TPL_FILL_MODE_UP;
    context_->SetTilingKey(InplaceGemmSymmTilingKey()
                               .SetApiLevel(SYMM_API_LEVEL_TENSOR)
                               .SetTransA(false)
                               .SetTransB(transB_)
                               .SetFillMode(fillCode)
                               .SetSide(SYMM_TPL_SIDE_LEFT)
                               .GetTilingKey());
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemmSymmInplaceTiling::DoTiling()
{
    // Orchestrator: extract/validate the symm inputs, init the platform budgets,
    // resolve the symmetric base block, then persist the flat tiling data, tiling
    // key and block dim.
    OP_TILING_CHECK(context_ == nullptr, OP_LOGE("GemmSymm", "tiling context is null."), return ge::GRAPH_FAILED);
    OP_TILING_CHECK(GetShapeAttrsInfo() != ge::GRAPH_SUCCESS,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "GetShapeAttrsInfo failed."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(InitPlatformInfo() != ge::GRAPH_SUCCESS,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "init platform info failed."),
                    return ge::GRAPH_FAILED);
    uint64_t baseM = SYMM_BLOCK_MIN;
    uint64_t baseN = SYMM_BLOCK_MIN;
    uint64_t baseK = SYMM_BLOCK_MIN;
    OP_TILING_CHECK(SelectBaseBlock(baseM, baseN, baseK) != ge::GRAPH_SUCCESS,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "select base block failed."),
                    return ge::GRAPH_FAILED);
    OP_TILING_CHECK(FillTilingData(baseM, baseN, baseK) != ge::GRAPH_SUCCESS,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "fill tiling data failed."),
                    return ge::GRAPH_FAILED);
    return PostTiling();
}

ge::graphStatus GemmSymmInplaceTiling::PostTiling()
{
    const size_t sizeTilingData = sizeof(GemmSymmTilingData);
    OP_TILING_CHECK(sizeTilingData % sizeof(uint64_t) != 0,
                    OP_LOGE(context_->GetNodeName(), "tiling data size[%zu] is not aligned to 8.", sizeTilingData),
                    return ge::GRAPH_FAILED);
    auto* rawTilingData = context_->GetRawTilingData();
    OP_TILING_CHECK(rawTilingData == nullptr,
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "raw tiling data is null."),
                    return ge::GRAPH_FAILED);
    rawTilingData->SetDataSize(sizeTilingData);
    context_->SetBlockDim(tilingData_.usedCoreNum);

    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_TILING_CHECK(workspaces == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "workspaces is null."),
                    return ge::GRAPH_FAILED);
    // Workspace: core-local diagonal images. Each mix core builds only the
    // (batch, mBlock) diagonal blocks its own AIC consumes:
    //   usedCoreNum * pairsPerCore * block * block * dtype bytes.
    const uint64_t wsBlock = static_cast<uint64_t>(tilingData_.baseM);
    uint64_t wsBytes = 0UL;
    if (wsBlock != 0UL && m_ != 0UL && batch_ != 0UL) {
        const uint64_t wsCores = std::max<uint64_t>(tilingData_.usedCoreNum, 1UL);
        const uint64_t wsPairs = std::max<uint64_t>(pairsPerCore_, 1UL);
        const uint64_t blockElems = wsBlock * wsBlock;
        auto mulOk = [](uint64_t lhs, uint64_t rhs, uint64_t& out) -> bool {
            if (lhs != 0UL && rhs > std::numeric_limits<uint64_t>::max() / lhs) {
                return false;
            }
            out = lhs * rhs;
            return true;
        };
        uint64_t wsElems = 0UL;
        OP_TILING_CHECK(!mulOk(wsCores, wsPairs, wsElems) || !mulOk(wsElems, blockElems, wsElems) ||
                            !mulOk(wsElems, dtypeSize_, wsBytes),
                        CUBE_INNER_ERR_REPORT(context_->GetNodeName(),
                                              "the workspace byte size overflows uint64: cores=%lu, pairs=%lu, "
                                              "block=%lu, dtype=%lu.",
                                              wsCores, wsPairs, wsBlock, dtypeSize_),
                        return ge::GRAPH_FAILED);
    }
    constexpr uint64_t WS_ALIGN = 512UL;
    OP_TILING_CHECK(wsBytes > std::numeric_limits<uint64_t>::max() - (WS_ALIGN - 1UL),
                    CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "the aligned workspace size overflows uint64."),
                    return ge::GRAPH_FAILED);
    wsBytes = (wsBytes + WS_ALIGN - 1UL) / WS_ALIGN * WS_ALIGN;
    workspaces[0] = static_cast<size_t>(wsBytes);

    auto* tilingPtr = static_cast<GemmSymmTilingData*>(rawTilingData->GetData());
    OP_TILING_CHECK(tilingPtr == nullptr, CUBE_INNER_ERR_REPORT(context_->GetNodeName(), "tiling data ptr is null."),
                    return ge::GRAPH_FAILED);
    *tilingPtr = tilingData_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GemmSymmInplaceDoTiling(gert::TilingContext* context)
{
    OP_TILING_CHECK(context == nullptr, OP_LOGE("GemmSymm", "tiling context is null."), return ge::GRAPH_FAILED);
    GemmSymmInplaceTiling tiling(context);
    return tiling.DoTiling();
}

} // namespace inplace_gemm_symm
} // namespace optiling

namespace optiling {
struct InplaceGemmSymmCompileInfo {};

static ge::graphStatus InplaceGemmSymmTilingFunc(gert::TilingContext* context)
{
    return inplace_gemm_symm::GemmSymmInplaceDoTiling(context);
}

static ge::graphStatus TilingParseForInplaceGemmSymm(gert::TilingParseContext* context)
{
    if (context == nullptr || context->GetCompiledInfo<InplaceGemmSymmCompileInfo>() == nullptr) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(InplaceGemmSymm)
    .Tiling(InplaceGemmSymmTilingFunc)
    .TilingParse<InplaceGemmSymmCompileInfo>(TilingParseForInplaceGemmSymm);
} // namespace optiling
