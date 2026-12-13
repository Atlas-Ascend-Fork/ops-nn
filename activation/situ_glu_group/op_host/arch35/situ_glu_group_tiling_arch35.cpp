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
 * \file situ_glu_group_tiling_arch35.cpp
 * \brief Tiling implementation for SituGluGroup Arch35 (Ascend 950/350/960), with optional weight / group_index.
 * Tiling structure mirrors SwigluGroup.
 */

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <string>
#include <vector>
#include <graph/utils/type_utils.h>
#include "base/err_msg.h"
#include "activation/situ_glu_group/op_kernel/arch35/situ_glu_group_tiling_key.h"
#include "situ_glu_group_tiling_arch35.h"
#include "util/shape_util.h"

using namespace ge;
namespace optiling {
namespace {
constexpr int64_t X_INDEX = 0;
constexpr int64_t WEIGHT_INDEX = 1;
constexpr int64_t GROUP_INDEX_INDEX = 2;
constexpr int64_t Y_INDEX = 0;
constexpr int64_t DIM_ATTR_INDEX = 0;
constexpr int64_t BETA_ATTR_INDEX = 1;
constexpr int64_t LINEAR_BETA_ATTR_INDEX = 2;
constexpr int64_t ACTIVATE_LEFT_ATTR_INDEX = 3;
constexpr int64_t GROUP_LIST_TYPE_ATTR_INDEX = 4;

constexpr int64_t BLOCK_SIZE = 32;
constexpr int64_t GLU_SPLIT_FACTOR = 2;
// FP32 vector length on arch35 (one full vector register).
constexpr int64_t VECTOR_LANES_FP32 = 64;
// Halving step of the row-factor binary search. Kept separate from GLU_SPLIT_FACTOR (the GLU split factor)
// so the two semantics can evolve independently.
constexpr int64_t BISECT_HALF = 2;
constexpr int64_t DOUBLE_BUFFER = 2;
constexpr int64_t B16_BYTES = 2;
constexpr int64_t B32_BYTES = 4;
constexpr int64_t B32_ALIGN_NUM = BLOCK_SIZE / B32_BYTES;
// Arch35 (Ascend 950/350) cacheline size is 512B. Split d-factor by one cacheline so each chunk is cacheline
// aligned; the element count per cacheline depends on the x dtype size.
constexpr int64_t ASCEND950_CACHE_LINE_BYTES = 512;
// The group_index groupIndexFactor is aligned down to this many elements (16 * 8B = 128B).
constexpr int64_t GROUP_INDEX_ALIGN_ELEMS = 16;
// The VF tail chunk is loaded with a full vector-length LoadAlign (not masked), which may read up
// to (VL - 1) elements past the aligned row end. Keep a small reserve so the last buffer can never
// over-read past UB, and leave headroom for any framework/stack usage.
constexpr uint64_t UB_RESERVE_BYTES = 8 * 1024;
constexpr size_t MAX_DIM_NUM = 8;
// Initial split factor used when shrinking groupIndexFactor: halving starts from 2 chunks.
constexpr int64_t MIN_GROUP_INDEX_SPLIT_FACTOR = 2;
// Number of per-row UB buffers used by the kernel: gate + up + y.
constexpr int64_t UB_BUFFER_NUM = 3;

constexpr float BETA_DEFAULT = 1.0f;
constexpr float LINEAR_BETA_DEFAULT = 0.0f;

constexpr int64_t INT64_MAX_VALUE = std::numeric_limits<int64_t>::max();
constexpr int64_t UINT32_MAX_VALUE = std::numeric_limits<uint32_t>::max();
// The group_index count-mode sum is accumulated in int64 vector registers (256B / 8B = 32 lanes)
// and the kernel saturates every lane at bs before the cross-lane reduction, so the widest
// intermediate is 32 * bs. Keep that representable; 2 * lanes leaves margin for the saturating add.
constexpr int64_t GROUP_INDEX_VF_LANES = 32;
constexpr int64_t MAX_GROUP_INDEX_BS = INT64_MAX_VALUE / (2 * GROUP_INDEX_VF_LANES);

// The Tiling layer is the only layer that observes these platform facts, so it owns the
// single formal first report instead of only writing a PLOG. EZ1008 is Execution_Error
// ("Failed to execute operator %s. Reason: %s."), which matches a failed tiling execution.
void ReportTilingFailure(const char* opNodeName, const char* failReason)
{
    REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                              (std::vector<const char*>{opNodeName, failReason}));
}

// Overflow-checked arithmetic. Signed overflow is undefined behavior, and a post-multiply sign
// check is not a valid overflow guard (a wrapped product can land on a positive value), so every
// shape-product / UB-size multiplication is guarded *before* the multiply.
bool MulOverflow(int64_t lhs, int64_t rhs, int64_t& result) { return __builtin_mul_overflow(lhs, rhs, &result); }
bool AddOverflow(int64_t lhs, int64_t rhs, int64_t& result) { return __builtin_add_overflow(lhs, rhs, &result); }

// Saturating variants used by the UB-budget math: on overflow they return INT64_MAX, which makes
// the following "<= ubSize_" comparison fail safe (treat the tile as too large) instead of wrapping.
int64_t SaturatingMul(int64_t lhs, int64_t rhs)
{
    int64_t result = 0;
    if (MulOverflow(lhs, rhs, result)) {
        return INT64_MAX_VALUE;
    }
    return result;
}
int64_t SaturatingAdd(int64_t lhs, int64_t rhs)
{
    int64_t result = 0;
    if (AddOverflow(lhs, rhs, result)) {
        return INT64_MAX_VALUE;
    }
    return result;
}

int64_t CeilDiv(int64_t dividend, int64_t divisor)
{
    if (divisor <= 0) {
        return dividend;
    }
    int64_t ceilSum = 0;
    if (AddOverflow(dividend, divisor - 1, ceilSum)) {
        return INT64_MAX_VALUE;
    }
    return ceilSum / divisor;
}
int64_t DownAlign(int64_t dividend, int64_t divisor)
{
    if (divisor <= 0) {
        return dividend;
    }
    return (dividend / divisor) * divisor;
}
int64_t RoundUp(int64_t dividend, int64_t divisor) { return SaturatingMul(CeilDiv(dividend, divisor), divisor); }

// Returns false when lhs dimLen is negative or the element-count product overflows int64.
bool ShapeElementNum(const gert::Shape& shapeIn, int64_t& elemCount)
{
    elemCount = 1;
    for (size_t axisIdx = 0; axisIdx < shapeIn.GetDimNum(); axisIdx++) {
        int64_t dimLen = shapeIn.GetDim(axisIdx);
        if (dimLen < 0 || MulOverflow(elemCount, dimLen, elemCount)) {
            return false;
        }
    }
    return true;
}

class SituGluGroupArch35Tiling {
public:
    explicit SituGluGroupArch35Tiling(gert::TilingContext* context) : context_(context) {}

    ge::graphStatus Init();
    ge::graphStatus DoTiling();

private:
    gert::TilingContext* context_ = nullptr;
    SituGluGroupTilingData tilingData_;

private:
    ge::graphStatus GetPlatformInfo();
    ge::graphStatus GetShapeAttrsInfo();
    ge::graphStatus CheckWeightInfo();
    ge::graphStatus CheckGroupIndexInfo();
    ge::graphStatus CheckOutputInfo();
    ge::graphStatus CalcGroupIndexTiling();
    ge::graphStatus CalcOpTiling();
    void InitCoreTiling();
    void SetFullDTiling();
    void SetSplitDTiling();
    int64_t AddWeightSize(int64_t totalSize, int64_t rowFactor) const;
    int64_t CalcTotalSize(int64_t rowFactor, int64_t dFactor) const;
    void CalcDAndRowFactorTiling(int64_t rowsPerTile, int64_t dStep);
    void SetZeroWorkloadTiling();
    void FillTilingData();
    void PrintTilingInfo();

    uint64_t coreNum_ = 0;
    uint64_t ubSize_ = 0;
    int64_t libApiWorkSpaceSize_ = 0;
    uint64_t usedCoreNums_ = 0;
    int64_t xDims_ = 0;
    int64_t cutDim_ = 0;
    int64_t cutDimSize_ = 0;
    int64_t bs_ = 1;
    int64_t d_ = 1;
    int64_t splitD_ = 0;
    int64_t xElemSize_ = B16_BYTES;
    ge::DataType xDtype_ = ge::DT_FLOAT;
    float beta_ = BETA_DEFAULT;
    float linearBeta_ = LINEAR_BETA_DEFAULT;
    int64_t activateLeft_ = 1;
    int64_t groupListType_ = 0;
    bool hasWeight_ = false;
    bool hasGroupIndex_ = false;
    int64_t groupIndexElemNum_ = 0;
    int64_t groupIndexLoop_ = 0;
    int64_t groupIndexFactor_ = 0;
    int64_t tailGroupIndexFactor_ = 0;
    int64_t rowOfFormerBlock_ = 0;
    int64_t rowFactor_ = 0;
    int64_t dLoop_ = 0;
    int64_t dFactor_ = 0;
    int64_t tailDFactor_ = 0;
};

ge::graphStatus SituGluGroupArch35Tiling::Init() { return GetPlatformInfo(); }

ge::graphStatus SituGluGroupArch35Tiling::GetPlatformInfo()
{
    // Platform parameters are queried directly in Tiling, never passed through
    // TilingParse -> CompileInfo (compile-time values can drift from the runtime environment).
    auto platInfo = context_->GetPlatformInfo();
    if (platInfo == nullptr) {
        OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "platform info is null");
        ReportTilingFailure(context_->GetNodeName(), "platform info is null");
        return ge::GRAPH_FAILED;
    }
    auto ascendPlatform = platform_ascendc::PlatformAscendC(platInfo);
    coreNum_ = ascendPlatform.GetCoreNumAiv();
    ascendPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize_);
    libApiWorkSpaceSize_ = ascendPlatform.GetLibApiWorkSpaceSize();
    // Reject illegal platform values before they are used as divisors / buffer sizes.
    // The formal first report must carry the observed value and the requirement so it is actionable
    // without opening the debug log.
    if (coreNum_ == 0) {
        const std::string reason = "core num must be greater than 0, but got " + std::to_string(coreNum_);
        OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "%s", reason.c_str());
        ReportTilingFailure(context_->GetNodeName(), reason.c_str());
        return ge::GRAPH_FAILED;
    }
    if (ubSize_ == 0) {
        const std::string reason = "ubSize must be greater than 0, but got " + std::to_string(ubSize_);
        OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "%s", reason.c_str());
        ReportTilingFailure(context_->GetNodeName(), reason.c_str());
        return ge::GRAPH_FAILED;
    }
    if (ubSize_ <= UB_RESERVE_BYTES) {
        const std::string reason = "ubSize " + std::to_string(ubSize_) + " is too small, it must be greater than " +
                                   std::to_string(UB_RESERVE_BYTES) + " bytes";
        OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "%s", reason.c_str());
        ReportTilingFailure(context_->GetNodeName(), reason.c_str());
        return ge::GRAPH_FAILED;
    }
    // Downstream tiling and the kernel buffer pool use only the usable UB (total minus reserve).
    ubSize_ -= UB_RESERVE_BYTES;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SituGluGroupArch35Tiling::GetShapeAttrsInfo()
{
    auto* opAttrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, opAttrs);
    auto* dimAttr = opAttrs->GetAttrPointer<int64_t>(DIM_ATTR_INDEX);
    cutDim_ = dimAttr == nullptr ? -1 : *dimAttr;
    auto* betaAttr = opAttrs->GetAttrPointer<float>(BETA_ATTR_INDEX);
    beta_ = betaAttr == nullptr ? BETA_DEFAULT : *betaAttr;
    auto* linearBetaAttr = opAttrs->GetAttrPointer<float>(LINEAR_BETA_ATTR_INDEX);
    linearBeta_ = linearBetaAttr == nullptr ? LINEAR_BETA_DEFAULT : *linearBetaAttr;
    auto* activateLeftAttr = opAttrs->GetAttrPointer<bool>(ACTIVATE_LEFT_ATTR_INDEX);
    activateLeft_ = (activateLeftAttr == nullptr || *activateLeftAttr) ? 1 : 0;
    // group_list_type: 0=cumsum (each element is a cumulative row end offset), 1=count (each
    // element is a per-group row count). Both modes are supported; the semantics only change how
    // the kernel derives realBs from group_index, not the tiling itself.
    auto* groupListTypeAttr = opAttrs->GetAttrPointer<int64_t>(GROUP_LIST_TYPE_ATTR_INDEX);
    groupListType_ = (groupListTypeAttr != nullptr) ? static_cast<int64_t>(*groupListTypeAttr) : 0;
    OP_CHECK_IF(
        (groupListType_ != 0 && groupListType_ != 1),
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context_->GetNodeName(), "group_list_type", std::to_string(groupListType_),
            ("Invalid group_list_type: " + std::to_string(groupListType_) + ", only 0(cumsum), 1(count) supported.")),
        return ge::GRAPH_FAILED);
    // beta/linearBeta 不做有限性/非零拦截，与同族 situ_glu 保持一致：属性按 float32 承载，
    // 超出 float32 的值与 0 直接进入计算（遵循公式自然结果），由调用方保证取值合理。
    auto shapeX = context_->GetInputShape(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, shapeX);
    const gert::Shape& xShape = shapeX->GetStorageShape();
    xDims_ = static_cast<int64_t>(xShape.GetDimNum());
    OP_CHECK_IF((xDims_ < 1 || xDims_ > static_cast<int64_t>(MAX_DIM_NUM)),
                OP_LOGE_FOR_INVALID_SHAPEDIM(context_->GetNodeName(), "x", std::to_string(xDims_), "[1, 8]"),
                return ge::GRAPH_FAILED);
    // A -1 dim means the framework has not materialized the shape yet. InferShape keeps -1 as a legal
    // placeholder, but tiling can only plan with concrete dims, so reject it here instead of letting
    // unknown values drive the merge loops below.
    OP_CHECK_IF(Ops::Base::IsUnknownShape(xShape),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "x", Ops::Base::ToString(xShape),
                                                      "shape with unknown dim (-1) reached tiling, shape must be "
                                                      "resolved before tiling"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF((cutDim_ > (xDims_ - 1) || cutDim_ < -1 * xDims_),
                OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeName(), "dim", std::to_string(cutDim_),
                                          "in [-" + std::to_string(xDims_) + ", " + std::to_string(xDims_ - 1) + "]"),
                return ge::GRAPH_FAILED);
    cutDim_ = cutDim_ < 0 ? (cutDim_ + xDims_) : cutDim_;
    cutDimSize_ = xShape.GetDim(cutDim_);
    // Merge x to 2D: bs = product of dims before cutDim, d = product of dims from cutDim on.
    // Guard every multiplication: a wrapped product must be rejected before it can drive tiling.
    bs_ = 1;
    for (int64_t axisIdx = 0; axisIdx < cutDim_; axisIdx++) {
        int64_t dimLen = xShape.GetDim(axisIdx);
        OP_CHECK_IF((dimLen < 0),
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "x", std::to_string(dimLen),
                                                          "x dims must be non-negative"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(MulOverflow(bs_, dimLen, bs_),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "x", std::to_string(dimLen),
                                                          "product of x dims before dim axis overflows int64"),
                    return ge::GRAPH_FAILED);
    }
    d_ = 1;
    for (int64_t axisIdx = cutDim_; axisIdx < xDims_; axisIdx++) {
        int64_t dimLen = xShape.GetDim(axisIdx);
        OP_CHECK_IF((dimLen < 0),
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "x", std::to_string(dimLen),
                                                          "x dims must be non-negative"),
                    return ge::GRAPH_FAILED);
        OP_CHECK_IF(MulOverflow(d_, dimLen, d_),
                    OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "x", std::to_string(dimLen),
                                                          "product of x dims from dim axis on overflows int64"),
                    return ge::GRAPH_FAILED);
    }
    // Empty tensors are supported (bs == 0 or d == 0). The total element count must still fit in
    // int64: the kernel derives GM offsets from bs * d, so a wrapped product would corrupt them.
    int64_t totalElems = 0;
    OP_CHECK_IF(MulOverflow(bs_, d_, totalElems),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "x",
                                                      std::to_string(bs_) + "*" + std::to_string(d_),
                                                      "total element count of x overflows int64"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF((cutDimSize_ % GLU_SPLIT_FACTOR != 0),
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context_->GetNodeName(), "x", std::to_string(cutDimSize_),
                                                          "size of x at dim should be divisible by 2"),
                return ge::GRAPH_FAILED);

    auto inputXDesc = context_->GetInputDesc(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputXDesc);
    xDtype_ = inputXDesc->GetDataType();
    OP_CHECK_IF(
        (xDtype_ != ge::DT_FLOAT16 && xDtype_ != ge::DT_BF16 && xDtype_ != ge::DT_FLOAT),
        OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "x", ge::TypeUtils::DataTypeToSerialString(xDtype_).c_str(),
                                  "FLOAT16, BFLOAT16, FLOAT"),
        return ge::GRAPH_FAILED);
    xElemSize_ = (xDtype_ == ge::DT_FLOAT) ? B32_BYTES : B16_BYTES;

    if (CheckWeightInfo() == ge::GRAPH_FAILED || CheckGroupIndexInfo() == ge::GRAPH_FAILED ||
        CheckOutputInfo() == ge::GRAPH_FAILED) {
        return ge::GRAPH_FAILED;
    }
    splitD_ = d_ / GLU_SPLIT_FACTOR;
    // DataCopyPad src/dstStride is uint32_t. The kernel passes (d - curDFactor) and
    // (splitD - curDFactor) element counts that are scaled by sizeof(T) inside the copy params;
    // reject shapes whose row span in bytes cannot be represented so the stride is never truncated.
    OP_CHECK_IF((d_ > UINT32_MAX_VALUE / xElemSize_) || (splitD_ > UINT32_MAX_VALUE / xElemSize_),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "x",
                                                      std::to_string(d_) + ", split=" + std::to_string(splitD_),
                                                      "row span in bytes must fit in uint32 for DataCopyPad stride"),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SituGluGroupArch35Tiling::CheckWeightInfo()
{
    auto weightDescPtr = context_->GetOptionalInputDesc(WEIGHT_INDEX);
    if (weightDescPtr != nullptr) {
        auto weightDtypeVal = weightDescPtr->GetDataType();
        OP_CHECK_IF((weightDtypeVal != ge::DT_FLOAT),
                    OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "weight",
                                              ge::TypeUtils::DataTypeToSerialString(weightDtypeVal).c_str(), "FLOAT"),
                    return ge::GRAPH_FAILED);
        auto weightShapePtr = context_->GetOptionalInputShape(WEIGHT_INDEX);
        if (weightShapePtr != nullptr) {
            auto weightShapeStorage = weightShapePtr->GetStorageShape();
            auto weightRank = weightShapeStorage.GetDimNum();
            OP_CHECK_IF(
                (weightRank < 1 || weightRank > MAX_DIM_NUM),
                OP_LOGE_FOR_INVALID_SHAPEDIM(context_->GetNodeName(), "weight", std::to_string(weightRank), "[1, 8]"),
                return ge::GRAPH_FAILED);
            int64_t weightElemCount = 0;
            OP_CHECK_IF(!ShapeElementNum(weightShapeStorage, weightElemCount),
                        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                            context_->GetNodeName(), "weight", std::to_string(weightElemCount),
                            "weight element count overflows int64 or has a negative dim"),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF((weightElemCount != bs_),
                        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                            context_->GetNodeName(), "weight", std::to_string(weightElemCount),
                            "weight element num should equal the product of x dims before the dim axis (" +
                                std::to_string(bs_) + ")"),
                        return ge::GRAPH_FAILED);
            hasWeight_ = true;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SituGluGroupArch35Tiling::CheckGroupIndexInfo()
{
    auto groupIndexDescPtr = context_->GetOptionalInputDesc(GROUP_INDEX_INDEX);
    if (groupIndexDescPtr != nullptr) {
        auto groupIndexDtypeVal = groupIndexDescPtr->GetDataType();
        OP_CHECK_IF(
            (groupIndexDtypeVal != ge::DT_INT64),
            OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "group_index",
                                      ge::TypeUtils::DataTypeToSerialString(groupIndexDtypeVal).c_str(), "INT64"),
            return ge::GRAPH_FAILED);
        auto groupIndexShapePtr = context_->GetOptionalInputShape(GROUP_INDEX_INDEX);
        if (groupIndexShapePtr != nullptr) {
            auto groupIndexShapeStorage = groupIndexShapePtr->GetStorageShape();
            OP_CHECK_IF((groupIndexShapeStorage.GetDimNum() != 1),
                        OP_LOGE_FOR_INVALID_SHAPEDIM(context_->GetNodeName(), "group_index",
                                                     std::to_string(groupIndexShapeStorage.GetDimNum()), "1"),
                        return ge::GRAPH_FAILED);
            OP_CHECK_IF(!ShapeElementNum(groupIndexShapeStorage, groupIndexElemNum_),
                        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context_->GetNodeName(), "group_index",
                                                                  std::to_string(groupIndexElemNum_),
                                                                  "group_index element count overflows int64"),
                        return ge::GRAPH_FAILED);
            // Empty tensor is not supported: a passed group_index must have a positive element count.
            OP_CHECK_IF((groupIndexElemNum_ <= 0),
                        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context_->GetNodeName(), "group_index",
                                                                  std::to_string(groupIndexElemNum_),
                                                                  "group_index must be non-empty"),
                        return ge::GRAPH_FAILED);
            // A row count this large cannot be materialized, but reject it explicitly so the
            // kernel's saturating sum never has to rely on an unstated platform bound.
            OP_CHECK_IF(
                (bs_ > MAX_GROUP_INDEX_BS),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "x row count", std::to_string(bs_),
                                                      "row count exceeds the group_index reduce limit"),
                return ge::GRAPH_FAILED);
            hasGroupIndex_ = true;
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SituGluGroupArch35Tiling::CheckOutputInfo()
{
    auto yDesc = context_->GetOutputDesc(Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yDesc);
    auto yDtype = yDesc->GetDataType();
    // dtype/shape constraints here involve both x and y, so use the multi-tensor error entries
    // (EZ0021 / EZ0016) and carry both actual values instead of a single-parameter message.
    std::string dtypeMsg = "x dtype is " + ge::TypeUtils::DataTypeToSerialString(xDtype_) + ", y dtype is " +
                           ge::TypeUtils::DataTypeToSerialString(yDtype);
    OP_CHECK_IF((yDtype != xDtype_),
                OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context_->GetNodeName(), "x and y", dtypeMsg.c_str(),
                                                       "y dtype must be same as x dtype"),
                return ge::GRAPH_FAILED);

    auto yShape = context_->GetOutputShape(Y_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, yShape);
    auto yStorageShape = yShape->GetStorageShape();
    OP_CHECK_IF((static_cast<int64_t>(yStorageShape.GetDimNum()) != xDims_),
                OP_LOGE_FOR_INVALID_SHAPEDIM(context_->GetNodeName(), "y", std::to_string(yStorageShape.GetDimNum()),
                                             std::to_string(xDims_)),
                return ge::GRAPH_FAILED);
    auto shapeX = context_->GetInputShape(X_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context_, shapeX);
    const gert::Shape& xStorageShape = shapeX->GetStorageShape();
    for (int64_t i = 0; i < xDims_; ++i) {
        const int64_t xDim = xStorageShape.GetDim(i);
        const int64_t yDim = yStorageShape.GetDim(i);
        std::string shapeMsg = "x[" + std::to_string(i) + "]=" + std::to_string(xDim) + ", y[" + std::to_string(i) +
                               "]=" + std::to_string(yDim);
        if (i == cutDim_) {
            const int64_t expectedDim = cutDimSize_ / GLU_SPLIT_FACTOR;
            OP_CHECK_IF((yDim != expectedDim),
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                            context_->GetNodeName(), "x and y", shapeMsg.c_str(),
                            "y at dim should be x at dim divided by 2 (" + std::to_string(expectedDim) + ")"),
                        return ge::GRAPH_FAILED);
        } else {
            OP_CHECK_IF((yDim != xDim),
                        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context_->GetNodeName(), "x and y", shapeMsg.c_str(),
                                                               "y at non-cut dim should equal x"),
                        return ge::GRAPH_FAILED);
        }
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SituGluGroupArch35Tiling::CalcGroupIndexTiling()
{
    if (!hasGroupIndex_) {
        return ge::GRAPH_SUCCESS;
    }

    const int64_t int64Align = BLOCK_SIZE / static_cast<int64_t>(sizeof(int64_t));
    groupIndexFactor_ = groupIndexElemNum_;
    int64_t groupIndexSize = SaturatingMul(SaturatingMul(RoundUp(groupIndexFactor_, int64Align), DOUBLE_BUFFER),
                                           static_cast<int64_t>(sizeof(int64_t)));
    // The kernel keeps GROUP_INDEX_SUM_SLOT_NUM 32B slots per core: the sum and the probe.
    int64_t groupIndexSumSize = GROUP_INDEX_SUM_SLOT_NUM * BLOCK_SIZE;
    if (SaturatingAdd(groupIndexSize, groupIndexSumSize) <= static_cast<int64_t>(ubSize_)) {
        groupIndexLoop_ = 1;
        tailGroupIndexFactor_ = groupIndexFactor_;
        return ge::GRAPH_SUCCESS;
    }

    // groupIndexFactor_ = ceil(groupIndexElemNum_ / base) is non-increasing in `base`, so the
    // "fits in UB" predicate is monotone. Bisect for the smallest fitting base instead of the
    // previous linear scan, which could iterate O(groupIndexElemNum_ / factor) times for a very
    // long group_index.
    int64_t lo = MIN_GROUP_INDEX_SPLIT_FACTOR;
    int64_t hi = std::max(groupIndexElemNum_, lo);
    int64_t bestBase = hi;
    while (lo <= hi) {
        int64_t mid = lo + (hi - lo) / 2;
        int64_t tryFactor = CeilDiv(groupIndexElemNum_, mid);
        int64_t trySize = SaturatingMul(SaturatingMul(RoundUp(tryFactor, int64Align), DOUBLE_BUFFER),
                                        static_cast<int64_t>(sizeof(int64_t)));
        if (SaturatingAdd(trySize, groupIndexSumSize) <= static_cast<int64_t>(ubSize_)) {
            bestBase = mid;
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }
    // bestBase == hi == max(elementNum, 2) gives factor 1, whose buffer always fits the UB budget.
    groupIndexFactor_ = std::max(CeilDiv(groupIndexElemNum_, bestBase), static_cast<int64_t>(1));
    if (groupIndexFactor_ > GROUP_INDEX_ALIGN_ELEMS) {
        groupIndexFactor_ = DownAlign(groupIndexFactor_, GROUP_INDEX_ALIGN_ELEMS);
        groupIndexFactor_ = std::max(groupIndexFactor_, static_cast<int64_t>(1));
    }
    groupIndexLoop_ = CeilDiv(groupIndexElemNum_, groupIndexFactor_);
    tailGroupIndexFactor_ = groupIndexElemNum_ % groupIndexFactor_ == 0 ? groupIndexFactor_ :
                                                                          groupIndexElemNum_ % groupIndexFactor_;
    return ge::GRAPH_SUCCESS;
}

void SituGluGroupArch35Tiling::InitCoreTiling()
{
    rowOfFormerBlock_ = CeilDiv(bs_, static_cast<int64_t>(coreNum_));
    usedCoreNums_ = std::min(CeilDiv(bs_, rowOfFormerBlock_), static_cast<int64_t>(coreNum_));
}

void SituGluGroupArch35Tiling::SetFullDTiling()
{
    dLoop_ = 1;
    dFactor_ = splitD_;
    tailDFactor_ = dFactor_;
}

void SituGluGroupArch35Tiling::SetSplitDTiling()
{
    dLoop_ = CeilDiv(splitD_, dFactor_);
    tailDFactor_ = splitD_ % dFactor_ == 0 ? dFactor_ : splitD_ % dFactor_;
}

int64_t SituGluGroupArch35Tiling::AddWeightSize(int64_t totalSize, int64_t rowFactor) const
{
    if (!hasWeight_) {
        return totalSize;
    }
    int64_t weightBytes = SaturatingMul(RoundUp(rowFactor, B32_ALIGN_NUM), B32_BYTES);
    weightBytes = SaturatingMul(weightBytes, DOUBLE_BUFFER);
    return SaturatingAdd(totalSize, weightBytes);
}

int64_t SituGluGroupArch35Tiling::CalcTotalSize(int64_t rowFactor, int64_t dFactor) const
{
    // Gate, up and y share the x dtype (2 bytes for fp16/bf16, 4 bytes for float32).
    // The activation is computed by the VF (RegBase) path, so no fp32 UB scratch is needed.
    // Saturating math: an overflowing byte count is reported as INT64_MAX so the UB-budget
    // comparison rejects the tile instead of accepting a wrapped (too small) size.
    int64_t alignNum = BLOCK_SIZE / xElemSize_;
    int64_t bufBytes = SaturatingMul(rowFactor, RoundUp(dFactor, alignNum));
    bufBytes = SaturatingMul(bufBytes, xElemSize_);
    bufBytes = SaturatingMul(bufBytes, DOUBLE_BUFFER);
    int64_t totalSize = SaturatingMul(bufBytes, UB_BUFFER_NUM); // gate + up + y
    // 16-bit narrow_f32 path (splitD >= 1): the whole row tile (rowFactor * d) is converted to a
    // float UB copy before the packed gather, so reserve that buffer in the budget. The kernel also
    // selects this path for splitD == 1 when a per-row weight is present (weighted cases must not
    // fall back to the per-row SPLIT copies); reserving it for every splitD == 1 tile is safe (at
    // worst the PAIR16 path over-reserves a few bytes per row). Only reserve when the alignment rule
    // the kernel uses can hold: the y store offsets stay 32B aligned only when
    // rowsPerIter * splitD is a multiple of blockElems.
    if (xElemSize_ == B16_BYTES && splitD_ >= 1 && splitD_ * B16_BYTES < BLOCK_SIZE) {
        // The kernel takes the 16-bit narrow_f32 path (contiguous copy + packed gather) for every
        // sub-block cut axis now, including narrow ones where a single vector cannot cover an aligned
        // row chunk (handled by a multi-subvector walk on the device). Reserve the fp32 copy of the
        // whole row tile unconditionally so the UB budget matches the kernel allocation.
        const int64_t f32Bytes = SaturatingMul(SaturatingMul(rowFactor, d_), B32_BYTES);
        totalSize = SaturatingAdd(totalSize, f32Bytes);
    }
    return AddWeightSize(totalSize, rowFactor);
}

void SituGluGroupArch35Tiling::CalcDAndRowFactorTiling(int64_t rowsPerTile, int64_t dStep)
{
    rowFactor_ = rowsPerTile;
    if (CalcTotalSize(rowsPerTile, splitD_) <= static_cast<int64_t>(ubSize_)) {
        SetFullDTiling();
    } else {
        int64_t chunkBase = 1;
        int64_t maxChunkBase = CeilDiv(splitD_, dStep);
        dFactor_ = dStep;
        while (chunkBase <= maxChunkBase) {
            // Base * dStep stays small because the budget check below breaks the loop well before
            // chunkBase can grow large; keep the multiply guarded so an absurd splitD_ cannot wrap.
            int64_t candDFactor = SaturatingMul(chunkBase, dStep);
            if (candDFactor > splitD_) {
                candDFactor = splitD_;
            }
            if (CalcTotalSize(rowsPerTile, candDFactor) > static_cast<int64_t>(ubSize_)) {
                break;
            }
            dFactor_ = candDFactor;
            if (candDFactor == splitD_) {
                break;
            }
            if (chunkBase >= maxChunkBase) {
                break;
            }
            chunkBase++;
        }
        SetSplitDTiling();
    }

    if (dFactor_ == splitD_) {
        int64_t rowLo = 1;
        int64_t rowHi = rowOfFormerBlock_;
        while (rowLo < rowHi) {
            // Round up without (rowHi - rowLo + 1), which can overflow when rowHi is near INT64_MAX.
            int64_t delta = rowHi - rowLo;
            int64_t mid = rowLo + CeilDiv(delta, BISECT_HALF);
            if (CalcTotalSize(mid, dFactor_) <= static_cast<int64_t>(ubSize_)) {
                rowLo = mid;
            } else {
                rowHi = mid - 1;
            }
        }
        rowFactor_ = rowLo;
    }
}

void SituGluGroupArch35Tiling::SetZeroWorkloadTiling()
{
    // Zero workload: one core is launched whose row loop count is 0, so the kernel returns without
    // touching global memory. rowFactor/dFactor stay positive to keep kernel queue buffers valid.
    // The kernel also returns directly from ProcessGroupIndexTiling when bs <= 0 or splitD <= 0, so
    // an empty output never reads group_index or derives a row plan from it.
    rowOfFormerBlock_ = 0;
    rowFactor_ = 1;
    dLoop_ = 1;
    // The kernel still allocates the gate/up/y queue buffers from rowFactor*dFactor during Init even
    // though Process returns immediately for the zero-workload case, and it also allocates the weight
    // queue when weight is present. Cap dFactor by the UB ubBudget left after the weight buffer so a
    // huge splitD can never overrun the buffer pool. AddWeightSize is used here too, keeping this
    // path on the same ubBudget accounting as the non-empty path.
    int64_t ubBudget = static_cast<int64_t>(ubSize_);
    const int64_t weightBufBytes = AddWeightSize(0, rowFactor_);
    ubBudget = (weightBufBytes < ubBudget) ? (ubBudget - weightBufBytes) : 0;
    const int64_t perRowBytes = DOUBLE_BUFFER * UB_BUFFER_NUM * xElemSize_;
    int64_t maxDPerBuf = ubBudget / perRowBytes;
    maxDPerBuf -= BLOCK_SIZE / xElemSize_; // headroom for the per-row RoundUp alignment
    maxDPerBuf = std::max(maxDPerBuf, static_cast<int64_t>(1));
    dFactor_ = std::min(std::max(splitD_, static_cast<int64_t>(1)), maxDPerBuf);
    tailDFactor_ = dFactor_;
    usedCoreNums_ = 1;
}

ge::graphStatus SituGluGroupArch35Tiling::CalcOpTiling()
{
    if (CalcGroupIndexTiling() == ge::GRAPH_FAILED) {
        return ge::GRAPH_FAILED;
    }
    if (bs_ == 0 || d_ == 0) {
        SetZeroWorkloadTiling();
        return ge::GRAPH_SUCCESS;
    }
    InitCoreTiling();
    // Start from one row per tile; CalcDAndRowFactorTiling grows rowFactor afterwards if it fits.
    int64_t rowsPerTile = 1;
    int64_t dChunk = ASCEND950_CACHE_LINE_BYTES / xElemSize_; // elements per cacheline
    CalcDAndRowFactorTiling(rowsPerTile, dChunk);
    return ge::GRAPH_SUCCESS;
}

void SituGluGroupArch35Tiling::FillTilingData()
{
    tilingData_.set_bs(bs_);
    tilingData_.set_d(d_);
    tilingData_.set_splitD(splitD_);
    tilingData_.set_rowFactor(rowFactor_);
    tilingData_.set_dLoop(dLoop_);
    tilingData_.set_dFactor(dFactor_);
    tilingData_.set_tailDFactor(tailDFactor_);
    tilingData_.set_beta(beta_);
    tilingData_.set_linearBeta(linearBeta_);
    tilingData_.set_activateLeft(activateLeft_);
    tilingData_.set_ubSize(ubSize_);
    tilingData_.set_groupIndexLoop(groupIndexLoop_);
    tilingData_.set_groupIndexFactor(groupIndexFactor_);
    tilingData_.set_tailGroupIndexFactor(tailGroupIndexFactor_);
    tilingData_.set_groupIndexElemNum(groupIndexElemNum_);
    tilingData_.set_hasWeight(hasWeight_ ? 1 : 0);
    tilingData_.set_hasGroupIndex(hasGroupIndex_ ? 1 : 0);
    tilingData_.set_groupListType(groupListType_);
}

void SituGluGroupArch35Tiling::PrintTilingInfo()
{
    OP_LOGD(context_->GetNodeName(),
            "SituGluGroupArch35Tiling shape: bs:%ld, d:%ld, splitD:%ld, groupIndexElemNum:%ld, hasGroupIndex:%d, "
            "hasWeight:%d.",
            bs_, d_, splitD_, groupIndexElemNum_, static_cast<int32_t>(hasGroupIndex_),
            static_cast<int32_t>(hasWeight_));
    OP_LOGD(context_->GetNodeName(), "SituGluGroupArch35Tiling rowTiling: rowOfFormerBlock:%ld, rowFactor:%ld.",
            rowOfFormerBlock_, rowFactor_);
    OP_LOGD(context_->GetNodeName(), "SituGluGroupArch35Tiling dTiling: dLoop:%ld, dFactor:%ld, tailDFactor:%ld.",
            dLoop_, dFactor_, tailDFactor_);
    OP_LOGD(context_->GetNodeName(),
            "SituGluGroupArch35Tiling groupIndexTiling: groupIndexLoop:%ld, groupIndexFactor:%ld, "
            "tailGroupIndexFactor:%ld, coreNum:%lu, ubSize:%luB.",
            groupIndexLoop_, groupIndexFactor_, tailGroupIndexFactor_, coreNum_, ubSize_);
    OP_LOGD(context_->GetNodeName(),
            "SituGluGroupArch35Tiling attrs: beta:%f, linearBeta:%f, activateLeft:%ld, groupListType:%ld.", beta_,
            linearBeta_, activateLeft_, groupListType_);
}

ge::graphStatus SituGluGroupArch35Tiling::DoTiling()
{
    if (GetShapeAttrsInfo() == ge::GRAPH_FAILED) {
        return ge::GRAPH_FAILED;
    }
    if (CalcOpTiling() == ge::GRAPH_FAILED) {
        return ge::GRAPH_FAILED;
    }
    FillTilingData();
    PrintTilingInfo();

    // The mode axis is a compile-time template argument (no hardcoded TilingKey branch in the
    // kernel); the data type is not part of the key, the build registers DTYPE_X per binary.
    context_->SetTilingKey(GET_TPL_TILING_KEY(SITU_GLU_GROUP_TPL_SCH_MODE_0));
    // Row-only parallelism leaves most cores idle when bs is small (dim=0 or a 1-D input makes
    // bs == 1, and group_index truncation can also cut realBs below coreNum). The kernel is the
    // only layer that knows realBs, so it owns the row/column task split: launch the whole AIV
    // budget here and let blockIdx map to (row block, column block). Blocks without work return
    // immediately, so an over-provisioned launch only costs the block entry.
    context_->SetBlockDim((bs_ == 0 || d_ == 0) ? 1 : coreNum_);
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    workspaces[0] = libApiWorkSpaceSize_;
    auto* rawTilingData = context_->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context_, rawTilingData);
    tilingData_.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tilingData_.GetDataSize());

    OP_LOGD(context_->GetNodeName(), "SituGluGroupArch35Tiling done: blockDim:%lu, workspaceSize:%ldB.",
            (bs_ == 0 || d_ == 0) ? 1UL : coreNum_, libApiWorkSpaceSize_);
    return ge::GRAPH_SUCCESS;
}
} // namespace

ge::graphStatus Tiling4SituGluGroupArch35(gert::TilingContext* context)
{
    if (context == nullptr) {
        OP_LOGE_WITHOUT_REPORT("SituGluGroup", "Tiling context is null");
        ReportTilingFailure("SituGluGroup", "Tiling context is null");
        return ge::GRAPH_FAILED;
    }
    SituGluGroupArch35Tiling tiling(context);
    if (tiling.Init() == ge::GRAPH_FAILED) {
        return ge::GRAPH_FAILED;
    }
    return tiling.DoTiling();
}

ge::graphStatus TilingPrepareForSituGluGroup(gert::TilingParseContext* context)
{
    // No compile-info carries platform parameters; Tiling queries them directly.
    (void)context;
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(SituGluGroup)
    .Tiling(Tiling4SituGluGroupArch35)
    .TilingParse<SituGluGroupCompileInfo>(TilingPrepareForSituGluGroup);
} // namespace optiling
