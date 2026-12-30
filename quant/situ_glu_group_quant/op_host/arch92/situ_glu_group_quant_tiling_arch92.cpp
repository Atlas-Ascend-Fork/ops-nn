/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file situ_glu_group_quant_tiling_arch92.cpp
 * \brief Tiling of the hifloat4 quantization path (quant_mode = 1, ascend960dt / ascend960pr) of
 *        SituGluGroupQuant. The split logic (UB capacity, per-row basic block, core split) is
 *        ported from SwigluHiF4QuantRegbaseTiling of swiglu_hi_f4_quant; the differences are
 *        the ascend960dt / ascend960pr check, the optional weight contract of this op, int64-only
 *        group_index and the tiling key encoded with this op's template dimensions.
 *
 *        Version isolation of the tiling lives in this file only: the implementation is
 *        compiled for CANN 9.3.0 and later, and the entry rejects quant_mode = 1 otherwise.
 */

#include "situ_glu_group_quant_tiling_arch92.h"

#include <algorithm>
#include <set>
#include <sstream>
#include "platform/platform_info.h"
#include "tiling/platform/platform_ascendc.h"
#include "op_host/tiling_util.h"
#include "error_util.h"
#include "log/log.h"
#include "quant/situ_glu_group_quant/op_kernel/arch35/situ_glu_group_quant_tiling_key.h"
#include "../../../../common/inc/op_host/op_const_def_nn.h"
#include "base/err_msg.h"
#include "version/metadef_version.h"

using namespace std;
using namespace ge;
using namespace AscendC;
using namespace SituGluGroupQuantOp;

#if defined(METADEF_VERSION_NUM) && METADEF_VERSION_NUM >= 90300000
namespace optiling {
namespace {
// ==================== Constants ====================
constexpr int64_t INDEX_ATTR_BETA = 0;
constexpr int64_t INDEX_ATTR_LINEAR_BETA = 1;
constexpr int64_t INDEX_ATTR_ACTIVATE_LEFT = 2;
constexpr int64_t INDEX_ATTR_DST_TYPE = 5;
constexpr int64_t INDEX_ATTR_GROUP_LIST_TYPE = 8;
constexpr int64_t DTYPE_HIFLOAT4 = 42; // DT_HIFLOAT4

constexpr int64_t INDEX_INPUT_WEIGHT = 1;
constexpr int64_t INDEX_INPUT_GROUP_INDEX = 2;

constexpr int64_t LIMIT_GROUP_INDEX = 512;
constexpr int64_t N_BUFFER = 2;
constexpr int64_t DIGIT_TWO = 2;
constexpr int64_t DIGIT_FOUR = 4;
constexpr int64_t DIGIT_64 = 64;
constexpr int64_t DIGIT_128 = 128;
constexpr int64_t DIGIT_256 = 256;
constexpr int64_t DIGIT_512 = 512;
constexpr int64_t MAX_DIM_NUM = 7;
constexpr int64_t MIN_DIM_NUM = 2;

// UB budget per 64-element group, same as swiglu_hi_f4_quant: the activation buffer of this
// op holds the same 64 bfloat16 values per group.
constexpr int64_t RESERVED_UB_SIZE = 4096;
constexpr int64_t UB_BLOCK_SIZE = 32;
constexpr int64_t HIFP4_OUTPUT_REG_ONELOOP_GROUP_NUM = 8;
constexpr int64_t HIFP4_MID_UB_RES_NUM = 7;
constexpr int64_t HIFP4_ONE_GROUP_INPUT_BYTES = 256;
constexpr int64_t HIFP4_ONE_GROUP_OUTPUT_BYTES = 32;
constexpr int64_t HIFP4_ONE_GROUP_OUTPUT_SCALE_BYTES = 4;
constexpr int64_t HIFP4_ONE_GROUP_MID_UB_RES_BYTES = 117;
constexpr int64_t HIFP4_ONE_GROUP_ACT_BYTES = 128;

const set<ge::DataType> X_SUPPORT_DTYPE_SET = {ge::DT_FLOAT16, ge::DT_BF16};
const set<ge::DataType> Y_SUPPORT_DTYPE_SET = {Ops::NN::DT_HIFLOAT4};
const set<ge::DataType> SCALE_SUPPORT_DTYPE_SET = {Ops::NN::DT_HIFLOAT4_SCALE};

// ==================== Helper Functions ====================
template <typename T>
static string Shape2String(const T& shape)
{
    ostringstream oss;
    oss << "[";
    if (shape.GetDimNum() > 0) {
        for (size_t i = 0; i < shape.GetDimNum() - 1; ++i) {
            oss << shape.GetDim(i) << ", ";
        }
        oss << shape.GetDim(shape.GetDimNum() - 1);
    }
    oss << "]";
    return oss.str();
}

static int64_t CeilDiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

static int64_t FloorDiv(int64_t a, int64_t b) { return a / b; }

static bool HasUnknownDim(const gert::Shape& shape)
{
    for (size_t i = 0; i < shape.GetDimNum(); i++) {
        if (shape.GetDim(i) < 0) {
            return true;
        }
    }
    return false;
}

static string DtypeToString(ge::DataType dtype) { return std::to_string(static_cast<int>(dtype)); }
} // namespace

// ==================== Class Methods ====================
ge::graphStatus SituGluGroupQuantHiF4Tiling::CheckSoc()
{
    // The runtime platform info wins over the compile-time cache.
    platform_ascendc::SocVersion socVersion = compileInfo_.socVersion;
    auto* platformInfo = context_->GetPlatformInfo();
    if (platformInfo != nullptr) {
        socVersion = platform_ascendc::PlatformAscendC(platformInfo).GetSocVersion();
    }
    OP_CHECK_IF(socVersion != platform_ascendc::SocVersion::ASCEND960DT &&
                    socVersion != platform_ascendc::SocVersion::ASCEND960PR,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context_->GetNodeName(), "quant_mode", "1",
                    "quant_mode=1 (hifloat4 quantization) is only supported on ascend960dt and ascend960pr."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SituGluGroupQuantHiF4Tiling::ParseAttrs()
{
    auto* attrs = context_->GetAttrs();
    OP_CHECK_IF(attrs == nullptr, OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "%s", "attrs is null"),
                return ReportTilingExecutionFailure(context_->GetNodeName(), "attrs is null"));
    const float* attrBeta = attrs->GetAttrPointer<float>(INDEX_ATTR_BETA);
    const float* attrLinearBeta = attrs->GetAttrPointer<float>(INDEX_ATTR_LINEAR_BETA);
    const bool* attrActivateLeft = attrs->GetAttrPointer<bool>(INDEX_ATTR_ACTIVATE_LEFT);
    beta_ = (attrBeta != nullptr) ? *attrBeta : 1.0f;
    linearBeta_ = (attrLinearBeta != nullptr) ? *attrLinearBeta : 0.0f;
    activateLeft_ = (attrActivateLeft != nullptr) ? *attrActivateLeft : false;
    // This tiling only runs for quant_mode = 1, whose dst_type must be HIFLOAT4.
    const int64_t* attrDstType = attrs->GetAttrPointer<int64_t>(INDEX_ATTR_DST_TYPE);
    const int64_t dstType = (attrDstType != nullptr) ? *attrDstType : DTYPE_HIFLOAT4;
    OP_CHECK_IF(dstType != DTYPE_HIFLOAT4,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context_->GetNodeName(), "dst_type", std::to_string(dstType),
                    ("dst_type must be 42 (HIFLOAT4) when quant_mode=1, but got " + std::to_string(dstType) + ".")),
                return ge::GRAPH_FAILED);
    // The hifloat4 kernel derives the valid row count as the sum of group_index, i.e. count mode only;
    // cumsum mode (0) is served by the MX quantization path.
    const int64_t* attrGroupListType = attrs->GetAttrPointer<int64_t>(INDEX_ATTR_GROUP_LIST_TYPE);
    const int64_t groupListType = (attrGroupListType != nullptr) ? *attrGroupListType : 0;
    OP_CHECK_IF(
        groupListType != 1,
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "group_list_type", std::to_string(groupListType),
                                              "group_list_type must be 1 (count mode) when quant_mode=1."),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SituGluGroupQuantHiF4Tiling::ValidateInput()
{
    // ---- x: dtype fp16/bf16, rank in [2, 7], last dim a positive multiple of 128 ----
    auto xDesc = context_->GetInputDesc(0);
    OP_CHECK_IF(xDesc == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "x"), return ge::GRAPH_FAILED);
    const ge::DataType xDtype = xDesc->GetDataType();
    OP_CHECK_IF(X_SUPPORT_DTYPE_SET.find(xDtype) == X_SUPPORT_DTYPE_SET.end(),
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "x", DtypeToString(xDtype),
                                                      "x dtype must be float16 or bfloat16."),
                return ge::GRAPH_FAILED);

    auto xShape = context_->GetInputShape(0);
    OP_CHECK_IF(xShape == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "x"), return ge::GRAPH_FAILED);
    const gert::Shape& xStorageShape = xShape->GetStorageShape();
    dimNum_ = static_cast<int64_t>(xStorageShape.GetDimNum());
    OP_CHECK_IF(dimNum_ < MIN_DIM_NUM || dimNum_ > MAX_DIM_NUM,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    context_->GetNodeName(), "x", std::to_string(dimNum_),
                    "rank of x must be in [2, 7] when quant_mode=1, but got " + std::to_string(dimNum_) + "."),
                return ge::GRAPH_FAILED);

    inputDimNeg1_ = xStorageShape.GetDim(dimNum_ - 1);
    OP_CHECK_IF(inputDimNeg1_ <= 0 || inputDimNeg1_ % DIGIT_128 != 0,
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                    context_->GetNodeName(), "x", std::to_string(inputDimNeg1_),
                    "the last dim of x must be a positive multiple of 128 when quant_mode=1, but got " +
                        std::to_string(inputDimNeg1_) + "."),
                return ge::GRAPH_FAILED);

    // ---- rows: leading dims merged ----
    inputDimNeg2_ = 1;
    for (int64_t i = 0; i < dimNum_ - 1; i++) {
        inputDimNeg2_ *= xStorageShape.GetDim(i);
    }

    // ---- optional weight (index 1): float32, one scalar per row ----
    const gert::StorageShape* weightShape = context_->GetOptionalInputShape(INDEX_INPUT_WEIGHT);
    hasWeight_ = (weightShape != nullptr) ? 1 : 0;
    if (hasWeight_ != 0) {
        auto weightDesc = context_->GetOptionalInputDesc(INDEX_INPUT_WEIGHT);
        const string weightDtypeStr = (weightDesc != nullptr) ? DtypeToString(weightDesc->GetDataType()) :
                                                                string("unknown");
        OP_CHECK_IF(weightDesc == nullptr || weightDesc->GetDataType() != ge::DT_FLOAT,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "weight", weightDtypeStr,
                                                          "weight dtype must be float32 when quant_mode=1."),
                    return ge::GRAPH_FAILED);
        int64_t weightNumel = 1;
        const gert::Shape& weightStorageShape = weightShape->GetStorageShape();
        for (size_t i = 0; i < weightStorageShape.GetDimNum(); i++) {
            weightNumel *= weightStorageShape.GetDim(i);
        }
        OP_CHECK_IF(weightNumel != inputDimNeg2_,
                    OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                        context_->GetNodeName(), "weight", std::to_string(weightNumel),
                        "weight element count must equal the flattened input row count (totalRows=" +
                            std::to_string(inputDimNeg2_) + "), but got " + std::to_string(weightNumel) + "."),
                    return ge::GRAPH_FAILED);
    }

    // ---- optional group_index (index 2): int64, rank 1, length in [1, 512] ----
    const gert::StorageShape* groupIndexShape = context_->GetOptionalInputShape(INDEX_INPUT_GROUP_INDEX);
    hasGroupIndex_ = (groupIndexShape != nullptr) ? 1 : 0;
    if (hasGroupIndex_ != 0) {
        auto groupIndexDesc = context_->GetOptionalInputDesc(INDEX_INPUT_GROUP_INDEX);
        const string groupIndexDtypeStr = (groupIndexDesc != nullptr) ? DtypeToString(groupIndexDesc->GetDataType()) :
                                                                        string("unknown");
        OP_CHECK_IF(groupIndexDesc == nullptr || groupIndexDesc->GetDataType() != ge::DT_INT64,
                    OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "group_index", groupIndexDtypeStr,
                                                          "group_index dtype must be int64."),
                    return ge::GRAPH_FAILED);
        const gert::Shape& groupIndexStorageShape = groupIndexShape->GetStorageShape();
        OP_CHECK_IF(groupIndexStorageShape.GetDimNum() != 1,
                    OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "group_index",
                                                             std::to_string(groupIndexStorageShape.GetDimNum()),
                                                             "rank of group_index must be 1 when quant_mode=1."),
                    return ge::GRAPH_FAILED);
        groupIndexNum_ = groupIndexStorageShape.GetDim(0);
        OP_CHECK_IF(groupIndexNum_ > LIMIT_GROUP_INDEX || groupIndexNum_ <= 0,
                    OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                        context_->GetNodeName(), "group_index", std::to_string(groupIndexNum_),
                        "group_index shape[0] must be in [1, 512] when quant_mode=1, but got " +
                            std::to_string(groupIndexNum_) + "."),
                    return ge::GRAPH_FAILED);
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SituGluGroupQuantHiF4Tiling::ValidateOutput()
{
    // EPR comes from x, whose last dim is already validated to be static.
    outputYDimNeg1_ = inputDimNeg1_ / DIGIT_TWO;

    auto yDesc = context_->GetOutputDesc(0);
    OP_CHECK_NULL_EXEC_FAILURE(context_, yDesc, "output y desc is null");
    const ge::DataType yDtype = yDesc->GetDataType();
    OP_CHECK_IF(Y_SUPPORT_DTYPE_SET.find(yDtype) == Y_SUPPORT_DTYPE_SET.end(),
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "y", DtypeToString(yDtype),
                                                      "output y dtype must be HIFLOAT4 when quant_mode=1."),
                return ge::GRAPH_FAILED);

    auto scaleDesc = context_->GetOutputDesc(1);
    OP_CHECK_NULL_EXEC_FAILURE(context_, scaleDesc, "output y_scale desc is null");
    const ge::DataType scaleDtype = scaleDesc->GetDataType();
    OP_CHECK_IF(SCALE_SUPPORT_DTYPE_SET.find(scaleDtype) == SCALE_SUPPORT_DTYPE_SET.end(),
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "y_scale", DtypeToString(scaleDtype),
                                                      "output y_scale dtype must be HIFLOAT4_SCALE when quant_mode=1."),
                return ge::GRAPH_FAILED);

    auto yShape = context_->GetOutputShape(0);
    auto scaleShape = context_->GetOutputShape(1);
    OP_CHECK_NULL_EXEC_FAILURE(context_, yShape, "output y shape is null");
    OP_CHECK_NULL_EXEC_FAILURE(context_, scaleShape, "output y_scale shape is null");
    const gert::Shape& yStorageShape = yShape->GetStorageShape();
    const gert::Shape& scaleStorageShape = scaleShape->GetStorageShape();
    // Output shapes with a dynamic dim cannot be compared here.
    if (HasUnknownDim(yStorageShape) || HasUnknownDim(scaleStorageShape)) {
        return ge::GRAPH_SUCCESS;
    }

    const int64_t yLastDimIdx = static_cast<int64_t>(yStorageShape.GetDimNum()) - 1;
    OP_CHECK_IF(yLastDimIdx < 0 || yStorageShape.GetDim(yLastDimIdx) != outputYDimNeg1_,
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context_->GetNodeName(), "x, y",
                    Shape2String(context_->GetInputShape(0)->GetStorageShape()) + ", " + Shape2String(yStorageShape),
                    "the last dim of y must be half the last dim of x when quant_mode=1."),
                return ge::GRAPH_FAILED);

    gert::Shape correctScaleShape = yStorageShape;
    correctScaleShape.SetDim(yLastDimIdx, CeilDiv(outputYDimNeg1_, DIGIT_64));
    correctScaleShape.AppendDim(1);
    OP_CHECK_IF(scaleStorageShape != correctScaleShape,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    context_->GetNodeName(), "y_scale", Shape2String(scaleStorageShape),
                    "expected shape is " + Shape2String(correctScaleShape) + " when quant_mode=1."),
                return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

// ==================== Core Tiling ====================
int64_t SituGluGroupQuantHiF4Tiling::GetUbFactorNeg1()
{
    const int64_t vlByteSize = DIGIT_256;
    const int64_t ubReserveAlignBuf = HIFP4_MID_UB_RES_NUM * UB_BLOCK_SIZE * N_BUFFER +
                                      N_BUFFER * vlByteSize * DIGIT_FOUR + RESERVED_UB_SIZE * DIGIT_FOUR;
    const int64_t bytesPerGroup = HIFP4_ONE_GROUP_MID_UB_RES_BYTES + HIFP4_ONE_GROUP_INPUT_BYTES +
                                  HIFP4_ONE_GROUP_OUTPUT_BYTES + HIFP4_ONE_GROUP_OUTPUT_SCALE_BYTES +
                                  HIFP4_ONE_GROUP_ACT_BYTES;
    const int64_t ubCap = (compileInfo_.ubSize - ubReserveAlignBuf) / N_BUFFER / bytesPerGroup;
    return std::max<int64_t>(1, ubCap / HIFP4_OUTPUT_REG_ONELOOP_GROUP_NUM);
}

void SituGluGroupQuantHiF4Tiling::SetTilingParamsNeg1()
{
    tilingResult_.basicDimNeg1 = DIGIT_512;
    tilingResult_.basicDimNeg2 = 1;

    const int64_t ubTotalBasicBlock = GetUbFactorNeg1();
    const int64_t basicNumNeg1 = CeilDiv(outputYDimNeg1_, tilingResult_.basicDimNeg1);
    if (ubTotalBasicBlock >= basicNumNeg1) {
        // the whole row fits in the UB
        tilingResult_.maxBasicNumUbDimNeg1 = basicNumNeg1;
        tilingResult_.maxBasicNumUbDimNeg2 = std::max<int64_t>(1, FloorDiv(ubTotalBasicBlock, basicNumNeg1));
        tilingResult_.ubLoopPerRow = 1;
        tilingResult_.ubTailPerRow = outputYDimNeg1_;
    } else {
        tilingResult_.maxBasicNumUbDimNeg1 = ubTotalBasicBlock;
        tilingResult_.maxBasicNumUbDimNeg2 = 1;
        tilingResult_.ubLoopPerRow = CeilDiv(basicNumNeg1, tilingResult_.maxBasicNumUbDimNeg1);
        tilingResult_.ubTailPerRow = outputYDimNeg1_ - (tilingResult_.ubLoopPerRow - 1) *
                                                           tilingResult_.maxBasicNumUbDimNeg1 *
                                                           tilingResult_.basicDimNeg1;
    }

    // row-level core split
    const int64_t basicNumNeg2 = CeilDiv(inputDimNeg2_, tilingResult_.basicDimNeg2);
    // zero rows: one idle block (the kernel loop count is 0) instead of a division by zero
    tilingResult_.usedCoreNum = std::max<int64_t>(1, std::min(basicNumNeg2, compileInfo_.totalCoreNum));

    tilingResult_.tailCoreBasicNumDimNeg2 = basicNumNeg2 / tilingResult_.usedCoreNum;
    tilingResult_.tailCoreLoopTimes = CeilDiv(tilingResult_.tailCoreBasicNumDimNeg2,
                                              tilingResult_.maxBasicNumUbDimNeg2);
    tilingResult_.tailCoreLastLoopBasicNum = tilingResult_.tailCoreBasicNumDimNeg2 -
                                             (tilingResult_.tailCoreLoopTimes - 1) * tilingResult_.maxBasicNumUbDimNeg2;

    tilingResult_.frontCoreNum = basicNumNeg2 % tilingResult_.usedCoreNum;
    tilingResult_.frontCoreBasicNumDimNeg2 = tilingResult_.tailCoreBasicNumDimNeg2 + 1;
    tilingResult_.frontCoreLoopTimes = CeilDiv(tilingResult_.frontCoreBasicNumDimNeg2,
                                               tilingResult_.maxBasicNumUbDimNeg2);
    tilingResult_.frontCoreLastLoopBasicNum = tilingResult_.frontCoreBasicNumDimNeg2 -
                                              (tilingResult_.frontCoreLoopTimes - 1) *
                                                  tilingResult_.maxBasicNumUbDimNeg2;
}

ge::graphStatus SituGluGroupQuantHiF4Tiling::CalculateTiling()
{
    SetTilingParamsNeg1();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SituGluGroupQuantHiF4Tiling::FillTilingData()
{
    auto* tilingData = context_->GetTilingData<SituGluGroupQuantTilingData>();
    OP_CHECK_IF(tilingData == nullptr,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "%s", "get tilingdata ptr failed"),
                return ReportTilingExecutionFailure(context_->GetNodeName(), "get tilingdata ptr failed"));
    if (memset_s(tilingData, sizeof(SituGluGroupQuantTilingData), 0, sizeof(SituGluGroupQuantTilingData)) != EOK) {
        return ReportTilingExecutionFailure(context_->GetNodeName(), "memset tilingData failed");
    }

    tilingData->quantMode = SITU_GLU_QUANT_MODE_HIFLOAT4;
    tilingData->beta = beta_;
    tilingData->linearBeta = linearBeta_;
    tilingData->activateLeft = activateLeft_ ? 1 : 0;
    tilingData->hasWeight = hasWeight_;
    tilingData->groupIndexCount = groupIndexNum_;

    tilingData->usedCoreNum = tilingResult_.usedCoreNum;
    tilingData->inputDimNeg1 = inputDimNeg1_;
    tilingData->inputDimNeg2 = inputDimNeg2_;
    tilingData->outputYDimNeg1 = outputYDimNeg1_;
    tilingData->basicDimNeg1 = tilingResult_.basicDimNeg1;
    tilingData->basicDimNeg2 = tilingResult_.basicDimNeg2;
    tilingData->maxBasicNumUbDimNeg1 = tilingResult_.maxBasicNumUbDimNeg1;
    tilingData->maxBasicNumUbDimNeg2 = tilingResult_.maxBasicNumUbDimNeg2;
    tilingData->ubLoopPerRow = tilingResult_.ubLoopPerRow;
    tilingData->ubTailPerRow = tilingResult_.ubTailPerRow;
    tilingData->frontCoreNum = tilingResult_.frontCoreNum;
    tilingData->frontCoreBasicNumDimNeg2 = tilingResult_.frontCoreBasicNumDimNeg2;
    tilingData->frontCoreLoopTimes = tilingResult_.frontCoreLoopTimes;
    tilingData->frontCoreLastLoopBasicNum = tilingResult_.frontCoreLastLoopBasicNum;
    tilingData->tailCoreBasicNumDimNeg2 = tilingResult_.tailCoreBasicNumDimNeg2;
    tilingData->tailCoreLoopTimes = tilingResult_.tailCoreLoopTimes;
    tilingData->tailCoreLastLoopBasicNum = tilingResult_.tailCoreLastLoopBasicNum;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus SituGluGroupQuantHiF4Tiling::SetParams()
{
    // TPL tiling key: same template dimensions as the e4m3fn path (see the tiling key header).
    const uint64_t groupIndexMode = (hasGroupIndex_ != 0) ? TPL_HAS_GROUP_INDEX : TPL_NO_GROUP_INDEX;
    const uint64_t weightMode = (hasWeight_ != 0) ? TPL_HAS_WEIGHT : TPL_NO_WEIGHT;
    const uint64_t activateLeftMode = activateLeft_ ? TPL_ACTIVATE_LEFT : TPL_ACTIVATE_NOT_LEFT;
    // The hifloat4 kernel supports count mode only (enforced in ParseAttrs).
    const uint64_t groupListTypeMode = TPL_GROUP_LIST_COUNT;
    const uint64_t linearBetaMode = (linearBeta_ <= 0.0f) ? TPL_LINEAR_DISABLED : TPL_LINEAR_ENABLED;
    const int64_t tilingKey = GET_TPL_TILING_KEY(groupIndexMode, weightMode, activateLeftMode, groupListTypeMode,
                                                 linearBetaMode);
    context_->SetTilingKey(tilingKey);
    context_->SetBlockDim(static_cast<uint32_t>(tilingResult_.usedCoreNum));

    // Workspace: the system workspace is reserved, following swiglu_hi_f4_quant. The kernel calls no
    // libapi, so nothing is reserved when there is no runtime platform info (SuperKernel JIT /
    // tiling-sink), the same as the e4m3fn path.
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_IF(workspaces == nullptr,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "%s", "workspace sizes ptr is null"),
                return ReportTilingExecutionFailure(context_->GetNodeName(), "workspace sizes ptr is null"));
    size_t libApiWorkspaceSize = 0U;
    auto* platformInfo = context_->GetPlatformInfo();
    if (platformInfo != nullptr) {
        libApiWorkspaceSize = platform_ascendc::PlatformAscendC(platformInfo).GetLibApiWorkSpaceSize();
    }
    workspaces[0] = libApiWorkspaceSize;

    OP_LOGI(context_->GetNodeName(),
            "HiF4 tiling: quantMode=1, tilingKey=%ld, usedCoreNum=%ld, inputDimNeg2=%ld, inputDimNeg1=%ld, "
            "outputYDimNeg1=%ld, groupIndexCount=%ld, hasWeight=%ld, maxBasicNumUbDimNeg1=%ld, "
            "maxBasicNumUbDimNeg2=%ld, ubLoopPerRow=%ld, ubTailPerRow=%ld",
            tilingKey, tilingResult_.usedCoreNum, inputDimNeg2_, inputDimNeg1_, outputYDimNeg1_, groupIndexNum_,
            hasWeight_, tilingResult_.maxBasicNumUbDimNeg1, tilingResult_.maxBasicNumUbDimNeg2,
            tilingResult_.ubLoopPerRow, tilingResult_.ubTailPerRow);
    return ge::GRAPH_SUCCESS;
}

// ==================== Entry ====================
ge::graphStatus SituGluGroupQuantHiF4Tiling::DoTiling()
{
    OP_CHECK_IF(CheckSoc() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "%s", "HiF4 tiling CheckSoc failed"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(ParseAttrs() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "%s", "HiF4 tiling ParseAttrs failed"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(ValidateInput() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "%s", "HiF4 tiling ValidateInput failed"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(ValidateOutput() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "%s", "HiF4 tiling ValidateOutput failed"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(CalculateTiling() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "%s", "HiF4 tiling CalculateTiling failed"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(FillTilingData() != ge::GRAPH_SUCCESS,
                OP_LOGE_WITHOUT_REPORT(context_->GetNodeName(), "%s", "HiF4 tiling FillTilingData failed"),
                return ge::GRAPH_FAILED);
    return SetParams();
}

ge::graphStatus RunSituGluGroupQuantHiF4Tiling(gert::TilingContext* context,
                                               const SituGluGroupQuantCompileInfo& compileInfo)
{
    SituGluGroupQuantHiF4Tiling tiling(context, compileInfo);
    return tiling.DoTiling();
}

} // namespace optiling

#else

namespace optiling {
// CANN < 9.3.0: SocVersion::ASCEND960DT / ASCEND960PR do not exist, so the hifloat4 tiling is not built
// and every quant_mode = 1 request is rejected here.
ge::graphStatus RunSituGluGroupQuantHiF4Tiling(gert::TilingContext* context,
                                               const SituGluGroupQuantCompileInfo& compileInfo)
{
    (void)compileInfo;
    return ReportTilingExecutionFailure(context->GetNodeName(),
                                        "quant_mode=1 (hifloat4 quantization) requires CANN 9.3.0 or later.");
}
} // namespace optiling

#endif // defined(METADEF_VERSION_NUM) && METADEF_VERSION_NUM >= 90300000
