/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file max_pool2d_with_argmax_v2_simt_tiling.cpp
 * \brief
 */

#include <cctype>
#include <algorithm>
#include "log/log.h"
#include "util/math_util.h"
#include "utils/extern_math_util.h"
#include "error_util.h"
#include "op_host/tiling_base.h"
#include "op_host/tiling_templates_registry.h"
#include "adaptive_max_pool2d_simt_tiling.h"
#include "op_common/op_host/util/platform_util.h"
#include "platform/platform_ascendc.h"
#include "register/op_def_registry.h"
#include "platform/platform_info.h"
#include "register/op_impl_registry.h"

using namespace ge;

constexpr uint64_t CAL_KER_THRESHOLD = 10000;
constexpr int64_t N_IDX = 0;
constexpr int64_t C_IDX = 1;
constexpr int64_t H_IDX = 2;
constexpr int64_t W_IDX = 3;

namespace optiling {

constexpr uint64_t ADAPTIVE_MAX_POOL2D_TILING_KEY_INT32 = 0;
constexpr uint64_t ADAPTIVE_MAX_POOL2D_TILING_KEY_INT64 = 1;

static const gert::Shape g_vec_1_shape = {1};

static const gert::Shape& EnsureNotScalar(const gert::Shape& inShape)
{
    if (inShape.IsScalar()) {
        return g_vec_1_shape;
    }
    return inShape;
}

bool AdaMaxPool2dTilingSIMT::IsCapable() { return true; }

ge::graphStatus AdaMaxPool2dTilingSIMT::GetPlatformInfo()
{
    auto compileInfo = reinterpret_cast<const AdaptiveMaxPool2dCompileInfo*>(context_->GetCompileInfo());
    OP_CHECK_IF(
        compileInfo == nullptr,
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{context_->GetNodeName(),
                                      "compileInfo is null; tiling preparation or calculation cannot continue"})),
        return ge::GRAPH_FAILED);
    coreNum_ = compileInfo->coreNum;
    OP_CHECK_IF(coreNum_ <= 0,
                REPORT_PREDEFINED_ERR_MSG(
                    "EZ1008", (std::vector<const char*>{"opName", "reason"}),
                    (std::vector<const char*>{context_->GetNodeName(), "GetPlatformInfo get corenum <= 0"})),
                return ge::GRAPH_FAILED);
    sysWorkspaceSize_ = compileInfo->sysWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaMaxPool2dTilingSIMT::CheckPlatformAndGetShapes()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_IF(
        platformInfo == nullptr,
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{context_->GetNodeName(),
                                      "platformInfo is null; tiling preparation or calculation cannot continue"})),
        return ge::GRAPH_FAILED);
    auto inputX = context_->GetInputShape(FIRPOS);
    OP_CHECK_IF(
        inputX == nullptr,
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "x", "required input x shape is missing"),
        return ge::GRAPH_FAILED);
    auto inputShape = EnsureNotScalar(inputX->GetStorageShape());
    auto outX = context_->GetOutputShape(FIRPOS);
    OP_CHECK_IF(outX == nullptr,
                REPORT_PREDEFINED_ERR_MSG(
                    "EZ1008", (std::vector<const char*>{"opName", "reason"}),
                    (std::vector<const char*>{context_->GetNodeName(),
                                              "outX is null; tiling preparation or calculation cannot continue"})),
                return ge::GRAPH_FAILED);
    auto outShape = EnsureNotScalar(outX->GetStorageShape());
    auto indicesX = context_->GetOutputShape(SECPOS);
    OP_CHECK_IF(indicesX == nullptr,
                REPORT_PREDEFINED_ERR_MSG(
                    "EZ1008", (std::vector<const char*>{"opName", "reason"}),
                    (std::vector<const char*>{context_->GetNodeName(),
                                              "indicesX is null; tiling preparation or calculation cannot continue"})),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        inputShape.GetDimNum() != NCHW_DIMS,
        OP_LOGE_FOR_INVALID_SHAPEDIM(context_->GetNodeName(), "x", std::to_string(inputShape.GetDimNum()).c_str(), "4"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        inputShape.GetDim(N_IDX) < 1 || inputShape.GetDim(C_IDX) < 1 || inputShape.GetDim(H_IDX) < 1 ||
            inputShape.GetDim(W_IDX) < 1,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "x", Ops::Base::ToString(inputShape).c_str(),
                                              "The dimensions N, C, Hi, Wi must be at least 1"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        outShape.GetDimNum() != NCHW_DIMS,
        OP_LOGE_FOR_INVALID_SHAPEDIM(context_->GetNodeName(), "y", std::to_string(outShape.GetDimNum()).c_str(), "4"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        outShape.GetDim(H_IDX) < 1 || outShape.GetDim(W_IDX) < 1,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "y", Ops::Base::ToString(outShape).c_str(),
                                              "The dimensions Ho, Wo must be at least 1"),
        return ge::GRAPH_FAILED);

    const int64_t n = inputShape.GetDim(N_IDX);
    const int64_t c = inputShape.GetDim(C_IDX);
    const int64_t hi = inputShape.GetDim(H_IDX);
    const int64_t wi = inputShape.GetDim(W_IDX);
    const int64_t ho = outShape.GetDim(H_IDX);
    const int64_t wo = outShape.GetDim(W_IDX);
    int64_t nc = 0;
    int64_t inputHW = 0;
    int64_t outputHW = 0;
    int64_t inputCount = 0;
    int64_t outputCount = 0;
    OP_CHECK_IF(ge::MulOverflow(n, c, nc) || ge::MulOverflow(hi, wi, inputHW) || ge::MulOverflow(ho, wo, outputHW) ||
                    ge::MulOverflow(nc, inputHW, inputCount) || ge::MulOverflow(nc, outputHW, outputCount),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    context_->GetNodeName(), "x, y",
                    (Ops::Base::ToString(inputShape) + ", " + Ops::Base::ToString(outShape)).c_str(),
                    "element-count multiplication overflowed"),
                return ge::GRAPH_FAILED);

    inputData.inputShape = array<uint64_t, NCHW_DIMS>{
        uint64_t(inputShape.GetDim(N_IDX)), uint64_t(inputShape.GetDim(C_IDX)), uint64_t(inputShape.GetDim(H_IDX)),
        uint64_t(inputShape.GetDim(W_IDX))};
    inputData.outShape = array<uint64_t, NCHW_DIMS>{uint64_t(inputShape.GetDim(N_IDX)),
                                                    uint64_t(inputShape.GetDim(C_IDX)),
                                                    uint64_t(outShape.GetDim(H_IDX)), uint64_t(outShape.GetDim(W_IDX))};

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaMaxPool2dTilingSIMT::CheckDataTypeAndAttrs()
{
    auto inputDesc = context_->GetInputDesc(0);
    OP_CHECK_IF(inputDesc == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "x",
                                                         "required input x descriptor is missing"),
                return ge::GRAPH_FAILED);
    dtype = inputDesc->GetDataType();
    OP_CHECK_IF(
        (dtype != ge::DT_FLOAT && dtype != ge::DT_FLOAT16 && dtype != ge::DT_BF16),
        OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "x", ge::TypeUtils::DataTypeToSerialString(dtype).c_str(),
                                  "float, float16, bfloat16"),
        return ge::GRAPH_FAILED);

    auto indicesX = context_->GetOutputShape(SECPOS);
    OP_CHECK_IF(indicesX == nullptr,
                REPORT_PREDEFINED_ERR_MSG(
                    "EZ1008", (std::vector<const char*>{"opName", "reason"}),
                    (std::vector<const char*>{context_->GetNodeName(),
                                              "indicesX is null; tiling preparation or calculation cannot continue"})),
                return ge::GRAPH_FAILED);
    auto indicesShape = EnsureNotScalar(indicesX->GetStorageShape());
    if (indicesShape.GetDimNum() != NCHW_DIMS) {
        VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(),
                                        "AdaptiveMaxPool2d: indices shape dim = %zu, should be 4",
                                        indicesShape.GetDimNum());
        return ge::GRAPH_FAILED;
    }

    array<uint64_t, NCHW_DIMS> indicesArray{uint64_t(indicesShape.GetDim(N_IDX)), uint64_t(indicesShape.GetDim(C_IDX)),
                                            uint64_t(indicesShape.GetDim(H_IDX)), uint64_t(indicesShape.GetDim(W_IDX))};
    if (indicesArray != inputData.outShape) {
        VECTOR_INNER_ERR_REPORT_TILIING(context_->GetNodeName(),
                                        "AdaptiveMaxPool2d: indices shape and values shape is different");
        return ge::GRAPH_FAILED;
    }

    auto indicesDesc = context_->GetOutputDesc(SECPOS);
    OP_CHECK_IF(indicesDesc == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "indices",
                                                         "required output indices descriptor is missing"),
                return ge::GRAPH_FAILED);
    const int64_t plane = static_cast<int64_t>(inputData.inputShape[H_DIM_]) *
                          static_cast<int64_t>(inputData.inputShape[W_DIM_]);
    // 32-bit path requires plane <= INT32_MAX: FORMAT_T also holds Hi/Wi, ncSize and window bounds.
    OP_CHECK_IF(
        plane > MAX_INT32 && indicesDesc->GetDataType() != ge::DT_INT64,
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context_->GetNodeName(), "indices",
                                              ge::TypeUtils::DataTypeToSerialString(indicesDesc->GetDataType()).c_str(),
                                              "H*W exceeds int32 max, indices must be int64"),
        return ge::GRAPH_FAILED);

    auto attrPtr = context_->GetAttrs();
    OP_CHECK_IF(attrPtr == nullptr,
                REPORT_PREDEFINED_ERR_MSG(
                    "EZ1008", (std::vector<const char*>{"opName", "reason"}),
                    (std::vector<const char*>{context_->GetNodeName(),
                                              "attrPtr is null; tiling preparation or calculation cannot continue"})),
                return ge::GRAPH_FAILED);
    auto outputSizePtr = attrPtr->GetAttrPointer<gert::ContinuousVector>(0);
    OP_CHECK_IF(outputSizePtr == nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "output_size",
                                                         "required parameter output_size is missing"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(outputSizePtr->GetSize() != DOUB,
                OP_LOGE_FOR_INVALID_LISTSIZE(context_->GetNodeName(), "output_size",
                                             std::to_string(outputSizePtr->GetSize()).c_str(), "2"),
                return ge::GRAPH_FAILED);
    const int64_t* outputSize = static_cast<const int64_t*>(outputSizePtr->GetData());
    OP_CHECK_IF(outputSize[0] <= 0 || outputSize[1] <= 0,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context_->GetNodeName(), "output_size",
                    (std::to_string(outputSize[0]) + ", " + std::to_string(outputSize[1])).c_str(),
                    "each element of output_size (output H and W) must be greater than 0"),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaMaxPool2dTilingSIMT::GetShapeAttrsInfo()
{
    auto status = CheckPlatformAndGetShapes();
    if (status != ge::GRAPH_SUCCESS)
        return status;
    return CheckDataTypeAndAttrs();
}

ge::graphStatus AdaMaxPool2dTilingSIMT::DoOpTiling()
{
    tiling.set_N(inputData.inputShape[N_DIM_]);
    tiling.set_C(inputData.inputShape[C_DIM_]);
    tiling.set_Hi(inputData.inputShape[H_DIM_]);
    tiling.set_Wi(inputData.inputShape[W_DIM_]);
    tiling.set_Ho(inputData.outShape[H_DIM_]);
    tiling.set_Wo(inputData.outShape[W_DIM_]);
    tiling.set_kMaxSizeH(inputData.kernelHMax);
    tiling.set_kMaxSizeW(inputData.kernelWMax);
    tiling.set_coreNums(0);
    tiling.set_useCoreNum(0);
    tiling.set_totalIdx(0);
    tiling.set_blockFactor(0);
    tiling.set_blockTail(0);
    tiling.set_ncFactor(0);
    tiling.set_hoFactor(0);
    tiling.set_woFactor(0);
    tiling.set_ncOuter(0);
    tiling.set_hoOuter(0);
    tiling.set_woOuter(0);
    tiling.set_ncTail(0);
    tiling.set_hoTail(0);
    tiling.set_woTail(0);
    int64_t outputDataCount = tiling.get_N() * tiling.get_C() * tiling.get_Hi() * tiling.get_Wi();
    int64_t threads = std::min(outputDataCount, MAX_THREAD_NUM);
    int64_t blockNum = Ops::Base::CeilDiv(outputDataCount, threads);
    blockNum = std::min(blockNum, static_cast<int64_t>(coreNum_));
    context_->SetBlockDim(blockNum);
    context_->SetTilingKey(GetTilingKey());
    tiling.set_threadNums(threads);
    tiling.set_blockNums(blockNum);
    return ge::GRAPH_SUCCESS;
}

uint64_t AdaMaxPool2dTilingSIMT::GetTilingKey() const
{
    const int64_t n = static_cast<int64_t>(inputData.inputShape[N_DIM_]);
    const int64_t c = static_cast<int64_t>(inputData.inputShape[C_DIM_]);
    const int64_t hi = static_cast<int64_t>(inputData.inputShape[H_DIM_]);
    const int64_t wi = static_cast<int64_t>(inputData.inputShape[W_DIM_]);
    const int64_t ho = static_cast<int64_t>(inputData.outShape[H_DIM_]);
    const int64_t wo = static_cast<int64_t>(inputData.outShape[W_DIM_]);
    int64_t nc = 0;
    int64_t inputHW = 0;
    int64_t outputHW = 0;
    int64_t inputCount = 0;
    int64_t outputCount = 0;
    if (ge::MulOverflow(n, c, nc) || ge::MulOverflow(hi, wi, inputHW) || ge::MulOverflow(ho, wo, outputHW) ||
        ge::MulOverflow(nc, inputHW, inputCount) || ge::MulOverflow(nc, outputHW, outputCount)) {
        return ADAPTIVE_MAX_POOL2D_TILING_KEY_INT64;
    }
    return (inputCount > MAX_INT32 || outputCount > MAX_INT32) ? ADAPTIVE_MAX_POOL2D_TILING_KEY_INT64 :
                                                                 ADAPTIVE_MAX_POOL2D_TILING_KEY_INT32;
}

ge::graphStatus AdaMaxPool2dTilingSIMT::GetWorkspaceSize()
{
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_IF(
        currentWorkspace == nullptr,
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{context_->GetNodeName(),
                                      "currentWorkspace is null; tiling preparation or calculation cannot continue"})),
        return ge::GRAPH_FAILED);
    currentWorkspace[0] = sysWorkspaceSize_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaMaxPool2dTilingSIMT::PostTiling()
{
    auto rawTilingData = context_->GetRawTilingData();
    OP_CHECK_IF(rawTilingData == nullptr, OP_LOGE(context_, "raw tiling data is null."), return ge::GRAPH_FAILED);
    OP_CHECK_IF(rawTilingData->GetCapacity() < tiling.GetDataSize(),
                OP_LOGE(context_, "tiling data's[%zu] is larger than capacity[%zu].", tiling.GetDataSize(),
                        rawTilingData->GetCapacity()),
                return ge::GRAPH_FAILED);
    tiling.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

void AdaMaxPool2dTilingSIMT::DumpTilingInfo()
{
    std::string str;
    str += " threadNums:" + std::to_string(tiling.get_threadNums());
    str += " blockNums:" + std::to_string(tiling.get_blockNums());
    str += " nDim:" + std::to_string(tiling.get_N());
    str += " cDim:" + std::to_string(tiling.get_C());
    str += " hInDim:" + std::to_string(tiling.get_Hi());
    str += " wInDim:" + std::to_string(tiling.get_Wi());
    str += " hOutDim:" + std::to_string(tiling.get_Ho());
    str += " wOutDim:" + std::to_string(tiling.get_Wo());
    str += " kMaxSizeH:" + std::to_string(tiling.get_kMaxSizeH());
    str += " kMaxSizeW:" + std::to_string(tiling.get_kMaxSizeW());
}
REGISTER_TILING_TEMPLATE("AdaptiveMaxPool2d", AdaMaxPool2dTilingSIMT, 0);
} // namespace optiling
