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
 * \file max_pool_with_argmax_v3_tiling_base.cpp
 * \brief
 */

#include "op_host/tiling_templates_registry.h"
#include "log/log.h"
#include "error_util.h"
#include "platform/platform_info.h"
#include "max_pool_with_argmax_v3_tiling.h"
#include "op_host/tiling_util.h"

using namespace AscendC;
using namespace ge;

namespace optiling {

const int INPUT_IDX_X = 0;
const int NCHW_DIMS = 4;
const int CHW_DIMS = 3;
const int KERNEL_POS = 0;
const int STRIDE_POS = 1;
const int PADDING_POS = 2;
const int DTYPE_POS = 3;
const int DILATION_POS = 4;
const int CEIL_POS = 5;
const int FORMAT_POS = 6;
const int WS_SYS_SIZE = 16 * 1024 * 1024;
static const int MP_MAX_2D_DIM_ZERO = 0;
static const int MP_MAX_2D_DIM_ONE = 1;
static const int MP_MAX_2D_DIM_TWO = 2;
static const int MP_MAX_2D_DIM_THREE = 3;
static const int64_t MP_MAX_2D_TYPE_INT32 = 3;
static const int64_t MP_MAX_2D_TYPE_INT64 = 9;
static const int64_t MP_MAX_2D_INT32_MAX = 2147483647;

ge::graphStatus MaxPoolWithArgmaxV3BaseTiling::GetPlatformInfo()
{
    auto platformPtr = context_->GetPlatformInfo();
    if (platformPtr == nullptr) {
        auto compileInfoPtr = static_cast<const MaxPoolWithArgmaxV3CompileInfo*>(context_->GetCompileInfo());
        OP_CHECK_IF(compileInfoPtr == nullptr, CUBE_INNER_ERR_REPORT(context_, "compile info is null"),
                    return ge::GRAPH_FAILED);
        coreNum = compileInfoPtr->coreNum;

        ubSize = compileInfoPtr->ubSize;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformPtr);
        coreNum = ascendcPlatform.GetCoreNumAiv();

        uint64_t ubSizePlatform;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatform);
        ubSize = static_cast<int64_t>(ubSizePlatform);
    }
    OP_CHECK_IF(coreNum == 0, CUBE_INNER_ERR_REPORT(context_, "coreNum is 0"), return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolWithArgmaxV3BaseTiling::GetShapeAttrsInfo()
{
    auto inputX = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputX);
    auto inputShape = Ops::Base::EnsureNotScalar(inputX->GetStorageShape());
    if (!(inputShape.GetDimNum() == NCHW_DIMS || inputShape.GetDimNum() == CHW_DIMS)) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(context_->GetNodeName(), "x", std::to_string(inputShape.GetDimNum()).c_str(),
                                     "3 or 4");
        return ge::GRAPH_FAILED;
    }
    if (inputShape.GetShapeSize() <= 0) {
        OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(context_->GetNodeName(), "x",
                                                  std::to_string(inputShape.GetShapeSize()).c_str(),
                                                  "Shape size of x must be greater than 0");
        return ge::GRAPH_FAILED;
    }
    auto inputDesc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputDesc);
    dtype = inputDesc->GetDataType();
    if (dtype != ge::DataType::DT_BF16 && dtype != ge::DataType::DT_FLOAT16 && dtype != ge::DataType::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "x", Ops::Base::ToString(dtype).c_str(),
                                  "float, float16 and bfloat16");
        return ge::GRAPH_FAILED;
    }

    auto outX = context_->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outX);
    auto outShape = Ops::Base::EnsureNotScalar(outX->GetStorageShape());
    auto indicesX = context_->GetOutputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, indicesX);
    auto indicesShape = Ops::Base::EnsureNotScalar(indicesX->GetStorageShape());
    if (indicesShape != outShape) {
        std::string shapeMsg = Ops::Base::ToString(indicesShape) + " and " + Ops::Base::ToString(outShape);
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context_->GetNodeName(), "indices and y", shapeMsg.c_str(),
                                               "The Shapes of indices and y must be the same");
        return ge::GRAPH_FAILED;
    }
    auto runtimeAttrs = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, runtimeAttrs);

    std::string inputFormatStr("NCHW");
    const char* inputFormat = runtimeAttrs->GetAttrPointer<char>(FORMAT_POS);
    if (inputFormat != nullptr) {
        inputFormatStr = inputFormat;
    }
    if (!(inputFormatStr == "NCHW" || inputFormatStr == "NHWC")) {
        OP_LOGE_FOR_INVALID_FORMAT(context_->GetNodeName(), "data_format", inputFormatStr.c_str(), "NCHW or NHWC");
        return ge::GRAPH_FAILED;
    }
    if (inputShape.GetDimNum() == CHW_DIMS) {
        if (inputFormatStr == "NCHW") {
            inputFormatStr = "CHW";
        } else {
            inputFormatStr = "HWC";
        }
    }
    int h_dim = MP_MAX_2D_DIM_TWO, w_dim = MP_MAX_2D_DIM_THREE;
    if (inputFormatStr == "NCHW") {
        inputData.inputFormat = ge::Format::FORMAT_NCHW;
        inputData.batches = inputShape.GetDim(MP_MAX_2D_DIM_ZERO) * inputShape.GetDim(MP_MAX_2D_DIM_ONE);
        inputData.nInput = inputShape.GetDim(MP_MAX_2D_DIM_ZERO);
        inputData.cInput = inputShape.GetDim(MP_MAX_2D_DIM_ONE);
    } else if (inputFormatStr == "NHWC") {
        inputData.inputFormat = ge::Format::FORMAT_NHWC;
        h_dim = MP_MAX_2D_DIM_ONE;
        w_dim = MP_MAX_2D_DIM_TWO;
        inputData.batches = inputShape.GetDim(MP_MAX_2D_DIM_ZERO) * inputShape.GetDim(MP_MAX_2D_DIM_THREE);
        inputData.nInput = inputShape.GetDim(MP_MAX_2D_DIM_ZERO);
        inputData.cInput = inputShape.GetDim(MP_MAX_2D_DIM_THREE);
    } else if (inputFormatStr == "CHW") {
        inputData.inputFormat = ge::Format::FORMAT_NCHW;
        h_dim -= 1;
        w_dim -= 1;
        inputData.batches = 1 * inputShape.GetDim(MP_MAX_2D_DIM_ZERO);
        inputData.nInput = 1;
        inputData.cInput = inputShape.GetDim(MP_MAX_2D_DIM_ZERO);
    } else if (inputFormatStr == "HWC") {
        inputData.inputFormat = ge::Format::FORMAT_NHWC;
        h_dim = MP_MAX_2D_DIM_ONE - 1;
        w_dim = MP_MAX_2D_DIM_TWO - 1;
        inputData.batches = 1 * inputShape.GetDim(MP_MAX_2D_DIM_TWO);
        inputData.nInput = 1;
        inputData.cInput = inputShape.GetDim(MP_MAX_2D_DIM_TWO);
    } else {
        OP_LOGE_FOR_INVALID_FORMAT(context_->GetNodeName(), "x", inputFormatStr.c_str(), "NCHW, NHWC, CHW or HWC");
        return ge::GRAPH_FAILED;
    }

    if (outShape.GetDim(h_dim) < 1 || outShape.GetDim(w_dim) < 1) {
        std::string shapeMsg = "[" + std::to_string(outShape.GetDim(h_dim)) + ", " +
                               std::to_string(outShape.GetDim(w_dim)) + "]";
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "y", shapeMsg.c_str(),
                                              "H and W dims of output shape must be greater than 0");
        return ge::GRAPH_FAILED;
    }

    inputData.inputShape = array<uint64_t, HW_DIMS>{uint64_t(inputShape.GetDim(h_dim)),
                                                    uint64_t(inputShape.GetDim(w_dim))};
    inputData.outShape = array<uint64_t, HW_DIMS>{uint64_t(outShape.GetDim(h_dim)), uint64_t(outShape.GetDim(w_dim))};

    int64_t hValue = 0;
    int64_t wValue = 0;
    const gert::TypedContinuousVector<int64_t>* kernelSize = runtimeAttrs->GetListInt(KERNEL_POS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, kernelSize);
    hValue = *(kernelSize->GetData());
    wValue = *(kernelSize->GetData() + 1);
    inputData.kernelSize = array<uint64_t, HW_DIMS>{uint64_t(hValue), uint64_t(wValue)};
    if (hValue <= 0 || wValue <= 0) {
        std::string shapeMsg = "[" + std::to_string(hValue) + ", " + std::to_string(wValue) + "]";
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "ksize", shapeMsg.c_str(),
                                              "Each element of ksize must be greater than 0");
        return ge::GRAPH_FAILED;
    }

    int64_t khValue = hValue;
    int64_t kwValue = wValue;
    const gert::TypedContinuousVector<int64_t>* stride = runtimeAttrs->GetListInt(STRIDE_POS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, stride);
    hValue = *(stride->GetData());
    wValue = *(stride->GetData() + 1);
    inputData.stride = array<uint64_t, HW_DIMS>{uint64_t(hValue), uint64_t(wValue)};
    if (hValue <= 0 || wValue <= 0) {
        std::string strideMsg = "[" + std::to_string(hValue) + ", " + std::to_string(wValue) + "]";
        OP_LOGE_FOR_INVALID_STRIDE(context_->GetNodeName(), "strides", strideMsg.c_str(),
                                   "Each element must be greater than 0");
        return ge::GRAPH_FAILED;
    }

    const gert::TypedContinuousVector<int64_t>* padding = runtimeAttrs->GetListInt(PADDING_POS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, padding);
    hValue = *(padding->GetData());
    wValue = *(padding->GetData() + 1);
    inputData.pad = array<uint64_t, HW_DIMS>{uint64_t(hValue), uint64_t(wValue)};
    if (hValue > khValue / MAX_DIV || wValue > kwValue / MAX_DIV) {
        std::string padMsg = "pad [" + std::to_string(hValue) + ", " + std::to_string(wValue) + "], kernel [" +
                             std::to_string(khValue) + ", " + std::to_string(kwValue) + "]";
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context_->GetNodeName(), "pads", padMsg.c_str(),
            "Each element of pads must not exceed half of the corresponding ksize element");
        return ge::GRAPH_FAILED;
    }

    inputData.dilation = array<uint64_t, HW_DIMS>{1, 1};
    hValue = 1;
    wValue = 1;
    const gert::TypedContinuousVector<int64_t>* dilation = runtimeAttrs->GetListInt(DILATION_POS);
    if (dilation != nullptr) {
        hValue = *(dilation->GetData());
        wValue = *(dilation->GetData() + 1);
        inputData.dilation = array<uint64_t, HW_DIMS>{uint64_t(hValue), uint64_t(wValue)};
        if (hValue <= 0 || wValue <= 0) {
            std::string dilationMsg = "[" + std::to_string(hValue) + ", " + std::to_string(wValue) + "]";
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "dilation", dilationMsg.c_str(),
                                                  "Each element of dilation must be greater than 0");
            return ge::GRAPH_FAILED;
        }
    }

    inputData.ceilMode = false;
    const bool* ceilModePtr = runtimeAttrs->GetAttrPointer<bool>(CEIL_POS);
    if (ceilModePtr != nullptr) {
        inputData.ceilMode = *ceilModePtr;
    }

    int indexDtype = MP_MAX_2D_TYPE_INT32;
    const int* indexDtypePtr = runtimeAttrs->GetAttrPointer<int>(DTYPE_POS);
    if (indexDtypePtr != nullptr) {
        indexDtype = *indexDtypePtr;
    }
    if (indexDtype != MP_MAX_2D_TYPE_INT32 && indexDtype != MP_MAX_2D_TYPE_INT64) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "dtype", std::to_string(indexDtype).c_str(),
                                              "dtype only supports 3(int32) or 9(int64)");
        return ge::GRAPH_FAILED;
    }
    inputData.indexDtype = (indexDtype == MP_MAX_2D_TYPE_INT32) ? ge::DataType::DT_INT32 : ge::DataType::DT_INT64;
    // argmax 为输入平面内下标 H*W-1；int32 输出在上界超 INT32_MAX 时会静默截断。
    const int64_t planeSize = static_cast<int64_t>(inputData.inputShape[H_DIM]) *
                              static_cast<int64_t>(inputData.inputShape[W_DIM]);
    const int64_t argmaxBound = planeSize - 1;
    if (inputData.indexDtype == ge::DataType::DT_INT32 && argmaxBound > MP_MAX_2D_INT32_MAX) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context_->GetNodeName(), "dtype(Targmax)",
            ("argmax index bound " + std::to_string(argmaxBound) + " exceeds INT32_MAX").c_str(),
            "argmax index exceeds INT32_MAX; use dtype(Targmax)=9(int64)");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

bool MaxPoolWithArgmaxV3BaseTiling::IsCapable() { return true; }

ge::graphStatus MaxPoolWithArgmaxV3BaseTiling::DoOpTiling() { return ge::GRAPH_SUCCESS; }

ge::graphStatus MaxPoolWithArgmaxV3BaseTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t MaxPoolWithArgmaxV3BaseTiling::GetTilingKey() const { return 0; }

ge::graphStatus MaxPoolWithArgmaxV3BaseTiling::GetWorkspaceSize()
{
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    const bool isRegbase = context_->GetPlatformInfo() != nullptr && Ops::NN::OpTiling::IsRegbaseSocVersion(context_);
    currentWorkspace[0] = isRegbase ? 0U : static_cast<size_t>(WS_SYS_SIZE);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolWithArgmaxV3BaseTiling::PostTiling() { return ge::GRAPH_SUCCESS; }
} // namespace optiling
