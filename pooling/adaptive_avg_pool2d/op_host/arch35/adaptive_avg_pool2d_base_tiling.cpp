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
 * \file adaptive_avg_pool2d_base_tiling.cpp
 * \brief
 */

#include "log/log.h"
#include "adaptive_avg_pool2d_base_tiling.h"
#include "op_host/tiling_util.h"
#include "op_common/op_host/util/op_const_def.h"

using Ops::NN::Optiling::TilingRegistry;
using namespace std;

namespace optiling {

ge::graphStatus AdaptivePool2dBaseTiling::GetAndCheckDataFormat() { return ge::GRAPH_SUCCESS; }

ge::graphStatus AdaptivePool2dBaseTiling::CheckNpuArch()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    auto npuArch = ascendcPlatform.GetCurNpuArch();
    nodeName = context_->GetNodeName();
    OP_LOGD(nodeName, "GetShapeAttrsInfo begin 950, arch:%d.", npuArch);

    if (npuArch != Ops::Base::DAV_3510 && npuArch != Ops::Base::DAV_9201 && npuArch != Ops::Base::DAV_9202) {
        return ge::GRAPH_PARAM_INVALID;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptivePool2dBaseTiling::CheckOutDims()
{
    const char* opName_ = "AdaptiveAvgPool2d";
    auto outputShape = context_->GetOutputShape(OUTPUT_IDX_SHAPE);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputShape);
    auto outShape = outputShape->GetStorageShape();
    int64_t nOutDim = 0;
    int64_t cOutDim = 0;
    int64_t hOutDim = 0;
    int64_t wOutDim = 0;
    if (outShape.GetDimNum() == DIM_NUM_FOUR) {
        nOutDim = outShape.GetDim(DIM_N);
        cOutDim = outShape.GetDim(DIM_C);
        hOutDim = outShape.GetDim(DIM_H);
        wOutDim = outShape.GetDim(DIM_W);
    } else if (outShape.GetDimNum() == DIM_NUM_THREE) {
        nOutDim = 1;
        cOutDim = outShape.GetDim(DIM_C - 1);
        hOutDim = outShape.GetDim(DIM_H - 1);
        wOutDim = outShape.GetDim(DIM_W - 1);
    } else {
        OP_LOGE_FOR_INVALID_SHAPEDIM(opName_, "out", std::to_string(outShape.GetDimNum()).c_str(), "3 or 4");
        return ge::GRAPH_FAILED;
    }

    if (nOutDim != static_cast<int64_t>(input_.nIn) || cOutDim != static_cast<int64_t>(input_.cIn) ||
        hOutDim != static_cast<int64_t>(input_.hOut) || wOutDim != static_cast<int64_t>(input_.wOut)) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            opName_, "out",
            ("[" + std::to_string(nOutDim) + ", " + std::to_string(cOutDim) + ", " + std::to_string(hOutDim) + ", " +
             std::to_string(wOutDim) + "]")
                .c_str(),
            ("Invalid shape, expected [" + std::to_string(input_.nIn) + ", " + std::to_string(input_.cIn) + ", " +
             std::to_string(input_.hOut) + ", " + std::to_string(input_.wOut) + "]")
                .c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptivePool2dBaseTiling::GetRealOutDims(const int64_t* outputSize, const gert::Shape& xShape,
                                                         size_t output_size_len, size_t input_dim_num)
{
    const char* opName_ = "AdaptiveAvgPool2d";
    std::vector<int64_t> realOutDims = {};
    if (output_size_len == OUTPUT_DIM_MAX) {
        for (size_t i = 0; i < OUTPUT_DIM_MAX; i++) {
            realOutDims.push_back(outputSize[i]);
        }
    } else if (output_size_len == ONE_DIM) {
        for (size_t i = 0; i < OUTPUT_DIM_MAX; i++) {
            realOutDims.push_back(outputSize[0]);
        }
    } else {
        for (size_t i = 0; i < OUTPUT_DIM_MAX; i++) {
            realOutDims.push_back(xShape.GetDim(i + input_dim_num - OUTPUT_DIM_MAX));
        }
    }
    if (realOutDims[0] <= 0 || realOutDims[1] <= 0) {
        OP_LOGE_FOR_INVALID_VALUES_WITH_REASON(
            opName_, "Length of output_size_h, output_size_w",
            (std::to_string(realOutDims[0]) + ", " + std::to_string(realOutDims[1])).c_str(),
            "the value of outputsize should > 0");
        return ge::GRAPH_FAILED;
    }
    input_.hOut = static_cast<uint64_t>(realOutDims[0]);
    input_.wOut = static_cast<uint64_t>(realOutDims[1]);

    ge::graphStatus getCheckOutDimsResult = CheckOutDims();
    if (getCheckOutDimsResult != ge::GRAPH_SUCCESS) {
        return getCheckOutDimsResult;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptivePool2dBaseTiling::GetShapeAttrsInfo()
{
    const char* opName_ = "AdaptiveAvgPool2d";
    ge::graphStatus checkNpuArchResult = CheckNpuArch();
    if (checkNpuArchResult != ge::GRAPH_SUCCESS) {
        return checkNpuArchResult;
    }
    OP_LOGD(nodeName, "GetShapeAttrsInfo begin.");
    auto inputX = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputX);
    auto inputXDesc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputXDesc);
    auto xDtype = inputXDesc->GetDataType();
    if (xDtype != ge::DT_FLOAT && xDtype != ge::DT_FLOAT16 && xDtype != ge::DT_BF16) {
        std::string xDtypeStr = std::to_string(static_cast<int32_t>(xDtype));
        OP_LOGE_FOR_INVALID_DTYPE(opName_, "x", xDtypeStr.c_str(), "[0(DT_FLOAT), 1(DT_FLOAT16), 27(DT_BF16)]");
        return ge::GRAPH_FAILED;
    }
    input_.xDtype = xDtype;
    auto outputDesc = context_->GetOutputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputDesc);
    auto outputDtype = outputDesc->GetDataType();
    if (outputDtype != ge::DT_FLOAT && outputDtype != ge::DT_FLOAT16 && outputDtype != ge::DT_BF16) {
        std::string outputDtypeStr = std::to_string(static_cast<int32_t>(outputDtype));
        OP_LOGE_FOR_INVALID_DTYPE(opName_, "output", outputDtypeStr.c_str(),
                                  "[0(DT_FLOAT), 1(DT_FLOAT16), 27(DT_BF16)]");
        return ge::GRAPH_FAILED;
    }
    gert::Shape xShape = Ops::NN::OpTiling::EnsureNotScalar(inputX->GetStorageShape());
    int64_t nIn = 0;
    int64_t cIn = 0;
    int64_t hIn = 0;
    int64_t wIn = 0;
    if (xShape.GetDimNum() == DIM_NUM_FOUR) {
        nIn = xShape.GetDim(DIM_N);
        cIn = xShape.GetDim(DIM_C);
        hIn = xShape.GetDim(DIM_H);
        wIn = xShape.GetDim(DIM_W);
    } else if (xShape.GetDimNum() == DIM_NUM_THREE) {
        nIn = 1;
        cIn = xShape.GetDim(DIM_C - 1);
        hIn = xShape.GetDim(DIM_H - 1);
        wIn = xShape.GetDim(DIM_W - 1);
    } else {
        OP_LOGE_FOR_INVALID_SHAPEDIM(opName_, "x", std::to_string(xShape.GetDimNum()).c_str(), "3 or 4");
        return ge::GRAPH_FAILED;
    }
    if (nIn < 1 || cIn < 1 || hIn < 1 || wIn < 1) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            opName_, "x",
            (std::to_string(nIn) + ", " + std::to_string(cIn) + ", " + std::to_string(hIn) + ", " + std::to_string(wIn))
                .c_str(),
            "Invalid shape. Maybe empty tensor. Each dimension must be >= 1.");
        return ge::GRAPH_FAILED;
    }
    input_.nIn = static_cast<uint64_t>(nIn);
    input_.cIn = static_cast<uint64_t>(cIn);
    input_.hIn = static_cast<uint64_t>(hIn);
    input_.wIn = static_cast<uint64_t>(wIn);
    auto attrPtr = context_->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context_, attrPtr);
    auto outputSizePtr = attrPtr->GetAttrPointer<gert::ContinuousVector>(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outputSizePtr);
    size_t output_size_len = outputSizePtr->GetSize();
    size_t input_dim_num = xShape.GetDimNum();
    if (output_size_len != OUTPUT_DIM_MAX && output_size_len != ONE_DIM && output_size_len != NONE_DIM) {
        OP_LOGE_FOR_INVALID_LISTSIZE(opName_, "Length of output_size", std::to_string(output_size_len).c_str(),
                                     "0, 1, or 2");
        return ge::GRAPH_FAILED;
    }
    const int64_t* outputSize = static_cast<const int64_t*>(outputSizePtr->GetData());
    ge::graphStatus getRealOutDimsResult = GetRealOutDims(outputSize, xShape, output_size_len, input_dim_num);
    if (getRealOutDimsResult != ge::GRAPH_SUCCESS) {
        return getRealOutDimsResult;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus AdaptivePool2dBaseTiling::GetPlatformInfo()
{
    const char* opName_ = "AdaptiveAvgPool2d";
    auto platformPtr = context_->GetPlatformInfo();
    if (platformPtr == nullptr) {
        auto compileInfoPtr = static_cast<const AdaptivePool2dCompileInfo*>(context_->GetCompileInfo());
        if (compileInfoPtr == nullptr) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(opName_, "compileInfo", "null", "compile info is null");
            return ge::GRAPH_FAILED;
        }
        input_.coreNum = compileInfoPtr->coreNum;
        input_.ubSize = compileInfoPtr->ubSizePlatForm;
    } else {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformPtr);
        input_.coreNum = ascendcPlatform.GetCoreNumAiv();

        uint64_t ubSize;
        ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
        input_.ubSize = ubSize;
    }
    if (input_.coreNum == 0) {
        OP_LOGE_FOR_INVALID_CONFIG_WITH_REASON(opName_, std::to_string(input_.coreNum).c_str(), "coreNum",
                                               "AdaptiveAvgPool2d", "Failed to get core num.");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

bool AdaptivePool2dBaseTiling::IsCapable() { return true; }

ge::graphStatus AdaptivePool2dBaseTiling::DoOpTiling() { return ge::GRAPH_SUCCESS; }

ge::graphStatus AdaptivePool2dBaseTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

ge::graphStatus AdaptivePool2dBaseTiling::GetWorkspaceSize()
{
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    const bool isRegbase = Ops::NN::OpTiling::IsRegbaseSocVersion(context_);
    currentWorkspace[0] = isRegbase ? 0U : SYS_WORKSPACE_SIZE;
    return ge::GRAPH_SUCCESS;
}

uint64_t AdaptivePool2dBaseTiling::CalKernelSizeOneDimMax(uint64_t inSize, uint64_t outSize)
{
    // kernel sizemax
    uint64_t kernelSize = 1;
    outSize = outSize == 0 ? 1 : outSize;
    if (outSize > KERNEL_CALC_COUNT_THERSHOLD) {
        return (inSize + outSize - 1) / outSize + 1;
    }
    for (uint64_t i = 0; i < outSize; i++) {
        auto kernelLeft = (i * inSize) / outSize;
        auto kernelRight = ((i + 1) * inSize + outSize - 1) / outSize;
        auto kernelCurrent = kernelRight - kernelLeft;
        kernelSize = kernelCurrent > kernelSize ? kernelCurrent : kernelSize;
    }
    return kernelSize;
}

ge::graphStatus AdaptivePool2dBaseTiling::PostTiling() { return ge::GRAPH_SUCCESS; }

uint64_t AdaptivePool2dBaseTiling::GetTilingKey() const { return 0; }

void AdaptivePool2dBaseTiling::DumpTilingInfo() { return; }
} // namespace optiling
