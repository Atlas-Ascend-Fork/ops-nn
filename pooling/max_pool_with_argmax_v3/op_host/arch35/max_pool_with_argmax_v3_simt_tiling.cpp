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
 * \file max_pool_with_argmax_v3_simt_tiling.cpp
 * \brief
 */
#include <algorithm>
#include "op_host/tiling_templates_registry.h"
#include "max_pool_with_argmax_v3_simt_tiling.h"

using namespace AscendC;
using namespace ge;

namespace optiling {

static constexpr int64_t MP_MAX_2D_TYPE_INT32 = 3;
static constexpr int64_t MP_MAX_2D_TYPE_INT64 = 9;

ge::graphStatus MaxPoolWithArgmaxV3TilingSIMT::GetShapeAttrsInfo()
{
    auto runtimeAttrs = context_->GetAttrs();
    const char* data_format = runtimeAttrs->GetAttrPointer<char>(FORMAT_POS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, data_format);
    inputData.data_format = data_format;
    if (!(inputData.data_format == "NCHW" || inputData.data_format == "NHWC")) {
        OP_LOGE_FOR_INVALID_FORMAT(context_->GetNodeName(), "data_format", data_format, "NCHW or NHWC");
        return ge::GRAPH_FAILED;
    }
    auto inputX = context_->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputX);
    auto inputShape = Ops::Base::EnsureNotScalar(inputX->GetStorageShape());

    auto outX = context_->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, outX);
    auto outShape = Ops::Base::EnsureNotScalar(outX->GetStorageShape());

    auto indicesX = context_->GetOutputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, indicesX);
    auto indicesShape = Ops::Base::EnsureNotScalar(indicesX->GetStorageShape());

    const uint32_t dimNum = inputShape.GetDimNum();
    if (dimNum != NCHW_DIMS && dimNum != CHW_DIMS) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(context_->GetNodeName(), "x", std::to_string(dimNum).c_str(), "3 or 4");
        return ge::GRAPH_FAILED;
    }
    const bool isNhwc = inputData.data_format == "NHWC";
    if (dimNum == NCHW_DIMS) {
        if (isNhwc) {
            nDimPos = 0;
            cDimPos = 3;
            hDimPos = 1;
            wDimPos = 2;
        } else {
            nDimPos = 0;
            cDimPos = 1;
            hDimPos = 2;
            wDimPos = 3;
        }
        inputData.inputShape = array<uint64_t, NCHW_DIMS>{
            uint64_t(inputShape.GetDim(nDimPos)), uint64_t(inputShape.GetDim(cDimPos)),
            uint64_t(inputShape.GetDim(hDimPos)), uint64_t(inputShape.GetDim(wDimPos))};
        inputData.outShape = array<uint64_t, NCHW_DIMS>{
            uint64_t(inputShape.GetDim(nDimPos)), uint64_t(inputShape.GetDim(cDimPos)),
            uint64_t(outShape.GetDim(hDimPos)), uint64_t(outShape.GetDim(wDimPos))};
    } else {
        // 3D 输入与 base 保持一致：NCHW 按 CHW、NHWC 按 HWC 解析，逻辑上补 N=1 归一化为 4D
        if (isNhwc) {
            cDimPos = 2;
            hDimPos = 0;
            wDimPos = 1;
        } else {
            cDimPos = 0;
            hDimPos = 1;
            wDimPos = 2;
        }
        inputData.inputShape = array<uint64_t, NCHW_DIMS>{1, uint64_t(inputShape.GetDim(cDimPos)),
                                                          uint64_t(inputShape.GetDim(hDimPos)),
                                                          uint64_t(inputShape.GetDim(wDimPos))};
        inputData.outShape = array<uint64_t, NCHW_DIMS>{1, uint64_t(inputShape.GetDim(cDimPos)),
                                                        uint64_t(outShape.GetDim(hDimPos)),
                                                        uint64_t(outShape.GetDim(wDimPos))};
    }
    auto inputDesc = context_->GetInputDesc(0);
    OP_CHECK_NULL_WITH_CONTEXT(context_, inputDesc);
    dtype = inputDesc->GetDataType();
    if (dtype != ge::DataType::DT_BF16 && dtype != ge::DataType::DT_FLOAT16 && dtype != ge::DataType::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "x", Ops::Base::ToString(dtype).c_str(),
                                  "float, float16 and bfloat16");
        return ge::GRAPH_FAILED;
    }
    if (indicesShape != outShape) {
        std::string shapeMsg = Ops::Base::ToString(indicesShape) + " and " + Ops::Base::ToString(outShape);
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context_->GetNodeName(), "indices and y", shapeMsg.c_str(),
                                               "The Shapes of indices and y must be the same");
        return ge::GRAPH_FAILED;
    }
    OP_CHECK_NULL_WITH_CONTEXT(context_, runtimeAttrs);
    const gert::TypedContinuousVector<int64_t>* kernelSize = runtimeAttrs->GetListInt(KERNEL_POS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, kernelSize);
    inputData.kernelSize = array<uint64_t, HW_DIMS>{uint64_t(*(kernelSize->GetData())),
                                                    uint64_t(*(kernelSize->GetData() + 1))};
    const gert::TypedContinuousVector<int64_t>* stride = runtimeAttrs->GetListInt(STRIDE_POS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, stride);
    inputData.stride = array<uint64_t, HW_DIMS>{uint64_t(*(stride->GetData())), uint64_t(*(stride->GetData() + 1))};
    const gert::TypedContinuousVector<int64_t>* padding = runtimeAttrs->GetListInt(PADDING_POS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, padding);
    inputData.pad = array<uint64_t, HW_DIMS>{uint64_t(*(padding->GetData())), uint64_t(*(padding->GetData() + 1))};
    const gert::TypedContinuousVector<int64_t>* dilation = runtimeAttrs->GetListInt(DILATION_POS);
    OP_CHECK_NULL_WITH_CONTEXT(context_, dilation);
    inputData.dilation = array<uint64_t, HW_DIMS>{uint64_t(*(dilation->GetData())),
                                                  uint64_t(*(dilation->GetData() + 1))};
    inputData.ceilMode = false;
    const bool* ceilMode = runtimeAttrs->GetAttrPointer<bool>(CEIL_POS);
    if (ceilMode != nullptr) {
        inputData.ceilMode = *ceilMode;
    }
    // argmax 为输入平面内下标 H*W-1；int32 输出在上界超 INT32_MAX 时会静默截断。
    const int* indexDtypePtr = runtimeAttrs->GetAttrPointer<int>(DTYPE_POS);
    int indexDtype = MP_MAX_2D_TYPE_INT32;
    if (indexDtypePtr != nullptr) {
        indexDtype = *indexDtypePtr;
    }
    if (indexDtype != MP_MAX_2D_TYPE_INT32 && indexDtype != MP_MAX_2D_TYPE_INT64) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "dtype", std::to_string(indexDtype).c_str(),
                                              "dtype only supports 3(int32) or 9(int64)");
        return ge::GRAPH_FAILED;
    }
    const bool useInt32Argmax = (indexDtype == MP_MAX_2D_TYPE_INT32);
    const int64_t planeSize = static_cast<int64_t>(inputData.inputShape[H_DIM_]) *
                              static_cast<int64_t>(inputData.inputShape[W_DIM_]);
    const int64_t argmaxBound = planeSize - 1;
    if (useInt32Argmax && argmaxBound > MAX_INT32) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context_->GetNodeName(), "dtype(Targmax)",
            ("argmax index bound " + std::to_string(argmaxBound) + " exceeds INT32_MAX").c_str(),
            "argmax index exceeds INT32_MAX; use dtype(Targmax)=9(int64)");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolWithArgmaxV3TilingSIMT::DoOpTiling()
{
    tiling.set_nDim(inputData.inputShape[N_DIM_]);
    tiling.set_cDim(inputData.inputShape[C_DIM_]);
    tiling.set_hInDim(inputData.inputShape[H_DIM_]);
    tiling.set_wInDim(inputData.inputShape[W_DIM_]);
    tiling.set_hOutDim(inputData.outShape[H_DIM_]);
    tiling.set_wOutDim(inputData.outShape[W_DIM_]);
    tiling.set_kSizeH(inputData.kernelSize[H_IDX_]);
    tiling.set_kSizeW(inputData.kernelSize[W_IDX_]);
    tiling.set_stridesH(inputData.stride[H_IDX_]);
    tiling.set_stridesW(inputData.stride[W_IDX_]);
    tiling.set_padH(inputData.pad[H_IDX_]);
    tiling.set_padW(inputData.pad[W_IDX_]);
    tiling.set_dilationH(inputData.dilation[H_IDX_]);
    tiling.set_dilationW(inputData.dilation[W_IDX_]);
    tiling.set_ceilMode(inputData.ceilMode);
    outputDataCount = tiling.get_nDim() * tiling.get_cDim() * tiling.get_hOutDim() * tiling.get_wOutDim();
    // idxOffset/maxidx 是输入平面索引，索引宽度需按输入元素数一并判断，避免输入超 INT32_MAX 时 int32 溢出
    inputDataCount = tiling.get_nDim() * tiling.get_cDim() * tiling.get_hInDim() * tiling.get_wInDim();
    int64_t threads = std::min(outputDataCount, MAX_THREAD_NUM);
    int64_t blockNum = Ops::Base::CeilDiv(outputDataCount, threads);
    blockNum = std::min(blockNum, static_cast<int64_t>(coreNum));
    context_->SetBlockDim(blockNum);
    tiling.set_threadNums(threads);
    tiling.set_blockNums(blockNum);
    OP_LOGI(context_->GetNodeName(), "%s", ToString(tiling).c_str());
    return ge::GRAPH_SUCCESS;
}

uint64_t MaxPoolWithArgmaxV3TilingSIMT::GetTilingKey() const
{
    // 索引宽度同时受输出量(kernel 循环量)、输入元素数(idxOffset/maxidx 平面索引)以及属性参数范围约束
    const uint64_t maxInt32U = static_cast<uint64_t>(MAX_INT32);
    const bool attrExceedsInt32 = inputData.kernelSize[H_IDX_] > maxInt32U ||
                                  inputData.kernelSize[W_IDX_] > maxInt32U || inputData.stride[H_IDX_] > maxInt32U ||
                                  inputData.stride[W_IDX_] > maxInt32U || inputData.pad[H_IDX_] > maxInt32U ||
                                  inputData.pad[W_IDX_] > maxInt32U || inputData.dilation[H_IDX_] > maxInt32U ||
                                  inputData.dilation[W_IDX_] > maxInt32U;
    bool needInt64 = (outputDataCount > MAX_INT32) || (inputDataCount > MAX_INT32) || attrExceedsInt32;
    if (!needInt64) {
        const uint64_t dilationH = inputData.dilation[H_IDX_];
        const uint64_t dilationW = inputData.dilation[W_IDX_];
        const uint64_t effKernelH = (inputData.kernelSize[H_IDX_] - 1) * dilationH + 1;
        const uint64_t effKernelW = (inputData.kernelSize[W_IDX_] - 1) * dilationW + 1;
        const uint64_t maxHstart = (inputData.outShape[H_DIM_] - 1) * inputData.stride[H_IDX_];
        const uint64_t maxWstart = (inputData.outShape[W_DIM_] - 1) * inputData.stride[W_IDX_];
        const uint64_t height = inputData.inputShape[H_DIM_];
        const uint64_t width = inputData.inputShape[W_DIM_];
        needInt64 = (effKernelH > maxInt32U) || (effKernelW > maxInt32U) || (maxHstart > maxInt32U) ||
                    (maxWstart > maxInt32U) || (maxHstart + effKernelH > maxInt32U) ||
                    (maxWstart + effKernelW > maxInt32U) || (height + dilationH > maxInt32U) ||
                    (width + dilationW > maxInt32U);
    }
    if (inputData.data_format == "NCHW") {
        return needInt64 ? SIMT_NCHW_TILING_KEY_INT64 : SIMT_NCHW_TILING_KEY_INT32;
    } else if (inputData.data_format == "NHWC") {
        return needInt64 ? SIMT_NHWC_TILING_KEY_INT64 : SIMT_NHWC_TILING_KEY_INT32;
    }
    return SIMT_NCHW_TILING_KEY_INT32;
}

ge::graphStatus MaxPoolWithArgmaxV3TilingSIMT::PostTiling()
{
    OP_CHECK_IF(context_->GetRawTilingData()->GetCapacity() < tiling.GetDataSize(),
                OP_LOGE(context_, "Tiling data size [%zu] is larger than capacity [%zu].", tiling.GetDataSize(),
                        context_->GetRawTilingData()->GetCapacity()),
                return ge::GRAPH_FAILED);
    tiling.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tiling.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

std::string MaxPoolWithArgmaxV3TilingSIMT::ToString(MaxPoolWithArgmaxV3SimtTilingData& tilingData)
{
    std::string str;
    str += " threadNums:" + std::to_string(tilingData.get_threadNums());
    str += " blockNums:" + std::to_string(tilingData.get_blockNums());
    str += " nDim:" + std::to_string(tilingData.get_nDim());
    str += " cDim:" + std::to_string(tilingData.get_cDim());
    str += " hInDim:" + std::to_string(tilingData.get_hInDim());
    str += " wInDim:" + std::to_string(tilingData.get_wInDim());
    str += " hOutDim:" + std::to_string(tilingData.get_hOutDim());
    str += " wOutDim:" + std::to_string(tilingData.get_wOutDim());
    str += " kSizeH:" + std::to_string(tilingData.get_kSizeH());
    str += " kSizeW:" + std::to_string(tilingData.get_kSizeW());
    str += " stridesH:" + std::to_string(tilingData.get_stridesH());
    str += " stridesW:" + std::to_string(tilingData.get_stridesW());
    str += " padH:" + std::to_string(tilingData.get_padH());
    str += " padW:" + std::to_string(tilingData.get_padW());
    str += " dilationH:" + std::to_string(tilingData.get_dilationH());
    str += " dilationW:" + std::to_string(tilingData.get_dilationW());
    str += " ceilMode:" + std::to_string(tilingData.get_ceilMode());
    return str;
}
REGISTER_OPS_TILING_TEMPLATE(MaxPoolWithArgmaxV3, MaxPoolWithArgmaxV3TilingSIMT, 100);
} // namespace optiling
