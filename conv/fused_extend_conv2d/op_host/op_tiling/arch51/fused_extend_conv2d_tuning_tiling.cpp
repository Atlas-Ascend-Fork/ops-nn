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
 * \file fused_extend_conv2d_tuning_tiling.cpp
 * \brief FusedExtendConv2D new-semantics KB key conversion.
 */

#include "fused_extend_conv2d_tuning_tiling.h"
#include <cstring>
#include <memory>

namespace tuningtiling {
namespace {
constexpr uint32_t KB_FUSE_TYPE_INVALID = 0xFFFFFFFFU;
constexpr uint32_t KB_ACT_TYPE_INVALID = 0xFFFFFFFFU;
constexpr uint32_t KB_QUANT_MODE_SCALAR = 1;
constexpr uint32_t KB_QUANT_MODE_VECTOR = 2;
constexpr size_t KB_SCALE_DEQ_ND_DIM = 1;
constexpr int64_t KB_SCALE_DEQ_SCALAR_LEN = 1;
constexpr size_t KB_SCALE_DEQ_INPUT_INDEX = 6;
constexpr uint32_t KB_SCALE_DEQ_DTYPE_INT64 = 1;
constexpr uint32_t KB_SCALE_DEQ_DTYPE_UINT64 = 2;
constexpr uint32_t KB_SCALE_REQ_MODE_FLOAT_PER_TENSOR = 1;
constexpr uint32_t KB_SCALE_REQ_MODE_PACKED = 2;
constexpr uint32_t KB_SCALE_REQ_DTYPE_INT64 = 1;
constexpr uint32_t KB_SCALE_REQ_DTYPE_UINT64 = 2;
constexpr uint32_t KB_SCALE_REQ_DTYPE_FLOAT = 3;

uint32_t ParseFuseTypeForKb(const char* text)
{
    if (text == nullptr) {
        return KB_FUSE_TYPE_INVALID;
    }
    if (std::strcmp(text, "add") == 0) {
        return 2;
    }
    if (std::strcmp(text, "add_relu") == 0) {
        return 4;
    }
    return KB_FUSE_TYPE_INVALID;
}

uint32_t ParseActTypeForKb(const char* text)
{
    if (text == nullptr || text[0] == '\0' || std::strcmp(text, "none") == 0) {
        return 0;
    }
    if (std::strcmp(text, "silu") == 0) {
        return 1;
    }
    return KB_ACT_TYPE_INVALID;
}

uint32_t ScaleDeqDtypeCode(ge::DataType dtype)
{
    if (dtype == ge::DataType::DT_INT64) {
        return KB_SCALE_DEQ_DTYPE_INT64;
    }
    if (dtype == ge::DataType::DT_UINT64) {
        return KB_SCALE_DEQ_DTYPE_UINT64;
    }
    return 0;
}

uint32_t ScaleReqDtypeCode(ge::DataType dtype)
{
    if (dtype == ge::DataType::DT_INT64) {
        return KB_SCALE_REQ_DTYPE_INT64;
    }
    if (dtype == ge::DataType::DT_UINT64) {
        return KB_SCALE_REQ_DTYPE_UINT64;
    }
    if (dtype == ge::DataType::DT_FLOAT) {
        return KB_SCALE_REQ_DTYPE_FLOAT;
    }
    return 0;
}

uint32_t ScaleReqModeOf(ge::DataType dtype)
{
    if (dtype == ge::DataType::DT_FLOAT) {
        return KB_SCALE_REQ_MODE_FLOAT_PER_TENSOR;
    }
    if (dtype == ge::DataType::DT_INT64 || dtype == ge::DataType::DT_UINT64) {
        return KB_SCALE_REQ_MODE_PACKED;
    }
    return 0;
}
} // namespace

bool TilingForFusedExtendConv2DInput(const gert::TilingContext* context, std::shared_ptr<void>& inputArgs, size_t& size)
{
    if (context == nullptr) {
        return false;
    }
    auto args = std::make_shared<FusedExtendConv2DInputArgs>();
    if (args == nullptr) {
        return false;
    }
    auto attrs = context->GetAttrs();
    if (attrs == nullptr) {
        return false;
    }

    auto aDesc = context->GetInputDesc(tuningtiling::INPUT_A_INDEX);
    auto aShape = context->GetInputShape(tuningtiling::INPUT_A_INDEX);
    auto bDesc = context->GetInputDesc(tuningtiling::INPUT_B_INDEX);
    auto bShape = context->GetInputShape(tuningtiling::INPUT_B_INDEX);
    auto cDesc = context->GetOutputDesc(tuningtiling::INPUT_C_INDEX);
    auto cShape = context->GetOutputShape(tuningtiling::INPUT_C_INDEX);
    if (aDesc == nullptr || aShape == nullptr || bDesc == nullptr || bShape == nullptr || cDesc == nullptr ||
        cShape == nullptr) {
        return false;
    }

    args->aDtype = aDesc->GetDataType();
    args->aFormat = aDesc->GetOriginFormat();
    args->cDtype = cDesc->GetDataType();
    args->cFormat = cDesc->GetOriginFormat();
    args->bDtype = bDesc->GetDataType();
    args->bFormat = bDesc->GetOriginFormat();
    const auto& aOriShape = aShape->GetOriginShape();
    const auto& bOriShape = bShape->GetOriginShape();
    const auto& cOriShape = cShape->GetOriginShape();
    args->aShapeN = aOriShape.GetDim(tuningtiling::FORMAT_NCHW_N_INDEX);
    args->aShapeH = aOriShape.GetDim(tuningtiling::FORMAT_NCHW_H_INDEX);
    args->aShapeW = aOriShape.GetDim(tuningtiling::FORMAT_NCHW_W_INDEX);
    args->bShapeN = bOriShape.GetDim(tuningtiling::FORMAT_NCHW_N_INDEX);
    args->bShapeC = bOriShape.GetDim(tuningtiling::FORMAT_NCHW_C_INDEX);
    args->bShapeH = bOriShape.GetDim(tuningtiling::FORMAT_NCHW_H_INDEX);
    args->bShapeW = bOriShape.GetDim(tuningtiling::FORMAT_NCHW_W_INDEX);
    args->cShapeH = cOriShape.GetDim(tuningtiling::FORMAT_NCHW_H_INDEX);
    args->cShapeW = cOriShape.GetDim(tuningtiling::FORMAT_NCHW_W_INDEX);

    auto biasShape = context->GetOptionalInputShape(tuningtiling::INPUT_BIAS_INDEX);
    auto biasDesc = context->GetOptionalInputDesc(tuningtiling::INPUT_BIAS_INDEX);
    args->biasFlag = biasShape != nullptr && biasDesc != nullptr;
    args->biasDtype = args->biasFlag ? biasDesc->GetDataType() : ge::DT_FLOAT16;
    args->hf32Flag = false;

    const gert::ContinuousVector* stridesList = attrs->GetAttrPointer<gert::ContinuousVector>(0);
    const gert::ContinuousVector* padsList = attrs->GetAttrPointer<gert::ContinuousVector>(1);
    const gert::ContinuousVector* dilationsList = attrs->GetAttrPointer<gert::ContinuousVector>(2);
    const int64_t* groups = attrs->GetAttrPointer<int64_t>(3);
    if (stridesList == nullptr || padsList == nullptr || dilationsList == nullptr || groups == nullptr) {
        return false;
    }
    const int64_t* stridesData = reinterpret_cast<const int64_t*>(stridesList->GetData());
    const int64_t* padsData = reinterpret_cast<const int64_t*>(padsList->GetData());
    const int64_t* dilationsData = reinterpret_cast<const int64_t*>(dilationsList->GetData());
    args->groups = *groups;
    args->strideH = stridesData[tuningtiling::FORMAT_NCHW_H_INDEX];
    args->strideW = stridesData[tuningtiling::FORMAT_NCHW_W_INDEX];
    args->dilationH = dilationsData[tuningtiling::FORMAT_NCHW_H_INDEX];
    args->dilationW = dilationsData[tuningtiling::FORMAT_NCHW_W_INDEX];
    args->padTop = padsData[tuningtiling::PAD_TOP_INDEX];
    args->padBottom = padsData[tuningtiling::PAD_BOTTOM_INDEX];
    args->padLeft = padsData[tuningtiling::PAD_LEFT_INDEX];
    args->padRight = padsData[tuningtiling::PAD_RIGHT_INDEX];

    // 14 IR attrs: dual_output(9), y_dtype(10), y_req_dtype(11), act_type(12), fuse_type(13).
    const bool* dualOutput = attrs->GetAttrPointer<bool>(9);
    const int64_t* yDtype = attrs->GetAttrPointer<int64_t>(10);
    const int64_t* yReqDtype = attrs->GetAttrPointer<int64_t>(11);
    const char* actType = attrs->GetStr(12);
    const char* fuseType = attrs->GetStr(13);
    args->dualOutput = (dualOutput != nullptr && *dualOutput) ? 1U : 0U;
    args->yDtype = yDtype != nullptr ? static_cast<int32_t>(*yDtype) : -1;
    args->yReqDtype = yReqDtype != nullptr ? static_cast<int32_t>(*yReqDtype) : -1;
    args->actType = ParseActTypeForKb(actType);
    args->fuseType = ParseFuseTypeForKb(fuseType);
    if (args->actType == KB_ACT_TYPE_INVALID || args->fuseType == KB_FUSE_TYPE_INVALID) {
        return false;
    }
    args->schemaVersion = FUSED_EXTENDCONV2D_KB_SCHEMA_VERSION;

    auto scaleDeqDesc = context->GetOptionalInputDesc(KB_SCALE_DEQ_INPUT_INDEX);
    args->hasScaleDeq = scaleDeqDesc != nullptr ? 1U : 0U;
    args->scaleDeqMode = 0U;
    if (scaleDeqDesc != nullptr) {
        auto scaleDeqShape = context->GetOptionalInputShape(KB_SCALE_DEQ_INPUT_INDEX);
        const bool perTensor = scaleDeqShape != nullptr &&
                               scaleDeqShape->GetStorageShape().GetDimNum() == KB_SCALE_DEQ_ND_DIM &&
                               scaleDeqShape->GetStorageShape().GetDim(0) == KB_SCALE_DEQ_SCALAR_LEN;
        args->scaleDeqMode = perTensor ? KB_QUANT_MODE_SCALAR : KB_QUANT_MODE_VECTOR;
    }
    args->scaleDeqDtypeCode = scaleDeqDesc != nullptr ? ScaleDeqDtypeCode(scaleDeqDesc->GetDataType()) : 0U;

    auto scaleReqDesc = context->GetOptionalInputDesc(7);
    args->hasScaleReq = scaleReqDesc != nullptr ? 1U : 0U;
    args->scaleReqMode = scaleReqDesc != nullptr ? ScaleReqModeOf(scaleReqDesc->GetDataType()) : 0U;
    args->scaleReqDtypeCode = scaleReqDesc != nullptr ? ScaleReqDtypeCode(scaleReqDesc->GetDataType()) : 0U;
    args->hasOffsetReq = context->GetOptionalInputShape(8) != nullptr ? 1U : 0U;
    args->hasRequant = (args->hasScaleReq != 0 || args->hasOffsetReq != 0) ? 1U : 0U;
    args->hasX2 = context->GetOptionalInputShape(3) != nullptr ? 1U : 0U;
    args->hasReluWeight = context->GetOptionalInputShape(4) != nullptr ? 1U : 0U;
    args->hasReluValue = context->GetOptionalInputShape(5) != nullptr ? 1U : 0U;

    inputArgs = args;
    size = sizeof(FusedExtendConv2DInputArgs);
    return true;
}

DECLARE_STRUCT_RELATE_WITH_OP_V2(FusedExtendConv2D, FusedExtendConv2DInputArgs, aDtype, bDtype, cDtype, biasDtype,
                                 aShapeN, aShapeH, aShapeW, bShapeN, bShapeC, bShapeH, bShapeW, cShapeH, cShapeW,
                                 aFormat, bFormat, cFormat, groups, strideH, strideW, dilationH, dilationW, padTop,
                                 padBottom, padLeft, padRight, biasFlag, hf32Flag, schemaVersion, actType, fuseType,
                                 hasRequant, dualOutput, yDtype, yReqDtype, hasScaleDeq, scaleDeqMode,
                                 scaleDeqDtypeCode, hasScaleReq, scaleReqMode, scaleReqDtypeCode, hasOffsetReq, hasX2,
                                 hasReluWeight, hasReluValue);
REGISTER_OP_BANK_KEY_CONVERT_FUN_V2(FusedExtendConv2D, TilingForFusedExtendConv2DInput);
REGISTER_TUNING_TILING_CLASS(FusedExtendConv2D, Conv2DV2TunnerTiling);
} // namespace tuningtiling
