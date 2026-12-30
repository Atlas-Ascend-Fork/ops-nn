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
 * \file fused_extend_conv2d_tiling_impl.cpp
 * \brief FusedExtendConv2D arch51 tiling implementation (Fused input/attr validation, requant/dual_output rules,
 *        KB schema adaptation, cache key fields and 5162 UB double-buffer tile search).
 */
#include "fused_extend_conv2d_tiling_impl.h"
#include "fused_extend_conv2d_tuning_tiling.h"

#include <cstring>
#include <memory>
#include "conv/common/op_kernel/arch35/conv_tilingkey.h"
#include "fused_extend_conv2d_tilingdata.h"
#include <string>

namespace optiling {
namespace conv_ops_tiling {
namespace {
// Keep in sync with UbPlanTile / UbPlanBatch in conv2d_small_kernel_tile_ops_ub_5162.h.
constexpr uint64_t FUSED_UB_DB_BUDGET_BYTES = 108UL * 1024UL;
constexpr uint64_t FUSED_UB_DB_N_ALIGN = 16UL;
constexpr uint64_t FUSED_UB_DB_M_ALIGN = 32UL;
constexpr int64_t FUSED_SCALAR_SCALE_DEQ_LEN = 1;

uint64_t FusedUbTileElems(uint64_t tileN, uint64_t tileH, uint64_t woL0, uint64_t singleCoreHo, uint64_t singleCoreWo,
                          uint64_t coreHo, uint64_t coreWo, uint64_t fullWo)
{
    const uint64_t nPad = ConvAlignB(tileN, FUSED_UB_DB_N_ALIGN);
    const uint64_t nTile = tileH < coreHo ? tileH : coreHo;
    const uint64_t wTile = woL0 < coreWo ? woL0 : coreWo;
    // Mirrors HwScheme::FillChunk: a core covering part of Wo uses row-split fixpipe, otherwise one M row.
    if (coreWo < fullWo) {
        return nPad * nTile * ConvAlignB(wTile, FUSED_UB_DB_M_ALIGN);
    }
    return nPad * ConvAlignB(nTile * wTile, FUSED_UB_DB_M_ALIGN);
}

struct FusedUbDbCandidate {
    uint64_t n = 0;
    uint64_t h = 0;
    uint64_t tiles = 0;
    uint64_t tileArea = 0;
};

bool MatchesFusedUbFusion(uint64_t fuseType)
{
    // Quant-only uses none=0 and still runs the UB vector quant tail; requant is tracked by hasRequant separately.
    return fuseType == static_cast<uint64_t>(FusedFuseType::NONE) ||
           fuseType == static_cast<uint64_t>(FusedFuseType::ADD) ||
           fuseType == static_cast<uint64_t>(FusedFuseType::ADD_RELU);
}
} // namespace

uint32_t FusedExtendConv2dTiling::GetRoundModeAttrIndex() const { return FUSEDEXTENDCONV_ATTR_ROUND_MODE_INDEX; }

uint32_t FusedExtendConv2dTiling::GetTotalShapeAttrIndex() const { return FUSEDEXTENDCONV_ATTR_TOTAL_SHAPE_INDEX; }

uint32_t FusedExtendConv2dTiling::GetFixedShiftValueAttrIndex() const
{
    return FUSEDEXTENDCONV_ATTR_FIXED_SHIFT_VALUE_INDEX;
}

ge::graphStatus FusedExtendConv2dTiling::CheckExtendOptionalInputs()
{
    // FusedExtendConv2D does not expose offset_w/clip_value0/clip_value1; optional inputs are validated by the
    // Fused-specific scale/relu/tail rules below.
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FusedExtendConv2dTiling::CheckOpSpecificParamsDtype()
{
    // Only fp16 x fp16 (a16w16) and int8 x int8 (a8w8) are routed to the Fused vector-tail path; a16w8 is rejected.
    bool fp16Pair = descInfo_.fMapDtype == ge::DataType::DT_FLOAT16 &&
                    descInfo_.weightDtype == ge::DataType::DT_FLOAT16;
    bool int8Pair = descInfo_.fMapDtype == ge::DataType::DT_INT8 && descInfo_.weightDtype == ge::DataType::DT_INT8;
    if (!fp16Pair && !int8Pair) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            context_->GetNodeType(), "x, filter",
            (GeDtypeToString(descInfo_.fMapDtype) + ", " + GeDtypeToString(descInfo_.weightDtype)).c_str(),
            "FusedExtendConv2D only supports float16 x float16 or int8 x int8.");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FusedExtendConv2dTiling::CheckExtendReluLegal()
{
    // FusedExtendConv2D does not use ExtendConv2D enable_relu0/enable_relu1 or fixpipe relu/clip attributes;
    // its vector AddRelu tail is validated through fuse_type and relu_weight/relu_value.
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FusedExtendConv2dTiling::CheckActTypeLegal()
{
    auto actTypeText = context_->GetAttrs()->GetStr(FUSEDEXTENDCONV_ATTR_ACT_TYPE_INDEX);
    if (actTypeText == nullptr || actTypeText[0] == '\0' || std::string(actTypeText) == ACT_TYPE_NONE) {
        fixpipeInfo_.actType = static_cast<uint8_t>(ActType::NONE);
        return ge::GRAPH_SUCCESS;
    }
    std::string actType(actTypeText);
    if (opInfo_->npuArch != Ops::Base::DAV_5162) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context_->GetNodeType(), "act_type", actType.c_str(),
            FormatString("act_type is not supported on current npu arch [%u].", static_cast<uint32_t>(opInfo_->npuArch))
                .c_str());
        return ge::GRAPH_FAILED;
    }
    if (actType != ACT_TYPE_SILU) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeType(), "act_type", actType.c_str(),
                                              R"(The value must be one of ["none", "silu"].)");
        return ge::GRAPH_FAILED;
    }
    fixpipeInfo_.actType = static_cast<uint8_t>(ActType::SILU);
    OP_LOGD(context_->GetNodeType(), "AscendC: FusedExtendConv2D act_type is %s, actType is %u.", actType.c_str(),
            fixpipeInfo_.actType);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FusedExtendConv2dTiling::CheckExtendDualOutputLegal()
{
    auto dualOutputPtr = context_->GetAttrs()->GetBool(FUSEDEXTENDCONV_ATTR_DUAL_OUTPUT_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, dualOutputPtr);
    attrInfo_.dualOutput = static_cast<uint8_t>(*dualOutputPtr);
    fixpipeInfo_.dualOutput = attrInfo_.dualOutput;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FusedExtendConv2dTiling::CheckExtendDtypeLegal()
{
    // Fused output dtype hints: y_dtype (index 10) and y_req_dtype (index 11).
    const uint32_t dtypeAttrIndices[] = {FUSEDEXTENDCONV_ATTR_Y_DTYPE_INDEX, FUSEDEXTENDCONV_ATTR_Y_REQ_DTYPE_INDEX};
    const char* dtypeNames[] = {"y_dtype", "y_req_dtype"};
    const int64_t supportedDtypes[] = {-1, static_cast<int64_t>(ge::DataType::DT_FLOAT16),
                                       static_cast<int64_t>(ge::DataType::DT_INT8)};
    int32_t parsedDtypes[2] = {-1, -1};
    for (size_t i = 0; i < sizeof(dtypeAttrIndices) / sizeof(dtypeAttrIndices[0]); ++i) {
        auto dtypePtr = context_->GetAttrs()->GetInt(dtypeAttrIndices[i]);
        OPS_CHECK_NULL_WITH_CONTEXT(context_, dtypePtr);
        int64_t dtypeValue = *dtypePtr;
        bool supported = false;
        for (int64_t value : supportedDtypes) {
            if (dtypeValue == value) {
                supported = true;
                break;
            }
        }
        if (!supported) {
            OP_LOGE_FOR_INVALID_VALUE(context_->GetNodeType(), dtypeNames[i], std::to_string(dtypeValue),
                                      "[default(-1), float16(1), int8(2)].");
            return ge::GRAPH_FAILED;
        }
        parsedDtypes[i] = static_cast<int32_t>(dtypeValue);
    }
    fusedState_.yDtype = parsedDtypes[0];
    fusedState_.yReqDtype = parsedDtypes[1];
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FusedExtendConv2dTiling::CheckExtendScaleLegal()
{
    // FusedExtendConv2D new prototype: scale_deq(input 6) is the Conv/Fixpipe dequant parameter
    // (int64/uint64 packed, ND 1-D). A single value selects per-tensor scalar quant; [cout] selects the
    // per-channel vector-quant path. Tail requant inputs scale_req(input 7) / offset_req(input 8) are
    // validated by CheckFusedRequantLegal.
    auto scaleDeqDesc = context_->GetOptionalInputDesc(FUSEDEXTENDCONV_INPUT_SCALE_DEQ_INDEX);
    if (scaleDeqDesc == nullptr) {
        if (descInfo_.fMapDtype == ge::DataType::DT_INT8 || descInfo_.weightDtype == ge::DataType::DT_INT8) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
                context_->GetNodeType(), "scale_deq",
                "when the dtype of x/filter is int8, scale_deq must be passed for Conv dequant.");
            return ge::GRAPH_FAILED;
        }
        fixpipeInfo_.quantMode0 = static_cast<uint8_t>(QuantMode::NO_QUANT);
        fusedState_.hasScaleDeq = 0;
        fusedState_.scaleDeqDtype = -1;
        return ge::GRAPH_SUCCESS;
    }
    const ge::DataType scaleDeqDtype = scaleDeqDesc->GetDataType();
    if (scaleDeqDtype != ge::DataType::DT_INT64 && scaleDeqDtype != ge::DataType::DT_UINT64) {
        OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeType(), "scale_deq", GeDtypeToString(scaleDeqDtype).c_str(),
                                  "int64 or uint64");
        return ge::GRAPH_FAILED;
    }
    if (scaleDeqDesc->GetStorageFormat() != ge::Format::FORMAT_ND) {
        OP_LOGE_FOR_INVALID_FORMAT(context_->GetNodeType(), "scale_deq",
                                   formatToStrTab.at(scaleDeqDesc->GetStorageFormat()).c_str(), "ND");
        return ge::GRAPH_FAILED;
    }
    auto scaleDeqShape = context_->GetOptionalInputShape(FUSEDEXTENDCONV_INPUT_SCALE_DEQ_INDEX);
    if (scaleDeqShape == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeType(), "scale_deq",
                                                 "this parameter cannot be nullptr");
        return ge::GRAPH_FAILED;
    }
    if (scaleDeqShape->GetStorageShape().GetDimNum() != FORMAT_ND_DIM) {
        OP_LOGE_FOR_INVALID_SHAPEDIM(context_->GetNodeType(), "scale_deq",
                                     std::to_string(scaleDeqShape->GetStorageShape().GetDimNum()).c_str(),
                                     std::to_string(FORMAT_ND_DIM).c_str());
        return ge::GRAPH_FAILED;
    }
    const int64_t scaleDeqLen = scaleDeqShape->GetStorageShape().GetDim(0);
    if (scaleDeqLen != 1 && scaleDeqLen != oriShapeAttrInfo_.oriWeightN) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            context_->GetNodeType(), "scale_deq, filter",
            (VectorToString(GetInputShapeVec(context_, FUSEDEXTENDCONV_INPUT_SCALE_DEQ_INDEX), IntToString<int64_t>) +
             ", " + VectorToString(GetInputShapeVec(context_, INPUT_WEIGHT_INDEX), IntToString<int64_t>))
                .c_str(),
            FormatString("Shape[0] of scale_deq must be 1 or equal to the output channel count %ld of filter.",
                         oriShapeAttrInfo_.oriWeightN)
                .c_str());
        return ge::GRAPH_FAILED;
    }
    if (scaleDeqLen == FUSED_SCALAR_SCALE_DEQ_LEN) {
        // Conv per-tensor quant: the kernel loads the scalar through SetFixpipePreQuantFlag and no PPB vector is used.
        fixpipeInfo_.quantMode0 = static_cast<uint8_t>(QuantMode::SCALAR_QUANT);
    } else {
        fixpipeInfo_.channelWiseCoeff += INT64_DTYPE_SIZE_COMPARE_FP16;
        fixpipeInfo_.quantMode0 = static_cast<uint8_t>(QuantMode::VECTOR_QUANT);
    }
    fusedState_.hasScaleDeq = 1;
    fusedState_.scaleDeqDtype = static_cast<int32_t>(scaleDeqDtype);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FusedExtendConv2dTiling::CheckOpSpecificAttrsBeforeAct() { return CheckFusedFuseTypeLegal(); }

ge::graphStatus FusedExtendConv2dTiling::CheckOpSpecificAttrsAfterAct() { return CheckFusedRequantLegal(); }

// FusedExtendConv2D fuse_type/output validation.
// fuse_type accepts none / add / add_relu (values none=0 / add=2 / add_relu=4 written to tilingData.fuseType).
// none is the quant-only form: no Add/Relu vector tail, only AscendQuant folded in UB; it requires requant inputs.
// Requantization is no longer encoded in fuse_type: it is enabled iff scale_req(input 7) or offset_req(input 8)
// is present. x2(input 3) is required for both fuse types; relu_weight/relu_value(input 4/5) are only allowed for
// add_relu. Output rules: without requant dual_output must be false and y=y_req=float16 placeholders; with requant
// and dual_output=true, y=float16 and y_req=int8; with requant and dual_output=false, y=y_req=int8.
ge::graphStatus FusedExtendConv2dTiling::CheckFusedFuseTypeLegal()
{
    if (!flagInfo_.fusedExtendConvFlag) {
        return ge::GRAPH_SUCCESS;
    }
    auto fuseTypeText = context_->GetAttrs()->GetStr(FUSEDEXTENDCONV_ATTR_FUSE_TYPE_INDEX);
    std::uint8_t fuseType = static_cast<std::uint8_t>(FusedFuseType::NONE);
    if (!ParseFusedFuseType(fuseTypeText, fuseType)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeType(), "fuse_type",
                                              fuseTypeText == nullptr ? "" : fuseTypeText,
                                              R"(The value must be one of ["none", "add", "add_relu"].)");
        return ge::GRAPH_FAILED;
    }
    const char* fuseTypeName = fuseTypeText;
    if (opInfo_->npuArch != Ops::Base::DAV_5162) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeType(), "fuse_type", fuseTypeName,
                                              FormatString("fuse_type %s is not supported on current npu arch [%u].",
                                                           fuseTypeName, static_cast<uint32_t>(opInfo_->npuArch))
                                                  .c_str());
        return ge::GRAPH_FAILED;
    }
    if (oriShapeAttrInfo_.oriGroups != 1) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeType(), "groups",
                                              std::to_string(oriShapeAttrInfo_.oriGroups).c_str(),
                                              "FusedExtendConv2D only supports groups = 1.");
        return ge::GRAPH_FAILED;
    }
    const bool hasRelu = FusedFuseTypeHasRelu(fuseType);
    const bool hasAdd = FusedFuseTypeHasAdd(fuseType);
    const bool hasRequant = context_->GetOptionalInputShape(FUSEDEXTENDCONV_INPUT_SCALE_REQ_INDEX) != nullptr ||
                            context_->GetOptionalInputShape(FUSEDEXTENDCONV_INPUT_OFFSET_REQ_INDEX) != nullptr;
    if (!hasAdd && !hasRequant) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
            context_->GetNodeType(), "fuse_type", fuseTypeName,
            "fuse_type none is only for quant-only fusion and requires scale_req/offset_req inputs.");
        return ge::GRAPH_FAILED;
    }
    fusedState_.fuseType = fuseType;
    fusedState_.hasRequant = hasRequant ? 1 : 0;
    if (fixpipeInfo_.reluMode0 != static_cast<uint8_t>(ReluMode::NORELU) ||
        fixpipeInfo_.reluMode1 != static_cast<uint8_t>(ReluMode::NORELU) ||
        fixpipeInfo_.clipMode0 != static_cast<uint8_t>(ClipMode::NOCLIPRELU) ||
        fixpipeInfo_.clipMode1 != static_cast<uint8_t>(ClipMode::NOCLIPRELU)) {
        OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeType(), "fuse_type", fuseTypeName,
                                              "fixpipe relu/clip modes must remain disabled for FusedExtendConv2D.");
        return ge::GRAPH_FAILED;
    }
    auto addShape = context_->GetOptionalInputShape(FUSEDEXTENDCONV_INPUT_X2_INDEX);
    auto addDesc = context_->GetOptionalInputDesc(FUSEDEXTENDCONV_INPUT_X2_INDEX);
    // x2 (index 3) is mandatory for add / add_relu: fp16 ND with the same logical shape as y. Quant-only has no x2.
    if (hasAdd && (addShape == nullptr || addDesc == nullptr)) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context_->GetNodeType(), "x2",
            FormatString("When fuse_type is %s, x2 must be passed.", fuseTypeName).c_str());
        return ge::GRAPH_FAILED;
    }
    if (hasAdd && addDesc->GetDataType() != ge::DataType::DT_FLOAT16) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
            context_->GetNodeType(), "x2", GeDtypeToString(addDesc->GetDataType()).c_str(),
            FormatString("When fuse_type is %s, the dtype of x2 must be float16.", fuseTypeName).c_str());
        return ge::GRAPH_FAILED;
    }
    if (hasAdd && addDesc->GetStorageFormat() != ge::Format::FORMAT_ND) {
        OP_LOGE_FOR_INVALID_FORMAT(context_->GetNodeType(), "x2",
                                   formatToStrTab.at(addDesc->GetStorageFormat()).c_str(), "ND");
        return ge::GRAPH_FAILED;
    }
    auto yShape = context_->GetOutputShape(EXTENDCONV_OUTPUT_0_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, yShape);
    std::vector<int64_t> addDims;
    std::vector<int64_t> yDims;
    if (hasAdd) {
        for (size_t i = 0; i < addShape->GetStorageShape().GetDimNum(); ++i) {
            addDims.push_back(addShape->GetStorageShape().GetDim(i));
        }
        for (size_t i = 0; i < yShape->GetStorageShape().GetDimNum(); ++i) {
            yDims.push_back(yShape->GetStorageShape().GetDim(i));
        }
        if (addDims != yDims) {
            std::string addShapeStr = VectorsToString(std::vector<std::vector<int64_t>>{addDims}, IntToString<int64_t>);
            std::string yShapeStr = VectorsToString(std::vector<std::vector<int64_t>>{yDims}, IntToString<int64_t>);
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                context_->GetNodeType(), "x2, y", (addShapeStr + ", " + yShapeStr).c_str(),
                FormatString("When fuse_type is %s, the shape of x2 must be the same as the shape of y.", fuseTypeName)
                    .c_str());
            return ge::GRAPH_FAILED;
        }
        fusedState_.hasX2 = 1;
    }
    // relu_weight / relu_value (index 4/5): only add_relu allows them; ND format, dtypes follow the prototype.
    const uint32_t reluInputIndices[] = {FUSEDEXTENDCONV_INPUT_RELU_WEIGHT_INDEX,
                                         FUSEDEXTENDCONV_INPUT_RELU_VALUE_INDEX};
    const char* reluInputNames[] = {"relu_weight", "relu_value"};
    for (size_t i = 0; i < sizeof(reluInputIndices) / sizeof(reluInputIndices[0]); ++i) {
        auto reluShape = context_->GetOptionalInputShape(reluInputIndices[i]);
        auto reluDesc = context_->GetOptionalInputDesc(reluInputIndices[i]);
        if (!hasRelu) {
            if (reluShape != nullptr) {
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                    context_->GetNodeType(), "fuse_type", fuseTypeName,
                    FormatString("When fuse_type is %s, parameter %s cannot be passed.", fuseTypeName,
                                 reluInputNames[i])
                        .c_str());
                return ge::GRAPH_FAILED;
            }
            continue;
        }
        if (reluShape == nullptr) {
            continue;
        }
        if (reluDesc == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeType(), reluInputNames[i],
                                                     "input descriptor is nullptr.");
            return ge::GRAPH_FAILED;
        }
        const ge::DataType reluDtype = reluDesc->GetDataType();
        bool dtypeOk = (i == 0) ? (reluDtype == ge::DataType::DT_FLOAT) :
                                  (reluDtype == ge::DataType::DT_FLOAT16 || reluDtype == ge::DataType::DT_INT8 ||
                                   reluDtype == ge::DataType::DT_BF16 || reluDtype == ge::DataType::DT_FLOAT8_E4M3FN ||
                                   reluDtype == ge::DataType::DT_HIFLOAT8);
        if (!dtypeOk) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                context_->GetNodeType(), reluInputNames[i], GeDtypeToString(reluDtype).c_str(),
                FormatString("When fuse_type is %s, the dtype of %s is not supported.", fuseTypeName, reluInputNames[i])
                    .c_str());
            return ge::GRAPH_FAILED;
        }
        if (reluDesc->GetStorageFormat() != ge::Format::FORMAT_ND) {
            OP_LOGE_FOR_INVALID_FORMAT(context_->GetNodeType(), reluInputNames[i],
                                       formatToStrTab.at(reluDesc->GetStorageFormat()).c_str(), "ND");
            return ge::GRAPH_FAILED;
        }
    }
    // relu_weight / relu_value are optional Fused inputs. The fusion pass only emits ordinary Relu and leaves both
    // slots empty, so absence is the normal non-quant Conv2DV2 path and maps to hasReluWeight=hasReluValue=0.
    // Only the Fused tiling context is inspected here; never look up anchors on the original Conv2DV2 node.
    const auto reluWeightShape = context_->GetOptionalInputShape(FUSEDEXTENDCONV_INPUT_RELU_WEIGHT_INDEX);
    const auto reluValueShape = context_->GetOptionalInputShape(FUSEDEXTENDCONV_INPUT_RELU_VALUE_INDEX);
    fusedState_.hasReluWeight = static_cast<uint8_t>(reluWeightShape != nullptr);
    fusedState_.hasReluValue = static_cast<uint8_t>(reluValueShape != nullptr);
    // Output dtype rules driven by scale_req/offset_req presence and dual_output attr (index 9), not by fuse_type.
    auto dualOutputPtr = context_->GetAttrs()->GetBool(FUSEDEXTENDCONV_ATTR_DUAL_OUTPUT_INDEX);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, dualOutputPtr);
    const bool dualOutputAttr = *dualOutputPtr;
    bool dualOutput = false;
    if (!hasRequant) {
        if (dualOutputAttr) {
            OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(
                context_->GetNodeType(), "dual_output", "true",
                "When scale_req/offset_req are absent (no requant), dual_output must be false.");
            return ge::GRAPH_FAILED;
        }
        if (descInfo_.outDtype != ge::DataType::DT_FLOAT16) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                context_->GetNodeType(), "y", GeDtypeToString(descInfo_.outDtype).c_str(),
                "When scale_req/offset_req are absent (no requant), the dtype of output y must be float16.");
            return ge::GRAPH_FAILED;
        }
        if (descInfo_.out1Dtype != ge::DataType::DT_FLOAT16) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                context_->GetNodeType(), "y_req", GeDtypeToString(descInfo_.out1Dtype).c_str(),
                "When scale_req/offset_req are absent (no requant), the placeholder dtype of output y_req must be "
                "float16.");
            return ge::GRAPH_FAILED;
        }
        dualOutput = false;
    } else {
        if (!dualOutputAttr) {
            if (descInfo_.outDtype != ge::DataType::DT_INT8) {
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    context_->GetNodeType(), "y", GeDtypeToString(descInfo_.outDtype).c_str(),
                    "When requant is enabled and dual_output is false, the dtype of output y must be int8.");
                return ge::GRAPH_FAILED;
            }
            if (descInfo_.out1Dtype != ge::DataType::DT_INT8) {
                OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                    context_->GetNodeType(), "y_req", GeDtypeToString(descInfo_.out1Dtype).c_str(),
                    "When requant is enabled, the dtype of output y_req must be int8.");
                return ge::GRAPH_FAILED;
            }
            dualOutput = false;
            attrInfo_.dualOutput = 0;
            fixpipeInfo_.dualOutput = 0;
            fusedState_.fuseType = fuseType;
            OP_LOGD(context_->GetNodeType(),
                    "AscendC: fuse_type is %s (%u), hasRequant=%u, dual_output=0, single int8 quant output.",
                    fuseTypeName, fusedState_.fuseType, fusedState_.hasRequant);
            return ge::GRAPH_SUCCESS;
        }
        if (descInfo_.out1Dtype != ge::DataType::DT_INT8) {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                context_->GetNodeType(), "y_req", GeDtypeToString(descInfo_.out1Dtype).c_str(),
                "When scale_req/offset_req are present (requant), the dtype of output y_req must be int8.");
            return ge::GRAPH_FAILED;
        }
        if (descInfo_.outDtype == ge::DataType::DT_FLOAT16) {
            dualOutput = true;
        } else {
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(
                context_->GetNodeType(), "y", GeDtypeToString(descInfo_.outDtype).c_str(),
                "When scale_req/offset_req are present and dual_output is true, the dtype of output y must be "
                "float16.");
            return ge::GRAPH_FAILED;
        }
    }
    attrInfo_.dualOutput = dualOutput ? 1 : 0;
    fixpipeInfo_.dualOutput = attrInfo_.dualOutput;
    // Public tilingData.fuseType contract: none=0 / add=2 / add_relu=4; requant is tracked separately.
    fusedState_.fuseType = fuseType;
    OP_LOGD(context_->GetNodeType(),
            "AscendC: fuse_type is %s (%u), hasRequant=%u (scale_req/offset_req presence), dualOutput=%u.",
            fuseTypeName, fusedState_.fuseType, fusedState_.hasRequant, fixpipeInfo_.dualOutput);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus FusedExtendConv2dTiling::CheckFusedRequantLegal()
{
    if (!flagInfo_.fusedExtendConvFlag) {
        return ge::GRAPH_SUCCESS;
    }
    auto scaleReqDesc = context_->GetOptionalInputDesc(FUSEDEXTENDCONV_INPUT_SCALE_REQ_INDEX);
    auto scaleReqShape = context_->GetOptionalInputShape(FUSEDEXTENDCONV_INPUT_SCALE_REQ_INDEX);
    auto offsetReqDesc = context_->GetOptionalInputDesc(FUSEDEXTENDCONV_INPUT_OFFSET_REQ_INDEX);
    auto offsetReqShape = context_->GetOptionalInputShape(FUSEDEXTENDCONV_INPUT_OFFSET_REQ_INDEX);
    fusedState_.hasScaleReq = 0;
    fusedState_.hasOffsetReq = 0;
    fusedState_.scaleReqMode = 0;
    fusedState_.scaleReqDtype = -1;
    if (offsetReqShape != nullptr && scaleReqShape == nullptr) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context_->GetNodeType(), "scale_req",
            "offset_req is present, so scale_req must also be passed to enable requantization.");
        return ge::GRAPH_FAILED;
    }
    if (scaleReqShape != nullptr) {
        if (scaleReqDesc == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeType(), "scale_req",
                                                     "input descriptor is nullptr.");
            return ge::GRAPH_FAILED;
        }
        const ge::DataType dtype = scaleReqDesc->GetDataType();
        if (dtype != ge::DataType::DT_INT64 && dtype != ge::DataType::DT_UINT64 && dtype != ge::DataType::DT_FLOAT) {
            OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeType(), "scale_req", GeDtypeToString(dtype).c_str(),
                                      "int64, uint64 or float32");
            return ge::GRAPH_FAILED;
        }
        if (scaleReqDesc->GetStorageFormat() != ge::Format::FORMAT_ND) {
            OP_LOGE_FOR_INVALID_FORMAT(context_->GetNodeType(), "scale_req",
                                       formatToStrTab.at(scaleReqDesc->GetStorageFormat()).c_str(), "ND");
            return ge::GRAPH_FAILED;
        }
        if (scaleReqShape->GetStorageShape().GetDimNum() != FORMAT_ND_DIM) {
            OP_LOGE_FOR_INVALID_SHAPEDIM(context_->GetNodeType(), "scale_req",
                                         std::to_string(scaleReqShape->GetStorageShape().GetDimNum()).c_str(),
                                         std::to_string(FORMAT_ND_DIM).c_str());
            return ge::GRAPH_FAILED;
        }
        const int64_t scaleReqLen = scaleReqShape->GetStorageShape().GetDim(0);
        if (dtype == ge::DataType::DT_FLOAT) {
            if (scaleReqLen != 1) {
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context_->GetNodeType(), "scale_req",
                    VectorToString(GetInputShapeVec(context_, FUSEDEXTENDCONV_INPUT_SCALE_REQ_INDEX),
                                   IntToString<int64_t>)
                        .c_str(),
                    "Float scale_req must be per-tensor ND float[1].");
                return ge::GRAPH_FAILED;
            }
            fusedState_.scaleReqMode = 1;
        } else {
            if (scaleReqLen != 1 && scaleReqLen != oriShapeAttrInfo_.oriWeightN) {
                OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                    context_->GetNodeType(), "scale_req, filter",
                    VectorToString(GetInputShapeVec(context_, FUSEDEXTENDCONV_INPUT_SCALE_REQ_INDEX),
                                   IntToString<int64_t>)
                        .c_str(),
                    FormatString("Shape[0] of packed scale_req must be 1 or equal to the output channel count %ld.",
                                 oriShapeAttrInfo_.oriWeightN)
                        .c_str());
                return ge::GRAPH_FAILED;
            }
            fusedState_.scaleReqMode = 2;
        }
        fusedState_.hasScaleReq = 1;
        fusedState_.scaleReqDtype = static_cast<int32_t>(dtype);
    }
    if (offsetReqShape != nullptr) {
        if (offsetReqDesc == nullptr) {
            OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeType(), "offset_req",
                                                     "input descriptor is nullptr.");
            return ge::GRAPH_FAILED;
        }
        if (offsetReqDesc->GetDataType() != ge::DataType::DT_FLOAT) {
            OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeType(), "offset_req",
                                      GeDtypeToString(offsetReqDesc->GetDataType()).c_str(), "float32");
            return ge::GRAPH_FAILED;
        }
        if (offsetReqDesc->GetStorageFormat() != ge::Format::FORMAT_ND) {
            OP_LOGE_FOR_INVALID_FORMAT(context_->GetNodeType(), "offset_req",
                                       formatToStrTab.at(offsetReqDesc->GetStorageFormat()).c_str(), "ND");
            return ge::GRAPH_FAILED;
        }
        if (offsetReqShape->GetStorageShape().GetDimNum() != FORMAT_ND_DIM ||
            offsetReqShape->GetStorageShape().GetDim(0) != 1) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                context_->GetNodeType(), "offset_req",
                VectorToString(GetInputShapeVec(context_, FUSEDEXTENDCONV_INPUT_OFFSET_REQ_INDEX), IntToString<int64_t>)
                    .c_str(),
                "offset_req must be per-tensor ND float[1].");
            return ge::GRAPH_FAILED;
        }
        fusedState_.hasOffsetReq = 1;
    }
    const bool hasRequant = scaleReqShape != nullptr || offsetReqShape != nullptr;
    fusedState_.hasRequant = hasRequant ? 1 : 0;
    // Keep tiling aligned with the fusion pass: the FP16 non-quantized form has neither Conv scale_deq nor tail
    // scale_req/offset_req and is not supported yet. INT8 heads with scale_deq (dequant-only) and quantized FP16
    // tails carrying requant inputs remain eligible.
    if (fusedState_.hasScaleDeq == 0 && !hasRequant) {
        OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(
            context_->GetNodeType(), "scale_deq, scale_req/offset_req",
            "Non-quantized FusedExtendConv2D is not supported: neither head scale_deq nor tail "
            "scale_req/offset_req is present.");
        return ge::GRAPH_FAILED;
    }
    OP_LOGD(context_->GetNodeType(),
            "AscendC: FusedExtendConv2D requant=%u scale_req present=%u mode=%u dtype=%d offset_req present=%u; "
            "legacy vec_quant_* attributes are not read.",
            fusedState_.hasRequant, fusedState_.hasScaleReq, fusedState_.scaleReqMode, fusedState_.scaleReqDtype,
            fusedState_.hasOffsetReq);
    return ge::GRAPH_SUCCESS;
}

void FusedExtendConv2dTiling::FillFusedCacheTilingInputArgs()
{
    static_cast<ConvInputArgs&>(fusedCacheInputArgs_) = cacheInputArgs_;
    fusedCacheInputArgs_.fusedSchemaVersion = 3;
    fusedCacheInputArgs_.fuseType = fusedState_.fuseType;
    fusedCacheInputArgs_.hasRequant = fusedState_.hasRequant;
    fusedCacheInputArgs_.yDtype = fusedState_.yDtype;
    fusedCacheInputArgs_.yReqDtype = fusedState_.yReqDtype;
    fusedCacheInputArgs_.hasScaleDeq = fusedState_.hasScaleDeq;
    fusedCacheInputArgs_.scaleDeqDtype = fusedState_.scaleDeqDtype;
    fusedCacheInputArgs_.hasScaleReq = fusedState_.hasScaleReq;
    fusedCacheInputArgs_.scaleReqMode = fusedState_.scaleReqMode;
    fusedCacheInputArgs_.scaleReqDtype = fusedState_.scaleReqDtype;
    fusedCacheInputArgs_.hasOffsetReq = fusedState_.hasOffsetReq;
    fusedCacheInputArgs_.hasX2 = fusedState_.hasX2;
    fusedCacheInputArgs_.hasReluWeight = fusedState_.hasReluWeight;
    fusedCacheInputArgs_.hasReluValue = fusedState_.hasReluValue;
}

bool FusedExtendConv2dTiling::GetTilingFromCache()
{
    if (!CheckSupportCacheTiling()) {
        return false;
    }
    FusedConv2dTilingCache& tilingCache = FusedConv2dTilingCache::GetInstance();
    GetCacheTilingInputArgs();
    FillFusedCacheTilingInputArgs();
    if (tilingCache.GetCachedTiling(fusedCacheInputArgs_, cachedTilingData_)) {
        TranslateCachedTilingData();
        return true;
    }
    return false;
}

bool FusedExtendConv2dTiling::AddTilingToCache()
{
    if (!CheckSupportCacheTiling()) {
        return false;
    }
    FusedConv2dTilingCache& tilingCache = FusedConv2dTilingCache::GetInstance();
    if (tilingCache.GetCacheSize() == MAX_CACHE_SIZE) {
        return false;
    }
    GetCacheTilingInputArgs();
    FillFusedCacheTilingInputArgs();
    GetCachedTilingData();
    return tilingCache.AddCachedTiling(fusedCacheInputArgs_, cachedTilingData_);
}

bool FusedExtendConv2dTiling::IsRepoShapeConsistent()
{
    return tilingData_.get_cin() == shapeInfo_.ci && tilingData_.get_hin() == shapeInfo_.hi &&
           tilingData_.get_win() == shapeInfo_.wi && tilingData_.get_cout() == shapeInfo_.co &&
           tilingData_.get_kh() == shapeInfo_.kh && tilingData_.get_kw() == shapeInfo_.kw &&
           tilingData_.get_hout() == shapeInfo_.ho && tilingData_.get_wout() == shapeInfo_.wo &&
           tilingData_.get_strideH() == attrInfo_.strideH && tilingData_.get_strideW() == attrInfo_.strideW &&
           tilingData_.get_dilationH() == attrInfo_.dilationH && tilingData_.get_dilationW() == attrInfo_.dilationW &&
           tilingData_.get_padTop() == attrInfo_.padTop && tilingData_.get_padBottom() == attrInfo_.padBottom &&
           tilingData_.get_padLeft() == attrInfo_.padLeft && tilingData_.get_padRight() == attrInfo_.padRight &&
           tilingData_.get_groups() == attrInfo_.groups;
}

Conv2dBaseTiling::RepoTilingResult FusedExtendConv2dTiling::ValidateRepoTiling()
{
    // A KB entry for another shape may fall back to online tiling. Once the KB entry matches the current shape, the
    // Fused vector-tail path must route to a small-kernel template; otherwise fail immediately and never fall back.
    if (!IsRepoShapeConsistent()) {
        OP_LOGW(paramInfo_.nodeType.c_str(),
                "AscendC: tiling from the %s knowledge base is for another shape (cin %u, hin %lu, win %lu, cout %u, "
                "kh %u, kw %u, hout %lu, wout %lu, stride %u/%u, groups %u), fall back to online tiling.",
                tuningtiling::FUSED_EXTENDCONV2D_KB_BANK, tilingData_.get_cin(),
                static_cast<uint64_t>(tilingData_.get_hin()), static_cast<uint64_t>(tilingData_.get_win()),
                tilingData_.get_cout(), tilingData_.get_kh(), tilingData_.get_kw(),
                static_cast<uint64_t>(tilingData_.get_hout()), static_cast<uint64_t>(tilingData_.get_wout()),
                tilingData_.get_strideH(), tilingData_.get_strideW(), tilingData_.get_groups());
        return RepoTilingResult::FALLBACK_ONLINE;
    }
    SetNumBlocksRes();
    if (GetSmallKernelVal() == CONV_NOT_SMALL_KERNEL) {
        const char* rejectReason = smallKernelRejectReason_ != nullptr ? smallKernelRejectReason_ :
                                                                         "unknown small-kernel constraint";
        OP_LOGE(context_->GetNodeType(),
                "FusedExtendConv2D KB tiling matched the current shape but GetSmallKernelVal selected "
                "CONV_NOT_SMALL_KERNEL (fuse_type=%u, dual_output=%u, has_requant=%u, y_dtype=%d, y_req_dtype=%d). "
                "Reason: %s. FusedExtendConv2D supports only the 5162 small-kernel UB template; legacy tiling is not "
                "allowed.",
                static_cast<unsigned>(fusedState_.fuseType), static_cast<unsigned>(fixpipeInfo_.dualOutput),
                static_cast<unsigned>(fusedState_.hasRequant), static_cast<int>(fusedState_.yDtype),
                static_cast<int>(fusedState_.yReqDtype), rejectReason);
        return RepoTilingResult::FATAL_ERROR;
    }
    return RepoTilingResult::APPLIED;
}

const char* FusedExtendConv2dTiling::GetKBTilingBankName() const { return tuningtiling::FUSED_EXTENDCONV2D_KB_BANK; }

void FusedExtendConv2dTiling::GetTilingInputArgs(shared_ptr<void>& inputArgs, size_t& size)
{
    // FusedExtendConv2D uses the independent KB schema (schemaVersion=3) instead of legacy reserved bit fields.
    shared_ptr<tuningtiling::FusedExtendConv2DInputArgs>
        fusedInput = std::make_shared<tuningtiling::FusedExtendConv2DInputArgs>();
    fusedInput->aDtype = descInfo_.fMapDtype;
    fusedInput->bDtype = descInfo_.weightDtype;
    fusedInput->cDtype = descInfo_.outDtype;
    fusedInput->biasDtype = descInfo_.biasDtype;
    fusedInput->aShapeN = shapeInfo_.batch;
    fusedInput->aShapeH = shapeInfo_.hi;
    fusedInput->aShapeW = shapeInfo_.wi;
    fusedInput->bShapeN = shapeInfo_.co;
    fusedInput->bShapeC = shapeInfo_.ci / attrInfo_.groups;
    fusedInput->bShapeH = shapeInfo_.kh;
    fusedInput->bShapeW = shapeInfo_.kw;
    fusedInput->cShapeH = shapeInfo_.ho;
    fusedInput->cShapeW = shapeInfo_.wo;
    fusedInput->aFormat = descInfo_.fMapFormat;
    fusedInput->bFormat = descInfo_.weightFormat;
    fusedInput->cFormat = descInfo_.outFormat;
    fusedInput->groups = attrInfo_.groups;
    fusedInput->strideH = attrInfo_.strideH;
    fusedInput->strideW = attrInfo_.strideW;
    fusedInput->dilationH = attrInfo_.dilationH;
    fusedInput->dilationW = attrInfo_.dilationW;
    fusedInput->padTop = attrInfo_.padTop;
    fusedInput->padBottom = attrInfo_.padBottom;
    fusedInput->padLeft = attrInfo_.padLeft;
    fusedInput->padRight = attrInfo_.padRight;
    fusedInput->biasFlag = flagInfo_.hasBias;
    fusedInput->hf32Flag = (attrInfo_.hf32Mode == 1);
    fusedInput->schemaVersion = tuningtiling::FUSED_EXTENDCONV2D_KB_SCHEMA_VERSION;
    fusedInput->actType = fixpipeInfo_.actType;
    fusedInput->fuseType = fusedState_.fuseType;
    fusedInput->hasRequant = fusedState_.hasRequant;
    fusedInput->dualOutput = fixpipeInfo_.dualOutput;
    fusedInput->yDtype = fusedState_.yDtype;
    fusedInput->yReqDtype = fusedState_.yReqDtype;
    fusedInput->hasScaleDeq = fusedState_.hasScaleDeq;
    fusedInput->scaleDeqMode = fixpipeInfo_.quantMode0;
    fusedInput->scaleDeqDtypeCode = fusedState_.scaleDeqDtype == static_cast<int32_t>(ge::DataType::DT_INT64) ?
                                        1U :
                                        (fusedState_.scaleDeqDtype == static_cast<int32_t>(ge::DataType::DT_UINT64) ?
                                             2U :
                                             0U);
    fusedInput->hasScaleReq = fusedState_.hasScaleReq;
    fusedInput->scaleReqMode = fusedState_.scaleReqMode;
    fusedInput->scaleReqDtypeCode = fusedState_.scaleReqDtype == static_cast<int32_t>(ge::DataType::DT_INT64) ?
                                        1U :
                                        (fusedState_.scaleReqDtype == static_cast<int32_t>(ge::DataType::DT_UINT64) ?
                                             2U :
                                             (fusedState_.scaleReqDtype ==
                                                      static_cast<int32_t>(ge::DataType::DT_FLOAT) ?
                                                  3U :
                                                  0U));
    fusedInput->hasOffsetReq = fusedState_.hasOffsetReq;
    fusedInput->hasX2 = fusedState_.hasX2;
    fusedInput->hasReluWeight = fusedState_.hasReluWeight;
    fusedInput->hasReluValue = fusedState_.hasReluValue;
    inputArgs = fusedInput;
    size = sizeof(tuningtiling::FusedExtendConv2DInputArgs);
    OP_LOGD(paramInfo_.nodeType.c_str(),
            "AscendC: FusedExtendConv2D KB v3 input args: schemaVersion: %u, actType: %u, fuseType: %u, "
            "hasRequant: %u, dualOutput: %u, yDtype: %d, yReqDtype: %d, hasScaleDeq: %u, scaleDeqMode: %u, "
            "scaleDeqDtypeCode: %u, hasScaleReq: %u, scaleReqMode: %u, scaleReqDtypeCode: %u, "
            "hasOffsetReq: %u, hasX2: %u, hasReluWeight: %u, hasReluValue: %u.",
            fusedInput->schemaVersion, fusedInput->actType, fusedInput->fuseType, fusedInput->hasRequant,
            fusedInput->dualOutput, fusedInput->yDtype, fusedInput->yReqDtype, fusedInput->hasScaleDeq,
            fusedInput->scaleDeqMode, fusedInput->scaleDeqDtypeCode, fusedInput->hasScaleReq, fusedInput->scaleReqMode,
            fusedInput->scaleReqDtypeCode, fusedInput->hasOffsetReq, fusedInput->hasX2, fusedInput->hasReluWeight,
            fusedInput->hasReluValue);
}

bool FusedExtendConv2dTiling::IsUbQuantFlowFor5162(bool dualOutput) const
{
    return flagInfo_.fusedExtendConvFlag && dualOutput && descInfo_.out1Dtype == ge::DataType::DT_INT8 &&
           fusedState_.hasRequant != 0;
}

void FusedExtendConv2dTiling::AdjustSmallKernelUbTilingFor5162(uint64_t& nL0, uint64_t& hoL0)
{
    // Invoked by the shared PostTiling only after the small-kernel decision/key and cache storage are complete:
    // this re-search must never influence the small-kernel template selection or cached decision inputs.
    // FusedExtendConv2D on 5162 runs its Vector tail in UB. UB flow double buffering requires the tile to fit half
    // of the UB flow budget. Keep the analytic tiling when already DB-capable; otherwise search a smaller
    // (nL0, hoL0) tile. Fall back to the original tiling if even (n0, 1) cannot meet the threshold.
    // The cut-k template returns before the UB DB search in the legacy flow; keep it untouched here as well.
    const bool kernelSplit = tilingData_.get_khConv() > 0 && tilingData_.get_khConv() < tilingData_.get_kernelH();
    if (kernelSplit || !flagInfo_.fusedExtendConvFlag || !MatchesFusedUbFusion(fusedState_.fuseType)) {
        return;
    }
    const uint64_t n0 = convOpsConstParams_.n0;
    const uint64_t quantBytesPerElem = fusedState_.hasRequant != 0 ? 5UL : 4UL;
    const uint64_t dbThreshold = FUSED_UB_DB_BUDGET_BYTES / (CONST_VALUE_2 * quantBytesPerElem);
    const uint64_t singleCoreCo = tilingData_.get_singleCoreCo();
    const uint64_t singleCoreHo = tilingData_.get_singleCoreHo();
    const uint64_t singleCoreWo = tilingData_.get_singleCoreWo();
    const uint64_t woL0 = tilingData_.get_woL0() == 0 ? 1UL : tilingData_.get_woL0();
    const uint64_t fullWo = shapeInfo_.wo;
    const uint64_t curElems = FusedUbTileElems(nL0, hoL0, woL0, singleCoreHo, singleCoreWo, singleCoreHo, singleCoreWo,
                                               fullWo);
    if (curElems <= dbThreshold || nL0 < n0 || hoL0 == 0) {
        return;
    }
    FusedUbDbCandidate best;
    bool found = false;
    // Keep nL0 on n0 boundaries and search smaller tiles. Tile count is primary; ties prefer the larger tile,
    // then larger nL0, then larger hoL0.
    for (uint64_t candN = n0; candN <= nL0; candN += n0) {
        for (uint64_t candH = hoL0; candH >= 1; --candH) {
            const uint64_t elems = FusedUbTileElems(candN, candH, woL0, singleCoreHo, singleCoreWo, singleCoreHo,
                                                    singleCoreWo, fullWo);
            if (elems > dbThreshold) {
                continue;
            }
            const uint64_t tiles = ConvCeilDiv(singleCoreCo, candN) * ConvCeilDiv(singleCoreHo, candH);
            const uint64_t area = candN * candH;
            const bool better = !found || tiles < best.tiles ||
                                (tiles == best.tiles &&
                                 (area > best.tileArea ||
                                  (area == best.tileArea && (candN > best.n || (candN == best.n && candH > best.h)))));
            if (better) {
                best = {candN, candH, tiles, area};
                found = true;
            }
        }
    }
    if (found) {
        OP_LOGD(paramInfo_.nodeType.c_str(),
                "AscendC: 5162 FusedExtendConv2D UB DB tiling search: nL0 %lu -> %lu, hoL0 %lu -> %lu, "
                "elems %lu -> %lu, threshold %lu, tiles %lu.",
                nL0, best.n, hoL0, best.h, curElems,
                FusedUbTileElems(best.n, best.h, woL0, singleCoreHo, singleCoreWo, singleCoreHo, singleCoreWo, fullWo),
                dbThreshold, best.tiles);
        nL0 = best.n;
        hoL0 = best.h;
    } else {
        OP_LOGD(paramInfo_.nodeType.c_str(),
                "AscendC: 5162 FusedExtendConv2D UB DB tiling search found no better tile (curElems=%lu, "
                "threshold=%lu); keep original nL0=%lu, hoL0=%lu.",
                curElems, dbThreshold, nL0, hoL0);
    }
}

bool FusedExtendConv2dTiling::ValidateUbPostProcessTilingKey(uint64_t) const
{
    // FusedExtendConv2D always requires a small-kernel UB template. The base SetTilingKey logs the rejection reason
    // recorded by GetSmallKernelVal and returns GRAPH_FAILED when this hook rejects the tiling.
    return false;
}

ge::graphStatus FusedExtendConv2dTiling::PostTiling()
{
    tilingData_.set_fuseType(fusedState_.fuseType);
    return Conv2dBaseTiling::PostTiling();
}

} // namespace conv_ops_tiling
} // namespace optiling
