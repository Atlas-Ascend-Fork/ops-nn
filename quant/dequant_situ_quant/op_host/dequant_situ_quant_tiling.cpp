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
 * \file dequant_situ_quant_tiling.cpp
 * \brief
 */

#include <cmath>
#include <cstdint>
#include <algorithm>
#include <limits>
#include <string>
#include "tiling/tiling_api.h"
#include "dequant_situ_quant_tiling.h"
#include "op_host/tiling_util.h"
#include "op_host/tiling_templates_registry.h"
#include <vector>
#include "util/shape_util.h"
#include "base/err_msg.h"

#define CHECK_FAIL(cont, cond, ...)                      \
    do {                                                 \
        if (cond) {                                      \
            OP_LOGE(cont->GetNodeName(), ##__VA_ARGS__); \
            return ge::GRAPH_FAILED;                     \
        }                                                \
    } while (0)

namespace optiling {
using Ops::NN::Optiling::TilingBaseClass;
using Ops::NN::Optiling::TilingRegistry;

// Reserved UB space for TPipe/TQue management overhead, buffer alignment and
// high-level API temporaries. Tiling must account for it so that the estimate
// never reports "fits" while the kernel-side InitBuffer actually runs out.
constexpr uint32_t UB_RESERVED_BUFF = 8192;
constexpr uint32_t ALIGN_UINT_IN_CACHE_32B = 32;
constexpr uint32_t PACK_UINT_IN_CACHE_512B = 512;
constexpr uint32_t DEFAULT_BUFFER_NUM = 2;
constexpr uint32_t MAX_CORE_NUMBER = 64;
constexpr uint32_t PERFORMANCE_COL_LEN = 1536;
constexpr uint32_t PERFORMANCE_ROW_LEN = 128;
constexpr uint32_t MIN_CORE = 12;
constexpr uint64_t USER_WORKSPACE = 16777216; // 16 * 1024 * 1024
constexpr uint64_t BLOCK_BYTES = 32;
constexpr uint64_t BYTES_PER_FP32 = sizeof(float);
constexpr uint64_t BYTES_DEQUANT_BIAS_PER_ELEM = 2 * BYTES_PER_FP32; // bias按输入宽度2H展开
constexpr uint64_t BYTES_QUANT_SCALE_DYNAMIC = BYTES_PER_FP32;       // 动态: smooth scale[H]
constexpr uint64_t BYTES_QUANT_SCALE_STATIC = 2 * BYTES_PER_FP32;    // 静态: scale+offset[2H]

constexpr size_t INDEX_IN_X = 0;
constexpr size_t INDEX_IN_WEIGHT_SCALE = 1;
constexpr size_t INDEX_IN_ACTIVATION_SCALE = 2;
constexpr size_t INDEX_IN_BIAS = 3;
constexpr size_t INDEX_IN_QUANT_SCALE = 4;
constexpr size_t INDEX_IN_QUANT_OFFSET = 5;
constexpr size_t INDEX_IN_GROUP_INDEX = 6;
constexpr int64_t NUM_TWO = 2;
constexpr int64_t QUANT_TYPE_STATIC = 0;
constexpr int64_t QUANT_TYPE_DYNAMIC = 1;

void DequantSituQuantTiling::Reset()
{
    opName = nullptr;
    totalCore = 0;
    totalUsedCoreNum = 0;
    inputDTypeLen = 1;
    ubMinBlockLen = ALIGN_UINT_IN_CACHE_32B / inputDTypeLen;
    cacheLineLen = PACK_UINT_IN_CACHE_512B / inputDTypeLen;
    maxTileLen = 0;
    optBaseRowLen = 0;
    optBaseColLen = 0;
    workspaceSize_ = 0;
    hasDequantBias = false;
    hasQuantScale = false;
    hasQuantOffset = false;
    quantIsOne = false;
    quantOffsetIsOne_ = false;
    weightScaleIsOne_ = false;
    activationScaleIsOne_ = false;
    biasIsOne_ = false;
    dequantScaleIsOne = false;
    dequantBiasIsOne = false;
    activateLeft = 0;
    quantType = 0;
    beta = 4.0f;
    linearBeta = 25.0f;
    quantScaleShapeSize = 0;
    inDimx = 0;
    inDimy = 0;
    outDimy = 0;
    xDtype_ = ge::DT_INT8;
    isPreDequantized_ = false;
    hasWeightScale_ = false;
    hasActivationScale_ = false;
    hasGroupIndex_ = false;
    expertNum_ = 1;
}

bool DequantSituQuantTiling::IsCapable()
{
    if (Ops::NN::OpTiling::IsRegbaseSocVersion(context_)) {
        return false;
    }
    return true;
}

ge::graphStatus DequantSituQuantTiling::GetPlatformInfo()
{
    auto platformInfo = context_->GetPlatformInfo();
    if (platformInfo == nullptr) {
        const std::string msgOpName = std::string(Ops::Base::GetOpInfo(context_));
        const std::string msgReason = (std::string(__func__) + ": " + "fail to get platform info");
        OP_LOGE_WITHOUT_REPORT(msgOpName.c_str(), "%s", msgReason.c_str());
        REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                  (std::vector<const char*>{msgOpName.c_str(), msgReason.c_str()}));
        return ge::GRAPH_FAILED;
    };
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    totalCore = ascendcPlatform.GetCoreNumAiv();
    aicoreParams_.numBlocks = totalCore;
    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    aicoreParams_.ubSize = ubSizePlatForm;
    socVersion = ascendcPlatform.GetSocVersion();
    return ge::GRAPH_SUCCESS;
}

bool DequantSituQuantTiling::SetAttrs(const gert::RuntimeAttrs* attrs)
{
    auto betaPtr = attrs->GetAttrPointer<float>(0);
    beta = (betaPtr == nullptr) ? 4.0f : *betaPtr;
    OP_CHECK_IF(beta == 0.0f,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "beta", std::to_string(beta),
                                                      "beta must not be 0"),
                return false);

    auto linearBetaPtr = attrs->GetAttrPointer<float>(1);
    linearBeta = (linearBetaPtr == nullptr) ? 25.0f : *linearBetaPtr;

    auto isActivateLeftPtr = attrs->GetBool(2);
    bool isActivateLeft = isActivateLeftPtr == nullptr ? true : *isActivateLeftPtr;
    activateLeft = (isActivateLeft ? 1 : 0);

    auto str = attrs->GetStr(3);
    if (str == nullptr) {
        const std::string msgOpName = (context_ == nullptr || context_->GetNodeName() == nullptr ?
                                           "dequant_situ_quant" :
                                           context_->GetNodeName());
        const std::string msgReason = (std::string(__func__) + ": " +
                                       "The default quant_type attribute is unavailable in the Tiling context; check "
                                       "attribute registration.");
        OP_LOGE_WITHOUT_REPORT(msgOpName.c_str(), "%s", msgReason.c_str());
        REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                  (std::vector<const char*>{msgOpName.c_str(), msgReason.c_str()}));
        return false;
    };
    std::string quantTypeAttr{str};
    std::transform(quantTypeAttr.begin(), quantTypeAttr.end(), quantTypeAttr.begin(), ::tolower);
    OP_CHECK_IF((quantTypeAttr != "static") && (quantTypeAttr != "dynamic"),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "quant_type", quantTypeAttr.c_str(),
                                                      "quant_type should be static or dynamic with case insensitive"),
                return false);
    quantType = ((quantTypeAttr == "static") ? QUANT_TYPE_STATIC : QUANT_TYPE_DYNAMIC);

    tilingData.set_activateLeft(activateLeft);
    tilingData.set_beta(beta);
    tilingData.set_linearBeta(linearBeta);
    tilingData.set_quantType(quantType);
    return true;
}

ge::graphStatus DequantSituQuantTiling::CheckInputShapesInt8(int64_t dimNum, int64_t inDimy, int64_t outDimy,
                                                             const gert::Shape& xShape)
{
    CHECK_FAIL(context_, dimNum <= 1, "The shape dim of x can not be less than 2");

    // weight_scale: required, shape [inDimy] or [1]
    auto weightScaleShapePtr = context_->GetOptionalInputShape(INDEX_IN_WEIGHT_SCALE);
    OP_CHECK_IF(weightScaleShapePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "weight_scale"),
                return ge::GRAPH_FAILED);
    uint64_t weightScaleSize = weightScaleShapePtr->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(
        weightScaleSize != static_cast<uint64_t>(inDimy) && weightScaleSize != 1,
        OP_LOGE_FOR_INVALID_SHAPESIZE(context_->GetNodeName(), "weight_scale", std::to_string(weightScaleSize).c_str(),
                                      (std::to_string(inDimy) + " or 1").c_str()),
        return ge::GRAPH_FAILED);
    // Scalar (shape [1]) flag is host-authoritative and delivered via tiling,
    // because kernel-side GlobalTensor::GetSize() is unreliable for aclnn GM_ADDR.
    dequantScaleIsOne = (weightScaleSize == 1);

    // activation_scale: must be absent for int8
    OP_CHECK_IF(context_->GetOptionalInputShape(INDEX_IN_ACTIVATION_SCALE) != nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "activation_scale",
                                                         "activation_scale must be absent for int8 x"),
                return ge::GRAPH_FAILED);

    // bias: optional, shape [inDimy] or [1]
    auto biasShapePtr = context_->GetOptionalInputShape(INDEX_IN_BIAS);
    hasDequantBias = (biasShapePtr != nullptr);
    tilingData.set_dequantBiasIsEmpty(!hasDequantBias);
    dequantBiasIsOne = false;
    if (hasDequantBias) {
        uint64_t biasSize = biasShapePtr->GetStorageShape().GetShapeSize();
        OP_CHECK_IF(biasSize != static_cast<uint64_t>(inDimy) && biasSize != 1,
                    OP_LOGE_FOR_INVALID_SHAPESIZE(context_->GetNodeName(), "bias", std::to_string(biasSize).c_str(),
                                                  (std::to_string(inDimy) + " or 1").c_str()),
                    return ge::GRAPH_FAILED);
        dequantBiasIsOne = (biasSize == 1);
    }

    // quant_scale: optional, shape [outDimy] or [1]
    auto quantScaleShapePtr = context_->GetOptionalInputShape(INDEX_IN_QUANT_SCALE);
    hasQuantScale = (quantScaleShapePtr != nullptr);
    tilingData.set_quantScaleIsEmpty(!hasQuantScale);
    if (hasQuantScale) {
        quantScaleShapeSize = quantScaleShapePtr->GetStorageShape().GetShapeSize();
        OP_CHECK_IF(quantScaleShapeSize != static_cast<uint64_t>(outDimy) && quantScaleShapeSize != 1,
                    OP_LOGE_FOR_INVALID_SHAPESIZE(context_->GetNodeName(), "quant_scale",
                                                  std::to_string(quantScaleShapeSize).c_str(),
                                                  (std::to_string(outDimy) + " or 1").c_str()),
                    return ge::GRAPH_FAILED);
        quantIsOne = (quantScaleShapeSize == 1);
    } else {
        quantIsOne = false;
    }
    tilingData.set_quantIsOne(quantIsOne);

    // quant_offset: optional (only static), shape [outDimy] or [1]
    auto quantOffsetShapePtr = context_->GetOptionalInputShape(INDEX_IN_QUANT_OFFSET);
    hasQuantOffset = (quantOffsetShapePtr != nullptr);
    tilingData.set_quantOffsetIsEmpty(!hasQuantOffset);
    if (quantType == QUANT_TYPE_STATIC) {
        OP_CHECK_IF(!hasQuantScale, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "quant_scale"),
                    return ge::GRAPH_FAILED);
        if (hasQuantOffset) {
            uint64_t quantOffsetSize = quantOffsetShapePtr->GetStorageShape().GetShapeSize();
            OP_CHECK_IF(quantOffsetSize != static_cast<uint64_t>(outDimy) && quantOffsetSize != 1,
                        OP_LOGE_FOR_INVALID_SHAPESIZE(context_->GetNodeName(), "quant_offset",
                                                      std::to_string(quantOffsetSize).c_str(),
                                                      (std::to_string(outDimy) + " or 1").c_str()),
                        return ge::GRAPH_FAILED);
            quantOffsetIsOne_ = (quantOffsetSize == 1);
        }
    } else {
        // quant_offset is only meaningful for static quant; a dynamic quant call
        // that passes quant_offset would make the kernel write past quantBuf_.
        OP_CHECK_IF(hasQuantOffset,
                    OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "quant_offset",
                                                             "quant_offset is only valid when quant_type is static"),
                    return ge::GRAPH_FAILED);
    }
    tilingData.set_quantOffsetIsOne(quantOffsetIsOne_ ? 1 : 0);

    // group_index: must be absent for int8
    OP_CHECK_IF(context_->GetOptionalInputShape(INDEX_IN_GROUP_INDEX) != nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "group_index",
                                                         "group_index must be absent for int8 x"),
                return ge::GRAPH_FAILED);

    // check output shapes
    auto yShapePtr = context_->GetOutputShape(0);
    if (yShapePtr == nullptr) {
        const std::string msgOpName = std::string(((context_) == nullptr || (context_)->GetNodeName() == nullptr ?
                                                       "dequant_situ_quant" :
                                                       (context_)->GetNodeName()));
        OP_LOGE_WITHOUT_REPORT(msgOpName.c_str(), "%s",
                               "Tiling framework object yShapePtr is unavailable; check the operator registration and "
                               "context construction.");
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{msgOpName.c_str(), "Tiling framework object yShapePtr is unavailable; check the "
                                                         "operator registration and context construction."}));
        return ge::GRAPH_FAILED;
    };
    const gert::Shape yShape = yShapePtr->GetStorageShape();
    OP_CHECK_IF(yShape.GetDimNum() != static_cast<size_t>(dimNum),
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "y", Ops::Base::ToString(yShape),
                                                      "y shape dim must equal to x shape dim"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(yShape.GetShapeSize() == 0,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "y", Ops::Base::ToString(yShape),
                                                      "y must not be an empty tensor"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(yShape.GetDim(dimNum - 1) != outDimy,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "y", Ops::Base::ToString(yShape),
                                                      "y last dim must be x last dim / 2"),
                return ge::GRAPH_FAILED);
    // Leading dims of y must match x exactly: the kernel writes rows x leading dims
    // unconditionally, so a smaller declared y would be written out of bounds.
    for (int64_t i = 0; i < dimNum - 1; i++) {
        OP_CHECK_IF(yShape.GetDim(i) != xShape.GetDim(i),
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "y", Ops::Base::ToString(yShape),
                                                          "y leading dims must match x leading dims"),
                    return ge::GRAPH_FAILED);
    }

    auto yScaleShapePtr = context_->GetOutputShape(1);
    if (yScaleShapePtr == nullptr) {
        const std::string msgOpName = std::string(((context_) == nullptr || (context_)->GetNodeName() == nullptr ?
                                                       "dequant_situ_quant" :
                                                       (context_)->GetNodeName()));
        OP_LOGE_WITHOUT_REPORT(msgOpName.c_str(), "%s",
                               "Tiling framework object yScaleShapePtr is unavailable; check the operator registration "
                               "and context construction.");
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{msgOpName.c_str(), "Tiling framework object yScaleShapePtr is unavailable; check "
                                                         "the operator registration and context construction."}));
        return ge::GRAPH_FAILED;
    };
    const gert::Shape yScaleShape = yScaleShapePtr->GetStorageShape();
    OP_CHECK_IF(
        yScaleShape.GetShapeSize() == 0,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "y_scale", Ops::Base::ToString(yScaleShape),
                                              "y_scale must not be an empty tensor"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        yScaleShape.GetDimNum() != static_cast<size_t>(dimNum) - 1,
        OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "y_scale", Ops::Base::ToString(yScaleShape),
                                              "y_scale shape must be x.shape[:-1]"),
        return ge::GRAPH_FAILED);
    for (int64_t i = 0; i < dimNum - 1; i++) {
        OP_CHECK_IF(
            yScaleShape.GetDim(i) != xShape.GetDim(i),
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "y_scale", Ops::Base::ToString(yScaleShape),
                                                  "y_scale dims must match x leading dims"),
            return ge::GRAPH_FAILED);
    }

    tilingData.set_expertNum(1);
    tilingData.set_hasGroupIndex(0);
    tilingData.set_hasActivationScale(0);
    tilingData.set_isPreDequantized(0);
    tilingData.set_inputWidth(0);
    tilingData.set_outputWidth(0);
    tilingData.set_weightScaleIsOne(0);
    tilingData.set_activationScaleIsOne(0);
    tilingData.set_biasIsOne(0);
    tilingData.set_dequantScaleIsOne(dequantScaleIsOne);
    tilingData.set_dequantBiasIsOne(dequantBiasIsOne);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DequantSituQuantTiling::ValidateInt32Contract()
{
    // quant_scale/quant_offset must be absent
    OP_CHECK_IF(context_->GetOptionalInputShape(INDEX_IN_QUANT_SCALE) != nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "quant_scale",
                                                         "quant_scale is not supported for int32 x"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context_->GetOptionalInputShape(INDEX_IN_QUANT_OFFSET) != nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "quant_offset",
                                                         "quant_offset is not supported for int32 x"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(quantType != QUANT_TYPE_DYNAMIC,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "quant_type", std::to_string(quantType),
                                                      "quant_type must be dynamic for int32 x"),
                return ge::GRAPH_FAILED);

    // weight_scale: required
    auto weightScaleShapePtr = context_->GetOptionalInputShape(INDEX_IN_WEIGHT_SCALE);
    OP_CHECK_IF(weightScaleShapePtr == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "weight_scale"),
                return ge::GRAPH_FAILED);

    // activation_scale: required
    auto activationScaleShapePtr = context_->GetOptionalInputShape(INDEX_IN_ACTIVATION_SCALE);
    OP_CHECK_IF(activationScaleShapePtr == nullptr,
                OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "activation_scale"), return ge::GRAPH_FAILED);

    // group_index: optional
    auto groupIndexShapePtr = context_->GetOptionalInputShape(INDEX_IN_GROUP_INDEX);
    hasGroupIndex_ = (groupIndexShapePtr != nullptr);

    expertNum_ = 1;
    if (hasGroupIndex_) {
        const gert::Shape groupIndexShape = groupIndexShapePtr->GetStorageShape();
        OP_CHECK_IF(groupIndexShape.GetDimNum() != 1 || groupIndexShape.GetDim(0) <= 0,
                    OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "group_index",
                                                          Ops::Base::ToString(groupIndexShape),
                                                          "group_index must be a non-empty 1-D tensor"),
                    return ge::GRAPH_FAILED);
        expertNum_ = static_cast<uint32_t>(groupIndexShape.GetDim(0));
    }

    // weight_scale shape validation: (2H,) / (1,) without group_index,
    // [expertNum, 2H] with group_index (per-expert scales cannot be scalar)
    const gert::Shape weightScaleShape = weightScaleShapePtr->GetStorageShape();
    const bool weightShapeValid = hasGroupIndex_ ?
                                      (weightScaleShape.GetDimNum() == 2 &&
                                       weightScaleShape.GetDim(0) == static_cast<int64_t>(expertNum_) &&
                                       weightScaleShape.GetDim(1) == inDimy) :
                                      ((weightScaleShape.GetDimNum() == 1 && weightScaleShape.GetDim(0) == inDimy) ||
                                       (weightScaleShape.GetDimNum() == 1 && weightScaleShape.GetDim(0) == 1) ||
                                       (weightScaleShape.GetDimNum() == 2 && weightScaleShape.GetDim(0) == 1 &&
                                        weightScaleShape.GetDim(1) == inDimy));
    OP_CHECK_IF(!weightShapeValid,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    context_->GetNodeName(), "weight_scale", Ops::Base::ToString(weightScaleShape),
                    std::string("weight_scale must have shape [expert_count,input_width] when group_index is present, "
                                "otherwise [input_width] or [1,input_width]; expert_count=") +
                        std::to_string(expertNum_) + ", input_width=" + std::to_string(inDimy)),
                return ge::GRAPH_FAILED);
    weightScaleIsOne_ = !hasGroupIndex_ && weightScaleShape.GetShapeSize() == 1;
    tilingData.set_weightScaleIsOne(weightScaleIsOne_ ? 1 : 0);

    // activation_scale shape: (1,) per the API contract, or one value per row
    const gert::Shape activationScaleShape = activationScaleShapePtr->GetStorageShape();
    const bool actScaleValid = (activationScaleShape.GetDimNum() == 1 ||
                                (activationScaleShape.GetDimNum() == 2 && activationScaleShape.GetDim(1) == 1)) &&
                               (activationScaleShape.GetShapeSize() == inDimx ||
                                activationScaleShape.GetShapeSize() == 1);
    OP_CHECK_IF(!actScaleValid,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(
                    context_->GetNodeName(), "activation_scale", Ops::Base::ToString(activationScaleShape),
                    "activation_scale must be (1,) or contain one FP32 value per row"),
                return ge::GRAPH_FAILED);
    activationScaleIsOne_ = activationScaleShape.GetShapeSize() == 1;
    tilingData.set_activationScaleIsOne(activationScaleIsOne_ ? 1 : 0);

    // bias: optional, same shape contract as weight_scale
    auto biasShapePtr = context_->GetOptionalInputShape(INDEX_IN_BIAS);
    hasDequantBias = (biasShapePtr != nullptr);
    tilingData.set_dequantBiasIsEmpty(!hasDequantBias);
    if (hasDequantBias) {
        const gert::Shape biasShape = biasShapePtr->GetStorageShape();
        const bool biasShapeValid = hasGroupIndex_ ? (biasShape.GetDimNum() == 2 &&
                                                      biasShape.GetDim(0) == static_cast<int64_t>(expertNum_) &&
                                                      biasShape.GetDim(1) == inDimy) :
                                                     ((biasShape.GetDimNum() == 1 && biasShape.GetDim(0) == inDimy) ||
                                                      (biasShape.GetDimNum() == 1 && biasShape.GetDim(0) == 1) ||
                                                      (biasShape.GetDimNum() == 2 && biasShape.GetDim(0) == 1 &&
                                                       biasShape.GetDim(1) == inDimy));
        OP_CHECK_IF(
            !biasShapeValid,
            OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "bias", Ops::Base::ToString(biasShape),
                                                  "bias shape must match weight_scale"),
            return ge::GRAPH_FAILED);
        biasIsOne_ = !hasGroupIndex_ && biasShape.GetShapeSize() == 1;
    }
    tilingData.set_biasIsOne(biasIsOne_ ? 1 : 0);

    // check output shapes
    auto yShapePtr = context_->GetOutputShape(0);
    if (yShapePtr == nullptr) {
        const std::string msgOpName = std::string(((context_) == nullptr || (context_)->GetNodeName() == nullptr ?
                                                       "dequant_situ_quant" :
                                                       (context_)->GetNodeName()));
        OP_LOGE_WITHOUT_REPORT(msgOpName.c_str(), "%s",
                               "Tiling framework object yShapePtr is unavailable; check the operator registration and "
                               "context construction.");
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{msgOpName.c_str(), "Tiling framework object yShapePtr is unavailable; check the "
                                                         "operator registration and context construction."}));
        return ge::GRAPH_FAILED;
    };
    const gert::Shape yShape = yShapePtr->GetStorageShape();
    OP_CHECK_IF(yShape.GetDimNum() != 2 || yShape.GetDim(0) != inDimx || yShape.GetDim(1) != outDimy,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "y", Ops::Base::ToString(yShape),
                                                      "y shape must be [rows, input_width / 2]"),
                return ge::GRAPH_FAILED);

    auto yScaleShapePtr = context_->GetOutputShape(1);
    if (yScaleShapePtr == nullptr) {
        const std::string msgOpName = std::string(((context_) == nullptr || (context_)->GetNodeName() == nullptr ?
                                                       "dequant_situ_quant" :
                                                       (context_)->GetNodeName()));
        OP_LOGE_WITHOUT_REPORT(msgOpName.c_str(), "%s",
                               "Tiling framework object yScaleShapePtr is unavailable; check the operator registration "
                               "and context construction.");
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{msgOpName.c_str(), "Tiling framework object yScaleShapePtr is unavailable; check "
                                                         "the operator registration and context construction."}));
        return ge::GRAPH_FAILED;
    };
    const gert::Shape yScaleShape = yScaleShapePtr->GetStorageShape();
    OP_CHECK_IF(yScaleShape.GetDimNum() != 1 || yScaleShape.GetDim(0) != inDimx,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "y_scale",
                                                      Ops::Base::ToString(yScaleShape), "y_scale shape must be [rows]"),
                return ge::GRAPH_FAILED);

    // UB capacity check (xQueue and outQueue are double-buffered)
    const uint64_t inputBytes = static_cast<uint64_t>(inDimy) * sizeof(int32_t) * 2; // double buffer
    const uint64_t paramBytes = static_cast<uint64_t>(inDimy) * sizeof(float);
    // kernel tmpBuf_ holds sigmoid[alignH] + expNeg[alignH] + ones[8] (manual
    // sigmoid) and later Abs + maskTensor + tempInt32: (bufferWidth_+alignH)
    // floats, i.e. about 3*outDimy floats. Underestimating here lets large-H
    // inputs pass and fail in the kernel with a vector core exception.
    const uint64_t tempBytes = static_cast<uint64_t>(outDimy) * 3 * sizeof(float);
    const uint64_t outputBytes = (static_cast<uint64_t>(outDimy) * sizeof(int8_t) + BLOCK_BYTES) * 2; // double buffer
    const uint64_t requiredUb = inputBytes + paramBytes + (hasDequantBias ? paramBytes : 0) + tempBytes + outputBytes +
                                UB_RESERVED_BUFF;
    OP_CHECK_IF(aicoreParams_.ubSize < requiredUb,
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                    context_->GetNodeName(), "x", std::to_string(inDimy),
                    ("UB size " + std::to_string(aicoreParams_.ubSize) + " is smaller than required " +
                     std::to_string(requiredUb) + " bytes")),
                return ge::GRAPH_FAILED);

    tilingData.set_expertNum(expertNum_);
    tilingData.set_hasGroupIndex(hasGroupIndex_ ? 1 : 0);
    tilingData.set_hasActivationScale(1);
    tilingData.set_isPreDequantized(0);
    tilingData.set_inputWidth(static_cast<uint32_t>(inDimy));
    tilingData.set_outputWidth(static_cast<uint32_t>(outDimy));
    tilingData.set_quantScaleIsEmpty(1);
    tilingData.set_quantOffsetIsEmpty(1);
    tilingData.set_quantIsOne(0);
    tilingData.set_quantOffsetIsOne(0);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DequantSituQuantTiling::CheckInputShapesBF16()
{
    OP_CHECK_IF(quantType != QUANT_TYPE_DYNAMIC,
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "quant_type", std::to_string(quantType),
                                                      "quant_type must be dynamic for bfloat16/float16 x"),
                return ge::GRAPH_FAILED);

    OP_CHECK_IF(context_->GetOptionalInputShape(INDEX_IN_WEIGHT_SCALE) != nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "weight_scale",
                                                         "weight_scale must be absent for bfloat16/float16 x"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context_->GetOptionalInputShape(INDEX_IN_ACTIVATION_SCALE) != nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "activation_scale",
                                                         "activation_scale must be absent for bfloat16/float16 x"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context_->GetOptionalInputShape(INDEX_IN_BIAS) != nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "bias",
                                                         "bias must be absent for bfloat16/float16 x"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context_->GetOptionalInputShape(INDEX_IN_QUANT_SCALE) != nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "quant_scale",
                                                         "quant_scale must be absent for bfloat16/float16 x"),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(context_->GetOptionalInputShape(INDEX_IN_QUANT_OFFSET) != nullptr,
                OP_LOGE_FOR_INVALID_ARGUMENT_WITH_REASON(context_->GetNodeName(), "quant_offset",
                                                         "quant_offset must be absent for bfloat16/float16 x"),
                return ge::GRAPH_FAILED);

    // group_index is optional for bfloat16/float16 x: routed GMM1 outputs may
    // carry per-expert row groups with a dead tail; the kernel group loop skips
    // the dead rows. Counts are INT64 and the rows of each expert are consecutive.
    auto groupIndexShapePtr = context_->GetOptionalInputShape(INDEX_IN_GROUP_INDEX);
    hasGroupIndex_ = (groupIndexShapePtr != nullptr);
    expertNum_ = 1;
    if (hasGroupIndex_) {
        const gert::Shape groupIndexShape = groupIndexShapePtr->GetStorageShape();
        OP_CHECK_IF(groupIndexShape.GetDimNum() != 1 || groupIndexShape.GetDim(0) <= 0,
                    OP_LOGE(context_->GetNodeName(), "group_index must be a non-empty 1-D tensor"),
                    return ge::GRAPH_FAILED);
        expertNum_ = static_cast<uint32_t>(groupIndexShape.GetDim(0));
    }

    // check output shapes
    auto yShapePtr = context_->GetOutputShape(0);
    if (yShapePtr == nullptr) {
        const std::string msgOpName = std::string(((context_) == nullptr || (context_)->GetNodeName() == nullptr ?
                                                       "dequant_situ_quant" :
                                                       (context_)->GetNodeName()));
        OP_LOGE_WITHOUT_REPORT(msgOpName.c_str(), "%s",
                               "Tiling framework object yShapePtr is unavailable; check the operator registration and "
                               "context construction.");
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{msgOpName.c_str(), "Tiling framework object yShapePtr is unavailable; check the "
                                                         "operator registration and context construction."}));
        return ge::GRAPH_FAILED;
    };
    const gert::Shape yShape = yShapePtr->GetStorageShape();
    OP_CHECK_IF(yShape.GetDimNum() != 2 || yShape.GetDim(0) != inDimx || yShape.GetDim(1) != outDimy,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "y", Ops::Base::ToString(yShape),
                                                      "y shape must be [rows, input_width / 2]"),
                return ge::GRAPH_FAILED);

    auto yScaleShapePtr = context_->GetOutputShape(1);
    if (yScaleShapePtr == nullptr) {
        const std::string msgOpName = std::string(((context_) == nullptr || (context_)->GetNodeName() == nullptr ?
                                                       "dequant_situ_quant" :
                                                       (context_)->GetNodeName()));
        OP_LOGE_WITHOUT_REPORT(msgOpName.c_str(), "%s",
                               "Tiling framework object yScaleShapePtr is unavailable; check the operator registration "
                               "and context construction.");
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{msgOpName.c_str(), "Tiling framework object yScaleShapePtr is unavailable; check "
                                                         "the operator registration and context construction."}));
        return ge::GRAPH_FAILED;
    };
    const gert::Shape yScaleShape = yScaleShapePtr->GetStorageShape();
    OP_CHECK_IF(yScaleShape.GetDimNum() != 1 || yScaleShape.GetDim(0) != inDimx,
                OP_LOGE_FOR_INVALID_SHAPE_WITH_REASON(context_->GetNodeName(), "y_scale",
                                                      Ops::Base::ToString(yScaleShape), "y_scale shape must be [rows]"),
                return ge::GRAPH_FAILED);

    // UB capacity check (xQueue and outQueue are double-buffered)
    const uint64_t inputBytes = static_cast<uint64_t>(inDimy) * 2 * 2; // BF16 = 2 bytes, double buffer
    // kernel tmpBuf_ holds sigmoid[alignH] + expNeg[alignH] + ones[8] (manual
    // sigmoid) and later Abs + maskTensor + tempInt32: (bufferWidth_+alignH)
    // floats, i.e. about 3*outDimy floats. Underestimating here lets large-H
    // inputs pass and fail in the kernel with a vector core exception.
    const uint64_t tempBytes = static_cast<uint64_t>(outDimy) * 3 * sizeof(float);
    const uint64_t dequantBytes = static_cast<uint64_t>(inDimy) * sizeof(float);
    const uint64_t outputBytes = (static_cast<uint64_t>(outDimy) * sizeof(int8_t) + BLOCK_BYTES) * 2; // double buffer
    const uint64_t requiredUb = inputBytes + tempBytes + dequantBytes + outputBytes + UB_RESERVED_BUFF;
    OP_CHECK_IF(aicoreParams_.ubSize < requiredUb,
                OP_LOGE_FOR_INVALID_SHAPESIZE_WITH_REASON(
                    context_->GetNodeName(), "x", std::to_string(inDimy),
                    ("UB size " + std::to_string(aicoreParams_.ubSize) + " is smaller than required " +
                     std::to_string(requiredUb) + " bytes")),
                return ge::GRAPH_FAILED);

    hasDequantBias = false;
    tilingData.set_dequantBiasIsEmpty(1);
    tilingData.set_quantScaleIsEmpty(1);
    tilingData.set_quantOffsetIsEmpty(1);
    tilingData.set_quantIsOne(0);
    tilingData.set_quantOffsetIsOne(0);
    tilingData.set_expertNum(expertNum_);
    tilingData.set_hasGroupIndex(hasGroupIndex_ ? 1 : 0);
    tilingData.set_hasActivationScale(0);
    tilingData.set_isPreDequantized(1);
    tilingData.set_inputWidth(static_cast<uint32_t>(inDimy));
    tilingData.set_outputWidth(static_cast<uint32_t>(outDimy));
    tilingData.set_weightScaleIsOne(0);
    tilingData.set_activationScaleIsOne(0);
    tilingData.set_biasIsOne(0);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DequantSituQuantTiling::CheckInputShapes()
{
    auto xShapePtr = context_->GetInputShape(INDEX_IN_X);
    OP_CHECK_IF(xShapePtr == nullptr,
                OP_LOGE_WITH_INVALID_INPUT(
                    ((context_) == nullptr || (context_)->GetNodeName() == nullptr ? "dequant_situ_quant" :
                                                                                     (context_)->GetNodeName()),
                    "x"),
                return ge::GRAPH_FAILED);
    const gert::Shape xShape = xShapePtr->GetStorageShape();
    int64_t dimNum = xShape.GetDimNum();

    CHECK_FAIL(context_, xShape.GetShapeSize() == 0, "x must not be an empty tensor");

    int64_t shapeBefore = 1;
    for (int64_t i = 0; i < dimNum - 1; i++) {
        shapeBefore *= xShape.GetDim(i);
    }
    inDimy = xShape.GetDim(dimNum - 1);
    CHECK_FAIL(context_, inDimy % NUM_TWO != 0, "The last dim of x must be even number");

    inDimx = shapeBefore;
    outDimy = inDimy / NUM_TWO;

    tilingData.set_rowLen(inDimx);
    tilingData.set_colLen(outDimy);

    if (xDtype_ == ge::DT_INT8) {
        return CheckInputShapesInt8(dimNum, inDimy, outDimy, xShape);
    } else if (xDtype_ == ge::DT_INT32) {
        CHECK_FAIL(context_, dimNum != 2, "x shape rank must be 2 for int32, but is %ld", dimNum);
        return ValidateInt32Contract();
    } else if (xDtype_ == ge::DT_BF16 || xDtype_ == ge::DT_FLOAT16) {
        CHECK_FAIL(context_, dimNum != 2, "x shape rank must be 2 for bfloat16/float16, but is %ld", dimNum);
        return CheckInputShapesBF16();
    }
    return ge::GRAPH_FAILED;
}

ge::graphStatus DequantSituQuantTiling::GetShapeAttrsInfo() { return ge::GRAPH_SUCCESS; }

ge::graphStatus DequantSituQuantTiling::GetShapeAttrsInfoInner()
{
    opName = context_->GetNodeName();

    auto inputDesc = context_->GetInputDesc(INDEX_IN_X);
    OP_CHECK_IF(inputDesc == nullptr,
                OP_LOGE_WITH_INVALID_INPUT(
                    ((context_) == nullptr || (context_)->GetNodeName() == nullptr ? "dequant_situ_quant" :
                                                                                     (context_)->GetNodeName()),
                    "x"),
                return ge::GRAPH_FAILED);
    xDtype_ = inputDesc->GetDataType();
    OP_CHECK_IF(
        xDtype_ != ge::DT_INT8 && xDtype_ != ge::DT_INT32 && xDtype_ != ge::DT_BF16 && xDtype_ != ge::DT_FLOAT16,
        OP_LOGE_FOR_INVALID_DTYPE(context_->GetNodeName(), "x", ge::TypeUtils::DataTypeToSerialString(xDtype_).c_str(),
                                  "int8/int32/bfloat16/float16"),
        return ge::GRAPH_FAILED);

    isPreDequantized_ = (xDtype_ == ge::DT_BF16 || xDtype_ == ge::DT_FLOAT16);

    if (xDtype_ == ge::DT_INT8) {
        inputDTypeLen = sizeof(int8_t);
    } else if (xDtype_ == ge::DT_INT32) {
        inputDTypeLen = sizeof(int32_t);
    } else {
        inputDTypeLen = sizeof(int16_t);
    }

    const gert::RuntimeAttrs* attrs = context_->GetAttrs();
    if (attrs == nullptr) {
        const std::string msgOpName = std::string(((context_) == nullptr || (context_)->GetNodeName() == nullptr ?
                                                       "dequant_situ_quant" :
                                                       (context_)->GetNodeName()));
        OP_LOGE_WITHOUT_REPORT(
            msgOpName.c_str(), "%s",
            "Tiling framework object attrs is unavailable; check the operator registration and context construction.");
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{msgOpName.c_str(), "Tiling framework object attrs is unavailable; check the "
                                                         "operator registration and context construction."}));
        return ge::GRAPH_FAILED;
    };
    if (!SetAttrs(attrs)) {
        return ge::GRAPH_FAILED;
    }

    if (CheckInputShapes() == ge::GRAPH_FAILED) {
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

bool DequantSituQuantTiling::CalcUbMaxTileLen(const uint64_t ubSize, uint32_t& maxTileLen)
{
    uint64_t bytesPerElement = 8 + 2 + 16 + 16 + 4; // 46 (weightScale + inQueueX + tmpBuf + castBuf + outQueue)
    if (hasDequantBias) {
        bytesPerElement += BYTES_DEQUANT_BIAS_PER_ELEM;
    }
    if (hasQuantScale && !quantIsOne) {
        // kernel quantBuf_: dynamic -> H floats, static -> 2H floats
        bytesPerElement += (quantType == QUANT_TYPE_DYNAMIC) ? BYTES_QUANT_SCALE_DYNAMIC : BYTES_QUANT_SCALE_STATIC;
    } else if (hasQuantScale && quantIsOne && hasQuantOffset && !quantOffsetIsOne_) {
        // static with scalar scale but vector offset: kernel still allocates quantBuf_ (2H floats)
        bytesPerElement += BYTES_QUANT_SCALE_STATIC;
    }

    uint64_t availableUb = ubSize - UB_RESERVED_BUFF - ALIGN_UINT_IN_CACHE_32B;
    uint64_t maxElements = availableUb / bytesPerElement;
    maxTileLen = static_cast<uint32_t>(maxElements / ALIGN_UINT_IN_CACHE_32B * ALIGN_UINT_IN_CACHE_32B);
    OP_LOGI(opName, "CalcUbMaxTileLen ubSize:%lu, maxTileLen:%u, bytesPerElement:%lu", ubSize, maxTileLen,
            bytesPerElement);
    return true;
}

bool DequantSituQuantTiling::CalcOptBaseShape(uint32_t maxTileLen)
{
    uint32_t colLen = static_cast<uint32_t>(outDimy);
    uint32_t rowLen = static_cast<uint32_t>(inDimx);

    uint32_t baseColLen = std::min(colLen, maxTileLen);
    if (baseColLen < colLen && baseColLen > cacheLineLen) {
        baseColLen = baseColLen / cacheLineLen * cacheLineLen;
    }
    if (baseColLen == 0) {
        baseColLen = std::min(colLen, static_cast<uint32_t>(ALIGN_UINT_IN_CACHE_32B));
    }

    uint32_t baseRowLen = 1;

    optBaseRowLen = baseRowLen;
    optBaseColLen = baseColLen;

    totalUsedCoreNum = std::min(rowLen, static_cast<uint32_t>(totalCore));
    if (colLen < PERFORMANCE_COL_LEN && rowLen < PERFORMANCE_ROW_LEN) {
        totalUsedCoreNum = std::min(totalUsedCoreNum, static_cast<uint32_t>(MIN_CORE));
    }
    totalUsedCoreNum = std::min(totalUsedCoreNum, static_cast<uint32_t>(MAX_CORE_NUMBER));

    return true;
}

bool DequantSituQuantTiling::CalcTiling(const uint32_t totalCores, const uint64_t ubSize)
{
    ubMinBlockLen = ALIGN_UINT_IN_CACHE_32B / inputDTypeLen;
    cacheLineLen = PACK_UINT_IN_CACHE_512B / inputDTypeLen;

    if (xDtype_ == ge::DT_INT32 || xDtype_ == ge::DT_BF16 || xDtype_ == ge::DT_FLOAT16) {
        // INT32/BF16/FP16 path: no column tiling, whole row in UB
        tilingData.set_is32BAligned(1);
        tilingData.set_isDoubleBuffer(1);
        tilingData.set_baseRowLen(1);
        tilingData.set_baseColLen(static_cast<uint32_t>(outDimy));
        totalUsedCoreNum = inDimx == 0 ? 0 : std::min(static_cast<uint32_t>(inDimx), totalCore);
        tilingData.set_usedCoreNum(totalUsedCoreNum);
        return true;
    }

    // INT8 path
    tilingData.set_is32BAligned(static_cast<uint32_t>(outDimy % ubMinBlockLen == 0));
    tilingData.set_isDoubleBuffer(1);

    if (!CalcUbMaxTileLen(ubSize, maxTileLen)) {
        return false;
    }
    if (!CalcOptBaseShape(maxTileLen)) {
        return false;
    }

    tilingData.set_baseRowLen(optBaseRowLen);
    tilingData.set_baseColLen(optBaseColLen);
    tilingData.set_usedCoreNum(totalUsedCoreNum);
    return true;
}

ge::graphStatus DequantSituQuantTiling::DoOpTiling()
{
    if (GetShapeAttrsInfoInner() == ge::GRAPH_FAILED) {
        return ge::GRAPH_FAILED;
    }
    if (!CalcTiling(totalCore, aicoreParams_.ubSize)) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DequantSituQuantTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t DequantSituQuantTiling::GetTilingKey() const
{
    if (xDtype_ == ge::DT_INT32) {
        return DSQ_INT32_DYNAMIC;
    }
    if (xDtype_ == ge::DT_BF16) {
        return DSQ_BF16_DYNAMIC;
    }
    if (xDtype_ == ge::DT_FLOAT16) {
        return DSQ_FP16_DYNAMIC;
    }
    // INT8 path
    if (quantType == QUANT_TYPE_STATIC) {
        if (quantIsOne) {
            return hasDequantBias ? DSQ_STATIC_QUANT_ONE_BIAS : DSQ_STATIC_QUANT_ONE;
        } else {
            return hasDequantBias ? DSQ_STATIC_QUANT_VEC_BIAS : DSQ_STATIC_QUANT_VEC;
        }
    } else {
        if (hasQuantScale) {
            return hasDequantBias ? DSQ_DYNAMIC_QUANT_SMOOTH_BIAS : DSQ_DYNAMIC_QUANT_SMOOTH;
        } else {
            return hasDequantBias ? DSQ_DYNAMIC_QUANT_NO_SMOOTH_BIAS : DSQ_DYNAMIC_QUANT_NO_SMOOTH;
        }
    }
}

ge::graphStatus DequantSituQuantTiling::GetWorkspaceSize()
{
    if (xDtype_ == ge::DT_INT32 || xDtype_ == ge::DT_BF16 || xDtype_ == ge::DT_FLOAT16) {
        workspaceSize_ = 0;
        return ge::GRAPH_SUCCESS;
    }
    workspaceSize_ = USER_WORKSPACE;
    if (quantType == QUANT_TYPE_DYNAMIC && (static_cast<uint64_t>(outDimy) > optBaseColLen)) {
        workspaceSize_ += (totalUsedCoreNum * static_cast<uint64_t>(outDimy) * sizeof(float));
    }
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus DequantSituQuantTiling::PostTiling()
{
    context_->SetTilingKey(GetTilingKey());
    if (xDtype_ == ge::DT_INT32 || xDtype_ == ge::DT_BF16 || xDtype_ == ge::DT_FLOAT16) {
        context_->SetBlockDim(totalUsedCoreNum == 0 ? 1 : totalUsedCoreNum);
    } else {
        context_->SetBlockDim(totalUsedCoreNum);
    }
    size_t* workspaces = context_->GetWorkspaceSizes(1);
    workspaces[0] = workspaceSize_;
    if (context_->GetRawTilingData() == nullptr) {
        const std::string msgOpName = std::string(((context_) == nullptr || (context_)->GetNodeName() == nullptr ?
                                                       "dequant_situ_quant" :
                                                       (context_)->GetNodeName()));
        OP_LOGE_WITHOUT_REPORT(msgOpName.c_str(), "%s",
                               "Tiling framework object context_->GetRawTilingData() is unavailable; check the "
                               "operator registration and context construction.");
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{msgOpName.c_str(),
                                      "Tiling framework object context_->GetRawTilingData() is unavailable; check the "
                                      "operator registration and context construction."}));
        return ge::GRAPH_FAILED;
    };
    tilingData.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

void DequantSituQuantTiling::ShowTilingData()
{
    std::ostringstream info;
    info << "rowLen: " << tilingData.get_rowLen();
    info << ", colLen: " << tilingData.get_colLen();
    info << ", baseRowLen: " << tilingData.get_baseRowLen();
    info << ", baseColLen: " << tilingData.get_baseColLen();
    info << ", usedCoreNum: " << tilingData.get_usedCoreNum();
    info << ", quantType: " << tilingData.get_quantType();
    info << ", quantIsOne: " << tilingData.get_quantIsOne();
    info << ", quantOffsetIsOne: " << tilingData.get_quantOffsetIsOne();
    info << ", beta: " << tilingData.get_beta();
    info << ", linearBeta: " << tilingData.get_linearBeta();
    info << ", dequantBiasIsEmpty: " << tilingData.get_dequantBiasIsEmpty();
    info << ", expertNum: " << tilingData.get_expertNum();
    info << ", hasGroupIndex: " << tilingData.get_hasGroupIndex();
    info << ", hasActivationScale: " << tilingData.get_hasActivationScale();
    info << ", isPreDequantized: " << tilingData.get_isPreDequantized();
    info << ", inputWidth: " << tilingData.get_inputWidth();
    info << ", outputWidth: " << tilingData.get_outputWidth();
    OP_LOGI(opName, "%s", info.str().c_str());
}

REGISTER_TILING_TEMPLATE("DequantSituQuant", DequantSituQuantTiling, 0);

ge::graphStatus TilingForDequantSituQuant(gert::TilingContext* context)
{
    return TilingRegistry::GetInstance().DoTilingImpl(context);
}

ge::graphStatus TilingPrepareForDequantSituQuant(gert::TilingParseContext* context)
{
    OP_LOGD(context, "TilingPrepare4DequantSituQuant enter.");
    auto compileInfo = context->GetCompiledInfo<DequantSituQuantCompileInfo>();
    if (compileInfo == nullptr) {
        const std::string msgOpName = std::string(((context) == nullptr || (context)->GetNodeName() == nullptr ?
                                                       "dequant_situ_quant" :
                                                       (context)->GetNodeName()));
        OP_LOGE_WITHOUT_REPORT(msgOpName.c_str(), "%s",
                               "Tiling framework object compileInfo is unavailable; check the operator registration "
                               "and context construction.");
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{msgOpName.c_str(), "Tiling framework object compileInfo is unavailable; check "
                                                         "the operator registration and context construction."}));
        return ge::GRAPH_FAILED;
    };
    auto platformInfo = context->GetPlatformInfo();
    if (platformInfo == nullptr) {
        const std::string msgOpName = std::string(((context) == nullptr || (context)->GetNodeName() == nullptr ?
                                                       "dequant_situ_quant" :
                                                       (context)->GetNodeName()));
        OP_LOGE_WITHOUT_REPORT(msgOpName.c_str(), "%s",
                               "Tiling framework object platformInfo is unavailable; check the operator registration "
                               "and context construction.");
        REPORT_PREDEFINED_ERR_MSG(
            "EZ1008", (std::vector<const char*>{"opName", "reason"}),
            (std::vector<const char*>{msgOpName.c_str(), "Tiling framework object platformInfo is unavailable; check "
                                                         "the operator registration and context construction."}));
        return ge::GRAPH_FAILED;
    };
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->coreNum = ascendcPlatform.GetCoreNumAiv();
    if ((compileInfo->coreNum <= 0)) {
        const std::string msgOpName = (context == nullptr || context->GetNodeName() == nullptr ?
                                           "dequant_situ_quant" :
                                           context->GetNodeName());
        const std::string msgReason = std::string(
            ("Get core num failed, core num: " + std::to_string(static_cast<uint32_t>(compileInfo->coreNum))));
        OP_LOGE_WITHOUT_REPORT(msgOpName.c_str(), "%s", msgReason.c_str());
        REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                  (std::vector<const char*>{msgOpName.c_str(), msgReason.c_str()}));
        return ge::GRAPH_FAILED;
    };

    uint64_t ubSize;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    compileInfo->ubSize = ubSize;
    if ((compileInfo->ubSize <= 0)) {
        const std::string msgOpName = (context == nullptr || context->GetNodeName() == nullptr ?
                                           "dequant_situ_quant" :
                                           context->GetNodeName());
        const std::string msgReason = std::string(
            ("Get ub size failed, ub size: " + std::to_string(static_cast<uint32_t>(compileInfo->ubSize))));
        OP_LOGE_WITHOUT_REPORT(msgOpName.c_str(), "%s", msgReason.c_str());
        REPORT_PREDEFINED_ERR_MSG("EZ1008", (std::vector<const char*>{"opName", "reason"}),
                                  (std::vector<const char*>{msgOpName.c_str(), msgReason.c_str()}));
        return ge::GRAPH_FAILED;
    };

    OP_LOGD(context, "TilingPrepare4DequantSituQuant exit.");
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(DequantSituQuant)
    .Tiling(TilingForDequantSituQuant)
    .TilingParse<DequantSituQuantCompileInfo>(TilingPrepareForDequantSituQuant);

} // namespace optiling
