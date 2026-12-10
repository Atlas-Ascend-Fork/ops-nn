/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file modulate_grad_tiling.cc
 * \brief
 */
#include "modulate_grad_tiling.h"
#include <string>
#include "log/log.h"
#include "op_host/tiling_util.h"
#include "platform/platform_infos_def.h"
#include "platform/platform_info.h"
#include "register/op_def_registry.h"
#include "register/op_impl_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "util/math_util.h"
#include "modulate_grad_tiling_arch35.h"

namespace optiling {
struct ModulateGradTilingData {
    uint64_t B;
    uint64_t L;
    uint64_t D;
    uint32_t dataType = 2;
    uint32_t block_dim;
    uint32_t dataTypeSize = 4;

    uint32_t splitB;
    uint32_t coresPerB;
    uint32_t usedCores;
    uint32_t formerNum;
    uint32_t formerLength;
    uint32_t tailNum;
    uint32_t tailLength;
    uint32_t has_scale;
    uint32_t has_shift;
};

constexpr uint32_t GRAD_OUTPUT_INDEX = 0;
constexpr uint32_t INPUT_INDEX = 1;
constexpr uint32_t SCALE_INDEX = 2;
constexpr uint32_t SHIFT_INDEX = 3;

constexpr uint32_t DATA_TYPE_SIZE[] = {2, 2, 4};
constexpr uint32_t BLOCK_SIZE = 32;
constexpr uint32_t BUFFER_NUM = 2;
constexpr uint32_t UB_BLOCK_NUM = 384;
constexpr uint32_t MAX_AVAILABLE_UB_BLOCK_NUM = UB_BLOCK_NUM / BUFFER_NUM * BUFFER_NUM;

// 合法输入下平台信息异常属于内部错误，保留 EZ9999。
static ge::graphStatus ReportTilingFailure(const char* opName, const std::string& reason)
{
    OP_LOGE(opName, "%s", reason.c_str());
    return ge::GRAPH_FAILED;
}

static bool IsOptionalInputPresent(const gert::StorageShape* input)
{
    if (input == nullptr) {
        return false;
    }
    const gert::Shape shape = input->GetStorageShape();
    return shape.GetDimNum() > 0 && shape.GetShapeSize() > 0;
}

void PrintTilingData(gert::TilingContext* context, ModulateGradTilingData& tiling)
{
    OP_LOGD(context, "B:%lu.", tiling.B);
    OP_LOGD(context, "L:%lu", tiling.L);
    OP_LOGD(context, "D:%lu.", tiling.D);
    OP_LOGD(context, "dataType:%u.", tiling.dataType);
    OP_LOGD(context, "block_dim:%u.", tiling.block_dim);
    OP_LOGD(context, "dataTypeSize:%u.", tiling.dataTypeSize);
    OP_LOGD(context, "splitB:%u.", tiling.splitB);
    OP_LOGD(context, "coresPerB:%u.", tiling.coresPerB);
    OP_LOGD(context, "usedCores:%u.", tiling.usedCores);
    OP_LOGD(context, "formerLength:%u.", tiling.formerLength);
    OP_LOGD(context, "tailNum:%u.", tiling.tailNum);
    OP_LOGD(context, "tailLength:%u.", tiling.tailLength);
    OP_LOGD(context, "has_scale:%u.", tiling.has_scale);
    OP_LOGD(context, "has_shift:%u.", tiling.has_shift);
}
void GenerateTilingData(ModulateGradTilingData* tiling, uint32_t numBlocks)
{
    uint64_t B = tiling->B;
    uint64_t D = tiling->D;
    if (numBlocks == 0 || B == 0 || D == 0 || B * D == 0) {
        tiling->splitB = 0;
        tiling->coresPerB = 1;
        tiling->usedCores = 1;
        tiling->formerNum = 0;
        tiling->formerLength = 0;
        tiling->tailNum = 1;
        tiling->tailLength = 0;
        return;
    }
    numBlocks = numBlocks < B * D ? numBlocks : B * D;
    uint32_t splitBlock = numBlocks / 2;
    tiling->splitB = (B < splitBlock) ? 1 : 0;

    if (tiling->splitB) {
        tiling->coresPerB = numBlocks / B;
        tiling->usedCores = tiling->coresPerB * B;

        uint32_t dPerCore = D / tiling->coresPerB;
        uint32_t remainderD = D % tiling->coresPerB;

        tiling->formerNum = remainderD;
        tiling->formerLength = dPerCore + 1;
        tiling->tailNum = tiling->coresPerB - remainderD;
        tiling->tailLength = dPerCore;
    } else {
        numBlocks = numBlocks < B ? numBlocks : B;
        tiling->coresPerB = 1;
        uint32_t bPerCore = B / numBlocks;
        tiling->usedCores = numBlocks;
        uint32_t remainderB = B % numBlocks;

        tiling->formerNum = (remainderB == 0) ? 0 : remainderB;
        tiling->formerLength = (remainderB == 0) ? 0 : bPerCore + 1;
        tiling->tailNum = (remainderB == 0) ? numBlocks : (numBlocks - remainderB);
        tiling->tailLength = bPerCore;
    }
}
static ge::graphStatus CheckRequiredInputShapes(gert::TilingContext* context, const gert::Shape& gradOutputStorage,
                                                const gert::Shape& inputStorage)
{
    if (gradOutputStorage.GetDimNum() != 3 || inputStorage.GetDimNum() != 3) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            context->GetNodeName(), "grad_output and input",
            std::to_string(gradOutputStorage.GetDimNum()) + " and " + std::to_string(inputStorage.GetDimNum()),
            "both input tensors must have rank 3");
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < 3; ++i) {
        // Tiling runs on concrete runtime shapes; negative dims are unresolved or invalid.
        if (gradOutputStorage.GetDim(i) < 0 || inputStorage.GetDim(i) < 0) {
            const bool invalidGradOutput = gradOutputStorage.GetDim(i) < 0;
            const gert::Shape& badShape = invalidGradOutput ? gradOutputStorage : inputStorage;
            const char* name = invalidGradOutput ? "grad_output" : "input";
            OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                context->GetNodeName(), name, std::to_string(badShape.GetDim(i)).c_str(),
                ("dimension " + std::to_string(i) + " must be non-negative at tiling").c_str());
            return ge::GRAPH_FAILED;
        }
        if (gradOutputStorage.GetDim(i) != inputStorage.GetDim(i)) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                context->GetNodeName(), "grad_output and input",
                Ops::Base::ToString(gradOutputStorage) + " and " + Ops::Base::ToString(inputStorage),
                ("dimension " + std::to_string(i) + " must match; broadcasting is not supported").c_str());
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckOptionalInputShape(gert::TilingContext* context, const gert::StorageShape* optional,
                                               const gert::Shape& input, const char* name)
{
    if (optional == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    const gert::Shape shape = optional->GetStorageShape();
    const bool inputEmpty = (input.GetShapeSize() == 0);
    // Rank-0 and zero-size placeholders are treated as absent.
    if (shape.GetDimNum() == 0 || shape.GetShapeSize() == 0) {
        if (!inputEmpty) {
            OP_LOGD(context, "modulate_grad %s is empty (treated as absent).", name);
        }
        return ge::GRAPH_SUCCESS;
    }
    if (inputEmpty) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(context->GetNodeName(), name, "non-empty",
                                               "optional input must be empty when input is empty");
        return ge::GRAPH_FAILED;
    }
    if (shape.GetDimNum() != 2) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            context->GetNodeName(), name, std::to_string(shape.GetDimNum()).c_str(), "optional input rank must be 2");
        return ge::GRAPH_FAILED;
    }
    if (shape.GetDim(0) < 0 || shape.GetDim(1) < 0) {
        const size_t badDim = (shape.GetDim(0) < 0) ? 0 : 1;
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            context->GetNodeName(), name, std::to_string(shape.GetDim(badDim)).c_str(),
            ("dimension " + std::to_string(badDim) + " must be non-negative at tiling").c_str());
        return ge::GRAPH_FAILED;
    }
    const int64_t B = input.GetDim(0);
    const int64_t D = input.GetDim(2);
    if (shape.GetDim(0) != B || shape.GetDim(1) != D) {
        OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
            context->GetNodeName(), name, Ops::Base::ToString(shape).c_str(),
            ("shape must be [" + std::to_string(B) + ", " + std::to_string(D) + "]").c_str());
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckRequiredInputDescs(gert::TilingContext* context, ge::DataType inputDtype)
{
    if (inputDtype != ge::DT_FLOAT16 && inputDtype != ge::DT_BF16 && inputDtype != ge::DT_FLOAT) {
        OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "input", Ops::Base::ToString(inputDtype).c_str(),
                                              "only FLOAT16, BF16 and FLOAT are supported");
        return ge::GRAPH_FAILED;
    }
    const ge::DataType gradOutputDtype = context->GetInputDesc(GRAD_OUTPUT_INDEX)->GetDataType();
    if (gradOutputDtype != inputDtype) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(
            context->GetNodeName(), "grad_output and input",
            Ops::Base::ToString(gradOutputDtype) + " and " + Ops::Base::ToString(inputDtype),
            "both tensors must have the same dtype");
        return ge::GRAPH_FAILED;
    }
    const ge::Format gradOutputFormat = context->GetInputDesc(GRAD_OUTPUT_INDEX)->GetFormat().GetStorageFormat();
    const ge::Format inputFormat = context->GetInputDesc(INPUT_INDEX)->GetFormat().GetStorageFormat();
    if (gradOutputFormat != ge::FORMAT_ND || inputFormat != ge::FORMAT_ND) {
        OP_LOGE_FOR_INVALID_FORMATS_WITH_REASON(
            context->GetNodeName(), "grad_output and input",
            Ops::Base::ToString(gradOutputFormat) + " and " + Ops::Base::ToString(inputFormat),
            "both tensors must use ND format");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckOptionalInputDesc(gert::TilingContext* context, const gert::StorageShape* optional,
                                              uint32_t irIndex, const char* name, ge::DataType inputDtype)
{
    if (!IsOptionalInputPresent(optional)) {
        return ge::GRAPH_SUCCESS;
    }
    // Use the IR index so the descriptor refers to the same input in compressed TTK lists.
    const auto* desc = context->GetOptionalInputDesc(irIndex);
    if (desc == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    const ge::DataType dtype = desc->GetDataType();
    if (dtype != inputDtype) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context->GetNodeName(), (std::string(name) + " and input").c_str(),
                                               Ops::Base::ToString(dtype) + " and " + Ops::Base::ToString(inputDtype),
                                               "optional input dtype must match input dtype");
        return ge::GRAPH_FAILED;
    }
    const ge::Format format = desc->GetFormat().GetStorageFormat();
    if (format != ge::FORMAT_ND) {
        OP_LOGE_FOR_INVALID_FORMAT_WITH_REASON(context->GetNodeName(), name, Ops::Base::ToString(format).c_str(),
                                               "optional input must use ND format");
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckOutput(gert::TilingContext* context, uint32_t index, const gert::StorageShape* expected,
                                   const char* name, ge::DataType inputDtype)
{
    const auto* desc = context->GetOutputDesc(index);
    const gert::StorageShape* output = context->GetOutputShape(index);
    if (desc == nullptr || output == nullptr) {
        if (expected != nullptr) {
            OP_LOGE(context, "modulate_grad missing required output %s desc/shape.", name);
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }
    const ge::DataType dtype = desc->GetDataType();
    if (dtype != ge::DT_UNDEFINED && dtype != inputDtype) {
        OP_LOGE_FOR_INVALID_DTYPES_WITH_REASON(context->GetNodeName(), (std::string(name) + " and input").c_str(),
                                               Ops::Base::ToString(dtype) + " and " + Ops::Base::ToString(inputDtype),
                                               "output dtype must match input dtype");
        return ge::GRAPH_FAILED;
    }
    if (expected == nullptr) {
        return ge::GRAPH_SUCCESS;
    }
    const gert::Shape outputShape = output->GetStorageShape();
    const gert::Shape expectedShape = expected->GetStorageShape();
    if (outputShape.GetDimNum() != expectedShape.GetDimNum()) {
        OP_LOGE_FOR_INVALID_SHAPEDIMS_WITH_REASON(
            context->GetNodeName(), (std::string(name) + " and input").c_str(),
            std::to_string(outputShape.GetDimNum()) + " and " + std::to_string(expectedShape.GetDimNum()),
            "output rank must match its corresponding input rank");
        return ge::GRAPH_FAILED;
    }
    for (size_t i = 0; i < outputShape.GetDimNum(); ++i) {
        if (outputShape.GetDim(i) != expectedShape.GetDim(i)) {
            OP_LOGE_FOR_INVALID_SHAPES_WITH_REASON(
                context->GetNodeName(), (std::string(name) + " and input").c_str(),
                Ops::Base::ToString(outputShape) + " and " + Ops::Base::ToString(expectedShape),
                ("output dimension " + std::to_string(i) + " must match its input").c_str());
            return ge::GRAPH_FAILED;
        }
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus CheckOutputs(gert::TilingContext* context, const gert::StorageShape* input,
                                    const gert::StorageShape* scale, const gert::StorageShape* shift,
                                    ge::DataType inputDtype)
{
    const bool scalePresent = IsOptionalInputPresent(scale);
    const bool shiftPresent = IsOptionalInputPresent(shift);
    // GE keeps three output slots. TTK packs the present optional outputs after grad_input.
    // Tiling has no IR output instance info, so use the output count to infer the runtime index.
    const size_t outputNum = context->GetComputeNodeOutputNum();
    const uint32_t gradScaleIdx = 1U;
    const uint32_t gradShiftIdx = (outputNum < 3U && !scalePresent) ? 1U : 2U;
    if (CheckOutput(context, 0, input, "grad_input", inputDtype) != ge::GRAPH_SUCCESS ||
        CheckOutput(context, gradScaleIdx, scalePresent ? scale : nullptr, "grad_scale", inputDtype) !=
            ge::GRAPH_SUCCESS ||
        CheckOutput(context, gradShiftIdx, shiftPresent ? shift : nullptr, "grad_shift", inputDtype) !=
            ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus ValidateModulateGradTilingInputs(gert::TilingContext* context)
{
    const gert::StorageShape* gradOutputShape = context->GetInputShape(GRAD_OUTPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, gradOutputShape);
    const gert::StorageShape* inputShape = context->GetInputShape(INPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    const gert::Shape inputStorage = inputShape->GetStorageShape();
    if (CheckRequiredInputShapes(context, gradOutputShape->GetStorageShape(), inputStorage) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    const gert::StorageShape* scaleShape = context->GetOptionalInputShape(SCALE_INDEX);
    const gert::StorageShape* shiftShape = context->GetOptionalInputShape(SHIFT_INDEX);
    if (CheckOptionalInputShape(context, scaleShape, inputStorage, "scale") != ge::GRAPH_SUCCESS ||
        CheckOptionalInputShape(context, shiftShape, inputStorage, "shift") != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    const ge::DataType inputDtype = context->GetInputDesc(INPUT_INDEX)->GetDataType();
    if (CheckRequiredInputDescs(context, inputDtype) != ge::GRAPH_SUCCESS ||
        CheckOptionalInputDesc(context, scaleShape, SCALE_INDEX, "scale", inputDtype) != ge::GRAPH_SUCCESS ||
        CheckOptionalInputDesc(context, shiftShape, SHIFT_INDEX, "shift", inputDtype) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    return CheckOutputs(context, inputShape, scaleShape, shiftShape, inputDtype);
}

static ge::graphStatus TilingFunc(gert::TilingContext* context)
{
    if (ValidateModulateGradTilingInputs(context) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }
    const gert::StorageShape* scaleInput = context->GetOptionalInputShape(SCALE_INDEX);
    const gert::StorageShape* shiftInput = context->GetOptionalInputShape(SHIFT_INDEX);
    const bool scalePresent = IsOptionalInputPresent(scaleInput);
    const bool shiftPresent = IsOptionalInputPresent(shiftInput);
    if (Ops::NN::OpTiling::IsRegbaseSocVersion(context)) {
        return ModulateGradTilingArch35(context, scalePresent, shiftPresent);
    }
    OP_LOGD(context->GetNodeName(), "Begin the tiling process for the non-regbase architecture");
    ModulateGradTiling tilingData;
    ModulateGradTilingData tiling{};
    const gert::StorageShape* input_shape = context->GetInputShape(INPUT_INDEX);
    OP_CHECK_NULL_WITH_CONTEXT(context, input_shape);
    const gert::Shape inputStorageShape = input_shape->GetStorageShape();
    if (inputStorageShape.GetDimNum() != 3) {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
            context->GetNodeName(), "input", std::to_string(inputStorageShape.GetDimNum()).c_str(), "rank must be 3");
        return ge::GRAPH_FAILED;
    }
    const uint64_t B = inputStorageShape.GetDim(0);
    const uint64_t L = inputStorageShape.GetDim(1);
    const uint64_t D = inputStorageShape.GetDim(2);
    const ge::DataType inputDtype = context->GetInputDesc(INPUT_INDEX)->GetDataType();
    switch (inputDtype) {
        case ge::DT_FLOAT16:
            tiling.dataType = 0;
            tiling.dataTypeSize = 2;
            break;
        case ge::DT_BF16:
            tiling.dataType = 1;
            tiling.dataTypeSize = 2;
            break;
        case ge::DT_FLOAT:
            tiling.dataType = 2;
            tiling.dataTypeSize = 4;
            break;
        default:
            OP_LOGE_FOR_INVALID_DTYPE_WITH_REASON(context->GetNodeName(), "input",
                                                  Ops::Base::ToString(inputDtype).c_str(),
                                                  "only FLOAT16, BF16 and FLOAT are supported");
            return ge::GRAPH_FAILED;
    }
    tiling.B = B;
    tiling.L = L;
    tiling.D = D;
    tiling.has_scale = scalePresent ? 1U : 0U;
    tiling.has_shift = shiftPresent ? 1U : 0U;
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context->GetPlatformInfo());
    const uint32_t block_dim = ascendcPlatform.GetCoreNumAiv();
    OP_LOGD(context, "ascendcPlatform CoreNum: %u.", block_dim);
    tiling.block_dim = block_dim;
    GenerateTilingData(&tiling, block_dim);
    context->SetBlockDim(tiling.usedCores);

    tilingData.set_B(tiling.B);
    tilingData.set_L(tiling.L);
    tilingData.set_D(tiling.D);
    tilingData.set_dataType(tiling.dataType);
    tilingData.set_block_dim(tiling.block_dim);
    tilingData.set_dataTypeSize(tiling.dataTypeSize);
    tilingData.set_splitB(tiling.splitB);
    tilingData.set_coresPerB(tiling.coresPerB);
    tilingData.set_usedCores(tiling.usedCores);
    tilingData.set_formerNum(tiling.formerNum);
    tilingData.set_formerLength(tiling.formerLength);
    tilingData.set_tailNum(tiling.tailNum);
    tilingData.set_tailLength(tiling.tailLength);
    tilingData.set_has_scale(tiling.has_scale);
    tilingData.set_has_shift(tiling.has_shift);

    PrintTilingData(context, tiling);
    auto rawTilingData = context->GetRawTilingData();
    OP_CHECK_NULL_WITH_CONTEXT(context, rawTilingData);
    tilingData.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tilingData.GetDataSize());

    size_t* currentWorkspace = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, currentWorkspace);
    currentWorkspace[0] = ascendcPlatform.GetLibApiWorkSpaceSize();
    return ge::GRAPH_SUCCESS;
}
ge::graphStatus TilingPrepareForModulateGrad(gert::TilingParseContext* context)
{
    OP_LOGD(context, "Tiling Prepare For ModulateGrad start.");
    auto compileInfo = context->GetCompiledInfo<ModulateGradCompileInfo>();
    OP_CHECK_NULL_WITH_CONTEXT(context, compileInfo);
    auto platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    compileInfo->totalCoreNum = ascendcPlatform.GetCoreNumAiv();
    if (compileInfo->totalCoreNum == 0) {
        return ReportTilingFailure(context->GetNodeName(), "the platform reports 0 available AIV cores (coreNum is 0)");
    }
    uint64_t ubSizePlatForm;
    ascendcPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSizePlatForm);
    compileInfo->ubSizePlatForm = ubSizePlatForm;
    OP_LOGD(context, "ub_size_platform is %lu bytes.", compileInfo->ubSizePlatForm);
    OP_LOGD(context, "Tiling Prepare For ModulateGrad end.");
    return ge::GRAPH_SUCCESS;
}
IMPL_OP_OPTILING(ModulateGrad).Tiling(TilingFunc).TilingParse<ModulateGradCompileInfo>(TilingPrepareForModulateGrad);
} // namespace optiling
