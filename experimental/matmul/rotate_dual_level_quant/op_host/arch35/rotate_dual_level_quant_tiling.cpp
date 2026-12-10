/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#include "rotate_dual_level_quant_tiling.h"
#include <algorithm>
#include <limits>
#include "log/log.h"
#include "platform/platform_infos_def.h"
#include "securec.h"

namespace optiling {
namespace {
namespace RDLQ = ::RotateDualLevelQuantNS;

// Port and attribute order in the RotateDualLevelQuant operator definition.
enum InputIndex : size_t { INPUT_X, INPUT_ROTATION, INPUT_ALPHA, INPUT_GROUP_LIST, INPUT_COUNT };
enum OutputIndex : size_t { OUTPUT_Y, OUTPUT_LEVEL0_SCALE, OUTPUT_LEVEL1_SCALE, OUTPUT_COUNT };
enum AttrIndex : size_t {
    ATTR_Y_DTYPE,
    ATTR_AXIS,
    ATTR_ROUND_MODE,
    ATTR_SCALE_ALG,
    ATTR_DST_TYPE_MAX,
    ATTR_TRANS,
    ATTR_GROUP_LIST_TYPE,
    ATTR_LEVEL0_BLOCK_SIZE,
    ATTR_LEVEL1_BLOCK_SIZE,
    ATTR_COUNT
};

// AscendC cast modes written to the tiling data.
constexpr int32_t ROUND_MODE_ROUND = 0;
constexpr int32_t ROUND_MODE_FLOOR = 1;
constexpr int32_t ROUND_MODE_RINT = 4;
constexpr uint32_t SCHEDULE_MODE_STATIC = 1;
constexpr size_t WORKSPACE_COUNT = 1;

// Match the RotateQuant epilogue: BF16 input and room for an FP8 output per element.
constexpr uint64_t MX_EPILOGUE_ELEMENTS = 16384;
constexpr uint64_t MX_BYTES_PER_ELEMENT = sizeof(uint16_t) + sizeof(uint8_t);
// Each MX group stores a 16-bit limit, maximum exponent and reciprocal, plus one E8M0 scale.
constexpr uint64_t MX_16BIT_FIELDS_PER_GROUP = 3;
constexpr uint64_t MX_BYTES_PER_GROUP = MX_16BIT_FIELDS_PER_GROUP * sizeof(uint16_t) + sizeof(uint8_t);
constexpr uint64_t MX_FIXED_UB_BYTES = MX_EPILOGUE_ELEMENTS * MX_BYTES_PER_ELEMENT +
                                       (MX_EPILOGUE_ELEMENTS / RDLQ::LEVEL1_BLOCK_SIZE) * MX_BYTES_PER_GROUP;
constexpr uint64_t MX_SCALE_ROW_BYTES = RDLQ::UB_ALIGNMENT_BYTES; // One aligned UB block per staged scale row.

constexpr uint32_t SINGLE_FIXPIPE_SLOT = 1;
constexpr uint32_t DOUBLE_FIXPIPE_SLOTS = 2;
constexpr uint32_t MAX_QUANT_WORKSPACE_BANKS = 2;
constexpr uint32_t SHARED_ROTATION_COUNT = 1;

constexpr uint64_t MxEpilogueUbBytes(uint64_t rows) { return MX_FIXED_UB_BYTES + rows * MX_SCALE_ROW_BYTES; }

uint64_t CeilDivPositive(uint64_t value, uint64_t divisor) { return value / divisor + (value % divisor != 0); }

uint64_t FixpipeReceiveBytes(uint64_t rows, uint64_t pitch)
{
    const uint64_t bytes = rows * pitch * sizeof(uint16_t) + RDLQ::FIXPIPE_READ_GUARD_BYTES;
    return CeilDivPositive(bytes, RDLQ::UB_ALIGNMENT_BYTES) * RDLQ::UB_ALIGNMENT_BYTES;
}

void FillPlatform(const platform_ascendc::PlatformAscendC& platform, RotateDualLevelQuantCompileInfo& compileInfo)
{
    compileInfo.isA5 = platform.GetSocVersion() == platform_ascendc::SocVersion::ASCEND950;
    compileInfo.aicNum = platform.GetCoreNumAic();
    compileInfo.aivNum = platform.GetCoreNumAiv();
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L1, compileInfo.l1Size);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_A, compileInfo.l0ASize);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_B, compileInfo.l0BSize);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L0_C, compileInfo.l0CSize);
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, compileInfo.ubSize);
    compileInfo.initialized = true;
}

std::vector<int64_t> Dimensions(const gert::Shape& shape)
{
    std::vector<int64_t> dims;
    for (size_t i = 0; i < shape.GetDimNum(); ++i) {
        dims.push_back(shape.GetDim(i));
    }
    return dims;
}

RDLQ::TargetType Target(ge::DataType dtype)
{
    switch (dtype) {
        case ge::DT_FLOAT4_E2M1:
            return RDLQ::TargetType::FP4_E2M1;
        case ge::DT_FLOAT8_E4M3FN:
            return RDLQ::TargetType::FP8_E4M3FN;
        case ge::DT_FLOAT8_E5M2:
            return RDLQ::TargetType::FP8_E5M2;
        default:
            return RDLQ::TargetType::UNSUPPORTED;
    }
}
} // namespace

bool RotateDualLevelQuantTiling::ReadPlatform()
{
    if (context_->GetPlatformInfo() != nullptr) {
        const platform_ascendc::PlatformAscendC platform(context_->GetPlatformInfo());
        FillPlatform(platform, compileInfo_);
    } else if (context_->GetCompileInfo() != nullptr) {
        compileInfo_ = *static_cast<const RotateDualLevelQuantCompileInfo*>(context_->GetCompileInfo());
    }
    if (!compileInfo_.initialized || !compileInfo_.isA5 || compileInfo_.aicNum == 0 ||
        compileInfo_.aivNum != RDLQ::AIV_NUM_RATIO * compileInfo_.aicNum || compileInfo_.l1Size == 0 ||
        compileInfo_.l0ASize == 0 || compileInfo_.l0BSize == 0 || compileInfo_.l0CSize == 0 ||
        compileInfo_.ubSize == 0) {
        OP_LOGE(context_->GetNodeName(), "Ascend950 with valid memory sizes and AIC:AIV=1:2 is required.");
        return false;
    }
    return true;
}

bool RotateDualLevelQuantTiling::ReadAndValidateInputs()
{
    const auto* attrs = context_->GetAttrs();
    if (attrs == nullptr || attrs->GetAttrNum() < ATTR_COUNT || context_->GetInputShape(INPUT_X) == nullptr ||
        context_->GetInputShape(INPUT_ROTATION) == nullptr || context_->GetInputDesc(INPUT_X) == nullptr ||
        context_->GetInputDesc(INPUT_ROTATION) == nullptr) {
        OP_LOGE(context_->GetNodeName(), "Input descriptors, shapes and nine internal attributes are required.");
        return false;
    }
    const auto* dtype = attrs->GetAttrPointer<int64_t>(ATTR_Y_DTYPE);
    const auto* axis = attrs->GetAttrPointer<int64_t>(ATTR_AXIS);
    const auto* roundMode = attrs->GetAttrPointer<char>(ATTR_ROUND_MODE);
    const auto* scaleAlg = attrs->GetAttrPointer<int64_t>(ATTR_SCALE_ALG);
    const auto* dstTypeMax = attrs->GetAttrPointer<float>(ATTR_DST_TYPE_MAX);
    const auto* trans = attrs->GetAttrPointer<bool>(ATTR_TRANS);
    const auto* groupType = attrs->GetAttrPointer<int64_t>(ATTR_GROUP_LIST_TYPE);
    const auto* level0BlockSize = attrs->GetAttrPointer<int64_t>(ATTR_LEVEL0_BLOCK_SIZE);
    const auto* level1BlockSize = attrs->GetAttrPointer<int64_t>(ATTR_LEVEL1_BLOCK_SIZE);
    if (dtype == nullptr || axis == nullptr || roundMode == nullptr || scaleAlg == nullptr || dstTypeMax == nullptr ||
        trans == nullptr || groupType == nullptr || level0BlockSize == nullptr || level1BlockSize == nullptr) {
        return false;
    }
    attrs_ = {*axis, roundMode, *scaleAlg, *dstTypeMax, *trans, *groupType, *level0BlockSize, *level1BlockSize};
    for (size_t i = 0; i < OUTPUT_COUNT; ++i) {
        if (context_->GetOutputDesc(i) == nullptr || context_->GetOutputShape(i) == nullptr ||
            ge::GetPrimaryFormat(context_->GetOutputDesc(i)->GetStorageFormat()) != ge::FORMAT_ND) {
            OP_LOGE(context_->GetNodeName(), "Three ND output descriptors and shapes are required.");
            return false;
        }
    }
    const auto xType = context_->GetInputDesc(INPUT_X)->GetDataType();
    if ((xType != ge::DT_FLOAT16 && xType != ge::DT_BF16) ||
        context_->GetInputDesc(INPUT_ROTATION)->GetDataType() != xType ||
        context_->GetOutputDesc(OUTPUT_LEVEL0_SCALE)->GetDataType() != ge::DT_FLOAT ||
        context_->GetOutputDesc(OUTPUT_LEVEL1_SCALE)->GetDataType() != ge::DT_FLOAT8_E8M0 ||
        *dtype != context_->GetOutputDesc(OUTPUT_Y)->GetDataType()) {
        OP_LOGE(context_->GetNodeName(), "Dtypes must match the FP16/BF16 -> FP4/FP8,FP32,E8M0 contract.");
        return false;
    }
    for (size_t i = 0; i < INPUT_COUNT; ++i) {
        const bool optional = i == INPUT_ALPHA || i == INPUT_GROUP_LIST;
        const auto* desc = optional ? context_->GetOptionalInputDesc(i) : context_->GetInputDesc(i);
        if (desc != nullptr && ge::GetPrimaryFormat(desc->GetStorageFormat()) != ge::FORMAT_ND) {
            OP_LOGE(context_->GetNodeName(), "All inputs must use ND format.");
            return false;
        }
    }
    const auto* alpha = context_->GetOptionalInputDesc(INPUT_ALPHA);
    const auto* alphaShape = context_->GetOptionalInputShape(INPUT_ALPHA);
    if (alpha != nullptr && (alpha->GetDataType() != ge::DT_BF16 || alphaShape == nullptr ||
                             Dimensions(alphaShape->GetStorageShape()) != std::vector<int64_t>{1})) {
        OP_LOGE(context_->GetNodeName(), "alpha must be BF16 [1].");
        return false;
    }
    const auto* groups = context_->GetOptionalInputDesc(INPUT_GROUP_LIST);
    const auto* groupShape = context_->GetOptionalInputShape(INPUT_GROUP_LIST);
    if (groups != nullptr && (groups->GetDataType() != ge::DT_INT64 || groupShape == nullptr)) {
        OP_LOGE(context_->GetNodeName(), "group_list must be INT64 with a shape.");
        return false;
    }
    const auto x = Dimensions(context_->GetInputShape(INPUT_X)->GetStorageShape());
    const auto rotation = Dimensions(context_->GetInputShape(INPUT_ROTATION)->GetStorageShape());
    const auto groupDims = groups == nullptr ? std::vector<int64_t>{} : Dimensions(groupShape->GetStorageShape());
    target_ = Target(context_->GetOutputDesc(OUTPUT_Y)->GetDataType());
    std::string reason;
    if (!RDLQ::ValidateShapes(x, rotation, groups == nullptr ? nullptr : &groupDims, false, shapeInfo_, reason) ||
        !RDLQ::ValidateAttributes(attrs_, x.size(), target_, reason)) {
        OP_LOGE(context_->GetNodeName(), "%s", reason.c_str());
        return false;
    }
    if (Dimensions(context_->GetOutputShape(OUTPUT_Y)->GetStorageShape()) != x ||
        Dimensions(context_->GetOutputShape(OUTPUT_LEVEL0_SCALE)->GetStorageShape()) != shapeInfo_.level0Scale ||
        Dimensions(context_->GetOutputShape(OUTPUT_LEVEL1_SCALE)->GetStorageShape()) != shapeInfo_.level1Scale) {
        OP_LOGE(context_->GetNodeName(), "Output shapes must be x.shape, [...,ceil(N/512)], [...,ceil(N/64),2].");
        return false;
    }
    tilingData_.groupMode = groups != nullptr;
    tilingKey_ = tilingData_.groupMode ? RDLQ::GROUPED_TILING_KEY : RDLQ::ORDINARY_TILING_KEY;
    tilingData_.groupNum = groups == nullptr ? 0 : static_cast<uint32_t>(groupDims.front());
    tilingData_.hasAlpha = alpha != nullptr;
    tilingData_.yDtype = static_cast<int32_t>(*dtype);
    return true;
}

void RotateDualLevelQuantTiling::MakeLogicalTiling()
{
    tilingData_.M = static_cast<uint32_t>(shapeInfo_.rows);
    tilingData_.N = static_cast<uint32_t>(shapeInfo_.n);
    tilingData_.rotK = static_cast<uint32_t>(shapeInfo_.rotK);
    tilingData_.rotationBlocksPerRow = tilingData_.N / tilingData_.rotK;
    tilingData_.rotationMatricesPerGroup = static_cast<uint32_t>(shapeInfo_.rotationsPerGroup);
    tilingData_.level0BlockSize = static_cast<uint32_t>(attrs_.level0BlockSize);
    tilingData_.level1BlockSize = static_cast<uint32_t>(attrs_.level1BlockSize);
    tilingData_.level0ScalesPerRow = static_cast<uint32_t>(shapeInfo_.level0Scale.back());
    // level1_scale ends in [scale pairs per row, scales per pair].
    tilingData_.level1ScalePairsPerRow = static_cast<uint32_t>(
        shapeInfo_.level1Scale[shapeInfo_.level1Scale.size() - 2]);
    tilingData_.level1ScalesPerRow = tilingData_.level1ScalePairsPerRow * RDLQ::SCALE_PAIR_SIZE;
    tilingData_.lastLevel0BlockSize = tilingData_.N == 0 ? 0 : (tilingData_.N - 1) % tilingData_.level0BlockSize + 1;
    tilingData_.logicalBlockCount = static_cast<uint64_t>(tilingData_.M) * tilingData_.level0ScalesPerRow;
    tilingData_.groupListType = static_cast<int32_t>(attrs_.groupListType);
    tilingData_.axis = static_cast<int32_t>(attrs_.axis);
    tilingData_.roundMode = attrs_.roundMode == "rint" ?
                                ROUND_MODE_RINT :
                                (attrs_.roundMode == "round" ? ROUND_MODE_ROUND : ROUND_MODE_FLOOR);
    tilingData_.scaleAlg = static_cast<int32_t>(attrs_.scaleAlg);
    tilingData_.level0MaxValue = RDLQ::TargetMax(target_);
    tilingData_.level0InvMaxValue = 1.0f / tilingData_.level0MaxValue;
    tilingData_.dstTypeMax = static_cast<float>(attrs_.dstTypeMax);
    tilingData_.invDstTypeMax = tilingData_.dstTypeMax == 0.0f ? 0.0f : 1.0f / tilingData_.dstTypeMax;
    tilingData_.usedCoreNum = 1; // Empty inputs still launch one core.
}

// Ascend950 RotateQuant base-block, M-loop and receive-slot policies.
bool RotateDualLevelQuantTiling::MakeKernelTiling()
{
    if (shapeInfo_.empty) {
        return true;
    }
    constexpr uint64_t align = RDLQ::CUBE_ALIGNMENT;
    const uint64_t k = tilingData_.rotK;
    const uint64_t weightBytes = k * k * sizeof(uint16_t);
    const uint64_t bufferedRowBytes = RDLQ::ROTATION_BUFFER_COUNT * k * sizeof(uint16_t);
    const uint64_t bufferedWeightBytes = RDLQ::ROTATION_BUFFER_COUNT * weightBytes;
    const uint64_t kCapacity = compileInfo_.l0BSize / bufferedRowBytes / align * align;
    if (compileInfo_.l1Size <= bufferedWeightBytes || compileInfo_.ubSize < MxEpilogueUbBytes(align) ||
        kCapacity == 0 || compileInfo_.ubSize > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    tilingData_.nL1 = tilingData_.kL1 = tilingData_.baseN = tilingData_.rotK;
    tilingData_.baseK = std::min(k, kCapacity);
    const uint64_t l1Rows = (compileInfo_.l1Size - bufferedWeightBytes) / bufferedRowBytes;
    const uint64_t l0aRows = compileInfo_.l0ASize /
                             (RDLQ::ROTATION_BUFFER_COUNT * tilingData_.baseK * sizeof(uint16_t));
    const uint64_t l0cRows = compileInfo_.l0CSize / (RDLQ::ROTATION_BUFFER_COUNT * k * sizeof(float));
    const uint64_t ubRows = (compileInfo_.ubSize - MX_FIXED_UB_BYTES) / MX_SCALE_ROW_BYTES;
    tilingData_.baseM = std::min({l1Rows, l0aRows, l0cRows, ubRows, MX_EPILOGUE_ELEMENTS / k}) / align * align;
    if (tilingData_.baseM == 0) {
        return false;
    }
    if (tilingData_.rotationMatricesPerGroup == SHARED_ROTATION_COUNT) {
        const uint64_t foldedM = static_cast<uint64_t>(tilingData_.M) * tilingData_.rotationBlocksPerRow;
        if (!tilingData_.groupMode && foldedM > std::numeric_limits<uint32_t>::max()) {
            return false;
        }
        const uint64_t rowsPerCore = CeilDivPositive(foldedM, compileInfo_.aicNum);
        const uint32_t panelRows = std::min<uint64_t>(tilingData_.baseM, CeilDivPositive(rowsPerCore, align) * align);
        if (tilingData_.groupMode ? TryFoldedGroupPanels(panelRows) : TryFoldedNormalPanels(foldedM, panelRows)) {
            tilingData_.rqPanels = true;
            return true;
        }
    }
    return PlanCompleteLevel0Blocks();
}

bool RotateDualLevelQuantTiling::SetLocalBuffers(uint32_t receiveRows, uint32_t quantRows, uint32_t slots)
{
    const uint64_t ub = compileInfo_.ubSize;
    const uint64_t receive = FixpipeReceiveBytes(receiveRows, tilingData_.rotK);
    const uint32_t scales = RDLQ::MAX_ROWS_PER_AIV * RDLQ::LEVEL0_SCALE_ROW_BYTES;
    const uint32_t workspace = RDLQ::MX_WORKSPACE_BYTES + scales;
    const uint64_t end = receive + workspace;
    const uint32_t workspaceBanks = end <= ub / MAX_QUANT_WORKSPACE_BANKS ? MAX_QUANT_WORKSPACE_BANKS : 1;
    if (end > ub / slots || quantRows > RDLQ::MAX_ROWS_PER_AIV * workspaceBanks) {
        return false;
    }
    tilingData_.ubDB = slots;
    tilingData_.maxRowsPerAiv = receiveRows;
    tilingData_.fixpipeReceiveBytes = static_cast<uint32_t>(receive);
    tilingData_.level0ScaleUbOffset = RDLQ::MX_WORKSPACE_BYTES;
    tilingData_.level0ScaleUbBytes = scales;
    tilingData_.quantWorkspaceBytes = workspace;
    tilingData_.workspaceStride = workspaceBanks > 1 ? ub / workspaceBanks : 0;
    tilingData_.totalUbBytes = tilingData_.workspaceStride + end;
    return true;
}

bool RotateDualLevelQuantTiling::SetFoldedPanelBuffers(uint32_t maxPanelRows, uint32_t tailRows, bool multipleTasks)
{
    const uint32_t width = std::min(tilingData_.N, tilingData_.level0BlockSize);
    const uint32_t slices = width / tilingData_.rotK;
    // Fixpipe sends ceil(rows/2) folded rows to AIV0 and the remainder to AIV1.
    const auto fitsLevel0Blocks = [slices](uint32_t rows) {
        return rows % slices == 0 && CeilDivPositive(rows, RDLQ::AIV_NUM_RATIO) % slices == 0;
    };
    if (tilingData_.N % width != 0 || !fitsLevel0Blocks(maxPanelRows) || !fitsLevel0Blocks(tailRows)) {
        return false;
    }
    const bool doubleBuffer = multipleTasks &&
                              MxEpilogueUbBytes(maxPanelRows) <= compileInfo_.ubSize / DOUBLE_FIXPIPE_SLOTS;
    const uint32_t rowsPerAiv = CeilDivPositive(maxPanelRows, RDLQ::AIV_NUM_RATIO);
    return SetLocalBuffers(rowsPerAiv, rowsPerAiv / slices, doubleBuffer ? DOUBLE_FIXPIPE_SLOTS : SINGLE_FIXPIPE_SLOT);
}

bool RotateDualLevelQuantTiling::TryFoldedNormalPanels(uint64_t foldedM, uint32_t panelRows)
{
    const uint64_t tasks = CeilDivPositive(foldedM, panelRows);
    const uint32_t usedCores = std::min<uint64_t>(tasks, compileInfo_.aicNum);
    const uint32_t tailRows = static_cast<uint32_t>(foldedM - (tasks - 1) * panelRows);
    const uint32_t maxPanelRows = tasks == 1 ? tailRows : panelRows;
    if (!SetFoldedPanelBuffers(maxPanelRows, tailRows, tasks > usedCores)) {
        return false;
    }
    tilingData_.mL1 = panelRows;
    tilingData_.tailML1 = tailRows;
    tilingData_.taskCount = tasks;
    tilingData_.usedCoreNum = usedCores;
    return true;
}

bool RotateDualLevelQuantTiling::TryFoldedGroupPanels(uint32_t panelRows)
{
    // Estimate the tail for uniform groups, or one original row if M is indivisible.
    // The device scheduler resolves the actual group lengths from groupList.
    const uint64_t groupRows = tilingData_.M % tilingData_.groupNum == 0 ? tilingData_.M / tilingData_.groupNum : 1;
    const uint32_t tailRows = static_cast<uint32_t>(groupRows * tilingData_.rotationBlocksPerRow % panelRows);
    if (!SetFoldedPanelBuffers(panelRows, tailRows, /*multipleTasks=*/true)) {
        return false;
    }
    tilingData_.mL1 = tilingData_.tailML1 = panelRows;
    tilingData_.usedCoreNum = compileInfo_.aicNum;
    tilingData_.taskCount = 0; // The device scheduler resolves the grouped task count.
    return true;
}

bool RotateDualLevelQuantTiling::PlanCompleteLevel0Blocks()
{
    // Keep all K-wide slices of each Level0 block on the same core.
    const uint32_t width = std::min(tilingData_.N, tilingData_.level0BlockSize);
    const uint64_t blocks = tilingData_.level0ScalesPerRow;
    const uint64_t cores = compileInfo_.aicNum;
    const uint64_t align = RDLQ::CUBE_ALIGNMENT;
    const uint64_t balanced = CeilDivPositive(CeilDivPositive(static_cast<uint64_t>(tilingData_.M) * blocks, cores),
                                              align) *
                              align;
    const uint64_t maxRows = MAX_QUANT_WORKSPACE_BANKS * RDLQ::MAX_ROWS_PER_AIV * RDLQ::AIV_NUM_RATIO;
    for (uint64_t rows = std::min({balanced, maxRows, static_cast<uint64_t>(tilingData_.baseM)}); rows >= align;
         rows -= align) {
        const uint32_t rowsPerAiv = rows / RDLQ::AIV_NUM_RATIO;
        const uint64_t tasks = CeilDivPositive(tilingData_.M, rows) * blocks;
        const uint32_t used = tilingData_.groupMode ? cores : std::min(tasks, cores);
        const bool multiple = tilingData_.groupMode || tasks > used || width > tilingData_.rotK;
        if (!(multiple && SetLocalBuffers(rowsPerAiv, rowsPerAiv, DOUBLE_FIXPIPE_SLOTS)) &&
            !SetLocalBuffers(rowsPerAiv, rowsPerAiv, SINGLE_FIXPIPE_SLOT)) {
            continue;
        }
        tilingData_.rqPanels = false;
        tilingData_.mL1 = tilingData_.baseM = rows;
        tilingData_.tailML1 = tilingData_.groupMode || tilingData_.M % rows == 0 ? rows : tilingData_.M % rows;
        tilingData_.taskCount = tilingData_.groupMode ? 0 : tasks;
        tilingData_.usedCoreNum = used;
        return true;
    }
    return false;
}

ge::graphStatus RotateDualLevelQuantTiling::SaveTiling()
{
    auto* raw = context_->GetRawTilingData();
    if (raw == nullptr || raw->GetData() == nullptr || raw->GetCapacity() < sizeof(tilingData_) ||
        memcpy_s(raw->GetData(), raw->GetCapacity(), &tilingData_, sizeof(tilingData_)) != EOK) {
        OP_LOGE(context_->GetNodeName(), "Tiling data buffer is missing or too small.");
        return ge::GRAPH_FAILED;
    }
    auto* workspaces = context_->GetWorkspaceSizes(WORKSPACE_COUNT);
    if (workspaces == nullptr) {
        return ge::GRAPH_FAILED;
    }
    workspaces[0] = shapeInfo_.empty ? 0 : RDLQ::SYSTEM_WORKSPACE_BYTES + tilingData_.userWorkspaceSize;
    raw->SetDataSize(sizeof(tilingData_));
    context_->SetTilingKey(tilingKey_);
    context_->SetBlockDim(tilingData_.usedCoreNum);
    context_->SetScheduleMode(SCHEDULE_MODE_STATIC);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus RotateDualLevelQuantTiling::DoTiling()
{
    if (context_ == nullptr || !ReadPlatform() || !ReadAndValidateInputs()) {
        return ge::GRAPH_FAILED;
    }
    MakeLogicalTiling();
    if (!MakeKernelTiling()) {
        return ge::GRAPH_FAILED;
    }
    return SaveTiling();
}

static ge::graphStatus Tiling(gert::TilingContext* context) { return RotateDualLevelQuantTiling(context).DoTiling(); }

static ge::graphStatus TilingParse(gert::TilingParseContext* context)
{
    if (context == nullptr) {
        return ge::GRAPH_FAILED;
    }
    auto* compileInfo = context->GetCompiledInfo<RotateDualLevelQuantCompileInfo>();
    if (compileInfo == nullptr) {
        return ge::GRAPH_FAILED;
    }
    // Leave an explicit invalid cache when platform metadata is unavailable.
    *compileInfo = RotateDualLevelQuantCompileInfo{};
    if (context->GetPlatformInfo() != nullptr) {
        const platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
        FillPlatform(platform, *compileInfo);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_OPTILING(RotateDualLevelQuant).Tiling(Tiling).TilingParse<RotateDualLevelQuantCompileInfo>(TilingParse);
} // namespace optiling
