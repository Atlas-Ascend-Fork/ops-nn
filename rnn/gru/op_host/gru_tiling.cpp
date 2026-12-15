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
 * \file gru_tiling.cpp
 * \brief
 */
#include <string>
#include <vector>

#include "gru_tiling.h"
#include "../op_kernel/gru_tiling_key.h"

using namespace AscendC;
namespace optiling {

namespace {
// 合法输入下 tiling 内部失败统一上报正式码 EZ1008，携带 opName 与 reason。
ge::graphStatus ReportTilingFailure(const char* opName, const std::string& reason)
{
    const std::vector<const char*> keys = {"opName", "reason"};
    const std::vector<const char*> values = {opName, reason.c_str()};
    REPORT_PREDEFINED_ERR_MSG("EZ1008", keys, values);
    OP_LOGE_WITHOUT_REPORT(opName, "%s", reason.c_str());
    return ge::GRAPH_FAILED;
}

} // namespace

GruTilingOp::GruTilingOp(gert::TilingContext* context) : context_(context) {}

ge::graphStatus GruTilingOp::GetOpInfo()
{
    // get x shape
    auto xTensor = context_->GetInputShape(0);
    OP_CHECK_IF(xTensor == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "x"), return ge::GRAPH_FAILED);
    auto xShape = xTensor->GetStorageShape();

    int32_t xDimNum = xShape.GetDimNum();

    // get bi shape
    auto biasTensor = context_->GetOptionalInputShape(3);
    auto biasHiddenTensor = context_->GetOptionalInputShape(4);
    gruParams_.isBias = (biasTensor != nullptr && biasHiddenTensor != nullptr) ? 1 : 0;

    auto whTensor = context_->GetInputShape(2);
    OP_CHECK_IF(whTensor == nullptr, OP_LOGE_WITH_INVALID_INPUT(context_->GetNodeName(), "wh"),
                return ge::GRAPH_FAILED);
    auto whShape = whTensor->GetStorageShape();
    gruParams_.hiddenSize = static_cast<int64_t>(whShape.GetDim(1)) / GRU_GATE_NUM;

    // get seq_length, init_h
    auto inithShape = context_->GetOptionalInputShape(6);
    gruParams_.isInith = (inithShape != nullptr) ? 1 : 0;

    if (xDimNum == DEFAULT_XSHAPE_SIZE) {
        //  定长: (T, B, I)
        gruParams_.isSeqLength = 0;
        gruParams_.timeStep = static_cast<int64_t>(xShape.GetDim(0));
        gruParams_.batch = static_cast<int64_t>(xShape.GetDim(1));
        gruParams_.inputSize = static_cast<int64_t>(xShape.GetDim(DEFAULT_XSHAPE_SIZE - 1));
        gruParams_.totalSteps = gruParams_.timeStep * gruParams_.batch; // T*B
    } else if (xDimNum == DYNAMIC_XSHAPE_SIZE) {
        //  不定长：(total_step, I)
        gruParams_.isSeqLength = 1;
        gruParams_.inputSize = static_cast<int64_t>(xShape.GetDim(1));
        //  读取batch_size
        gruParams_.totalSteps = static_cast<int64_t>(xShape.GetDim(0)); // sum(batch_size)
        auto batchSizeTensor = context_->GetOptionalInputShape(INPUT_LENGTHS_IDX);
        OP_CHECK_IF(batchSizeTensor == nullptr,
                    OP_LOGE(context_->GetNodeName(), "2D packed input requires batch_sizes."), return ge::GRAPH_FAILED);
        auto batchSizeShape = batchSizeTensor->GetStorageShape();
        gruParams_.timeStep = batchSizeShape.GetDim(0);
        auto outputHTensor = context_->GetOutputShape(1);
        OP_CHECK_IF(outputHTensor == nullptr,
                    OP_LOGE(context_->GetNodeName(), "failed to get output_h shape of packed input."),
                    return ge::GRAPH_FAILED);
        auto outputHShape = outputHTensor->GetStorageShape(); //  [B,H]
        gruParams_.batch = outputHShape.GetDim(0);
    } else {
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "x", std::to_string(xDimNum).c_str(),
                                                 "input_x only supports 2D or 3D");
        return ge::GRAPH_FAILED;
    }

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GruTilingOp::GetAttr()
{
    auto attrs = context_->GetAttrs();
    OPS_CHECK_NULL_WITH_CONTEXT(context_, attrs);

    //  get direction
    const char* direction = attrs->GetAttrPointer<char>(0);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, direction);
    if (strcmp(direction, "UNIDIRECTIONAL") == 0) {
        gruParams_.direction = 0;
    } else {
        gruParams_.direction = 1;
    }

    //  get is_training
    const bool* isTraining = attrs->GetAttrPointer<bool>(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, isTraining);
    gruParams_.isTraining = *isTraining;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GruTilingOp::GetVectorTiling()
{
    auto usedCore = (gruParams_.usedCoreNum + DEFAULT_INDEX_TWO - 1) / DEFAULT_INDEX_TWO;

    //  不定长
    int64_t realBatch = gruParams_.batch;

    // cut M
    gruParams_.singleCoreM = Ops::Base::CeilDiv(realBatch, usedCore);
    gruParams_.mCnt = Ops::Base::CeilDiv(realBatch, gruParams_.singleCoreM);
    gruParams_.singleCoreMTail = realBatch - (gruParams_.mCnt - 1) * gruParams_.singleCoreM;
    gruParams_.nCnt = realBatch < usedCore ? Ops::Base::CeilDiv(usedCore, gruParams_.mCnt) : 1;
    // cut N
    gruParams_.singleCoreN = Ops::Base::CeilDiv(gruParams_.hiddenSize, gruParams_.nCnt);
    gruParams_.nCnt = Ops::Base::CeilDiv(gruParams_.hiddenSize, gruParams_.singleCoreN);
    gruParams_.singleCoreNTail = gruParams_.hiddenSize - (gruParams_.nCnt - 1) * gruParams_.singleCoreN;

    // 激活函数UB预留
    uint32_t sigmoidMinSize = 0;
    uint32_t tanhMinSize = 0;
    std::vector<int64_t> dims = {MIN_BASE_SHAPE};
    GetSigmoidMaxMinTmpSize(ge::Shape(dims), FP16_BYTES, false, sigmoidMinSize, sigmoidMinSize);
    GetTanhMaxMinTmpSize(ge::Shape(dims), FP16_BYTES, false, tanhMinSize, tanhMinSize);

    uint32_t act_need = std::max(sigmoidMinSize, tanhMinSize);
    uint32_t multiple = (act_need + MIN_BASE_BUFFER - 1) / MIN_BASE_BUFFER;

    auto ubSplit = (gruParams_.dataType == 2 ? 6 : 5) + multiple;
    auto BLOCK_SIZE = 32;
    auto partUb = ((gruParams_.ubSize / ubSplit) + BLOCK_SIZE - 1) / BLOCK_SIZE * BLOCK_SIZE / 4;
    auto calBlockSize = BLOCK_SIZE / gruParams_.dataType;
    partUb = partUb / calBlockSize * calBlockSize;
    auto singleCoreNAlign = Ops::Base::CeilDiv(gruParams_.singleCoreN, calBlockSize) * calBlockSize;
    gruParams_.baseN = singleCoreNAlign < partUb ? singleCoreNAlign : partUb;
    gruParams_.baseM = partUb / gruParams_.baseN < gruParams_.singleCoreM ? partUb / gruParams_.baseN :
                                                                            gruParams_.singleCoreM;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GruTilingOp::GetMMTiling(GruTilingData& tilingData, matmul_tiling::DataType dataType)
{
    int32_t hiddenBlock = 3;
    int64_t aivDouble = 2;
    matmul_tiling::MultiCoreMatmulTiling gruMatmul1;
    gruParams_.usedCoreNum = context_->GetPlatformInfo()->GetCoreNumByType("AiCore") * aivDouble;
    auto ret = gruMatmul1.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm1 SetAType fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul1.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm1 SetBType fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul1.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                              matmul_tiling::DataType::DT_FLOAT);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm1 SetCType fail."),
                    return ge::GRAPH_FAILED);

    if (gruParams_.isBias) {
        gruMatmul1.SetBiasType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType);
        ret = gruMatmul1.SetBias(true);
        OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm1 SetBias fail."),
                        return ge::GRAPH_FAILED);
    }

    ret = gruMatmul1.SetDim(gruParams_.sysAivCoreNum);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm1 SetDim fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul1.SetOrgShape(gruParams_.totalSteps, gruParams_.hiddenSize * hiddenBlock, gruParams_.inputSize);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm1 SetOrgShape fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul1.SetShape(gruParams_.totalSteps, gruParams_.hiddenSize * hiddenBlock, gruParams_.inputSize);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm1 Set single shape fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul1.SetBufferSpace(-1, -1, -1);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm1 SetBufferShape fail."),
                    return ge::GRAPH_FAILED);

    ret = gruMatmul1.GetTiling(tilingData.inputMMParam);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm1 GetTiling fail."),
                    return ge::GRAPH_FAILED);

    matmul_tiling::MultiCoreMatmulTiling gruMatmul2;
    ret = gruMatmul2.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm2 SetAType fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul2.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm2 SetBType fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul2.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND,
                              matmul_tiling::DataType::DT_FLOAT);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm2 SetCType fail."),
                    return ge::GRAPH_FAILED);

    if (gruParams_.isBias) {
        gruMatmul2.SetBiasType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dataType);
        ret = gruMatmul2.SetBias(true);
        OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm2 SetBias fail."),
                        return ge::GRAPH_FAILED);
    }

    ret = gruMatmul2.SetDim(gruParams_.sysAivCoreNum);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm2 SetDim fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul2.SetOrgShape(gruParams_.batch, gruParams_.hiddenSize * hiddenBlock, gruParams_.hiddenSize);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm2 SetOrgShape fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul2.SetShape(gruParams_.batch, gruParams_.hiddenSize * hiddenBlock, gruParams_.hiddenSize);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm2 Set single shape fail."),
                    return ge::GRAPH_FAILED);
    ret = gruMatmul2.SetBufferSpace(-1, -1, -1);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm2 SetBufferSpace fail."),
                    return ge::GRAPH_FAILED);

    ret = gruMatmul2.GetTiling(tilingData.hiddenMMParam);
    OP_TILING_CHECK(ret == -1, ReportTilingFailure(context_->GetNodeName(), "mm2 GetTiling fail."),
                    return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GruTilingOp::CalcTilingKey()
{
    //  判断是否需要切分L0c输出，分次搬入UB
    int64_t tilingKey = 0;
    if (gruParams_.dataType == FP16_BYTES) {
        tilingKey = GET_TPL_TILING_KEY(GRU_TPL_MM_FP16_SPLIT);
    } else if (gruParams_.dataType == FP32_BYTES) {
        tilingKey = GET_TPL_TILING_KEY(GRU_TPL_MM_FP32_SPLIT);
    }
    gruParams_.tilingKey = tilingKey;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GruTilingOp::SetTilingData(GruTilingData& tilingData)
{
    tilingData.tilingKey = gruParams_.tilingKey;
    tilingData.usedCoreNum = gruParams_.usedCoreNum;
    tilingData.timeStep = gruParams_.timeStep;
    tilingData.batch = gruParams_.batch;
    tilingData.inputSize = gruParams_.inputSize;
    tilingData.hiddenSize = gruParams_.hiddenSize;
    tilingData.isBias = gruParams_.isBias;
    tilingData.isInith = gruParams_.isInith;
    tilingData.isSeqLength = gruParams_.isSeqLength;
    tilingData.direction = gruParams_.direction;
    tilingData.isTraining = gruParams_.isTraining;
    tilingData.totalSteps = gruParams_.totalSteps;

    //  vector data
    tilingData.singleCoreM = gruParams_.singleCoreM;
    tilingData.singleCoreMTail = gruParams_.singleCoreMTail;
    tilingData.singleCoreN = gruParams_.singleCoreN;
    tilingData.singleCoreNTail = gruParams_.singleCoreNTail;
    tilingData.mCnt = gruParams_.mCnt;
    tilingData.nCnt = gruParams_.nCnt;
    tilingData.baseM = gruParams_.baseM;
    tilingData.baseN = gruParams_.baseN;

    return ge::GRAPH_SUCCESS;
}

void GruTilingOp::PrintTilingData()
{
    OP_LOGD(context_->GetNodeName(), "Start PrintTilingData");
    OP_LOGD(context_->GetNodeName(), "tilingKey is %ld.", gruParams_.tilingKey);
    OP_LOGD(context_->GetNodeName(), "ubSize is %ld bytes.", gruParams_.ubSize);
    OP_LOGD(context_->GetNodeName(), "timeStep is %ld.", gruParams_.timeStep);
    OP_LOGD(context_->GetNodeName(), "batch is %ld.", gruParams_.batch);
    OP_LOGD(context_->GetNodeName(), "usedCoreNum is %ld.", gruParams_.usedCoreNum);
    OP_LOGD(context_->GetNodeName(), "inputSize is %ld.", gruParams_.inputSize);
    OP_LOGD(context_->GetNodeName(), "hiddenSize is %ld.", gruParams_.hiddenSize);
    OP_LOGD(context_->GetNodeName(), "isBias is %ld.", gruParams_.isBias);
    OP_LOGD(context_->GetNodeName(), "isInith is %ld.", gruParams_.isInith);
    OP_LOGD(context_->GetNodeName(), "direction is %ld.", gruParams_.direction);
    OP_LOGD(context_->GetNodeName(), "isTraining is %ld.", gruParams_.isTraining ? 1 : 0);
    OP_LOGD(context_->GetNodeName(), "isSeqLength is %ld.", gruParams_.isSeqLength ? 1 : 0);
    OP_LOGD(context_->GetNodeName(), "singleCoreM is %ld.", gruParams_.singleCoreM);
    OP_LOGD(context_->GetNodeName(), "singleCoreMTail is %ld.", gruParams_.singleCoreMTail);
    OP_LOGD(context_->GetNodeName(), "singleCoreN is %ld.", gruParams_.singleCoreN);
    OP_LOGD(context_->GetNodeName(), "singleCoreNTail is %ld.", gruParams_.singleCoreNTail);
    OP_LOGD(context_->GetNodeName(), "baseN is %ld.", gruParams_.baseN);
    OP_LOGD(context_->GetNodeName(), "baseM is %ld.", gruParams_.baseM);
    OP_LOGD(context_->GetNodeName(), "mCnt is %ld.", gruParams_.mCnt);
    OP_LOGD(context_->GetNodeName(), "nCnt is %ld.", gruParams_.nCnt);
    OP_LOGD(context_->GetNodeName(), "totalSteps is %ld.", gruParams_.totalSteps);
    OP_LOGD(context_->GetNodeName(), "End PrintTilingData.");
}

ge::graphStatus GruTilingOp::Init()
{
    // set sync op batchmode
    context_->SetScheduleMode(SCHEDULE_MODE);

    auto inputDesc = context_->GetInputDesc(0);
    OP_CHECK_IF(inputDesc == nullptr, OP_LOGE(context_->GetNodeName(), "failed to get the input descriptor of x."),
                return ge::GRAPH_FAILED);
    auto dataType = inputDesc->GetDataType();
    gruParams_.dataType = dataType == ge::DT_FLOAT ? FP32_BYTES : FP16_BYTES;

    // get op info
    OP_CHECK_IF(GetOpInfo() != ge::GRAPH_SUCCESS,
                OP_LOGE(context_->GetNodeName(), "failed to get GRU input information."), return ge::GRAPH_FAILED);

    // get attr
    OP_CHECK_IF(GetAttr() != ge::GRAPH_SUCCESS, OP_LOGE(context_->GetNodeName(), "failed to get GRU attributes."),
                return ge::GRAPH_FAILED);

    // get UB L1 size
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_IF(platformInfo == nullptr, OP_LOGE(context_->GetNodeName(), "failed to get the platform info."),
                return ge::GRAPH_FAILED);
    gruParams_.sysAicCoreNum = platformInfo->GetCoreNumByType("AiCore");
    // AiCore 核数为 0/负值会使分块除零。
    OP_CHECK_IF(gruParams_.sysAicCoreNum <= 0,
                OP_LOGE(context_->GetNodeName(),
                        "the AiCore count reported by the platform should be positive, but %ld was obtained.",
                        gruParams_.sysAicCoreNum),
                return ge::GRAPH_FAILED);
    int32_t doubleNum = 2;
    gruParams_.sysAivCoreNum = gruParams_.sysAicCoreNum * doubleNum;
    platformInfo->GetLocalMemSize(fe::LocalMemType::UB, gruParams_.ubSize);
    platformInfo->GetLocalMemSize(fe::LocalMemType::L1, gruParams_.l1Size);
    OP_CHECK_IF(gruParams_.ubSize <= 0 || gruParams_.l1Size <= 0,
                OP_LOGE(context_->GetNodeName(),
                        "the UB/L1 memory size reported by the platform should be positive, but UB=%lu, L1=%lu "
                        "were obtained.",
                        gruParams_.ubSize, gruParams_.l1Size),
                return ge::GRAPH_FAILED);

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GruTilingOp::DoTiling()
{
    // 910B/C AscendC

    auto inputDesc = context_->GetInputDesc(0);
    OP_CHECK_IF(inputDesc == nullptr, OP_LOGE(context_->GetNodeName(), "failed to get the input descriptor of x."),
                return ge::GRAPH_FAILED);
    auto dataType = inputDesc->GetDataType();

    GruTilingData* tilingData = context_->GetTilingData<GruTilingData>();
    if (tilingData == nullptr) {
        return ReportTilingFailure(context_->GetNodeName(),
                                   "DoTiling: GetTilingData<GruTilingData>() returned nullptr. "
                                   "Check the GE TilingContext tiling-data buffer allocation.");
    }
    if (memset_s(tilingData, sizeof(GruTilingData), 0, sizeof(GruTilingData)) != EOK) {
        return ReportTilingFailure(context_->GetNodeName(),
                                   "DoTiling: failed to clear the GruTilingData buffer with memset_s.");
    }

    // MM 分块参数与 GM 偏移为 int32，各轴超限会被 static_cast 截断，按轴独立拦截。
    OP_CHECK_IF(gruParams_.timeStep > INT32_MAX,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "x",
                                                         std::to_string(gruParams_.timeStep).c_str(),
                                                         "timeStep exceeds INT32_MAX; matmul tiling M/N/K are int32."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        gruParams_.batch > INT32_MAX,
        OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "x", std::to_string(gruParams_.batch).c_str(),
                                                 "batch exceeds INT32_MAX; matmul tiling M/N/K are int32."),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(gruParams_.inputSize > INT32_MAX,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(context_->GetNodeName(), "x",
                                                         std::to_string(gruParams_.inputSize).c_str(),
                                                         "inputSize exceeds INT32_MAX; matmul tiling M/N/K are int32."),
                return ge::GRAPH_FAILED);
    // MM 的 N 维为 3*hiddenSize，上限按 3H 折算。
    OP_CHECK_IF(gruParams_.hiddenSize > INT32_MAX / GRU_GATE_NUM,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    context_->GetNodeName(), "wh", std::to_string(gruParams_.hiddenSize).c_str(),
                    "hiddenSize exceeds INT32_MAX / 3; the matmul N dim is 3*hiddenSize and M/N/K are int32."),
                return ge::GRAPH_FAILED);
    OP_CHECK_IF(gruParams_.totalSteps > INT32_MAX,
                OP_LOGE_FOR_INVALID_SHAPEDIM_WITH_REASON(
                    context_->GetNodeName(), "x", std::to_string(gruParams_.totalSteps).c_str(),
                    "totalSteps (timeStep*batch) exceeds INT32_MAX; matmul tiling M/N/K are int32."),
                return ge::GRAPH_FAILED);

    // GetMMTiling 失败必须阻断，否则 MM tiling 参数未定义即继续执行。
    if (GetMMTiling(*tilingData, static_cast<matmul_tiling::DataType>(dataType)) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (GetVectorTiling() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (CalcTilingKey() != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    if (SetTilingData(*tilingData) != ge::GRAPH_SUCCESS) {
        return ge::GRAPH_FAILED;
    }

    auto launchCore = (gruParams_.usedCoreNum + DEFAULT_INDEX_TWO - 1) / DEFAULT_INDEX_TWO;
    context_->SetBlockDim(launchCore);
    context_->SetTilingKey(gruParams_.tilingKey);

    auto ascendcPlatform = platform_ascendc::PlatformAscendC(context_->GetPlatformInfo());
    size_t sysWorkspaceByteSize = static_cast<size_t>(ascendcPlatform.GetLibApiWorkSpaceSize());
    // 两块MM的GM空间
    int64_t inputMMWorkspaceSize = gruParams_.totalSteps * 3 * gruParams_.hiddenSize * 4;
    int64_t hiddenMMWorkspaceSize = gruParams_.timeStep * gruParams_.batch * 3 * gruParams_.hiddenSize *
                                    4; //  3是门数量 4是float字节
    int64_t workspaceSize = inputMMWorkspaceSize + hiddenMMWorkspaceSize;
    size_t* workspace_size = context_->GetWorkspaceSizes(1);
    OP_CHECK_IF(workspace_size == nullptr,
                OP_LOGE(context_->GetNodeName(), "failed to get the workspace size buffer from the context."),
                return ge::GRAPH_FAILED);
    *workspace_size = workspaceSize + sysWorkspaceByteSize;

    PrintTilingData();

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus TilingForGru(gert::TilingContext* context)
{
    GruTilingOp tilingOp(context);
    OP_CHECK_IF(tilingOp.Init() != ge::GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "failed to initialize GRU tiling."), return ge::GRAPH_FAILED);
    return tilingOp.DoTiling();
}

ge::graphStatus TilingPrepareForGru(gert::TilingParseContext* context) { return ge::GRAPH_SUCCESS; }

IMPL_OP_OPTILING(Gru).Tiling(TilingForGru).TilingParse<GruCompileInfo>(TilingPrepareForGru);
} // namespace optiling
