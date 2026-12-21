/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file group_norm_grad_batch_group_full_load_tiling_arch35.cpp
 * \brief
 */
#include "group_norm_grad_tiling.h"
#include "group_norm_grad_tiling_common.h"
#include "op_host/tiling_templates_registry.h"

namespace optiling {
namespace {
// dtype字节数
constexpr uint32_t FLOAT_DTYPE_BYTES = 4;
constexpr uint32_t FLOAT16_DTYPE_BYTES = 2;
// UB 预留 1024 B
constexpr uint32_t UB_RESERVE_SIZE = 1024;
// wsDb/wsDg 两段 workspace
constexpr int64_t WS_NC_BUF_COUNT = 2;
constexpr int64_t CONST_ONE = 1;
constexpr int64_t CONST_TWO = 2;
constexpr int64_t CONST_FOUR = 4;
} // namespace

// BatchGroupFullLoad模板 tiling（优先级110，tilingKey 601~605）：cpg×hw 全载域。
class GroupNormGradBatchGroupFullLoadTiling : public GroupNormGradTilingBase {
public:
    explicit GroupNormGradBatchGroupFullLoadTiling(gert::TilingContext* context) : GroupNormGradTilingBase(context) {}

protected:
    bool IsCapable() override;
    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus GetWorkspaceSize() override;
    ge::graphStatus PostTiling() override;

private:
    ge::graphStatus FuseStageTiling();
    ge::graphStatus Stage4Tiling();
    int64_t FuseStageUbBytes(const int64_t gFactor) const;
    void SetTilingData();
    void PrintTilingData();

private:
    const char* opName = "GroupNormGrad";
    GroupNormGradBatchGroupFullLoadTilingData tilingData;
    // 布局派生
    int64_t hwAlign_ = 0;            // tile 行距（相邻行首的元素间隔）
    int64_t cpgAlign_ = 0;           // 块行分配对齐
    int64_t cpgRowStride_ = 0;       // 块内相邻行首的元素间隔（Cpg==1 的扁平块为 1）
    int64_t hwFoldPoint_ = 0;        // HW 折叠逻辑点数（每行折叠部分和个数，0=不折叠）
    int64_t hwReduceTmpBuffer_ = 0;  // HW 归约折叠临时的行距（0=不折叠）
    int64_t cpgReduceTmpBuffer_ = 0; // Cpg 归约折叠临时的行距（0=不折叠）
    // FuseStage 切分
    int64_t usedCoreNum_ = 0;
    int64_t gFactor_ = 0;
    int64_t gFactorAlign_ = 0;
    int64_t gLoopCnt_ = 0;
    int64_t gTailBlockLen_ = 0;
    int64_t ngLoopPerCore_ = 0;
    int64_t ngLoopTailCore_ = 0; // 尾核 NGLoop 块数
    uint32_t blockElems_ = 0;
    uint32_t hwFoldTmpElems_ = 0;  // HW折叠临时单流元素数
    uint32_t cpgFoldTmpElems_ = 0; // Cpg折叠临时元素数
    float sInv_ = 1.0f;
    // stage4 计算结果载体
    RaReduceCommonComputeParam raReduce_;
    int64_t stage4UsedCoreNum_ = 0;
    // workspace（float 元素数）
    int64_t workSpaceSize_ = 0;
    uint32_t modeKey_ = 600; // tilingKey 基座（+dtype 组合后缀 1~5 → 601~605）
};

bool GroupNormGradBatchGroupFullLoadTiling::IsCapable() { return true; }

// FuseStage：单块（gFactor 个 g）的 UB 占用量（字节）
int64_t GroupNormGradBatchGroupFullLoadTiling::FuseStageUbBytes(const int64_t gFactor) const
{
    // ---------- dtype字节数与require开关 ----------
    int64_t tTypeBytes = GetTypeSize(context_, commonParams.tTypeStr);
    int64_t uTypeBytes = GetTypeSize(context_, commonParams.uTypeStr);

    // ---------- 块行 32B 对齐粒度 ----------
    int64_t fp16PerBlock = static_cast<int64_t>(commonParams.blockSize / FLOAT16_DTYPE_BYTES);

    // ---------- 单块tile（dy/x/dx） ----------
    // 四场景与 kernel 一致：
    //   hw==1 && cpg==1：扁平 [gF]                    → tile = gF（列宽 1）
    //   仅 hw==1       ：[gF, 块内列宽]              → tile = gF * 块内列宽
    //   仅 cpg==1      ：[gF*Cpg, hwAlign]           → tile = gF * Cpg * hwAlign
    //   都不为 1       ：[gF*Cpg, hwAlign]           → tile = gF * Cpg * hwAlign
    int64_t tileElems = (commonParams.HxW == CONST_ONE) ? (gFactor * cpgRowStride_) :
                                                          (gFactor * commonParams.CPerG * hwAlign_);
    int64_t tileBytes = (tileElems + static_cast<int64_t>(commonParams.vectorLenElems)) * tTypeBytes;

    // ---------- 块形buffer（[gF, 块内列宽]；Cpg==1 时即 [gF] 扁平） ----------
    int64_t gFactorCpgAlignElems = gFactor * cpgRowStride_;
    int64_t gFactorCpgAlignF32Bytes = gFactorCpgAlignElems * FLOAT_DTYPE_BYTES;

    // ---------- G方向行向量buffer（[gFactorAlign]） ----------
    int64_t gFactorAlign = Ops::Base::CeilAlign(gFactor, fp16PerBlock); // 单条 gF 行向量 buffer 的 G 方向行距
    int64_t gFactorAlignF32Bytes = gFactorAlign * FLOAT_DTYPE_BYTES;

    // dy/x
    int64_t bytes = CONST_FOUR * tileBytes;
    // ds/db
    bytes += CONST_TWO * gFactorCpgAlignF32Bytes;
    // mean/rstd
    if (commonParams.dgammaIsRequire || commonParams.dxIsRequire) {
        bytes += CONST_FOUR * gFactorAlign * uTypeBytes + CONST_TWO * gFactorAlignF32Bytes;
    }
    if (commonParams.dxIsRequire) {
        bytes += CONST_TWO * tileBytes; // dx
        // gamma
        bytes += CONST_TWO * gFactorCpgAlignElems * uTypeBytes + gFactorCpgAlignF32Bytes;
        bytes += CONST_FOUR * gFactorAlignF32Bytes; // sum1/sum2 + c2/c3
    }
    // dgamma/dbeta 搬出块（各自 require）
    int64_t outBlockNum = (commonParams.dgammaIsRequire ? CONST_ONE : 0) +
                          (commonParams.dbetaIsRequire ? CONST_ONE : 0);
    bytes += CONST_TWO * outBlockNum * gFactorCpgAlignF32Bytes;
    // 折叠临时
    if (commonParams.HxW > CONST_ONE) {
        int64_t hwFoldRows = gFactor * commonParams.CPerG;
        // kernel: DOUBLE_BUFFER * hwFoldTmpElems（不折叠时为 [VecLen] 占位）
        int64_t hwFoldTmpElems = (hwReduceTmpBuffer_ > 0) ?
                                     (CONST_TWO * hwFoldRows * hwReduceTmpBuffer_) :
                                     (CONST_TWO * static_cast<int64_t>(commonParams.vectorLenElems));
        bytes += hwFoldTmpElems * FLOAT_DTYPE_BYTES;
    }
    if (commonParams.dxIsRequire && commonParams.CPerG > CONST_ONE) {
        // kernel: 单份 cpgFoldTmpElems（不折叠时 [VecLen] 占位）
        int64_t cpgFoldTmpElems = (cpgReduceTmpBuffer_ > 0) ? (gFactor * cpgReduceTmpBuffer_) :
                                                              static_cast<int64_t>(commonParams.vectorLenElems);
        bytes += cpgFoldTmpElems * FLOAT_DTYPE_BYTES;
    }
    return bytes;
}

// FuseStage tiling：布局派生、全载 gFactor、并行度、NGLoop 分核
ge::graphStatus GroupNormGradBatchGroupFullLoadTiling::FuseStageTiling()
{
    // ---------- 基础输入量 ----------
    int64_t hw = commonParams.HxW;
    int64_t cPerG = commonParams.CPerG;
    int64_t vlElems = static_cast<int64_t>(commonParams.vectorLenElems); // 矢量寄存器元素数
    int64_t tTypeBytes = GetTypeSize(context_, commonParams.tTypeStr);
    OP_TILING_CHECK(tTypeBytes == 0, OP_LOGE(context_->GetNodeName(), "Calculated tTypeBytes is zero"),
                    return ge::GRAPH_FAILED);
    int64_t tPerBlock = commonParams.blockSize / tTypeBytes;
    int64_t f32PerBlock = static_cast<int64_t>(commonParams.blockSize / FLOAT_DTYPE_BYTES);
    int64_t fp16PerBlock = static_cast<int64_t>(commonParams.blockSize / FLOAT16_DTYPE_BYTES);
    int64_t ubSize = static_cast<int64_t>(commonParams.ubSizePlatForm);
    int64_t coreNum = static_cast<int64_t>(commonParams.coreNum);

    // ---------- tile 行距：HW!=1 按 32B 对齐；HW==1 时 tile 为 [gF, cpgAlign]，取 1 ----------
    if (hw == CONST_ONE) {
        hwAlign_ = CONST_ONE;
    } else {
        hwAlign_ = Ops::Base::CeilAlign(hw, tPerBlock);
    }

    // ---------- 块行分配对齐与块行距 ----------
    cpgAlign_ = Ops::Base::CeilAlign(cPerG, fp16PerBlock);
    // 块内列宽：Cpg==1 时块是扁平的 [gF]（kernel 的 1D/逐行路径），不按 32B 撑行距
    cpgRowStride_ = (cPerG == CONST_ONE) ? CONST_ONE : cpgAlign_;

    // ---------- HW/Cpg二分折叠临时行距 ----------
    // foldPoint=严格小于ceil(轴长/VL)的最大2的幂，且 foldPoint <= 2*VL
    hwFoldPoint_ = 0;
    hwReduceTmpBuffer_ = 0;
    if (hw > CONST_TWO * vlElems) {
        hwFoldPoint_ = FindNearestPower2(Ops::Base::CeilDiv(hw, vlElems));
        OP_TILING_CHECK(hwFoldPoint_ > CONST_TWO * vlElems,
                        OP_LOGI(context_->GetNodeName(), "batch_group_full_load HW fold 2VL limit. HxW: %ld", hw),
                        return ge::GRAPH_PARAM_INVALID);
        hwReduceTmpBuffer_ = Ops::Base::CeilAlign(hwFoldPoint_, f32PerBlock);
    }
    cpgReduceTmpBuffer_ = 0;
    if (cPerG > CONST_TWO * vlElems) {
        int64_t cpgFoldPoint = FindNearestPower2(Ops::Base::CeilDiv(cPerG, vlElems));
        OP_TILING_CHECK(cpgFoldPoint > CONST_TWO * vlElems,
                        OP_LOGI(context_->GetNodeName(), "batch_group_full_load Cpg fold 2VL limit. CPerG: %ld", cPerG),
                        return ge::GRAPH_PARAM_INVALID);
        cpgReduceTmpBuffer_ = Ops::Base::CeilAlign(cpgFoldPoint, f32PerBlock);
    }

    // ---------- 全载能力：最大可行 gFactor ----------
    int64_t lo = CONST_ONE;
    int64_t hi = commonParams.G;
    int64_t maxGroupNum = 0;
    while (lo <= hi) {
        int64_t mid = lo + (hi - lo) / CONST_TWO;
        if (FuseStageUbBytes(mid) + UB_RESERVE_SIZE <= ubSize) {
            maxGroupNum = mid;
            lo = mid + CONST_ONE;
        } else {
            hi = mid - CONST_ONE;
        }
    }
    // 单 g 放不下：不承接，回落 cpg_hw_recompute(120)/mix(200)
    OP_TILING_CHECK(
        maxGroupNum < CONST_ONE,
        OP_LOGI(context_->GetNodeName(),
                "batch_group_full_load full-load not feasible. CPerG: %ld, HxW: %ld, ubSize: %ld", cPerG, hw, ubSize),
        return ge::GRAPH_PARAM_INVALID);

    // ---------- 并行度：收缩 G 方向数据块 ----------
    int64_t paraLo = CONST_ONE;
    int64_t paraHi = maxGroupNum;
    gFactor_ = CONST_ONE;
    while (paraLo <= paraHi) {
        int64_t mid = paraLo + (paraHi - paraLo) / CONST_TWO;
        if (commonParams.N * Ops::Base::CeilDiv(commonParams.G, mid) >= coreNum) {
            gFactor_ = mid;
            paraLo = mid + CONST_ONE;
        } else {
            paraHi = mid - CONST_ONE;
        }
    }

    // ---------- NGLoop 分核：N×gLoopCnt 个数据块均分各核 ----------
    gLoopCnt_ = Ops::Base::CeilDiv(commonParams.G, gFactor_);
    gTailBlockLen_ = commonParams.G % gFactor_;
    int64_t ngLoopBlocks = commonParams.N * gLoopCnt_;
    ngLoopPerCore_ = Ops::Base::CeilDiv(ngLoopBlocks, coreNum);
    usedCoreNum_ = Ops::Base::CeilDiv(ngLoopBlocks, ngLoopPerCore_);
    ngLoopTailCore_ = ngLoopBlocks - ngLoopPerCore_ * (usedCoreNum_ - CONST_ONE);

    // ---------- 派生量下发 ----------
    gFactorAlign_ = Ops::Base::CeilAlign(gFactor_, fp16PerBlock);
    blockElems_ = static_cast<uint32_t>(gFactor_ * cpgRowStride_); // 与 kernel 的 [gF, 块内列宽] 一致
    // HW 折叠临时 buffer（不折叠时 [VecLen] 占位）
    hwFoldTmpElems_ = static_cast<uint32_t>(hwReduceTmpBuffer_ > 0 ? gFactor_ * cPerG * hwReduceTmpBuffer_ : vlElems);
    // Cpg 折叠临时 buffer（不折叠时 [VecLen] 占位）
    cpgFoldTmpElems_ = static_cast<uint32_t>(cpgReduceTmpBuffer_ > 0 ? gFactor_ * cpgReduceTmpBuffer_ : vlElems);
    sInv_ = 1.0f / static_cast<float>(cPerG * hw);
    return ge::GRAPH_SUCCESS;
}

// stage4：NC reduce 成 C，复用 ra_reduce_common 公共件
ge::graphStatus GroupNormGradBatchGroupFullLoadTiling::Stage4Tiling()
{
    RaReduceCommonPrepareParam raParam;
    raParam.c = commonParams.C;
    raParam.reduceNCnt = commonParams.N;
    raParam.elemSize = GetTypeSize(context_, commonParams.uTypeStr);
    raParam.ubSize = static_cast<uint32_t>(commonParams.ubSizePlatForm);
    raParam.coreNum = commonParams.coreNum;
    raParam.blockSize = commonParams.blockSize;
    raParam.vectorLenElems = commonParams.vectorLenElems;
    raParam.isReqDgamma = commonParams.dgammaIsRequire;
    raParam.isReqDbeta = commonParams.dbetaIsRequire;
    OP_TILING_CHECK(NCreduceTiling(raParam, raReduce_) != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "batch_group_full_load stage4 not capable"),
                    return ge::GRAPH_PARAM_INVALID);
    stage4UsedCoreNum_ = raReduce_.coreNum;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupNormGradBatchGroupFullLoadTiling::DoOpTiling()
{
    // 各段切分不可行时返回 GRAPH_PARAM_INVALID
    ge::graphStatus status = FuseStageTiling();
    OP_TILING_CHECK(status != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "batch_group_full_load fuse stage tiling status %d", status),
                    return status);
    status = Stage4Tiling();
    OP_TILING_CHECK(status != ge::GRAPH_SUCCESS,
                    OP_LOGI(context_->GetNodeName(), "batch_group_full_load stage4 tiling status %d", status),
                    return status);
    return ge::GRAPH_SUCCESS;
}

uint64_t GroupNormGradBatchGroupFullLoadTiling::GetTilingKey() const
{
    uint64_t tilingKey = this->modeKey_;
    if (commonParams.tTypeStr == ge::DataType::DT_FLOAT) {
        tilingKey += static_cast<uint64_t>(GNGDtypeKey::FLOAT_FLOAT);
    } else if (commonParams.tTypeStr == ge::DataType::DT_FLOAT16) {
        if (commonParams.uTypeStr == ge::DataType::DT_FLOAT16) {
            tilingKey += static_cast<uint64_t>(GNGDtypeKey::HALF_HALF);
        } else if (commonParams.uTypeStr == ge::DataType::DT_FLOAT) {
            tilingKey += static_cast<uint64_t>(GNGDtypeKey::HALF_FLOAT);
        }
    } else if (commonParams.tTypeStr == ge::DataType::DT_BF16) {
        if (commonParams.uTypeStr == ge::DataType::DT_BF16) {
            tilingKey += static_cast<uint64_t>(GNGDtypeKey::BF16_BF16);
        } else if (commonParams.uTypeStr == ge::DataType::DT_FLOAT) {
            tilingKey += static_cast<uint64_t>(GNGDtypeKey::BF16_FLOAT);
        }
    }
    OP_LOGD(opName, "batch_group_full_load tilingKey = %lld.", tilingKey);
    return tilingKey;
}

ge::graphStatus GroupNormGradBatchGroupFullLoadTiling::GetWorkspaceSize()
{
    // workspace 布局（float 元素）：wsDb[NC] | wsDg[NC]
    workSpaceSize_ = WS_NC_BUF_COUNT * (commonParams.N * commonParams.C);
    auto workspaces = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, workspaces);
    size_t usrWorkspaceSize = static_cast<size_t>(workSpaceSize_) * FLOAT_DTYPE_BYTES;
    workspaces[0] = commonParams.sysWorkspaceSize + usrWorkspaceSize;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus GroupNormGradBatchGroupFullLoadTiling::PostTiling()
{
    SetTilingData();
    PrintTilingData();
    // blockDim 覆盖 FuseStage 与 stage4 两者的用核数
    uint32_t blockDim = static_cast<uint32_t>(std::max(usedCoreNum_, stage4UsedCoreNum_));
    context_->SetBlockDim(blockDim);
    // kernel 含 SyncAll（FuseStage→stage4），schedule mode 1
    context_->SetScheduleMode(1);
    tilingData.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

void GroupNormGradBatchGroupFullLoadTiling::SetTilingData()
{
    // ---------- shape 与 require 开关 ----------
    tilingData.batchGroupFullLoadBase.set_N(commonParams.N);
    tilingData.batchGroupFullLoadBase.set_C(commonParams.C);
    tilingData.batchGroupFullLoadBase.set_G(commonParams.G);
    tilingData.batchGroupFullLoadBase.set_HW(commonParams.HxW);
    tilingData.batchGroupFullLoadBase.set_ubSize(static_cast<int32_t>(commonParams.ubSizePlatForm));
    tilingData.batchGroupFullLoadBase.set_dxIsRequire(commonParams.dxIsRequire ? 1 : 0);
    tilingData.batchGroupFullLoadBase.set_dgammaIsRequire(commonParams.dgammaIsRequire ? 1 : 0);
    tilingData.batchGroupFullLoadBase.set_dbetaIsRequire(commonParams.dbetaIsRequire ? 1 : 0);

    // ---------- 分核 ----------
    tilingData.batchGroupFullLoadBase.set_usedCoreNum(static_cast<uint32_t>(usedCoreNum_));       // 参与核数
    tilingData.batchGroupFullLoadBase.set_ngLoopPerCore(static_cast<uint32_t>(ngLoopPerCore_));   // 主核块数
    tilingData.batchGroupFullLoadBase.set_ngLoopTailCore(static_cast<uint32_t>(ngLoopTailCore_)); // 尾核块数

    // ---------- 各轴块大小与 buffer 行距/容量 ----------
    // G轴
    tilingData.batchGroupFullLoadBase.set_gFactor(static_cast<uint32_t>(gFactor_));           // 单块g数
    tilingData.batchGroupFullLoadBase.set_gFactorAlign(static_cast<uint32_t>(gFactorAlign_)); // gF行距（块对齐）
    tilingData.batchGroupFullLoadBase.set_gLoopCnt(static_cast<uint32_t>(gLoopCnt_));         // G方向块数
    tilingData.batchGroupFullLoadBase.set_gTailBlockLen(static_cast<uint32_t>(gTailBlockLen_)); // G尾块g数
    // HW轴
    tilingData.batchGroupFullLoadBase.set_hwFactorAlign(static_cast<uint32_t>(hwAlign_)); // tile行距
    // Cpg轴
    tilingData.batchGroupFullLoadBase.set_cpgFactorAlign(static_cast<uint32_t>(cpgRowStride_)); // 块行距
    tilingData.batchGroupFullLoadBase.set_blockElems(blockElems_); // 块形buffer元素容量

    // ---------- 归约折叠临时 ----------
    tilingData.batchGroupFullLoadBase.set_hwFoldPoint(static_cast<uint32_t>(hwFoldPoint_)); // HW折叠逻辑点数
    tilingData.batchGroupFullLoadBase.set_hwFoldPointAlign(static_cast<uint32_t>(hwReduceTmpBuffer_)); // HW折叠行距
    tilingData.batchGroupFullLoadBase.set_hwFoldTmpElems(hwFoldTmpElems_);   // HW折叠临时单流元素数
    tilingData.batchGroupFullLoadBase.set_cpgFoldTmpElems(cpgFoldTmpElems_); // Cpg折叠临时元素数

    // ---------- c2/c3 系数 ----------
    tilingData.batchGroupFullLoadBase.set_sInv(sInv_); // 1/(Cpg*HW)
    // stage4：计算结果经 NCreduceSetTilingData 落盘（非本 mode 字段置 0 由 NCreduceTiling 保证）
    NCreduceSetTilingData(tilingData.raReduceCommon, raReduce_);
}

void GroupNormGradBatchGroupFullLoadTiling::PrintTilingData()
{
    OP_LOGD(opName, "N:                       %ld.", commonParams.N);
    OP_LOGD(opName, "C:                       %ld.", commonParams.C);
    OP_LOGD(opName, "G:                       %ld.", commonParams.G);
    OP_LOGD(opName, "HW:                      %ld.", commonParams.HxW);
    OP_LOGD(opName, "CPerG:                   %ld.", commonParams.CPerG);
    OP_LOGD(opName, "ubSize:                  %ld.", static_cast<int64_t>(commonParams.ubSizePlatForm));
    OP_LOGD(opName, "dxIsRequire:             %d.", commonParams.dxIsRequire ? 1 : 0);
    OP_LOGD(opName, "dgammaIsRequire:         %d.", commonParams.dgammaIsRequire ? 1 : 0);
    OP_LOGD(opName, "dbetaIsRequire:          %d.", commonParams.dbetaIsRequire ? 1 : 0);
    OP_LOGD(opName, "usedCoreNum:             %ld.", usedCoreNum_);
    OP_LOGD(opName, "gFactor:                 %ld.", gFactor_);
    OP_LOGD(opName, "gFactorAlign:            %ld.", gFactorAlign_);
    OP_LOGD(opName, "gLoopCnt:                %ld.", gLoopCnt_);
    OP_LOGD(opName, "gTailBlockLen:           %ld.", gTailBlockLen_);
    OP_LOGD(opName, "ngLoopPerCore:           %ld.", ngLoopPerCore_);
    OP_LOGD(opName, "ngLoopTailCore:          %ld.", ngLoopTailCore_);
    OP_LOGD(opName, "hwFactorAlign:           %ld.", hwAlign_);
    OP_LOGD(opName, "cpgFactorAlign:          %ld.", cpgRowStride_);
    OP_LOGD(opName, "blockElems:              %u.", blockElems_);
    OP_LOGD(opName, "hwFoldPoint:             %ld.", hwFoldPoint_);
    OP_LOGD(opName, "hwFoldPointAlign:        %ld.", hwReduceTmpBuffer_);
    OP_LOGD(opName, "hwFoldTmpElems(单流):    %u.", hwFoldTmpElems_);
    OP_LOGD(opName, "cpgFoldTmpElems:         %u.", cpgFoldTmpElems_);
    OP_LOGD(opName, "sInv:                    %f.", sInv_);
    OP_LOGD(opName, "stage4UsedCoreNum:       %ld.", stage4UsedCoreNum_);
    OP_LOGD(opName, "ubBytes(gFactor):        %ld.", FuseStageUbBytes(gFactor_));
}

// 注册 BatchGroupFullLoad 模板 tiling（优先级 110，介于 empty=100 与 CpgHwRecompute=120 之间）
REGISTER_TILING_TEMPLATE("GroupNormGrad", GroupNormGradBatchGroupFullLoadTiling, 110);
} // namespace optiling
