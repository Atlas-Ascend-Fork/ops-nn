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
 * \file reverse_sequence_rowperm_tiling.cpp
 * \brief 行置换模板 tiling(960 专属):
 *        POST(最内连续段, max(seq,batch) 轴之后的合轴项)≥8KB 时, 算子退化为整行连续搬运,
 *        out 行 (s,b) = in 行 (perm_b(s), b), 无 UB 计算需求;
 *        sDim==1 时任意 seqlen 经钳位后 srcS 恒等于 s, 整体恒等搬运(pureCopy)。
 *        SBA 类(优先级 8)Scatter DMA 已有收益的形态不抢(复刻其收益守卫)。
 */

#include "reverse_sequence_rowperm_tiling.h"
#include "register/op_def_registry.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"
#include "platform/platform_info.h"
#include "error_util.h"
#include "../../op_kernel/arch35/reverse_sequence_struct.h"
#include "../../op_kernel/arch35/reverse_sequence_tiling_key.h"

using namespace AscendC;
using namespace ge;

namespace optiling {
using namespace ReverseSequence;

// 行置换收益判据: POST(最内连续段)≥8KB 时整行连续搬运, 纯 MTE 中继可逼近 memcpy 上限
static constexpr int64_t ROWPERM_MIN_ROW_BYTES = 8192;
static constexpr int64_t TYPE_SBA = 4;
static constexpr int64_t TEMPLATE_MODE_ROWPERM = 7;
const uint32_t WS_SYS_SIZE = 16U * 1024U * 1024U;
// 与 Scatter DMA 路径一致的 UB 预算/守卫参数(复刻 SBA DMA 收益判据使用)
static constexpr int64_t UB_BLOCK_BYTES = 32;
static constexpr int64_t OFFSET_TYPE_BYTES = 8;
static constexpr int64_t SCATTER_DMA_MAX_BLOCK = 4095;
static constexpr int64_t MIN_ROWS_DMA = 12;
static constexpr int64_t SBA_DMA_MIN_SLEN = 2048;
static constexpr int64_t SBA_DMA_MIN_TENSOR_BYTES = 8 * 1024 * 1024;
static constexpr int64_t SBA_DMA_MAX_BDIM = 16;
static constexpr int64_t DMA_UB_RESERVED_SIZE = 512;
static constexpr int64_t BANK_CYCLE_BYTES = 1024;
static constexpr int64_t BANK_AVOID_BYTES = 256;
static constexpr int64_t DOUBLE_BUFFER = 2;

bool ReverseSequenceRowPermTiling::SbaDmaWouldRun() const
{
    // 复刻 ReverseSequenceSBACommonTiling::DoDmaTiling 的收益判据,
    // SBA 类(优先级 8)会用 Scatter DMA 接手的形态不抢, 保持 SBA_DMA 路由不变
    int64_t tensorBytes = sDim_ * bDim_ * aLenElems_ * inputData_.xDtypeSize;
    if (sDim_ < SBA_DMA_MIN_SLEN && (tensorBytes < SBA_DMA_MIN_TENSOR_BYTES || bDim_ > SBA_DMA_MAX_BDIM)) {
        return false;
    }
    int64_t aLenBytes = aLenElems_ * inputData_.xDtypeSize;
    if (aLenBytes < UB_BLOCK_BYTES) {
        return false;
    }
    int64_t srcStrideBytes = Ops::Base::CeilAlign(aLenBytes, UB_BLOCK_BYTES);
    if (srcStrideBytes % BANK_CYCLE_BYTES == 0) {
        srcStrideBytes += BANK_AVOID_BYTES;
    }
    int64_t budget = static_cast<int64_t>(ubSize_) - DMA_UB_RESERVED_SIZE;
    if (budget <= 0) {
        return false;
    }
    int64_t rowsByUb = budget / (DOUBLE_BUFFER * bDim_ * (srcStrideBytes + OFFSET_TYPE_BYTES));
    int64_t rows = std::min(rowsByUb, SCATTER_DMA_MAX_BLOCK);
    if (rows > sDim_) {
        rows = sDim_;
    }
    return rows >= MIN_ROWS_DMA;
}

bool ReverseSequenceRowPermTiling::IsCapable()
{
    if (!isArch92_) {
        // 行置换 kernel 入口仅在 arch92(960) 编译单元注册
        return false;
    }
    // 合轴后布局 inputDim[0..comBineDims-1], seqAxis/batchAxis 已更新为合轴后位置;
    // POST(最内连续段)存在时必为最后一项
    int64_t posS = inputData_.seqAxis;
    int64_t posB = inputData_.batchAxis;
    sDim_ = inputData_.inputDim[posS];
    bDim_ = inputData_.inputDim[posB];
    bool hasPost = std::max(posS, posB) < inputData_.comBineDims - 1;
    aLenElems_ = hasPost ? inputData_.inputDim[inputData_.comBineDims - 1] : 1;
    rowBytes_ = aLenElems_ * inputData_.xDtypeSize;
    if (sDim_ == 1) {
        // sDim==1 时任意 seqlen 经钳位后 srcS 恒等于 s, 整体退化为恒等搬运
        pureCopy_ = true;
        rowBytes_ = inputData_.xShapeSize * inputData_.xDtypeSize;
        return rowBytes_ >= ROWPERM_MIN_ROW_BYTES;
    }
    if (inputData_.comBineType == TYPE_SBA && SbaDmaWouldRun()) {
        // SBA 类 Scatter DMA 已有收益的形态不抢
        return false;
    }
    return rowBytes_ >= ROWPERM_MIN_ROW_BYTES;
}

ge::graphStatus ReverseSequenceRowPermTiling::DoOpTiling()
{
    if (pureCopy_) {
        sDim_ = 1;
        bDim_ = 1;
        aLenElems_ = inputData_.xShapeSize;
        totalRows_ = 1;
        sStride_ = 1;
        bStride_ = 1;
    } else {
        int64_t posS = inputData_.seqAxis;
        int64_t posB = inputData_.batchAxis;
        bool hasPost = std::max(posS, posB) < inputData_.comBineDims - 1;
        int64_t rowDims = hasPost ? inputData_.comBineDims - 1 : inputData_.comBineDims;
        totalRows_ = 1;
        sStride_ = 1;
        bStride_ = 1;
        for (int64_t i = 0; i < rowDims; i++) {
            totalRows_ *= inputData_.inputDim[i];
            if (i > posS) {
                sStride_ *= inputData_.inputDim[i];
            }
            if (i > posB) {
                bStride_ *= inputData_.inputDim[i];
            }
        }
    }
    rowBytes_ = aLenElems_ * inputData_.xDtypeSize;
    int64_t budget = static_cast<int64_t>(ubSize_) - DMA_UB_RESERVED_SIZE;
    OP_CHECK_IF(
        budget <= DOUBLE_BUFFER * UB_BLOCK_BYTES,
        OP_LOGE(context_->GetNodeName(), "UB size %lu bytes is too small for rowperm; at least %ld bytes are required.",
                ubSize_, DMA_UB_RESERVED_SIZE + DOUBLE_BUFFER * UB_BLOCK_BYTES + 1),
        return ge::GRAPH_FAILED);
    int64_t chunkBytes = Ops::Base::FloorAlign(budget / DOUBLE_BUFFER, UB_BLOCK_BYTES);
    chunkElems_ = chunkBytes / inputData_.xDtypeSize;
    chunksPerRow_ = Ops::Base::CeilDiv(rowBytes_, chunkBytes);
    int64_t totalUnits = totalRows_ * chunksPerRow_;
    blockFactor_ = totalUnits / static_cast<int64_t>(coreNum_);
    blockTail_ = totalUnits - blockFactor_ * static_cast<int64_t>(coreNum_);
    usedCoreNum_ = blockFactor_ == 0 ? blockTail_ : static_cast<int64_t>(coreNum_);
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ReverseSequenceRowPermTiling::DoLibApiTiling() { return ge::GRAPH_SUCCESS; }

uint64_t ReverseSequenceRowPermTiling::GetTilingKey() const
{
    OP_LOGD("ReverseSequenceRowPermTiling::GetTilingKey begin");
    // 行置换模板仅 int64 寻址(行/元素偏移均为 int64 乘加)
    const uint64_t tilingKey = GET_TPL_TILING_KEY(TEMPLATE_MODE_ROWPERM, inputData_.xDtypeSize, 1);
    OP_LOGD(context_->GetNodeName(), "tilingKey is: [%lu]", tilingKey);
    return tilingKey;
}

ge::graphStatus ReverseSequenceRowPermTiling::GetWorkspaceSize()
{
    uint32_t sysWorkspace = WS_SYS_SIZE;
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OPS_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = sysWorkspace;

    return ge::GRAPH_SUCCESS;
}

ge::graphStatus ReverseSequenceRowPermTiling::PostTiling()
{
    context_->SetBlockDim(static_cast<uint32_t>(usedCoreNum_));
    return ge::GRAPH_SUCCESS;
}

void ReverseSequenceRowPermTiling::SetTilingData() const
{
    ReverseSequence::ReverseSequenceRowPermTilingData*
        tilingData = context_->GetTilingData<ReverseSequence::ReverseSequenceRowPermTilingData>();

    tilingData->sDim = sDim_;
    tilingData->bDim = bDim_;
    tilingData->aLenElems = aLenElems_;
    tilingData->rowBytes = rowBytes_;
    tilingData->totalRows = totalRows_;
    tilingData->sStride = sStride_;
    tilingData->bStride = bStride_;
    tilingData->chunksPerRow = chunksPerRow_;
    tilingData->chunkElems = chunkElems_;
    tilingData->blockFactor = blockFactor_;
    tilingData->blockTail = blockTail_;
    tilingData->usedCoreNum = usedCoreNum_;
    tilingData->pureCopy = pureCopy_ ? 1 : 0;
    tilingData->dtypeSize = inputData_.xDtypeSize;
}

void ReverseSequenceRowPermTiling::DumpTilingInfo()
{
    OP_LOGI(context_,
            "RowPermTiling pureCopy:%ld sDim:%ld bDim:%ld aLenElems:%ld rowBytes:%ld totalRows:%ld sStride:%ld "
            "bStride:%ld chunksPerRow:%ld chunkElems:%ld usedCoreNum:%ld dtypeSize:%ld",
            pureCopy_ ? 1 : 0, sDim_, bDim_, aLenElems_, rowBytes_, totalRows_, sStride_, bStride_, chunksPerRow_,
            chunkElems_, usedCoreNum_, inputData_.xDtypeSize);
}

ge::graphStatus ReverseSequenceRowPermTiling::GetPlatformInfo()
{
    auto platformInfoPtr = context_->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context_, platformInfoPtr);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfoPtr);
    auto npuArch = ascendcPlatform.GetCurNpuArch();
    isArch92_ = (npuArch == NpuArch::DAV_9201) || (npuArch == NpuArch::DAV_9202);
    return GetReverseSequencePlatformInfo(context_, ubSize_, coreNum_);
}

ge::graphStatus ReverseSequenceRowPermTiling::GetShapeAttrsInfo()
{
    return GetReverseSequenceShapeAttrsInfo(context_, inputData_);
}

REGISTER_TILING_TEMPLATE("ReverseSequence", ReverseSequenceRowPermTiling, 7);

} // namespace optiling
