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
 * \file repeat_interleave_tiling_repeat.cpp
 * \brief
 */

#include "repeat_interleave_tiling_repeat.h"
#include "op_common/op_host/util/math_util.h"
#include "op_common/op_host/util/platform_util.h"
#include "op_host/tiling_templates_registry.h"

namespace optiling {
static constexpr int64_t DOUBLE = 2;
static constexpr int64_t SYS_WORKSPACE_SIZE = 16 * 1024 * 1024;
static constexpr int64_t SPLIT_REPEAT_REPEAT_INT32_CAST_TRUE_SHAPE_INT64 = 3011;
static constexpr int64_t SPLIT_REPEAT_REPEAT_INT32_CAST_FALSE_SHAPE_INT64 = 3001;
static constexpr int64_t SPLIT_REPEAT_REPEAT_INT32_CAST_FALSE_SHAPE_INT32 = 3000;
static constexpr int64_t SPLIT_REPEAT_REPEAT_INT64_CAST_FALSE_SHAPE_INT64 = 3101;
// repeats仅有一个值（广播场景）：kernel直接按totalRepeatSum整除/取余计算输入位置，无cumsum前缀和
static constexpr int64_t SCALAR_REPEAT_REPEAT_INT32_SHAPE_INT32 = 600;
static constexpr int64_t SCALAR_REPEAT_REPEAT_INT32_SHAPE_INT64 = 601;
static constexpr int64_t SCALAR_REPEAT_REPEAT_INT64_SHAPE_INT64 = 611;
static constexpr int64_t MIN_TOTAL_REPEATS_SUM = 1024;
static constexpr int64_t MIN_CP_THRESHOLD = 2048;
static constexpr int64_t MIN_CP_SPLIT_FACTOR = 2048;
static constexpr int64_t REMAIN_TO_REPEAT_SIZE = 512;     // 2 * 256，预留空间在ub内使用非对齐复制
static constexpr int64_t REMAIN_TO_INPUT_REPEAT_IDX = 32; // 预留空间在ub内存储计算的输入repeat
static constexpr int64_t CP_AXIS = 2;
static constexpr int64_t REPEAT_UB_BUFFER = 16384;  // 16 * 1024
static constexpr int64_t UB_FOR_SIMT_CACHE = 32768; // 32 * 1024
static constexpr int64_t MIN_CP_AXIS_LIMIT = 512;
// Norm切核达标门限：模拟Norm的batch/CP切分后，usedCore达到totalCoreNum_的3/4（75%）即视为满足要求
static constexpr int64_t CORE_USAGE_THRESHOLD_NUM = 3;
static constexpr int64_t CORE_USAGE_THRESHOLD_DEN = 4;
static constexpr int64_t SCALAR_GATHER_CP_BYTES = 128;
static constexpr int64_t SCALAR_VREG_BYTES = 256;
static constexpr int64_t MAX_NORM_OUTPUT_ROWS = 1024;
static constexpr int64_t MAX_NORM_OUTPUT_BYTES = 64 * 1024;

bool RepeatInterleaveTilingKernelRepeatTiling::PreferScalarNorm(int64_t cp, int64_t elemBytes) const
{
    const int64_t repeat = yShape_.GetDim(axis_) / inputShape_.GetDim(axis_);
    if (repeat <= 0) {
        return true;
    }
    // 与 101 的 ProcessWholeCp 保持一致。B8 Gather 按 16 位索引计算寄存器容量。
    const int64_t gatherBytes = elemBytes == 1 ? sizeof(uint16_t) : elemBytes;
    const int64_t cpBytes = cp * elemBytes;
    if (cpBytes <= SCALAR_GATHER_CP_BYTES && repeat <= SCALAR_VREG_BYTES / (cp * gatherBytes)) {
        return true;
    }

    // 101 按输入行切核，限制最忙核的输出行数和字节数。
    const int64_t inputRows = Ops::Base::CeilDiv(mergedDim_[0] * inputShape_.GetDim(axis_), totalCoreNum_);
    if (inputRows > MAX_NORM_OUTPUT_ROWS / repeat) {
        return false;
    }
    return inputRows * repeat * cpBytes <= MAX_NORM_OUTPUT_BYTES;
}

bool RepeatInterleaveTilingKernelRepeatTiling::IsCapable()
{
    // 输出为空时交给 Norm，避免按 totalRepeatSum 分核时除零。
    if (yShape_.GetDim(axis_) == 0) {
        return false;
    }
    MergDimForTensor();
    if (repeatShape_.GetDimNum() == 0 || repeatShape_.GetDim(0) == 1) {
        const int64_t cp = mergedDim_[CP_AXIS];
        const int64_t elemBytes = ge::GetSizeByDataType(inputDtype_);
        if (cp <= SCALAR_VREG_BYTES / elemBytes) {
            return !PreferScalarNorm(cp, elemBytes);
        }
        int64_t allCpNums = mergedDim_[0] * yShape_.GetDim(axis_);
        if (allCpNums < totalCoreNum_ / DOUBLE &&
            (mergedDim_[CP_AXIS] * ge::GetSizeByDataType(inputDtype_) / (totalCoreNum_ / allCpNums) >
             ubSize_ / DOUBLE)) {
            return false;
        }
        return true;
    }

    // 102场景：模拟Norm的tensor路径batch/CP切核，若切分后核数使用率达到 3/4 则由102处理
    int64_t saturatedCoreNum = totalCoreNum_ / CORE_USAGE_THRESHOLD_DEN * CORE_USAGE_THRESHOLD_NUM;
    int64_t batchNum = mergedDim_[0];
    int64_t eachCoreBatchCount = Ops::Base::CeilDiv(batchNum, totalCoreNum_);
    int64_t usedCore = Ops::Base::CeilDiv(batchNum, eachCoreBatchCount);
    if ((usedCore < saturatedCoreNum) &&
        (mergedDim_[CP_AXIS] * ge::GetSizeByDataType(inputDtype_) > MIN_CP_THRESHOLD)) {
        int64_t ratio = totalCoreNum_ / usedCore;
        int64_t cpDim = mergedDim_[CP_AXIS];
        int64_t cpMin = MIN_CP_THRESHOLD / ge::GetSizeByDataType(inputDtype_);
        int64_t normalCP = std::max(Ops::Base::CeilDiv(cpDim, ratio), cpMin);
        int64_t cpSlice = Ops::Base::CeilDiv(cpDim, normalCP);
        usedCore = usedCore * cpSlice;
    }
    if (usedCore >= saturatedCoreNum) {
        return false;
    }
    if (mergedDim_[CP_AXIS] < MIN_CP_AXIS_LIMIT / ge::GetSizeByDataType(inputDtype_)) {
        return false;
    }
    // 其余场景（batch/CP切分无法满足核数要求）优先在本模板（3xx/6xx）处理
    return true;
}

void RepeatInterleaveTilingKernelRepeatTiling::SplitCPForKernelUbFactor()
{
    cpSplitBlocks_ = totalCoreNum_ / usedCoreNum_;
    for (; cpSplitBlocks_ > 1; cpSplitBlocks_--) {
        if (mergedDim_[CP_AXIS] / cpSplitBlocks_ < MIN_CP_SPLIT_FACTOR) {
            continue;
        } else {
            eachCoreCpCount_ = mergedDim_[CP_AXIS] / cpSplitBlocks_;
            tailCoreCpCount_ = mergedDim_[CP_AXIS] - eachCoreCpCount_ * cpSplitBlocks_;
            isSplitCPForKernel_ = 1;
            usedCoreNum_ = usedCoreNum_ * cpSplitBlocks_;
            break;
        }
    }
}

void RepeatInterleaveTilingKernelRepeatTiling::SplitCPUbFactor()
{
    // cp 轴很大，单个 buffer 放不下一行，需要将 cp 轴按片切分
    uint32_t ubBlock = Ops::Base::GetUbBlockSize(context_);
    uint32_t ubBlockFactor = ubBlock / ge::GetSizeByDataType(inputDtype_);
    isSplitCP_ = 1;
    singleBufSize_ = (ubSize_ - REPEAT_UB_BUFFER - REMAIN_TO_INPUT_REPEAT_IDX) / DOUBLE;
    cpSliceFactorAlign_ = Ops::Base::FloorAlign(singleBufSize_ / ge::GetSizeByDataType(inputDtype_),
                                                static_cast<int64_t>(ubBlockFactor));
    cpSliceNum_ = Ops::Base::CeilDiv(mergedDim_[CP_AXIS], cpSliceFactorAlign_);
    cpSliceFactorTail_ = mergedDim_[CP_AXIS] - (cpSliceNum_ - 1) * cpSliceFactorAlign_;
    cpCountInUb_ = 1;
}

void RepeatInterleaveTilingKernelRepeatTiling::GetUbFactor()
{
    int64_t batchNum = mergedDim_[0];
    // 使用 outputshape 进行分核（totalCps = batch * y轴长度，即输出总行数）；
    // repeats仅有一个值（广播）时，额外下发单值重复次数r = y轴长度 / 输入axis长度（repeatsCount），
    // kernel按 r 直接整除/取余计算输入位置
    if (repeatShape_.GetDimNum() == 0 || repeatShape_.GetDim(0) == 1) {
        repeatsCount_ = yShape_.GetDim(axis_) / inputShape_.GetDim(axis_);
    }
    totalRepeatSum_ = yShape_.GetDim(axis_);
    int64_t totalCps = batchNum * totalRepeatSum_;
    eachCoreCpCount_ = Ops::Base::CeilDiv(totalCps, totalCoreNum_);
    usedCoreNum_ = totalCoreNum_;
    if (eachCoreCpCount_ == 1) {
        usedCoreNum_ = Ops::Base::CeilDiv(totalCps, eachCoreCpCount_);
    }
    eachCoreCpCount_ = totalCps / usedCoreNum_;
    tailCoreCpCount_ = totalCps - eachCoreCpCount_ * usedCoreNum_;
    singleBufSize_ = (ubSize_ - REPEAT_UB_BUFFER - REMAIN_TO_INPUT_REPEAT_IDX - UB_FOR_SIMT_CACHE) / DOUBLE / DOUBLE -
                     REMAIN_TO_REPEAT_SIZE;
    cpCountInUb_ = singleBufSize_ / (mergedDim_[CP_AXIS] * ge::GetSizeByDataType(inputDtype_));
    if (usedCoreNum_ < totalCoreNum_ / DOUBLE) {
        SplitCPForKernelUbFactor();
    }
    if (cpCountInUb_ < 1) {
        SplitCPUbFactor();
    }
}

ge::graphStatus RepeatInterleaveTilingKernelRepeatTiling::DoOpTiling()
{
    constexpr int64_t reservedUbBytes = REPEAT_UB_BUFFER + REMAIN_TO_INPUT_REPEAT_IDX + UB_FOR_SIMT_CACHE +
                                        DOUBLE * DOUBLE * REMAIN_TO_REPEAT_SIZE;
    OP_CHECK_IF(
        ubSize_ <= reservedUbBytes,
        OP_LOGE(context_, "Platform UB capacity %ld bytes must exceed the repeat template reservation of %ld bytes.",
                ubSize_, reservedUbBytes),
        return ge::GRAPH_FAILED);
    UseInt64();
    CumSumTiling();
    GetUbFactor();
    return ge::GRAPH_SUCCESS;
}

uint64_t RepeatInterleaveTilingKernelRepeatTiling::GetTilingKey() const
{
    if (repeatShape_.GetDimNum() == 0 || repeatShape_.GetDim(0) == 1) {
        if (repeatDtype_ == ge::DT_INT32 && !isUseInt64_) {
            return SCALAR_REPEAT_REPEAT_INT32_SHAPE_INT32;
        } else if (repeatDtype_ == ge::DT_INT32 && isUseInt64_) {
            return SCALAR_REPEAT_REPEAT_INT32_SHAPE_INT64;
        } else {
            return SCALAR_REPEAT_REPEAT_INT64_SHAPE_INT64;
        }
    }
    if (repeatDtype_ == ge::DT_INT32 && isCumSumCast_ && isUseInt64_) {
        return SPLIT_REPEAT_REPEAT_INT32_CAST_TRUE_SHAPE_INT64;
    } else if (repeatDtype_ == ge::DT_INT32 && !isCumSumCast_ && isUseInt64_) {
        return SPLIT_REPEAT_REPEAT_INT32_CAST_FALSE_SHAPE_INT64;
    } else if (repeatDtype_ == ge::DT_INT32 && !isCumSumCast_ && !isUseInt64_) {
        return SPLIT_REPEAT_REPEAT_INT32_CAST_FALSE_SHAPE_INT32;
    }
    return SPLIT_REPEAT_REPEAT_INT64_CAST_FALSE_SHAPE_INT64;
}

void RepeatInterleaveTilingKernelRepeatTiling::SetRepeatKernelTilingData()
{
    kernelTilingRepeatData_.set_cumSumCoreNum(cumSumCoreNum_);
    kernelTilingRepeatData_.set_cumSumNormalCoreRepeatsCount(cumSumNormalCoreRepeatsCount_);
    kernelTilingRepeatData_.set_cumSumTailCoreRepeatsCount(cumSumTailCoreRepeatsCount_);
    kernelTilingRepeatData_.set_cumSumNormalCoreLoops(cumSumNormalCoreLoops_);
    kernelTilingRepeatData_.set_cumSumTailCoreLoops(cumSumTailCoreLoops_);
    kernelTilingRepeatData_.set_cumSumNormalUbFactors(cumSumNormalUbFactors_);
    kernelTilingRepeatData_.set_cumSumNormalCoreTailUbFactors(cumSumNormalCoreTailUbFactors_);
    kernelTilingRepeatData_.set_cumSumTailCoreTailUbFactors(cumSumTailCoreTailUbFactors_);

    kernelTilingRepeatData_.set_repeatsCount(repeatsCount_);
    kernelTilingRepeatData_.set_usedCoreNum(usedCoreNum_);
    kernelTilingRepeatData_.set_eachCoreCpCount(eachCoreCpCount_);
    kernelTilingRepeatData_.set_tailCoreCpCount(tailCoreCpCount_);
    kernelTilingRepeatData_.set_cpCountInUb(cpCountInUb_);
    kernelTilingRepeatData_.set_isSplitCP(isSplitCP_);
    kernelTilingRepeatData_.set_cpSliceNum(cpSliceNum_);
    kernelTilingRepeatData_.set_cpSliceFactorAlign(cpSliceFactorAlign_);
    kernelTilingRepeatData_.set_cpSliceFactorTail(cpSliceFactorTail_);
    kernelTilingRepeatData_.set_isSplitCPForKernel(isSplitCPForKernel_);
    kernelTilingRepeatData_.set_cpSplitBlocks(cpSplitBlocks_);
    kernelTilingRepeatData_.set_totalRepeatSum(totalRepeatSum_);
    kernelTilingRepeatData_.set_mergedDims(mergedDim_);
    kernelTilingRepeatData_.SaveToBuffer(context_->GetRawTilingData()->GetData(),
                                         context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(kernelTilingRepeatData_.GetDataSize());
}

ge::graphStatus RepeatInterleaveTilingKernelRepeatTiling::PostTiling()
{
    context_->SetBlockDim(std::max(cumSumCoreNum_, usedCoreNum_));
    // Scalar repeat (600/601/611) has no SyncAll; batch scheduling can wait for
    // all blocks to be resident and hang when blockDim exceeds free AIV cores.
    const bool isScalarRepeat = repeatShape_.GetDimNum() == 0 || repeatShape_.GetDim(0) == 1;
    context_->SetScheduleMode(isScalarRepeat ? 0U : 1U);
    const auto ubBytes = ubSize_ - UB_FOR_SIMT_CACHE;
    const auto status = context_->SetDynUBufSize(ubBytes);
    if (status != ge::GRAPH_SUCCESS) {
        OP_LOGE(context_, "SetDynUBufSize failed: requestedBytes=%ld, rc=%u", static_cast<int64_t>(ubBytes), status);
        return status;
    }
    SetRepeatKernelTilingData();
    return ge::GRAPH_SUCCESS;
}

void RepeatInterleaveTilingKernelRepeatTiling::DumpTilingInfo()
{
    std::ostringstream info;
    info << "usedCoreNum: " << usedCoreNum_;
    info << ", eachCoreCpCount: " << eachCoreCpCount_;
    info << ", tailCoreCpCount: " << tailCoreCpCount_;
    info << ", cpCountInUb: " << cpCountInUb_;
    info << ", isSplitCP: " << isSplitCP_;
    info << ", cpSliceNum: " << cpSliceNum_;
    info << ", cpSliceFactorAlign: " << cpSliceFactorAlign_;
    info << ", cpSliceFactorTail: " << cpSliceFactorTail_;
    info << ", isSplitCPForKernel: " << isSplitCPForKernel_;
    info << ", cpSplitBlocks: " << cpSplitBlocks_;
    info << ", totalRepeatSum: " << totalRepeatSum_;
    info << ", repeatsCount: " << repeatsCount_;
    info << ", tilingKey: " << GetTilingKey();
    OP_LOGI(context_->GetNodeName(), "%s", info.str().c_str());
    return;
}

ge::graphStatus RepeatInterleaveTilingKernelRepeatTiling::GetWorkspaceSize()
{
    auto platformInfo = context_->GetPlatformInfo();
    OP_CHECK_IF(platformInfo == nullptr, OP_LOGE(context_, "Missing platform information"), return ge::GRAPH_FAILED);
    auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
    auto sysWorkspace = ascendcPlatform.GetLibApiWorkSpaceSize();
    int64_t repeatsShape = repeatShape_.GetDimNum() == 0 ? 1 : repeatShape_.GetDim(0);
    int64_t cumSumDataTypeSize = isCumSumCast_ ? static_cast<int64_t>(sizeof(int64_t)) :
                                                 static_cast<int64_t>(ge::GetSizeByDataType(repeatDtype_));
    sysWorkspace += repeatsShape * cumSumDataTypeSize + cumSumCoreNum_ * cumSumDataTypeSize;
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_IF(currentWorkspace == nullptr, OP_LOGE(context_, "Missing workspace size output"),
                return ge::GRAPH_FAILED);
    currentWorkspace[0] = sysWorkspace;
    return ge::GRAPH_SUCCESS;
}

REGISTER_TILING_TEMPLATE("RepeatInterleave", RepeatInterleaveTilingKernelRepeatTiling, 2);
} // namespace optiling
