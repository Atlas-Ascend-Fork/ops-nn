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
 * \file batch_norm_tiling_infer_last_channel_arch35.cpp
 * \brief
 */
#include "batch_norm_tiling.h"

using namespace ge;

namespace {
constexpr int64_t TILINGKEY_INFER_LAST_CHANNEL = 900000;
constexpr int64_t TILINGKEY_INFER_LAST_CHANNEL_SMALL_A = 902000;
constexpr int64_t TILINGKEY_INFER_LAST_CHANNEL_CONTINUOUS_A = 901000;
constexpr int64_t MAX_SMALL_A = 8;
constexpr int64_t MIN_CONTINUOUS_A_LEN = 64;
constexpr int64_t MAX_CONTINUOUS_A_OUTER = 6;
constexpr int64_t MAX_CONTINUOUS_A_OUTER_FP16 = 3;
constexpr int64_t MIN_SMALL_A_B_LEN = 65536;
constexpr int64_t SMALL_SHAPE_NUM = 6;       // scale, offset, mean, var, outMean, outVar
constexpr int64_t BIG_SHAPE_NUM = 2;         // x, y
constexpr int64_t MEAN_VAR_OUTPUT_COUNT = 2; // mean, var
constexpr int64_t SMALL_LAST_CHANNEL_CACHE_BUFFER_NUM = 4;
constexpr int64_t SINGLE_TILE_SPLIT_MIN_BYTES = 32 * 1024;      // 单 tile 拆核的最小数据量门限
constexpr int64_t COMPACT_SMALL_A_MIN_BYTES = 32 * 1024 * 1024; // 小 C 紧凑行拷贝的最小数据量门限
} // namespace

namespace optiling {
class BatchNormInferLastChannelTiling : public BatchNormTilingInferBase {
public:
    explicit BatchNormInferLastChannelTiling(gert::TilingContext* context) : BatchNormTilingInferBase(context) {}
    ~BatchNormInferLastChannelTiling() override = default;

protected:
    bool IsCapable() override
    {
        if (fusedB1Len_ != 1) {
            OP_LOGD(context_, "BatchNorm Infer channel_last template not support fused shape(%ld, %ld, %ld).",
                    fusedB0Len_, fusedALen_, fusedB1Len_);
            return false;
        }
        return true;
    }

    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;

private:
    ge::graphStatus FillLastChannelTilingForBSplit(int64_t paramBytes, int64_t cacheBytes);
    int64_t GetBaseTilingAOuter() const;

    const char* opName = "BatchNormInferLastChannel";
    bool isSmallLastChannel_{false};
    bool isContinuousLastChannel_{false};
    BatchNormInferLastChannelTilingData tilingData;
};

inline static int64_t AlignUp(int64_t value, int64_t base) { return (value + base - 1) / base * base; }

int64_t BatchNormInferLastChannelTiling::GetBaseTilingAOuter() const
{
    if (aTileBase_ <= 0 || bytesPerElement_ <= 0 || aicoreParams_.ubSize <= 0) {
        return 0;
    }
    int64_t paramBytes = SMALL_SHAPE_NUM * FLOAT32_BYTES * aTileBase_;
    int64_t ubBufferSize = (static_cast<int64_t>(aicoreParams_.ubSize) / DOUBLE_BUFFER - paramBytes) /
                           bytesPerElement_ / BIG_SHAPE_NUM;
    int64_t bFactorMax = ubBufferSize / aTileBase_;
    if (bFactorMax <= 0) {
        return 0;
    }
    int64_t bInner = fusedB0Len_ <= bFactorMax ? fusedB0Len_ : bFactorMax;
    int64_t elemBytes = bInner * BIG_SHAPE_NUM * bytesPerElement_ + SMALL_SHAPE_NUM * FLOAT32_BYTES;
    if (elemBytes <= 0) {
        return 0;
    }
    int64_t aFactorMax = static_cast<int64_t>(aicoreParams_.ubSize) / DOUBLE_BUFFER / aTileBase_ / elemBytes;
    int64_t aInnerMax = fusedALen_ / aTileBase_;
    int64_t aInner = aInnerMax <= aFactorMax ? aInnerMax : aFactorMax;
    int64_t tileBlockALen = aInner == 0 ? aTileBase_ : aInner * aTileBase_;
    return Ops::Base::CeilDiv(fusedALen_, tileBlockALen);
}

ge::graphStatus BatchNormInferLastChannelTiling::FillLastChannelTilingForBSplit(int64_t paramBytes, int64_t cacheBytes)
{
    int64_t perElemBytes = BIG_SHAPE_NUM * DOUBLE_BUFFER * bytesPerElement_;
    int64_t elemFactorMax = (static_cast<int64_t>(aicoreParams_.ubSize) - paramBytes - cacheBytes) / perElemBytes;
    int64_t bInner = elemFactorMax / fusedALen_;
    bInner = bInner <= 0 ? 1 : bInner;
    bInner = fusedB0Len_ <= bInner ? fusedB0Len_ : bInner;
    while ((paramBytes + cacheBytes + bInner * fusedALen_ * BIG_SHAPE_NUM * DOUBLE_BUFFER * bytesPerElement_ >
            static_cast<int64_t>(aicoreParams_.ubSize)) &&
           bInner > 1) {
        bInner--;
    }
    int64_t bOuter = Ops::Base::CeilDiv(fusedB0Len_, bInner);
    int64_t bTail = fusedB0Len_ % bInner;
    int64_t tileBlockBTail = bTail == 0 ? bInner : bTail;
    int64_t totalTiles = bOuter;
    int64_t tilesPerCore = Ops::Base::CeilDiv(totalTiles, static_cast<int64_t>(aicoreParams_.blockDim));
    usedCoreNums_ = Ops::Base::CeilDiv(totalTiles, tilesPerCore);

    tilingData.set_totalTiles(totalTiles);
    tilingData.set_tilesPerCore(tilesPerCore);
    tilingData.set_usedCoreNums(usedCoreNums_);
    tilingData.set_totalALen(fusedALen_);
    tilingData.set_aOuter(1);
    tilingData.set_bOuter(bOuter);
    tilingData.set_tileBlockALen(fusedALen_);
    tilingData.set_tileBlockATail(fusedALen_);
    tilingData.set_tileBlockAPaddingNum(0);
    tilingData.set_tileBlockBLen(bInner);
    tilingData.set_tileBlockBTail(tileBlockBTail);
    tilingData.set_epsilon(epsilon_);
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BatchNormInferLastChannelTiling::DoOpTiling()
{
    aTileBase_ = vlFp16_;
    bytesPerElement_ = FLOAT16_BYTES;
    if (xDtype_ == ge::DT_FLOAT) {
        aTileBase_ = vlFp32_;
        bytesPerElement_ = FLOAT32_BYTES;
    }

    isSmallLastChannel_ = fusedALen_ > 0 && fusedALen_ <= MAX_SMALL_A && fusedB0Len_ > MIN_SMALL_A_B_LEN;
    if (isSmallLastChannel_) {
        int64_t meanVarOutBytes = MEAN_VAR_OUTPUT_COUNT * AlignUp(FLOAT32_BYTES * fusedALen_, blockSize_);
        int64_t paramBytes = DOUBLE_BUFFER * SMALL_SHAPE_NUM * FLOAT32_BYTES * fusedALen_ + meanVarOutBytes;
        int64_t paramCacheElemLen = (vlFp32_ / fusedALen_) * fusedALen_;
        int64_t offsetBytes = AlignUp(paramCacheElemLen * static_cast<int64_t>(sizeof(uint32_t)), blockSize_);
        int64_t cacheBytes = offsetBytes + SMALL_LAST_CHANNEL_CACHE_BUFFER_NUM *
                                               AlignUp(paramCacheElemLen * FLOAT32_BYTES, blockSize_);
        return FillLastChannelTilingForBSplit(paramBytes, cacheBytes);
    }

    int64_t baseAOuter = GetBaseTilingAOuter();
    int64_t maxContinuousAOuter = xDtype_ == ge::DT_FLOAT ? MAX_CONTINUOUS_A_OUTER : MAX_CONTINUOUS_A_OUTER_FP16;
    isContinuousLastChannel_ = fusedALen_ > MIN_CONTINUOUS_A_LEN && fusedB0Len_ > MIN_SMALL_A_B_LEN && baseAOuter > 1 &&
                               baseAOuter <= maxContinuousAOuter;
    if (isContinuousLastChannel_) {
        int64_t paramAlignLen = AlignUp(fusedALen_, vlFp32_);
        int64_t meanVarOutBytes = MEAN_VAR_OUTPUT_COUNT * AlignUp(FLOAT32_BYTES * fusedALen_, blockSize_);
        int64_t paramBytes = DOUBLE_BUFFER * SMALL_SHAPE_NUM * FLOAT32_BYTES * paramAlignLen + meanVarOutBytes;
        int64_t paramCacheBytes = SMALL_SHAPE_NUM * FLOAT32_BYTES * paramAlignLen;
        return FillLastChannelTilingForBSplit(paramBytes, paramCacheBytes);
    }
    // 切分A、B基本块， （B,A） -- >(Bouter, Aouter, Binner*Ainner*ATileBase)
    bool isA6Arch = (arch == NpuArch::DAV_9201 || arch == NpuArch::DAV_9202);
    // 小 C 紧凑行拷贝（仅 A6 fp32）：行宽取真实 C 替代 VL 对齐宽度，块大 burst 高，提升 MTE 带宽效率；
    // 行字节需满足 32B 对齐（fusedALen*FLOAT32_BYTES 为 blockSize 整数倍）、32MB 门限避免小数据量误入。
    // 门限换算为 B0 下界做除法比较（C*bytes 已受 <VL 约束），避免 C*B0*bytes 的大 shape 乘法溢出。
    bool useCompactSmallA = isA6Arch && (xDtype_ == ge::DT_FLOAT) && (fusedALen_ > 0) && (fusedALen_ < aTileBase_) &&
                            (fusedALen_ * FLOAT32_BYTES % blockSize_ == 0) &&
                            fusedB0Len_ >= Ops::Base::CeilDiv(COMPACT_SMALL_A_MIN_BYTES, fusedALen_ * bytesPerElement_);
    // 紧凑路径 UB 精算：参数 SMALL_SHAPE_NUM 个队列 × 双 buffer、行宽之外各预留一个 VL 的满宽访问
    // padding；x/y 双队列 × 双 buffer 同样各留一个 VL。相比非紧凑口径同时修正了参数项按单 buffer
    // 计的偏差；预算不可行时整体回退非紧凑口径。
    int64_t compactBFactorMax = 0;
    if (useCompactSmallA) {
        int64_t compactUbBytes = static_cast<int64_t>(aicoreParams_.ubSize) / DOUBLE_BUFFER -
                                 SMALL_SHAPE_NUM * DOUBLE_BUFFER * FLOAT32_BYTES * (fusedALen_ + aTileBase_) -
                                 BIG_SHAPE_NUM * DOUBLE_BUFFER * bytesPerElement_ * aTileBase_;
        if (compactUbBytes > 0) {
            compactBFactorMax = compactUbBytes / bytesPerElement_ / BIG_SHAPE_NUM / fusedALen_;
        }
        useCompactSmallA = compactBFactorMax > 0;
    }
    int64_t aRowBase = useCompactSmallA ? fusedALen_ : aTileBase_;

    int64_t aInner = 1;
    int64_t ubBufferSize = (aicoreParams_.ubSize / DOUBLE_BUFFER -
                            SMALL_SHAPE_NUM * FLOAT32_BYTES * aInner * aRowBase) /
                           bytesPerElement_ / BIG_SHAPE_NUM;

    // 先按照B切分，再切A
    int64_t bFactorMax = useCompactSmallA ? compactBFactorMax : ubBufferSize / aRowBase;
    int64_t bInner = fusedB0Len_ <= bFactorMax ? fusedB0Len_ : bFactorMax;
    if (useCompactSmallA) {
        // 按核数对齐 tile 数重选 bInner，避免 ceil 取整后仅部分核多带一个 tile 的负载不均。
        int64_t blockCnt = static_cast<int64_t>(aicoreParams_.blockDim);
        int64_t maxTilesPerCore = Ops::Base::CeilDiv(Ops::Base::CeilDiv(fusedB0Len_, bInner), blockCnt);
        int64_t balancedBInner = Ops::Base::CeilDiv(fusedB0Len_, maxTilesPerCore * blockCnt);
        if (balancedBInner > 0 && balancedBInner <= bInner) {
            bInner = balancedBInner;
        }
    }
    int64_t bOuter = Ops::Base::CeilDiv(fusedB0Len_, bInner);
    int64_t bTail = fusedB0Len_ % bInner;
    int64_t tileBlockBTail = bTail == 0 ? bInner : bTail;

    int64_t aFactorMax = aicoreParams_.ubSize / DOUBLE_BUFFER / aRowBase /
                         (bInner * BIG_SHAPE_NUM * bytesPerElement_ + SMALL_SHAPE_NUM * FLOAT32_BYTES);
    int64_t aInnerMax = fusedALen_ / aRowBase;
    aInner = aInnerMax <= aFactorMax ? aInnerMax : aFactorMax;

    int64_t tileBlockALen = aInner == 0 ? aRowBase : aInner * aRowBase;
    int64_t aOuter = Ops::Base::CeilDiv(fusedALen_, tileBlockALen);
    int64_t totalTiles = aOuter * bOuter;

    // 960 系列 UB 增大后，aInner 可能把整个 A 吞进单个 tile，导致只用 1 个核执行；
    // 此时退回按单 VL 切 A 恢复并行度，其余芯片保持原有 tiling 行为不变。
    // 字节数乘法置于短路条件末尾：totalTiles==1 时 A/B 长度均受 UB 约束，乘积不会溢出，非 960 平台不执行该乘法。
    // 紧凑路径下 aInner 恒为 1（行宽即真实 C），不会进入该分支。
    if (isA6Arch && totalTiles == 1 && aInner > 1 &&
        fusedALen_ * fusedB0Len_ * bytesPerElement_ >= SINGLE_TILE_SPLIT_MIN_BYTES) {
        aInner = 1;
        tileBlockALen = aTileBase_;
        aOuter = Ops::Base::CeilDiv(fusedALen_, tileBlockALen);
        totalTiles = aOuter * bOuter;
    }
    int64_t aTail = fusedALen_ % tileBlockALen;
    int64_t tileBlockATail = aTail == 0 ? tileBlockALen : aTail;
    int64_t tileBlockAPaddingNum = tileBlockALen - tileBlockATail;

    // 切核 （Bouter, Binner, Aouter, Ainner*ATileBase） -- > (Bouter*Aouter, Binner, Ainner*ATileBase)
    int64_t tilesPerCore = Ops::Base::CeilDiv(totalTiles, (int64_t)aicoreParams_.blockDim);
    usedCoreNums_ = Ops::Base::CeilDiv(totalTiles, tilesPerCore);

    tilingData.set_totalTiles(totalTiles);
    tilingData.set_tilesPerCore(tilesPerCore);
    tilingData.set_usedCoreNums(usedCoreNums_);
    tilingData.set_totalALen(fusedALen_);
    tilingData.set_aOuter(aOuter);
    tilingData.set_bOuter(bOuter);
    tilingData.set_tileBlockALen(tileBlockALen);
    tilingData.set_tileBlockATail(tileBlockATail);
    tilingData.set_tileBlockAPaddingNum(tileBlockAPaddingNum);
    tilingData.set_tileBlockBLen(bInner);
    tilingData.set_tileBlockBTail(tileBlockBTail);
    tilingData.set_epsilon(epsilon_);

    return ge::GRAPH_SUCCESS;
}

uint64_t BatchNormInferLastChannelTiling::GetTilingKey() const
{
    if (isSmallLastChannel_) {
        return TILINGKEY_INFER_LAST_CHANNEL_SMALL_A;
    }
    if (isContinuousLastChannel_) {
        return TILINGKEY_INFER_LAST_CHANNEL_CONTINUOUS_A;
    }
    return TILINGKEY_INFER_LAST_CHANNEL;
}

ge::graphStatus BatchNormInferLastChannelTiling::PostTiling()
{
    context_->SetBlockDim(usedCoreNums_);
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = workspaceSize_;
    auto rawTilingData = context_->GetRawTilingData();
    OP_CHECK_IF(tilingData.GetDataSize() > rawTilingData->GetCapacity(),
                OP_LOGE(context_->GetNodeName(), "actual tiling data size %zu > context tiling data size %zu",
                        tilingData.GetDataSize(), rawTilingData->GetCapacity()),
                return ge::GRAPH_FAILED);
    tilingData.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(tilingData.GetDataSize());

    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(BatchNorm, BatchNormInferLastChannelTiling, 90000);
} // namespace optiling
