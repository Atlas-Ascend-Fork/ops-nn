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
 * \file batch_norm_grad_ext2_tiling_infer_channel_last.cpp
 * \brief
 */

#include "batch_norm_grad_ext2_tiling.h"
#include "register/op_impl_registry.h"
#include "op_host/tiling_templates_registry.h"
#include "batch_norm_grad_ext2_tiling_infer_base.h"

using namespace ge;

namespace optiling {
static constexpr int ULONG_BIT_LEN = 64;
constexpr int64_t DEFAULT_BIN_ADD_R_FACTOR = 128;
constexpr int64_t FP32_BLOCK_ALIGN_NUM = 8;
constexpr int64_t FP16_BLOCK_ALIGN_NUM = 16;
constexpr int64_t CONST_ONE = 1;
constexpr int64_t CONST_TWO = 2;
constexpr int64_t CONST_FOUR = 4;
constexpr int64_t CONST_TEN = 10;
constexpr int64_t CONST_TWELVE = 12;
// 900000 R-vec 形状门控阈值（与 kernel infer_channel_last.h 的 kRVecLanes 配套）：
// 转置 DMA 与跨 lane 归约是每个 tile 的固定开销，R 太短摊不薄，故只在 R 足够长或通道足够多时启用。
constexpr int64_t RVEC_MIN_R_LEN = 750000;
constexpr int64_t RVEC_MIN_CHANNEL = 25;

class BatchNormGradExt2InferChannelLastTiling : public BatchNormGradExt2InferBase {
public:
    explicit BatchNormGradExt2InferChannelLastTiling(gert::TilingContext* context) : BatchNormGradExt2InferBase(context)
    {}
    ~BatchNormGradExt2InferChannelLastTiling() override = default;
    int64_t GetCacheID(const int64_t idx);

protected:
    bool IsCapable() override
    {
        OP_CHECK_IF(
            r0Dim != 1,
            OP_LOGD(context_,
                    "BatchNormGradExt2InferChannelLastTiling BA template is not capable, fused shape: (%ld, %ld, %ld)",
                    r1Dim, aDim, r0Dim),
            return false);

        CalcBasicInfo();

        OP_LOGD(context_,
                "BatchNormGradExt2InferChannelLastTiling BA template is capable, fused shape: (%ld, %ld, %ld)", r1Dim,
                aDim, r0Dim);
        return true;
    }

    ge::graphStatus DoOpTiling() override;
    uint64_t GetTilingKey() const override;
    ge::graphStatus PostTiling() override;

private:
    ge::graphStatus DoOpTilingForStage0();
    ge::graphStatus DoOpTilingForStage1();
    // dgamma/dbeta 是否走 kernel 的 …RSplit（R 轴多核切分）。与 kernel 的 UseRSplit 一一对应。
    bool UseRSplit() const;
    // 大 A + R 切分时的 UB 账本（与 kernel …RSplit 的 InitAccumBuffers / InitReduceBuffers 同公式）。
    bool CheckRSplitUb(const int64_t aBase) const;

    BatchNormGradExt2InferChannelLastTilingData tilingData_;
    // true：本形状的 dgamma/dbeta 走 …RSplit，PostTiling 需要满核启动 + batch 模式（SyncAll 前提）
    bool useRSplit_ = false;
};

ge::graphStatus BatchNormGradExt2InferChannelLastTiling::DoOpTiling()
{
    DoOpTilingForStage0();
    DoOpTilingForStage1();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BatchNormGradExt2InferChannelLastTiling::DoOpTilingForStage0()
{
    // 切分A、B基本块， （B,A） -- >(Bouter, Aouter, Binner*Ainner*aTileBase_)
    int64_t aInner = 1;
    int64_t ubBufferSize = (aicoreParams_.ubSize / DOUBLE_BUFFER -
                            (bytesPerWeight_ + bytesPerRunningVar_) * aInner * aTileBase_) /
                           bytesPerDy_ / INPUT_OUTPUT_NUM;

    // 先按照B切分，再切A
    int64_t bFactorMax = ubBufferSize / aTileBase_;
    int64_t bInner = r1Dim <= bFactorMax ? r1Dim : bFactorMax;
    int64_t bOuter = Ops::Base::CeilDiv(r1Dim, bInner);
    int64_t bTail = r1Dim % bInner;
    int64_t tileBlockBTail = bTail == 0 ? bInner : bTail;

    int64_t aFactorMax = aicoreParams_.ubSize / DOUBLE_BUFFER / aTileBase_ /
                         (bInner * INPUT_OUTPUT_NUM * bytesPerDy_ + bytesPerWeight_ + bytesPerRunningVar_);
    int64_t aInnerMax = aDim / aTileBase_;
    aInner = aInnerMax <= aFactorMax ? aInnerMax : aFactorMax;

    int64_t tileBlockALen = aInner == 0 ? aTileBase_ : aInner * aTileBase_;
    int64_t aOuter = Ops::Base::CeilDiv(aDim, tileBlockALen);
    int64_t aTail = aDim % tileBlockALen;
    int64_t tileBlockATail = aTail == 0 ? tileBlockALen : aTail;
    int64_t tileBlockAPaddingNum = tileBlockALen - tileBlockATail;

    // 切核 （Bouter, Binner, Aouter, Ainner*aTileBase_） -- > (Bouter*Aouter, Binner, Ainner*aTileBase_)
    int64_t totalTiles = aOuter * bOuter;
    int64_t tilesPerCore = Ops::Base::CeilDiv(totalTiles, static_cast<int64_t>(aicoreParams_.numBlocks));
    usedCoreNums_ = Ops::Base::CeilDiv(totalTiles, tilesPerCore);

    tilingData_.dxTilingData.totalTiles = totalTiles;
    tilingData_.dxTilingData.tilesPerCore = tilesPerCore;
    tilingData_.dxTilingData.usedCoreNums = usedCoreNums_;
    tilingData_.dxTilingData.aDim = aDim;
    tilingData_.dxTilingData.aOuter = aOuter;
    tilingData_.dxTilingData.bOuter = bOuter;
    tilingData_.dxTilingData.tileBlockALen = tileBlockALen;
    tilingData_.dxTilingData.tileBlockATail = tileBlockATail;
    tilingData_.dxTilingData.tileBlockAPaddingNum = tileBlockAPaddingNum;
    tilingData_.dxTilingData.tileBlockBLen = bInner;
    tilingData_.dxTilingData.tileBlockBTail = tileBlockBTail;
    tilingData_.dxTilingData.epsilon = epsilon_;
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus BatchNormGradExt2InferChannelLastTiling::DoOpTilingForStage1()
{
    // R-vec 形状门控：R = r1Dim * r0Dim（每通道归约长度），C = aDim（通道数）。
    // 本模板 IsCapable 已保证 r0Dim == 1，这里仍按折叠后的 R 计算，与 kernel 门控语义一致。
    const int64_t rVecRLen = r1Dim * r0Dim;
    tilingData_.rVecEnable = ((rVecRLen >= RVEC_MIN_R_LEN) || (aDim >= RVEC_MIN_CHANNEL)) ? 1 : 0;
    OP_LOGI(context_->GetNodeName(), "InferChannelLast R-vec gate: R %ld, C %ld, rVecEnable %d.", rVecRLen, aDim,
            tilingData_.rVecEnable);

    // 二分
    int64_t binAddRFactor = DEFAULT_BIN_ADD_R_FACTOR;
    int64_t binAddRLoop = r1Dim / binAddRFactor;
    int64_t binAddRTotalLoop = Ops::Base::CeilDiv(r1Dim, binAddRFactor);
    int64_t binAddRTail = r1Dim - (binAddRTotalLoop - 1) * binAddRFactor;
    // 计算最接近binAddRTotalLoop_的2^k
    int64_t binAddBasicBlockLoop = binAddRTotalLoop > 1 ?
                                       (1L << (ULONG_BIT_LEN - 1 - __builtin_clzl(binAddRTotalLoop - 1))) :
                                       0;
    int64_t mainFoldCount = binAddRLoop - binAddBasicBlockLoop;
    int64_t binAddCacheBufferCount = 1;
    int64_t binAddResultCacheID = 0;
    if (binAddBasicBlockLoop != 0) {
        binAddCacheBufferCount = ULONG_BIT_LEN - __builtin_clzl(binAddBasicBlockLoop);
        binAddResultCacheID = GetCacheID(binAddBasicBlockLoop - 1);
    }

    OP_LOGI(context_->GetNodeName(),
            "Binary add rFactor: %ld, rLoop: %ld, binAddRTotalLoop: %ld, rTail: %ld, basicBlockLoop: %ld, "
            "mainFoldCount:%ld,cacheBufferCount: "
            "%ld, resultCacheId:%ld ",
            binAddRFactor, binAddRLoop, binAddRTotalLoop, binAddRTail, binAddBasicBlockLoop, mainFoldCount,
            binAddCacheBufferCount, binAddResultCacheID);

    tilingData_.binAddRFactorStg1 = binAddRFactor;
    tilingData_.binAddRLoopStg1 = binAddRLoop;
    tilingData_.binAddRTotalLoopStg1 = binAddRTotalLoop;
    tilingData_.binAddRTailStg1 = binAddRTail;
    tilingData_.binAddBasicBlockLoopStg1 = binAddBasicBlockLoop;
    tilingData_.binAddMainFoldCountStg1 = mainFoldCount;
    tilingData_.binAddCacheBufferCountStg1 = binAddCacheBufferCount;
    tilingData_.binAddResultCacheIDStg1 = binAddResultCacheID;

    // 分核
    int64_t aBase = dyDtype_ == ge::DT_FLOAT ? FP32_BLOCK_ALIGN_NUM : FP16_BLOCK_ALIGN_NUM;
    int64_t factorMax = 0;
    if (dyDtype_ == ge::DT_FLOAT) {
        // 12 = compAccBuf_ 的 8 个字（dbeta/dgamma 各 hi/lo/lo2 + satS0/satS1 两个缩放伴生字）
        //      + mean/var/dbeta/dgamma 四个队列的 4 个字。
        factorMax = aicoreParams_.ubSize / aBase / FLOAT32_BYTES /
                    (binAddRFactor * CONST_FOUR + CONST_TWELVE + binAddCacheBufferCount * CONST_TWO);
    } else {
        factorMax = aicoreParams_.ubSize / aBase /
                    (binAddRFactor * (CONST_FOUR * FLOAT16_BYTES + FLOAT32_BYTES * CONST_TWO) +
                     FLOAT32_BYTES * CONST_TEN + binAddCacheBufferCount * FLOAT32_BYTES * CONST_TWO);
    }

    OP_CHECK_IF(
        factorMax <= 0,
        OP_LOGE_WITHOUT_REPORT(context_,
                               "RA recompute template is not capable. merged shape is (%ld, %ld), ub size: %luB, "
                               "tileBase: %ld, ub factor: %ld.",
                               r1Dim, aDim, aicoreParams_.ubSize, aBase, factorMax),
        return ge::GRAPH_PARAM_INVALID);

    // 尽量占多核
    int64_t aFactorMax = Ops::Base::CeilDiv(aDim, aBase);
    int64_t aFactorInnerMax = Ops::Base::CeilDiv(aFactorMax, static_cast<int64_t>(aicoreParams_.numBlocks));
    int64_t aFactorInner = aFactorInnerMax < factorMax ? aFactorInnerMax : factorMax;
    int64_t aInner = aFactorInner * aBase;

    int64_t aOuter = Ops::Base::CeilDiv(aDim, aInner);
    int64_t aTail = aDim - aInner * (aOuter - 1);

    // 不切R轴
    int64_t aOuterPerCore = Ops::Base::CeilDiv(aOuter, static_cast<int64_t>(aicoreParams_.numBlocks));
    int64_t usedCoreNums = Ops::Base::CeilDiv(aOuter, aOuterPerCore);

    tilingData_.aDimStg1 = aDim;
    tilingData_.aOuterStg1 = aOuter;
    tilingData_.aInnerStg1 = aInner;
    tilingData_.aTailStg1 = aTail;
    tilingData_.aOuterPerCoreStg1 = aOuterPerCore;
    tilingData_.usedCoreNumsStg1 = usedCoreNums;

    // ---- dgamma/dbeta 走 kernel 的 …RSplit（R 轴多核切分）的门控（与 kernel 的 UseRSplit 对应）----
    //   aDim <  vlFp32_：lane = R（原路径，行为不变）；
    //   vlFp32_ <= aDim <= BNG_RS_MAX_A：lane = A + R 跨核切分。本仓新增，目标 L1_242
    //     (3,3,1165,189) fp32 NHWC：旧路径 aBase=8 → aInner=8、aOuter=ceil(189/8)=24，
    //     usedCoreNumsStg1=24/72，且每条向量只有 8/64 lane，dgamma/dbeta ≈ 350us。
    //   其余大 A 形状（aDim > 256）旧路径的 aOuter 已 >= 72，能占满核，不走这条。
    // 门控必须极窄：加 dy fp32 限定后，198 条性能用例里只有 L1_242 命中（其它 NHWC 大 A 用例
    // 都是 training），390 条精度用例里 **0 条** 命中（fp32 + 该 A/R 区间没有推理用例）。
    useRSplit_ = UseRSplit();

    // …RSplit 按 GetBlockNum() 重新切 R，需要把全部核都启动起来：
    // blockDim = max(usedCoreNumsStg1, dx 的 usedCoreNums)，这里直接取满核数。
    if (useRSplit_) {
        tilingData_.usedCoreNumsStg1 = static_cast<int64_t>(aicoreParams_.numBlocks);
    }

    tilingData_.enableDx = static_cast<int32_t>(enableDx);
    tilingData_.enableDgamma = static_cast<int32_t>(enableDgamma);
    tilingData_.enableDbeta = static_cast<int32_t>(enableDbeta);

    // ---- UB 账本：按 infer_channel_last.h 两个阶段的真实 InitBuffer 重算并断言 ----
    // 两阶段之间有 pipe_->Reset()，UB 复用，故取两者较大值。上面的切分公式不改（决定 tile 形状）。
    //   DX 阶段 (BatchNormGradExt2InferChannelLastDx): 2*tileBlockALen*(gamma + runningVar)
    //                                                 + 4*tileBlockBLen*tileBlockALen*sizeof(T1)
    //   dgamma/dbeta 阶段 (…ChannelLastRecompute): 2*dyLen*sizeof(T1)*2 (dy+x)
    //                                                 + 2*4*(mean+dbeta+dgamma+varElems)
    //                                                 + compAccBuf_ = 6*varElems*4
    //   其中 varElems = ceil(aInnerStg1 / vlFp32) * vlFp32（kernel 为 RstdExactF32Ub 的整向量
    //   load 把 varQueue_ 向上取整到整向量）。
    const int64_t varElems = Ops::Base::CeilDiv(tilingData_.aInnerStg1, vlFp32_) * vlFp32_;
    const int64_t dxUbNeed = INPUT_OUTPUT_NUM * tilingData_.dxTilingData.tileBlockALen *
                                 (bytesPerWeight_ + bytesPerRunningVar_) +
                             INPUT_OUTPUT_NUM * INPUT_OUTPUT_NUM * tilingData_.dxTilingData.tileBlockBLen *
                                 tilingData_.dxTilingData.tileBlockALen * bytesPerDy_;
    const int64_t dyLenStg1 = tilingData_.binAddRFactorStg1 * tilingData_.aInnerStg1;
    // compAccBuf_ = COMP_ACC_WORDS * varElems * 4B：dbeta/dgamma 各 hi/lo/lo2 三个补偿字
    // （第三字记 lo 的残差，见 comp_sum.h CompAddWide）；fp32 另加 satS0/satS1 两个缩放伴生字
    // （2^-80 / 2^-160，见 CompAddScaled / CompFinalizeDgammaDbetaSat）。fp16 归约不会饱和，
    // kernel 侧也用 COMP_ACC_WORDS=6 编译，账本必须与 kernel 的 InitBuffer 完全一致。
    const int64_t COMP_ACC_WORDS = (dyDtype_ == ge::DT_FLOAT) ? 8 : 6;
    const int64_t recomputeUbNeed = INPUT_OUTPUT_NUM * INPUT_OUTPUT_NUM * dyLenStg1 * bytesPerDy_ +
                                    INPUT_OUTPUT_NUM * FLOAT32_BYTES * (3 * tilingData_.aInnerStg1 + varElems) +
                                    COMP_ACC_WORDS * varElems * FLOAT32_BYTES;
    const int64_t clUbNeed = std::max(dxUbNeed, recomputeUbNeed);
    OP_LOGI(context_->GetNodeName(), "InferChannelLast UB ledger: dx %ldB, recompute %ldB, max %ldB, ub %luB.",
            dxUbNeed, recomputeUbNeed, clUbNeed, aicoreParams_.ubSize);
    OP_CHECK_IF(clUbNeed > static_cast<int64_t>(aicoreParams_.ubSize),
                OP_LOGE_FOR_INVALID_VALUE_WITH_REASON(context_->GetNodeName(), "infer channel last UB footprint",
                                                      std::to_string(clUbNeed).c_str(),
                                                      "exceeds the unified buffer size of the infer channel last "
                                                      "template"),
                return ge::GRAPH_PARAM_INVALID);

    return ge::GRAPH_SUCCESS;
}

bool BatchNormGradExt2InferChannelLastTiling::UseRSplit() const
{
    if (aDim < vlFp32_) {
        return true;
    }
    // 大 A 的 lane = A 路径只接管 fp32 dy（目标 L1_242）。fp16 的大 A 推理形状（如
    // a=67/70/77/133）保持已验证的 Recompute 路径，避免把 fp16 dgamma/dbeta 的
    // 求和分组也换掉——这条改动的影响面只剩 L1_242 一条用例。
    if (dyDtype_ != ge::DT_FLOAT) {
        return false;
    }
    const int64_t aBase = FP32_BLOCK_ALIGN_NUM;
    return (aDim <= BNG_RS_MAX_A) && (r1Dim * r0Dim >= BNG_RS_MIN_R) && enableDgamma && enableDbeta &&
           CheckRSplitUb(aBase);
}

// …RSplit 的 UB 账本：与 kernel 的 InitAccumBuffers / InitReduceBuffers 用同一组公式与常量。
// 两个阶段之间有 pipe_->Reset()，UB 复用，取两者较大值再与 ubSize 比较。
bool BatchNormGradExt2InferChannelLastTiling::CheckRSplitUb(const int64_t aBase) const
{
    (void)aBase;
    const auto ceilAlign = [](int64_t x, int64_t a) { return (x + a - 1) / a * a; };
    const int64_t vl = vlFp32_;
    const int64_t laneA = aDim >= vl;
    const int64_t accStride = laneA ? ceilAlign(aDim, vl) : ceilAlign(aDim, FP32_BLOCK_ALIGN_NUM);

    int64_t rChunk = 0;
    if (laneA) {
        const int64_t bytesPerRow = static_cast<int64_t>(DOUBLE_BUFFER) * INPUT_OUTPUT_NUM * accStride * bytesPerDy_;
        rChunk = (BNG_RS_UB_ACC_BUDGET / bytesPerRow) / 8 * 8;
        if (rChunk > BNG_RS_MAX_TILE_ROWS) {
            rChunk = BNG_RS_MAX_TILE_ROWS;
        }
        if (rChunk < 8) {
            return false;
        }
    } else {
        const int64_t bytesPerRow = static_cast<int64_t>(DOUBLE_BUFFER) * INPUT_OUTPUT_NUM * aDim * bytesPerDy_;
        rChunk = (BNG_RS_UB_ACC_BUDGET * 85 / 100 / bytesPerRow) / vl * vl;
        if (rChunk > BNG_RS_MAX_TILE_ROWS) {
            rChunk = BNG_RS_MAX_TILE_ROWS;
        }
        if (rChunk < vl) {
            rChunk = vl;
        }
    }
    // dy/x 两路 × 双缓冲 + 两个 8 字累加器队列（compAccBuf_/partOutQueue_）
    const int64_t accUb = static_cast<int64_t>(DOUBLE_BUFFER) * INPUT_OUTPUT_NUM * rChunk * accStride * bytesPerDy_ +
                          2 * 8 * accStride * FLOAT32_BYTES;

    int64_t rCores = (static_cast<int64_t>(aicoreParams_.numBlocks) * 4) / BNG_RS_PARTIAL_WORDS;
    const int64_t rCoresByUb = BNG_RS_UB_REDUCE_BUDGET / (BNG_RS_PARTIAL_WORDS * accStride * FLOAT32_BYTES);
    if (rCores > rCoresByUb) {
        rCores = rCoresByUb;
    }
    if (rCores > static_cast<int64_t>(aicoreParams_.numBlocks)) {
        rCores = static_cast<int64_t>(aicoreParams_.numBlocks);
    }
    if (rCores < 1) {
        return false;
    }
    const int64_t partStride = laneA ? accStride : ceilAlign(aDim * FLOAT32_BYTES, blockSize_) / FLOAT32_BYTES;
    const int64_t redUb = (BNG_RS_PARTIAL_WORDS * rCores * partStride + vl) * FLOAT32_BYTES +
                          INPUT_OUTPUT_NUM * INPUT_OUTPUT_NUM * accStride * FLOAT32_BYTES;
    const int64_t rsUb = std::max(accUb, redUb);
    OP_LOGI(context_->GetNodeName(), "InferChannelLast RSplit UB ledger: acc %ldB, reduce %ldB, max %ldB, ub %luB.",
            accUb, redUb, rsUb, aicoreParams_.ubSize);
    return rsUb <= static_cast<int64_t>(aicoreParams_.ubSize);
}

uint64_t BatchNormGradExt2InferChannelLastTiling::GetTilingKey() const { return TILINGKEY_INFER_CHANNEL_LAST_BASE; }

int64_t BatchNormGradExt2InferChannelLastTiling::GetCacheID(const int64_t idx)
{
    return __builtin_popcountll(idx ^ (idx + CONST_ONE)) - CONST_ONE;
}

ge::graphStatus BatchNormGradExt2InferChannelLastTiling::PostTiling()
{
    context_->SetBlockDim(
        static_cast<uint32_t>(std::max(tilingData_.usedCoreNumsStg1, tilingData_.dxTilingData.usedCoreNums)));
    // aDim < VL 或大 A 走 R 轴多核切分（…RSplit），它的跨核合并用 SyncAll：
    // SyncAll 要求所有 block 同时启动（batch mode），否则先到的核可能读不到后到核的 partial。
    if (useRSplit_) {
        auto ret = context_->SetScheduleMode(1);
        OP_CHECK_IF(ret != ge::GRAPH_SUCCESS, OP_LOGE(context_->GetNodeName(), "SetScheduleMode batch mode failed."),
                    return ret);
    }
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = workspaceSize_;
    auto* tilingDataOut = context_->GetTilingData<std::decay_t<decltype(tilingData_)>>();
    OP_CHECK_NULL_WITH_CONTEXT(context_, tilingDataOut);
    *tilingDataOut = tilingData_;
    return ge::GRAPH_SUCCESS;
}

REGISTER_OPS_TILING_TEMPLATE(BatchNormGradExt2, BatchNormGradExt2InferChannelLastTiling, 90000);
} // namespace optiling
