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
 * \file batch_norm_ext2_tiling_block_split_r_arch35.cpp
 * \brief
 */
#include "batch_norm_ext2_tiling.h"

using namespace ge;

namespace {
constexpr int64_t TILINGKEY_BLOCK_SPLIT_R = 600000;

constexpr int64_t DOUBLE_BUFFER_NUM = 2;
constexpr int64_t GAMMA_BETA_NODE_NUM = 2;
constexpr int64_t RUNNING_MEAN_VAR_NODE_NUM = 4;
constexpr int64_t BATCH_MEAN_VAR_NODE_NUM = 2;
constexpr int64_t X_IN_OUT_NODE_NUM = 2;
// tMean / tM2 / tM2Low / tBufAdd（暂存，热循环期间复用为 tMeanLow）
// 与 welford 模板一致：为 per-lane 补偿残差让出第三个常驻 buffer（3 -> 4），
// 两侧（InitBuffer 与 UB 预算）必须一致。
constexpr int64_t TBUF_NODE_NUM = 4;
// workspace 每核占的 patternAAlign 行数：mean / var / **mean 低位肢** / **var 低位肢**
// （末级跨核加权合并需要每核 mean、var 的双肢；d_b_323 的近零方差通道靠它逼近真均值/真方差）
constexpr int64_t MEAN_AND_VAR_NODE_NUM = 4;
// 新增的常驻 UB：两块 all-core 低位肢（各 usedCoreNum×aUbFactor）+ 三个每通道小 buffer
// （batchMeanLow/batchVarLow 队列 + 末级 var 低位肢）
constexpr int64_t MEAN_LOW_EXTRA_NODE_NUM = 3;

constexpr int64_t RUNNING_MEAN_INPUT_IDX = 3;

constexpr int64_t BINARY_ADD_COEF = 2;
constexpr int64_t BINARY_ADD_COEF_FOUR = 4;
constexpr int64_t RA_BINARY_ADD_THRESHOLD = 4;
constexpr int64_t WSP_RESERVED_SIZE = 16L * 1024L * 1024L;
constexpr int64_t CACHE_LINE_SIZE = 256;
constexpr int64_t SPLIT_R_TEMPLATE_A_THRESHOLD = 512;
// UB 预算的安全余量：上式按 buffer 的"名义字节数"求和，而 InitBuffer 每块 buffer 还会
// 按 32B 对齐向上取整（最多 15 块，最坏多出 ~480B），AscendC 自身也可能预留少量 UBUF。
// 原来 TBUF_NODE_NUM=3 时有整整一个 tbuf（40KB 级）的富余，这些差异被掩盖；补上逐 lane
// 残差后名义余量只剩 ~200B（fp16 小 C 场景实测 253744B / 253952B），不够覆盖对齐开销，
// 故显式留出余量，避免踩到 UB 上限后内核行为未定义。
constexpr int64_t UB_RESERVE_SIZE = 32L * 1024L;

} // namespace
static int64_t FindBinaryQuotient(int64_t len)
{
    int64_t binaryQuotient = 1;
    while (binaryQuotient <= len) {
        binaryQuotient *= BINARY_ADD_COEF;
    }
    binaryQuotient /= BINARY_ADD_COEF;
    return binaryQuotient;
}

namespace optiling {
class BatchNormExt2BlockSplitRTiling : public BatchNormExt2RegbaseTilingBase {
public:
    explicit BatchNormExt2BlockSplitRTiling(gert::TilingContext* context) : BatchNormExt2RegbaseTilingBase(context) {}
    ~BatchNormExt2BlockSplitRTiling() override = default;

    void Reset(gert::TilingContext* context) override { BatchNormExt2RegbaseTilingBase::Reset(context); }

protected:
    bool IsCapable() override
    {
        // 只支持ra 场景
        if (r0_ != CONST_ONE) {
            return false;
        }

        if (a_ > SPLIT_R_TEMPLATE_A_THRESHOLD) {
            return false;
        }
        return true;
    }
    // 3、计算数据切分TilingData
    ge::graphStatus DoOpTiling() override;
    // 5、计算TilingKey
    uint64_t GetTilingKey() const override;
    // 7、保存Tiling数据
    ge::graphStatus PostTiling() override;
    void SetInputInfo();
    bool BinaryAddTiling(const int64_t binaryAddNum, int64_t& binaryAddK, int64_t& binaryAddLast);

private:
    BatchNormExt2BlockSplitRTilingData batchNormTilingData;
};

void BatchNormExt2BlockSplitRTiling::SetInputInfo()
{
    // dim
    batchNormTilingData.set_patternR(r1_);
    batchNormTilingData.set_patternA(a_);

    // attr
    batchNormTilingData.set_epsilon(epsilon_);
    batchNormTilingData.set_momentum(exponentialAvgFactor_);
    batchNormTilingData.set_momentumReverse(1 - exponentialAvgFactor_);
}

bool BatchNormExt2BlockSplitRTiling::BinaryAddTiling(const int64_t binaryAddNum, int64_t& binaryAddK,
                                                     int64_t& binaryAddLast)
{
    binaryAddK = 0;
    int64_t curBinaryAddNum = 1;
    while (curBinaryAddNum < binaryAddNum) {
        binaryAddK++;
        curBinaryAddNum *= BINARY_ADD_COEF_FOUR;
    }
    if (curBinaryAddNum == binaryAddNum) {
        binaryAddLast = 0;
    } else if (curBinaryAddNum == binaryAddNum * BINARY_ADD_COEF) {
        binaryAddK = binaryAddK - 1;
        binaryAddLast = 1;
    } else {
        OP_LOGI(context_->GetNodeName(), "BinaryAddTiling binaryAddNum %ld case not supported", binaryAddNum);
        return false;
    }
    return true;
}

ge::graphStatus BatchNormExt2BlockSplitRTiling::DoOpTiling()
{
    SetInputInfo();
    int64_t elemSize = FLOAT32_BYTES;
    int64_t gammaBetaNodeNum = GAMMA_BETA_NODE_NUM;
    int64_t runningMeanVarNodeNum = RUNNING_MEAN_VAR_NODE_NUM;
    int64_t inOutNodeNum = X_IN_OUT_NODE_NUM * DOUBLE_BUFFER_NUM;
    if (xDtype_ == ge::DT_FLOAT16 || xDtype_ == ge::DT_BF16) {
        elemSize = FLOAT16_BYTES;
        gammaBetaNodeNum = gammaBetaNodeNum / (FLOAT32_BYTES / FLOAT16_BYTES);
        inOutNodeNum = inOutNodeNum / (FLOAT32_BYTES / FLOAT16_BYTES);
    }

    int64_t patternAAlign = Ops::Base::CeilAlign(a_, static_cast<int64_t>(blockSize_ / elemSize));
    int64_t aUbFactor = CACHE_LINE_SIZE / elemSize;
    int64_t aUbLoop = Ops::Base::CeilDiv(a_, aUbFactor);
    int64_t aUbTail = a_ - (aUbLoop - 1) * aUbFactor;
    if (aUbLoop == 1) {
        aUbFactor = patternAAlign;
    }
    batchNormTilingData.set_patternAAlign(patternAAlign);
    batchNormTilingData.set_aUbFactor(aUbFactor);
    batchNormTilingData.set_aUbLoop(aUbLoop);
    batchNormTilingData.set_aUbTail(aUbTail);
    int64_t aAlignSize = aUbFactor * FLOAT32_BYTES;
    int64_t fp32EleNumPerBlock = blockSize_ / FLOAT32_BYTES;
    int64_t rFactorMaxAlignSize = Ops::Base::CeilAlign(static_cast<int64_t>(aicoreParams_.ubSize) /
                                                           (aAlignSize * (inOutNodeNum + TBUF_NODE_NUM)),
                                                       fp32EleNumPerBlock) *
                                  FLOAT32_BYTES;
    int64_t blockDimAlignSize = Ops::Base::CeilAlign(static_cast<int64_t>(aicoreParams_.blockDim), fp32EleNumPerBlock) *
                                FLOAT32_BYTES;
    // 第二阶段额外常驻：所有核的 mean/var 低位肢（各 blockDim × aUbFactor 上界）
    int64_t allCoreLowAlignSize = 2 *
                                  Ops::Base::CeilAlign(static_cast<int64_t>(aicoreParams_.blockDim),
                                                       fp32EleNumPerBlock) *
                                  aAlignSize;
    int64_t ubSizeCanUse = static_cast<int64_t>(aicoreParams_.ubSize) - blockDimAlignSize - rFactorMaxAlignSize -
                           allCoreLowAlignSize -
                           aAlignSize * (runningMeanVarNodeNum + gammaBetaNodeNum + BATCH_MEAN_VAR_NODE_NUM) -
                           aAlignSize * MEAN_LOW_EXTRA_NODE_NUM - UB_RESERVE_SIZE;
    // 固定开销（含 32KB 余量与两块 all-core 低位肢）逼近 ubSize 时 ubSizeCanUse 可能非正：
    // 此时 FloorDiv 得到负的 rUbFactor，下游 rGroups / usedCoreNums_ 会连带算成负值，直到末尾
    // 的 rUbFactor <= 0 才拦下，且日志仍按 "rUbFactor == 0" 打印，掩盖真实成因。与 RAR 模板
    // 同口径在这里显式拦下并交回框架（GRAPH_PARAM_INVALID 即"换下一个模板"的信号）。
    OP_CHECK_IF(ubSizeCanUse <= 0,
                OP_LOGI(context_->GetNodeName(),
                        "BatchNormExt2BlockSplitRTiling ubSizeCanUse %ld is not positive, expected > 0.", ubSizeCanUse),
                return ge::GRAPH_PARAM_INVALID);
    int64_t rUbFactor = Ops::Base::FloorDiv(ubSizeCanUse, aAlignSize * (inOutNodeNum + TBUF_NODE_NUM));
    rUbFactor = std::min(rUbFactor, batchNormTilingData.get_patternR());
    rUbFactor = Ops::Base::FloorAlign(rUbFactor, RA_BINARY_ADD_THRESHOLD);
    OP_CHECK_IF(rUbFactor == 0, OP_LOGI(context_->GetNodeName(), "BatchNormExt2BlockSplitRTiling rUbFactor == 0"),
                return ge::GRAPH_PARAM_INVALID);
    int64_t rGroups = Ops::Base::FloorDiv(batchNormTilingData.get_patternR(), rUbFactor);
    usedCoreNums_ = std::min(rGroups, static_cast<int64_t>(aicoreParams_.blockDim));
    int64_t tBufUbFactor = std::max(rUbFactor, usedCoreNums_);
    // LastFinalize tbuf无法复用，重新计算rFactor
    while (((rUbFactor * inOutNodeNum + tBufUbFactor * TBUF_NODE_NUM) * aAlignSize > ubSizeCanUse)) {
        rUbFactor -= RA_BINARY_ADD_THRESHOLD;
        rUbFactor = std::min(rUbFactor, batchNormTilingData.get_patternR());
        rUbFactor = Ops::Base::FloorAlign(rUbFactor, RA_BINARY_ADD_THRESHOLD);
        rGroups = Ops::Base::FloorDiv(batchNormTilingData.get_patternR(), rUbFactor);
        usedCoreNums_ = std::min(rGroups, static_cast<int64_t>(aicoreParams_.blockDim));
        tBufUbFactor = std::max(rUbFactor, usedCoreNums_);
    }
    OP_CHECK_IF(rUbFactor <= 0,
                OP_LOGI(context_->GetNodeName(),
                        "BatchNormExt2BlockSplitRTiling rUbFactor is %ld, try the next tiling template", rUbFactor),
                return ge::GRAPH_PARAM_INVALID);
    int64_t formerCoreBlockFactor = Ops::Base::CeilDiv(rGroups, usedCoreNums_);
    int64_t tailCoreBlockFactor = formerCoreBlockFactor - 1;
    int64_t tailCoreNums = formerCoreBlockFactor * usedCoreNums_ - rGroups;
    int64_t formerCoreNums = usedCoreNums_ - tailCoreNums;
    int64_t tailR = batchNormTilingData.get_patternR() - rGroups * rUbFactor;
    int64_t binaryAddQuotient = FindBinaryQuotient(rUbFactor);
    int64_t binaryAddNum = binaryAddQuotient / RA_BINARY_ADD_THRESHOLD;
    int64_t binaryAddK = 0;
    int64_t binaryAddLast = 0;
    auto res0 = BinaryAddTiling(binaryAddNum, binaryAddK, binaryAddLast);
    int64_t lastBinaryAddQuotient = FindBinaryQuotient(usedCoreNums_);
    int64_t lastBinaryAddK = 0;
    int64_t lastBinaryAddLast = 0;
    auto res1 = BinaryAddTiling(lastBinaryAddQuotient, lastBinaryAddK, lastBinaryAddLast);
    OP_CHECK_IF(res0 == false || res1 == false,
                OP_LOGI(context_->GetNodeName(), "BatchNormExt2BlockSplitRTiling BinaryAddTiling param invalid"),
                return ge::GRAPH_PARAM_INVALID);
    batchNormTilingData.set_tBufUbFactor(tBufUbFactor);
    batchNormTilingData.set_rUbFactor(rUbFactor);
    batchNormTilingData.set_formerCoreBlockFactor(formerCoreBlockFactor);
    batchNormTilingData.set_tailCoreBlockFactor(tailCoreBlockFactor);
    batchNormTilingData.set_formerCoreNums(formerCoreNums);
    batchNormTilingData.set_tailCoreNums(tailCoreNums);
    batchNormTilingData.set_tailR(tailR);
    batchNormTilingData.set_binaryAddQuotient(binaryAddQuotient);
    batchNormTilingData.set_binaryAddK(binaryAddK);
    batchNormTilingData.set_binaryAddLast(binaryAddLast);
    batchNormTilingData.set_lastBinaryAddQuotient(lastBinaryAddQuotient);
    batchNormTilingData.set_lastBinaryAddK(lastBinaryAddK);
    batchNormTilingData.set_lastBinaryAddLast(lastBinaryAddLast);

    batchNormTilingData.set_useRunningMeanVar(useRunningMeanVar_);

    return ge::GRAPH_SUCCESS;
}

uint64_t BatchNormExt2BlockSplitRTiling::GetTilingKey() const { return TILINGKEY_BLOCK_SPLIT_R; }

ge::graphStatus BatchNormExt2BlockSplitRTiling::PostTiling()
{
    context_->SetBlockDim(usedCoreNums_);
    size_t* currentWorkspace = context_->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context_, currentWorkspace);
    currentWorkspace[0] = WSP_RESERVED_SIZE + usedCoreNums_ * MEAN_AND_VAR_NODE_NUM *
                                                  batchNormTilingData.get_patternAAlign() * FLOAT32_BYTES;
    auto rawTilingData = context_->GetRawTilingData();
    OP_CHECK_IF(batchNormTilingData.GetDataSize() > rawTilingData->GetCapacity(),
                OP_LOGE(context_->GetNodeName(), "actual tiling data size %zu > context tiling data size %zu",
                        batchNormTilingData.GetDataSize(), rawTilingData->GetCapacity()),
                return ge::GRAPH_FAILED);
    batchNormTilingData.SaveToBuffer(rawTilingData->GetData(), rawTilingData->GetCapacity());
    rawTilingData->SetDataSize(batchNormTilingData.GetDataSize());
    uint32_t batch_mode = 1U;
    auto ret = context_->SetScheduleMode(batch_mode);

    return ret;
}

REGISTER_OPS_TILING_TEMPLATE(BatchNormExt2, BatchNormExt2BlockSplitRTiling, 12000);
} // namespace optiling
