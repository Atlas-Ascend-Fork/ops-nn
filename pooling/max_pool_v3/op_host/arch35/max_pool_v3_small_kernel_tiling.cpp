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
 * \file max_pool_v3_small_kernel_tiling.cpp
 * \brief
 */
#include "max_pool_v3_small_kernel_tiling.h"

namespace optiling {
static constexpr int64_t UB_RESVERVED_SIZE = 512;
static constexpr uint64_t NO_PADDING_TILING_KEY = 300001;
static constexpr uint64_t PADDING_TILING_KEY = 300002;
static constexpr int64_t DOUBLE_BUFFER = 2;
static constexpr int64_t DIGIT_TWO = 2;
static constexpr int64_t MIN_BLOCK_BYTES = 512;
static constexpr int64_t MAX_INPUT_ELEMENTS = std::numeric_limits<uint16_t>::max();
static constexpr int64_t GATHER_SINGLE_ROW = 0;
static constexpr int64_t GATHER_MULTI_ROW = 1;
static constexpr int64_t GATHER_MULTI_BATCH = 2;
static constexpr int64_t GATHER_SINGLE_KERNEL = 3;
static constexpr int64_t SPLIT_COLS = 1;
static constexpr int64_t SPLIT_ROWS = 2;
static constexpr int64_t SPLIT_BATCHS = 3;

static constexpr int64_t SCATTER_SINGLE_ROW = 0;
static constexpr int64_t SCATTER_MULTI_ROW = 1;
static constexpr int64_t COPY_SINGLE_ROW = 2;
static constexpr int64_t SCATTER_THREHOLD = 4;
static constexpr int64_t BLOCK_SPLIT_THREHOLD = 4096;
static constexpr int64_t B16 = 2;
static constexpr int64_t B64 = 8;
static constexpr int64_t B32 = 4;
static constexpr int64_t B8 = 1;
static constexpr int64_t SINGLE_KERNEL_MAX_REG_NUM = 16;
static constexpr int64_t GATHER_SINGLE_KERNEL_THREHOLD = 4;
// ---- 5162 (arch51) Gather-DMA 契约/阈值常量（与 kernel arch51 dma.h/s1.h 成对同值，分属不同 TU 须手工同步）----
static constexpr int64_t GATHER_DMA_MODE = 4;          // gatherMode 值：5162 行级 span 路径
static constexpr int64_t GATHER_DMA_CHUNK_RL = 8;      // chunk 行数（dma.h CHUNK_RL 成对同值）
static constexpr int64_t GATHER_DMA_TABLE_CNT_PAD = 2; // pad offset 表份数（dma.h TABLE_CNT 同义）
static constexpr int64_t GATHER_DMA_BUF_NUM = 2;       // gather 双缓冲数（dma.h 同名同值）
static constexpr int64_t GATHER_DMA_PHASE_NUM = 2; // DINTLV 双相槽宽因子：槽长 = 2×组输出（dma.h 同名同值）
static constexpr int64_t GATHER_DMA_STRIDE_W = 2;             // sW 契约值（DINTLV 相位对齐假设）
static constexpr int64_t GATHER_DMA_TAP_MIN = 2;              // tap（kH×kW）下限
static constexpr int64_t GATHER_DMA_MIN_W_IN = 3;             // 输入行宽下限（s1.h S1_MIN_W_IN 成对同值）
static constexpr int64_t GATHER_DMA_EDGE_COLS = 2;            // 首窗图像内列数下限（dma.h 成对同值）
static constexpr int64_t GATHER_DMA_MIN_OUT_ELEMS_B8 = 2048;  // b8 输出规模下限
static constexpr int64_t GATHER_DMA_MIN_OUT_ELEMS_B16 = 4096; // b16 输出规模下限

void MaxPoolV3SmallKernelTiling::InitializationVars()
{
    isPadding_ = false;
    if (inputData.pad[TOP_PAD_INDEX] != 0 || inputData.pad[BOTTOM_PAD_INDEX] != 0 ||
        inputData.pad[LEFT_PAD_INDEX] != 0 || inputData.pad[RIGHT_PAD_INDEX] != 0) {
        isPadding_ = true;
    }
    if (inputData.ceilMode && isPadding_ == false) {
        if (((inputData.outShape[W_DIM] - 1) * inputData.stride[W_DIM] + inputData.kernelSize[W_DIM]) >
                inputData.inputShape[W_DIM] ||
            ((inputData.outShape[H_DIM] - 1) * inputData.stride[H_DIM] + inputData.kernelSize[H_DIM]) >
                inputData.inputShape[H_DIM]) {
            isPadding_ = true;
        }
    }
    if (dtypeSize == B8 || dtypeSize == B16) {
        // b8, b16使用uint16索引
        maxGatherScatterElm_ = Ops::Base::GetVRegSize(context_) / B16;
    } else if (dtypeSize == B32 || dtypeSize == B64) {
        // b32, b64 使用uint32索引
        maxGatherScatterElm_ = Ops::Base::GetVRegSize(context_) / B32;
    } else {
        maxGatherScatterElm_ = Ops::Base::GetVRegSize(context_) / dtypeSize;
    }
    indiceUbSize_ = Ops::Base::CeilDiv(inputData.kernelSize[H_DIM] * inputData.kernelSize[W_DIM],
                                       maxGatherScatterElm_) *
                    Ops::Base::GetVRegSize(context_);
    availableUb_ = static_cast<int64_t>(ubSize - UB_RESVERVED_SIZE - indiceUbSize_) / dtypeSize;
    oneBlockNum_ = Ops::Base::GetUbBlockSize(context_) / dtypeSize;
    // 并发度
    paraNum_ = Ops::Base::GetVRegSize(context_) / DIGIT_TWO / dtypeSize;
}

bool MaxPoolV3SmallKernelTiling::IsCapable()
{
    // Only the big kernel handles windows with no input elements.
    if (inputData.inputFormat != ge::Format::FORMAT_NCHW || HasFullPadding()) {
        return false;
    }
    if (inputData.batches * inputData.outShape[W_DIM] * inputData.outShape[H_DIM] < coreNum) {
        return false;
    }
    InitializationVars();
    // A single window must fit the gather index range even after row alignment.
    const int64_t alignedKernelW = Ops::Base::CeilAlign(inputData.kernelSize[W_DIM], oneBlockNum_);
    if (alignedKernelW <= 0 || inputData.kernelSize[H_DIM] > MAX_INPUT_ELEMENTS / alignedKernelW) {
        return false;
    }
    if (IsBufferCapable()) {
        return true;
    }
    return false;
}

uint64_t MaxPoolV3SmallKernelTiling::GetTilingKey() const
{
    uint64_t tilingKey = NO_PADDING_TILING_KEY;
    if (isPadding_) {
        tilingKey = PADDING_TILING_KEY;
    }
    return tilingKey;
}

int64_t MaxPoolV3SmallKernelTiling::CalcBufferSize(int64_t inRows, int64_t inCols, int64_t outRows, int64_t outCols,
                                                   bool isPadding)
{
    int64_t tmpInDataBufferSize = inRows * Ops::Base::CeilAlign(inCols, oneBlockNum_);
    int64_t tmpOutDataBufferSize = Ops::Base::CeilAlign(outRows * outCols, oneBlockNum_);
    int64_t tmpTotalBufferSize = (tmpInDataBufferSize + tmpOutDataBufferSize) * DOUBLE_BUFFER;
    if (isPadding) {
        tmpTotalBufferSize += tmpInDataBufferSize;
    }
    return tmpTotalBufferSize;
}

bool MaxPoolV3SmallKernelTiling::IsBufferCapable()
{
    int64_t maxInCols = std::max(
        (inputData.outShape[W_DIM] - 1) * inputData.stride[W_DIM] + inputData.kernelSize[W_DIM],
        inputData.inputShape[W_DIM] + inputData.pad[LEFT_PAD_INDEX] + inputData.pad[RIGHT_PAD_INDEX]);
    int64_t maxInRows = std::max(
        (inputData.outShape[H_DIM] - 1) * inputData.stride[H_DIM] + inputData.kernelSize[H_DIM],
        inputData.inputShape[H_DIM] + inputData.pad[TOP_PAD_INDEX] + inputData.pad[BOTTOM_PAD_INDEX]);
    maxInCols = Ops::Base::CeilAlign(maxInCols, oneBlockNum_);
    int64_t oneBatchBuffer = CalcBufferSize(maxInRows, maxInCols, inputData.outShape[H_DIM], inputData.outShape[W_DIM],
                                            isPadding_);
    if (oneBatchBuffer < availableUb_ &&
        ((availableUb_ / oneBatchBuffer * inputData.outShape[W_DIM] * inputData.outShape[H_DIM]) >= paraNum_)) {
        return true;
    }
    int64_t minCols = inputData.kernelSize[W_DIM];
    int64_t minRows = inputData.kernelSize[H_DIM];
    int64_t minOutCols = 1;
    int64_t minOutRows = 1;
    if (inputData.outShape[W_DIM] > paraNum_) {
        minCols = (paraNum_ - 1) * inputData.stride[W_DIM] + inputData.kernelSize[W_DIM];
        minOutCols = paraNum_;
    } else {
        minCols = (inputData.outShape[W_DIM] - 1) * inputData.stride[W_DIM] + inputData.kernelSize[W_DIM];
        minRows = (paraNum_ / inputData.outShape[W_DIM] - 1) * inputData.stride[H_DIM] + inputData.kernelSize[H_DIM];
        minOutRows = paraNum_ / inputData.outShape[W_DIM];
        minOutCols = inputData.outShape[W_DIM];
    }
    minCols = Ops::Base::CeilAlign(minCols, oneBlockNum_);
    // 输出使用compact模式， 无需col对齐
    int64_t tmpTotalBufferSize = CalcBufferSize(minRows, minCols, minOutRows, minOutCols, isPadding_);

    return tmpTotalBufferSize <= availableUb_;
}

void MaxPoolV3SmallKernelTiling::CalcSplitMaxRows(int64_t maxInCols)
{
    int64_t outRowsLower = 1;
    int64_t outRowsUpper = inputData.outShape[H_DIM];
    while (outRowsLower < outRowsUpper) {
        int64_t outRowsMid = (outRowsLower + outRowsUpper + 1) / DIGIT_TWO;
        int64_t inRowsMid = (outRowsMid - 1) * inputData.stride[H_DIM] + inputData.kernelSize[H_DIM];
        int64_t midBuffer = CalcBufferSize(inRowsMid, maxInCols, outRowsMid, inputData.outShape[W_DIM], isPadding_);
        if (midBuffer <= availableUb_) {
            outRowsLower = outRowsMid;
        } else {
            outRowsUpper = outRowsMid - 1;
        }
    }
    outUbFactorW_ = inputData.outShape[W_DIM];
    outUbFactorH_ = outRowsLower;
    int64_t inputUbRows = (outRowsLower - 1) * inputData.stride[H_DIM] + inputData.kernelSize[H_DIM];
    int64_t inputBufferSize = inputUbRows * Ops::Base::CeilAlign(maxInCols, oneBlockNum_);
    if (inputBufferSize > MAX_INPUT_ELEMENTS) {
        int64_t tmpInRows = MAX_INPUT_ELEMENTS / Ops::Base::CeilAlign(maxInCols, oneBlockNum_);
        outUbFactorH_ = std::min((tmpInRows - inputData.kernelSize[H_DIM]) / inputData.stride[H_DIM] + 1,
                                 inputData.outShape[H_DIM]);
    }
    if (outUbFactorH_ <= 0) {
        OP_LOGE(context_, "MaxPool outUbFactorH_ is %ld, must be greater than 0.", outUbFactorH_);
        return;
    }
    ubFactorN_ = 1;
    nLoop_ = inputData.batches;
    hLoop_ = (inputData.outShape[H_DIM] + outUbFactorH_ - 1) / outUbFactorH_;
    wLoop_ = 1;
    splitMode_ = SPLIT_ROWS;
}

void MaxPoolV3SmallKernelTiling::CalcSplitMaxCols(int64_t minInRows)
{
    if (minInRows <= 0) {
        OP_LOGE(context_, "MaxPool minInRows is %ld, must be greater than 0.", minInRows);
        return;
    }
    int64_t outColsLower = 1;
    int64_t outColsUpper = inputData.outShape[W_DIM];
    while (outColsLower < outColsUpper) {
        int64_t outColsMid = (outColsLower + outColsUpper + 1) / DIGIT_TWO;
        int64_t inColsMid = (outColsMid - 1) * inputData.stride[W_DIM] + inputData.kernelSize[W_DIM];
        int64_t midBuffer = CalcBufferSize(minInRows, inColsMid, 1, outColsMid, isPadding_);
        if (midBuffer <= availableUb_) {
            outColsLower = outColsMid;
        } else {
            outColsUpper = outColsMid - 1;
        }
    }
    outUbFactorW_ = outColsLower;

    int64_t curInCols = (outUbFactorW_ - 1) * inputData.stride[W_DIM] + inputData.kernelSize[W_DIM];
    int64_t inputBufferSize = minInRows * Ops::Base::CeilAlign(curInCols, oneBlockNum_);
    if (inputBufferSize > MAX_INPUT_ELEMENTS) {
        int64_t tmpInCols = Ops::Base::FloorAlign(MAX_INPUT_ELEMENTS / minInRows, oneBlockNum_);
        outUbFactorW_ = std::min((tmpInCols - inputData.kernelSize[W_DIM]) / inputData.stride[W_DIM] + 1,
                                 inputData.outShape[W_DIM]);
    }
    if (outUbFactorW_ <= 0) {
        OP_LOGE(context_, "MaxPool outUbFactorW_ is %ld, must be greater than 0.", outUbFactorW_);
        return;
    }
    ubFactorN_ = 1;
    outUbFactorH_ = 1;
    nLoop_ = inputData.batches;
    hLoop_ = inputData.outShape[H_DIM];
    wLoop_ = (inputData.outShape[W_DIM] + outUbFactorW_ - 1) / outUbFactorW_;
    splitMode_ = SPLIT_COLS;
}

void MaxPoolV3SmallKernelTiling::CalcSplitMaxBatch(int64_t oneBacthBuffer, int64_t oneBatchInputSize)
{
    if (oneBatchInputSize <= 0 || oneBacthBuffer <= 0) {
        OP_LOGW(context_, "MaxPool oneBatchInputSize is %ld, oneBatchBuffer is %ld", oneBatchInputSize, oneBacthBuffer);
        nLoop_ = ubFactorN_;
        hLoop_ = 1;
        wLoop_ = 1;
        return;
    }
    outUbFactorH_ = inputData.outShape[H_DIM];
    outUbFactorW_ = inputData.outShape[W_DIM];
    ubFactorN_ = std::min(inputData.batches, availableUb_ / oneBacthBuffer);
    int64_t inputBufferSize = ubFactorN_ * oneBatchInputSize;
    if (inputBufferSize > MAX_INPUT_ELEMENTS) {
        ubFactorN_ = MAX_INPUT_ELEMENTS / oneBatchInputSize;
    }
    nLoop_ = (inputData.batches + ubFactorN_ - 1) / ubFactorN_;
    hLoop_ = 1;
    wLoop_ = 1;
    splitMode_ = SPLIT_BATCHS;
}

void MaxPoolV3SmallKernelTiling::DoUBTilingSingle()
{
    int64_t maxInCols = std::max(
        (inputData.outShape[W_DIM] - 1) * inputData.stride[W_DIM] + inputData.kernelSize[W_DIM],
        inputData.inputShape[W_DIM] + inputData.pad[LEFT_PAD_INDEX] + inputData.pad[RIGHT_PAD_INDEX]);
    int64_t maxInRows = std::max(
        (inputData.outShape[H_DIM] - 1) * inputData.stride[H_DIM] + inputData.kernelSize[H_DIM],
        inputData.inputShape[H_DIM] + inputData.pad[TOP_PAD_INDEX] + inputData.pad[BOTTOM_PAD_INDEX]);
    maxInCols = Ops::Base::CeilAlign(maxInCols, oneBlockNum_);
    int64_t minInRows = inputData.kernelSize[H_DIM];
    int64_t oneBacthBuffer = CalcBufferSize(maxInRows, maxInCols, inputData.outShape[H_DIM], inputData.outShape[W_DIM],
                                            isPadding_);
    int64_t oneRowsBuffer = CalcBufferSize(minInRows, maxInCols, 1, inputData.outShape[W_DIM], isPadding_);
    if (oneBacthBuffer <= 0 || oneRowsBuffer <= 0 ||
        inputData.batches * inputData.outShape[W_DIM] * inputData.outShape[H_DIM] <= 0) {
        nLoop_ = 0;
        hLoop_ = 0;
        wLoop_ = 0;
        isZero_ = true;
        return;
    }
    // h*w全载
    int64_t oneBatchInputSize = maxInRows * Ops::Base::CeilAlign(maxInCols, oneBlockNum_);
    if (oneBacthBuffer <= availableUb_ && oneBatchInputSize <= MAX_INPUT_ELEMENTS) {
        CalcSplitMaxBatch(oneBacthBuffer, oneBatchInputSize);
        return;
    }
    // w全载
    if (oneRowsBuffer <= availableUb_ && minInRows * maxInCols <= MAX_INPUT_ELEMENTS) {
        CalcSplitMaxRows(maxInCols);
        return;
    }
    // w不全载
    CalcSplitMaxCols(minInRows);
}

void MaxPoolV3SmallKernelTiling::DoUBTiling()
{
    int64_t ubStep = BLOCK_SPLIT_THREHOLD / dtypeSize;
    do {
        DoUBTilingSingle();
        if (nLoop_ * hLoop_ * wLoop_ >= coreNum || isZero_) {
            break;
        }
        availableUb_ -= ubStep;
    } while (availableUb_ > ubStep);
}

void MaxPoolV3SmallKernelTiling::DoBlockTiling()
{
    int64_t totalLoop = nLoop_ * hLoop_ * wLoop_;
    blockFactor_ = totalLoop / coreNum;
    blockTail_ = totalLoop - blockFactor_ * coreNum;
    usedCoreNum_ = blockFactor_ == 0 ? blockTail_ : coreNum;

    int64_t inCols = (outUbFactorW_ - 1) * inputData.stride[W_DIM] + inputData.kernelSize[W_DIM];
    int64_t inRows = (outUbFactorH_ - 1) * inputData.stride[H_DIM] + inputData.kernelSize[H_DIM];
    if (splitMode_ == SPLIT_BATCHS) {
        inRows = std::max(inRows,
                          inputData.inputShape[H_DIM] + inputData.pad[TOP_PAD_INDEX] + inputData.pad[BOTTOM_PAD_INDEX]);
    }
    if (splitMode_ != SPLIT_COLS) {
        inCols = std::max(inCols,
                          inputData.inputShape[W_DIM] + inputData.pad[LEFT_PAD_INDEX] + inputData.pad[RIGHT_PAD_INDEX]);
    }
    inUbSize_ = ubFactorN_ * inRows * Ops::Base::CeilAlign(inCols, oneBlockNum_);
    outUbSize_ = ubFactorN_ * Ops::Base::CeilAlign(outUbFactorW_ * outUbFactorH_, oneBlockNum_);
    // 5162 nopad s1 专用（kernel S1HmaxElements 同式）；其他架构无 s1 路径，恒 0 无消费方
    hmaxUbAvail_ = 0;
    auto platformInfoPtr = context_->GetPlatformInfo();
    if (platformInfoPtr != nullptr &&
        platform_ascendc::PlatformAscendC(platformInfoPtr).GetCurNpuArch() == Ops::Base::DAV_5162) {
        hmaxUbAvail_ = availableUb_ - DOUBLE_BUFFER * (inUbSize_ + outUbSize_);
        if (hmaxUbAvail_ < 0) {
            hmaxUbAvail_ = 0;
        }
    }
    if (wLoop_ == 1 && inputData.inputShape[W_DIM] <= maxGatherScatterElm_) {
        onceCopyRow_ = std::min(maxGatherScatterElm_ / inputData.inputShape[W_DIM], inputData.inputShape[H_DIM]);
    }
}

// 5162 (arch51) Gather-DMA 门控
static bool DmaEligibleBasic(int64_t dtypeSize, const MaxPoolV3InputInfo& input)
{
    return (dtypeSize == B8 || dtypeSize == B16) && input.stride[W_DIM] == GATHER_DMA_STRIDE_W && !input.ceilMode &&
           !input.globalPooling;
}

static bool DmaEligibleGeometry(const MaxPoolV3InputInfo& input, int64_t wLoop, int64_t hLoop, bool isPadding)
{
    const int64_t kH = input.kernelSize[H_DIM];
    const int64_t kW = input.kernelSize[W_DIM];
    const int64_t sW = input.stride[W_DIM];
    const int64_t lPad = input.pad[LEFT_PAD_INDEX];
    const int64_t lastWinW = (input.outShape[W_DIM] - 1) * sW - lPad + kW;
    const int64_t lastWinH = (input.outShape[H_DIM] - 1) * input.stride[H_DIM] - input.pad[TOP_PAD_INDEX] + kH;
    return wLoop == 1 &&                // span 表按整图行规划
           !(isPadding && hLoop > 1) && // pad 表行钳位假设 tile 顶=图像顶
           input.pad[TOP_PAD_INDEX] < kH && input.pad[BOTTOM_PAD_INDEX] < kH && // 四边 pad<k
           input.pad[LEFT_PAD_INDEX] < kW && input.pad[RIGHT_PAD_INDEX] < kW &&
           kH * kW >= GATHER_DMA_TAP_MIN &&                                              // tap 总数上/下限
           lastWinW <= input.inputShape[W_DIM] && lastWinH <= input.inputShape[H_DIM] && // 末窗口右/下沿不越输入
           (lPad == 0 || (lPad <= sW && kW - lPad <= GATHER_DMA_EDGE_COLS)) &&           // 左边界 lane0 路径覆盖
           input.inputShape[W_DIM] >= GATHER_DMA_MIN_W_IN &&                             // 输入行宽下限
           (!isPadding ||
            input.pad[TOP_PAD_INDEX] <= GATHER_DMA_CHUNK_RL * input.stride[H_DIM]); // 表B基址回退不越过通道起点
}

static bool DmaEligibleResource(int64_t vregBytes, int64_t dtypeSize, bool isPadding, int64_t outUbFactorW,
                                int64_t outUbSize, int64_t availableUb, const MaxPoolV3InputInfo& input)
{
    const int64_t goElm = vregBytes / dtypeSize; // 每组输出数：b8=32 / b16=16（kernel outPerRound_ 同式）
    const int64_t slotBytes = GATHER_DMA_PHASE_NUM * goElm * dtypeSize; // 槽长恒 64B（2×VReg 宽）
    const int64_t kW = input.kernelSize[W_DIM];
    const int64_t kH = input.kernelSize[H_DIM];
    const int64_t lPad = input.pad[LEFT_PAD_INDEX];
    const int64_t sW = input.stride[W_DIM];
    const int64_t j0 = isPadding ? (lPad + sW - 1) / sW : 0;  // 首 tile 左 pad 输出数（kernel j0_ 同式）
    int64_t groups = (outUbFactorW - j0 + goElm - 1) / goElm; // 列组数（kernel groups_ 同式）
    if (groups == 0) {
        groups = 1; // kernel 0 兜底 1 同式
    }
    const int64_t spanMain = kH * (kW / GATHER_DMA_PHASE_NUM +
                                   kW % GATHER_DMA_PHASE_NUM); // 主通路每 (rl,g) span 数（kernel 同式）
    int64_t rowSpanSlots;
    if (isPadding) {
        const int64_t spanG0 = kH * (1 + (kW - 1) / GATHER_DMA_PHASE_NUM +
                                     (kW % GATHER_DMA_PHASE_NUM == 0 ? 1 : 0)); // g0 组左边界相位（kernel 同式）
        rowSpanSlots = spanG0 + (groups - 1) * spanMain;
    } else {
        rowSpanSlots = groups * spanMain;
    }
    const int64_t entriesPerUnit = GATHER_DMA_CHUNK_RL * rowSpanSlots; // 每 chunk 单元表项数（kernel Init 同式）
    const int64_t gatherUb = GATHER_DMA_BUF_NUM * entriesPerUnit * slotBytes;
    const int64_t tableCnt = isPadding ? GATHER_DMA_TABLE_CNT_PAD : 1; // pad 双表 A/B（kernel TABLE_CNT 同义）
    const int64_t tableBytes = tableCnt * entriesPerUnit * static_cast<int64_t>(sizeof(int32_t)); // offset 表 i32 字节
    const int64_t dmaUbNeed = gatherUb + tableBytes + DOUBLE_BUFFER * (outUbSize + goElm) * dtypeSize;
    const int64_t inputTotalBytes = static_cast<int64_t>(input.batches) * input.inputShape[H_DIM] *
                                    input.inputShape[W_DIM] * dtypeSize;
    return entriesPerUnit <= MAX_INPUT_ELEMENTS && dmaUbNeed <= availableUb * dtypeSize &&
           inputTotalBytes <= std::numeric_limits<int32_t>::max();
}

static bool DmaEligiblePerf(int64_t dtypeSize, const MaxPoolV3InputInfo& input)
{
    const int64_t minOutElems = (dtypeSize == B8) ? GATHER_DMA_MIN_OUT_ELEMS_B8 : GATHER_DMA_MIN_OUT_ELEMS_B16;
    const int64_t totalOutElems = input.batches * input.outShape[H_DIM] * input.outShape[W_DIM];
    return totalOutElems >= minOutElems;
}

void MaxPoolV3SmallKernelTiling::CalcGatherMode()
{
    int64_t max_reg_num = (dtypeSize == B64) ? SINGLE_KERNEL_MAX_REG_NUM / DIGIT_TWO : SINGLE_KERNEL_MAX_REG_NUM;
    int64_t kernelElm = inputData.kernelSize[H_DIM] * inputData.kernelSize[W_DIM];
    bool gatherSingleKernel = kernelElm >= maxGatherScatterElm_ / DIGIT_TWO &&
                              kernelElm <= max_reg_num * maxGatherScatterElm_;
    auto platformInfo = context_->GetPlatformInfo();
    if (platformInfo != nullptr) {
        auto ascendcPlatform = platform_ascendc::PlatformAscendC(platformInfo);
        if (ascendcPlatform.GetCurNpuArch() == Ops::Base::DAV_5162) {
            // 5162 Gather-DMA 门控：资格→几何→资源→性能四段（段序即求值序），任一不过回落 arch35。
            bool dmaEligible = DmaEligibleBasic(dtypeSize, inputData) &&
                               DmaEligibleGeometry(inputData, wLoop_, hLoop_, isPadding_) &&
                               DmaEligibleResource(Ops::Base::GetVRegSize(context_), dtypeSize, isPadding_,
                                                   outUbFactorW_, outUbSize_, availableUb_, inputData) &&
                               DmaEligiblePerf(dtypeSize, inputData);
            if (dmaEligible) {
                gatherMode_ = GATHER_DMA_MODE;
                return;
            }
            gatherSingleKernel = kernelElm > GATHER_SINGLE_KERNEL_THREHOLD * maxGatherScatterElm_ &&
                                 kernelElm <= max_reg_num * maxGatherScatterElm_;
        }
    }
    if (gatherSingleKernel) {
        gatherMode_ = GATHER_SINGLE_KERNEL;
    } else if (inputData.outShape[H_DIM] * inputData.outShape[W_DIM] <= maxGatherScatterElm_) {
        gatherMode_ = GATHER_MULTI_BATCH;
    } else if (inputData.outShape[W_DIM] <= maxGatherScatterElm_) {
        gatherMode_ = GATHER_MULTI_ROW;
    } else {
        gatherMode_ = GATHER_SINGLE_ROW;
    }
}

void MaxPoolV3SmallKernelTiling::CalcCopyMode()
{
    bool isArch5162 = false;
    auto platformInfo = context_->GetPlatformInfo();
    if (platformInfo != nullptr) {
        isArch5162 = platform_ascendc::PlatformAscendC(platformInfo).GetCurNpuArch() == Ops::Base::DAV_5162;
    }
    if (inputData.inputShape[W_DIM] <= maxGatherScatterElm_ && splitMode_ != SPLIT_COLS) {
        copyMode_ = SCATTER_MULTI_ROW;
    } else if (!isArch5162 && inputData.inputShape[W_DIM] <= SCATTER_THREHOLD * maxGatherScatterElm_) {
        copyMode_ = SCATTER_SINGLE_ROW;
    } else {
        copyMode_ = COPY_SINGLE_ROW;
    }
}

void MaxPoolV3SmallKernelTiling::SetTilingData()
{
    tilingData.set_hInDim(inputData.inputShape[H_DIM]);
    tilingData.set_wInDim(inputData.inputShape[W_DIM]);
    tilingData.set_nOutDim(inputData.batches);
    tilingData.set_hOutDim(inputData.outShape[H_DIM]);
    tilingData.set_wOutDim(inputData.outShape[W_DIM]);
    tilingData.set_kH(inputData.kernelSize[H_DIM]);
    tilingData.set_kW(inputData.kernelSize[W_DIM]);
    tilingData.set_sH(inputData.stride[H_DIM]);
    tilingData.set_sW(inputData.stride[W_DIM]);
    tilingData.set_tPad(inputData.pad[TOP_PAD_INDEX]);
    tilingData.set_lPad(inputData.pad[LEFT_PAD_INDEX]);
    tilingData.set_blockFactor(blockFactor_);
    tilingData.set_blockTail(blockTail_);
    tilingData.set_ubFactorN(ubFactorN_);
    tilingData.set_outUbFactorH(outUbFactorH_);
    tilingData.set_outUbFactorW(outUbFactorW_);
    tilingData.set_nLoop(nLoop_);
    tilingData.set_hLoop(hLoop_);
    tilingData.set_wLoop(wLoop_);
    tilingData.set_inUbSize(inUbSize_);
    tilingData.set_outUbSize(outUbSize_);
    tilingData.set_indiceUbSize(indiceUbSize_);
    tilingData.set_gatherMode(gatherMode_);
    tilingData.set_copyMode(copyMode_);
    tilingData.set_onceCopyRow(onceCopyRow_);
    tilingData.set_splitMode(splitMode_);
    tilingData.set_hmaxUbAvail(hmaxUbAvail_);
}

ge::graphStatus MaxPoolV3SmallKernelTiling::DoOpTiling()
{
    DoUBTiling();
    DoBlockTiling();
    CalcCopyMode();
    CalcGatherMode();
    SetTilingData();
    return ge::GRAPH_SUCCESS;
}

ge::graphStatus MaxPoolV3SmallKernelTiling::PostTiling()
{
    context_->SetBlockDim(usedCoreNum_);
    if (tilingData.GetDataSize() > context_->GetRawTilingData()->GetCapacity()) {
        return ge::GRAPH_FAILED;
    }

    tilingData.SaveToBuffer(context_->GetRawTilingData()->GetData(), context_->GetRawTilingData()->GetCapacity());
    context_->GetRawTilingData()->SetDataSize(tilingData.GetDataSize());
    return ge::GRAPH_SUCCESS;
}

void MaxPoolV3SmallKernelTiling::DumpTilingInfo()
{
    std::string str;
    str += " hInDim:" + std::to_string(tilingData.get_hInDim());
    str += " wInDim:" + std::to_string(tilingData.get_wInDim());
    str += " nOutDim:" + std::to_string(tilingData.get_nOutDim());
    str += " hOutDim:" + std::to_string(tilingData.get_hOutDim());
    str += " wOutDim:" + std::to_string(tilingData.get_wOutDim());
    str += " kH:" + std::to_string(tilingData.get_kH());
    str += " kW:" + std::to_string(tilingData.get_kW());
    str += " sH:" + std::to_string(tilingData.get_sH());
    str += " sW:" + std::to_string(tilingData.get_sW());
    str += " tPad:" + std::to_string(tilingData.get_tPad());
    str += " lPad:" + std::to_string(tilingData.get_lPad());
    str += " blockFactor:" + std::to_string(tilingData.get_blockFactor());
    str += " blockTail:" + std::to_string(tilingData.get_blockTail());
    str += " ubFactorN:" + std::to_string(tilingData.get_ubFactorN());
    str += " outUbFactorH:" + std::to_string(tilingData.get_outUbFactorH());
    str += " outUbFactorW:" + std::to_string(tilingData.get_outUbFactorW());
    str += " nLoop:" + std::to_string(tilingData.get_nLoop());
    str += " hLoop:" + std::to_string(tilingData.get_hLoop());
    str += " wLoop:" + std::to_string(tilingData.get_wLoop());
    str += " inUbSize:" + std::to_string(tilingData.get_inUbSize());
    str += " outUbSize:" + std::to_string(tilingData.get_outUbSize());
    str += " indiceUbSize:" + std::to_string(tilingData.get_indiceUbSize());
    str += " gatherMode:" + std::to_string(tilingData.get_gatherMode());
    str += " copyMode:" + std::to_string(tilingData.get_copyMode());
    str += " onceCopyRow:" + std::to_string(tilingData.get_onceCopyRow());
    str += " splitMode:" + std::to_string(tilingData.get_splitMode());
    str += " hmaxUbAvail:" + std::to_string(tilingData.get_hmaxUbAvail());
    OP_LOGI(context_->GetNodeName(), "%s", str.c_str());
}

REGISTER_OPS_TILING_TEMPLATE(MaxPoolV3, MaxPoolV3SmallKernelTiling, 0);
REGISTER_OPS_TILING_TEMPLATE(MaxPoolV2, MaxPoolV2SmallKernelTiling, 0);

} // namespace optiling
