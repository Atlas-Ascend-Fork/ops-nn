/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef FUSED_MULTI_CONV2D_COMMON_H
#define FUSED_MULTI_CONV2D_COMMON_H

#include "fused_multi_conv2d_tensorutils.h"
#include "fused_multi_conv2d_geometry.h"

namespace FusedMultiConv2d {

namespace S = FusedMultiConv2dShape;

// ==== 事件编号与 unit flag 常量（各方向硬上限 8 个；landed/ring 场景执行器共用）====

constexpr int EVID_L1FREE0 = 0, EVID_L1FREE1 = 1, EVID_MTE2LAUNCH = 2, EVID_WFREE_A = 3, EVID_WFREE_B = 4;
constexpr int EVID_L1READY0 = 0, EVID_W1L1READY = 1, EVID_L1READY1_A = 2, EVID_L1READY1_B = 3, EVID_L1READYW2 = 7,
              EVID_WREADY_A = 4, EVID_WREADY_B = 5, EVID_W1READY = 6;

constexpr int EVID_BAND_COMPUTE_DONE = 0, EVID_L0FREE1_A = 1, EVID_L0FREE1_B = 2, EVID_L0BFREE = 3, EVID_L0BFREE_B = 4;
constexpr int EVID_L0READY0 = 0, EVID_L0READY1_A = 1, EVID_L0READY1_B = 2, EVID_L0BREADY = 3, EVID_L0BREADY_B = 4;

constexpr int EVID_FIXFREE = 0, EVID_FIXFREE_B = 1, EVID_FIXREADY = 0, EVID_FIXREADY_B = 1;

// unit flag 模式（与 conv/common/op_kernel/arch35/conv_util.h 取值一致）：MMAD 声明 L0C 可写、
// Fixpipe 声明可读；WITH_FLIP 在完成时翻转读写状态。K 循环内每个 MMAD 带 ENABLE_ONLY、
// 末个 MMAD 带 WITH_FLIP，Fixpipe 带 WITH_FLIP——FIX 指令提前入队预热，硬件仅在访问 L0C
// 时同步末个 MMAD 的翻转（conv2d_v2 small_kernel 同款；翻转在读完成时发生，后续搬运可
// 与下一块的 MMAD 并行）。
constexpr uint8_t UNIT_FLAG_DISABLE = 0;
constexpr uint8_t UNIT_FLAG_ENABLE_ONLY = 2;
constexpr uint8_t UNIT_FLAG_ENABLE_WITH_FLIP = 3;
constexpr int EVID_MIDFREE = 0, EVID_MIDREADY = 0;

constexpr int EVID_MAX_PER_KIND = 8;

// 搬入输入窗口；inputL1/inputGlobal 为目标/源，batchOffset 为批次起点，currentBand 为窗口，
// inputHeight/inputWidth 为原图尺寸，channelBlock 为通道分形，channelBegin/channelCount 为通道范围。
template <typename T>
__aicore__ inline void LoadFmChannels(LocalTensor<T> inputL1, GlobalTensor<T> inputGlobal, int batchOffset,
                                      const S::BandLite& currentBand, int inputHeight, int inputWidth, int channelBlock,
                                      int channelBegin, int channelCount)
{
    if (channelCount <= 0) {
        return;
    }
    const int windowPositions = currentBand.xRows * currentBand.wIn;
    const int destinationChannelOffset = channelBegin / channelBlock * windowPositions * channelBlock;
    const int sourceChannelOffset = batchOffset + channelBegin * inputHeight * inputWidth;
    if (currentBand.wIn == inputWidth) {
        GM2L1_DN2NZ(inputL1[destinationChannelOffset],
                    inputGlobal[sourceChannelOffset + currentBand.xRow0 * inputWidth], channelCount,
                    currentBand.xRows * inputWidth, inputHeight * inputWidth, windowPositions);
        return;
    }
    for (int rowIndex = 0; rowIndex < currentBand.xRows; ++rowIndex) {
        GM2L1_DN2NZ(inputL1[destinationChannelOffset + rowIndex * currentBand.wIn * channelBlock],
                    inputGlobal[sourceChannelOffset + (currentBand.xRow0 + rowIndex) * inputWidth + currentBand.xCol0],
                    channelCount, currentBand.wIn, inputHeight * inputWidth, windowPositions);
    }
}

// 搬入整宽窗口中的连续行；inputL1/inputGlobal 为目标/源，batchOffset 为批次起点，band 为完整窗口，
// inputHeight/inputWidth/channelBlock/channelCount 为输入尺寸，rowBegin/rowCount 为窗口内行范围。
template <typename T>
__aicore__ inline void LoadFmRows(LocalTensor<T> inputL1, GlobalTensor<T> inputGlobal, int batchOffset,
                                  const S::BandLite& band, int inputHeight, int inputWidth, int channelBlock,
                                  int channelCount, int rowBegin, int rowCount)
{
    if (rowCount <= 0) {
        return;
    }
    GM2L1_DN2NZ(inputL1[rowBegin * inputWidth * channelBlock],
                inputGlobal[batchOffset + (band.xRow0 + rowBegin) * inputWidth], channelCount, rowCount * inputWidth,
                inputHeight * inputWidth, band.xRows * inputWidth);
}

// 推进到下一输出块；rowBandCount/columnSegmentCount 为行带/列段数，batchIndex/rowBandIndex/columnSegmentIndex
// 为原地更新的批次/行带/列段索引。
__aicore__ inline void AdvanceChunk(int rowBandCount, int columnSegmentCount, int& batchIndex, int& rowBandIndex,
                                    int& columnSegmentIndex)
{
    if (++columnSegmentIndex == columnSegmentCount) {
        columnSegmentIndex = 0;
        if (++rowBandIndex == rowBandCount) {
            rowBandIndex = 0;
            ++batchIndex;
        }
    }
}

} // namespace FusedMultiConv2d

#endif
