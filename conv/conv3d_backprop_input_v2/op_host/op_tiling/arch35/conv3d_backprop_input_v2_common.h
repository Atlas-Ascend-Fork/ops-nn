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
 * \file conv3d_backprop_input_v2_common.h
 * \brief
 */
#ifndef CONV3D_BACKPROP_INPUT_V2_COMMON_H
#define CONV3D_BACKPROP_INPUT_V2_COMMON_H

#include <cstdint>

namespace Ops {
namespace NN {
namespace Conv {

constexpr uint32_t HIF8_DATA_SIZE = 1;
constexpr uint32_t C04_COUT_SIZE = 4;
constexpr int32_t ONE_BLOCK_SIZE = 32;
constexpr uint32_t BYTE_BLOCK = 32;
constexpr uint64_t TWO = 2;
constexpr uint32_t TWO_U32 = 2;
constexpr uint32_t THREE_U32 = 3;
constexpr uint32_t FOUR_U32 = 4;
constexpr uint64_t ONE_U64 = 1;
constexpr uint32_t ONE_U32 = 1;
constexpr int32_t ONE_S32 = 1;
constexpr uint64_t BYTE_64 = 64;
constexpr uint32_t MAX_BASE_MN = 1024;
constexpr uint32_t MAX_BASE_MN_A16W8 = 512;
constexpr uint32_t HUGE_M_MIN_BLOCK_PER_CORE = 8; // 海量M判定: baseM=512 时每核至少保留的 M 块数
// KernelSplit(SPLIT_HW) M方向细分准入: 比较 batch×D×G 并行度上限, 达到或超过该值时不细分 M 基本块。
// batch×D×G = batchDepth*groupCnt(其中 batchDepth=batch_n*d、groupCnt=real_g), 该值较大时细分会使
// baseM 被压到极低导致块数膨胀、性能劣化。
constexpr uint64_t KERNEL_SPLIT_M_SPLIT_BATCH_GROUP_LIMIT = 4;
// 内积模板跨核负载均衡(仅 A6/Ascend960 生效): 空闲块占比阈值(分母)。
// 1x1/小kernel 触发阈值为 5%(1/20), 较大kernel 为 10%(1/10);
// 采纳候选时要求空闲占比 <= 5%(利用率 >= 95%, 1/20); 有效块数不足核数一半时放宽到 <= 10%(利用率 >= 90%,
// 见 N_BALANCE_ACCEPT_IDLE_DENOM_LOW_UTIL)。A5/Ascend950 按版本隔离跳过该逻辑。
constexpr uint32_t N_BALANCE_TRIGGER_IDLE_DENOM_1X1 = 20;
constexpr uint32_t N_BALANCE_TRIGGER_IDLE_DENOM_GENERAL = 10;
constexpr uint32_t N_BALANCE_ACCEPT_IDLE_DENOM = 20;
// 当前严重欠利用(totalCnt不足核数一半)时, 放宽采纳条件为利用率>=90%(1/10), 以tile粒度换核利用率
constexpr uint32_t N_BALANCE_ACCEPT_IDLE_DENOM_LOW_UTIL = 10;
constexpr uint32_t BASIC_BLOCK_SIZE_512 = 512;
constexpr uint32_t BASIC_BLOCK_SIZE_256 = 256;
constexpr uint32_t BASIC_BLOCK_SIZE_128 = 128;
constexpr uint32_t BASIC_BLOCK_SIZE_64 = 64;
constexpr uint32_t BASIC_BLOCK_SIZE_32 = 32;

constexpr uint32_t BASIC_BLOCK_SIZE_16 = 16;
constexpr uint32_t TOTAL_CNT_LOWER_RATIO = 10;
constexpr uint32_t TOTAL_CNT_UPPER_RATIO = 45;

constexpr uint32_t B2_TRANSPOSE_AND_REVERSE = 1;
constexpr uint32_t B2_REVERSE_ONLY = 2;
constexpr uint32_t B2_NO_TRANSPOSE_NO_REVERSE = 0;

struct L0TilingParams {
    uint8_t al0Pbuffer = 1;
    uint8_t bl0Pbuffer = 1;
    uint8_t cl0Pbuffer = 1;
    uint32_t baseM = 16;
    uint32_t baseK = 16;
    uint32_t baseN = 16;
    uint32_t singleCoreCin = 16; // 每个核实际处理的 Cin 数量，不会随 baseN shrink 改变
};

struct L1TilingParams {
    uint8_t al1Pbuffer = 1;
    uint8_t bl1Pbuffer = 1;
    uint32_t stepKa = 1;
    uint32_t stepKb = 1;
    uint8_t iterateOrder = 1;
    uint8_t isBiasFullLoad = 0;
};

struct CoreTilingParams {
    uint32_t singleCoreDin = 1;
    uint64_t singleCoreM = 1;
    uint32_t singleCoreCout = 16;
    uint64_t singleCoreCin = 16;
};

struct TilingRunInfo {
    uint64_t mValue = 0;
    uint64_t kValue = 0;
    uint64_t nValue = 0;
    uint64_t lenHkWkC0 = 0;
    bool enableC04Flag = false;
    bool enableFullLoadTiling = false;
    uint32_t m0 = 16;
    uint32_t n0 = 16;
    uint32_t k0 = 16;
    bool enableVecTransFlag = false;
    bool enableSplitKernelFlag = false;
    uint8_t tilingHkWkMode = 0;
    uint64_t kSegment = 0;
    uint64_t kSegmentTail = 0;
    uint64_t kValueSegment = 0;
    bool enableSplitK = false;
    bool useUbAccumForSplitK = false;
    bool enableSmallKernel = false;
};

struct PlatformInfo {
    uint64_t l0_ab_size = 0;
    uint64_t l0_c_size = 0;
    uint64_t l1_size = 0;
    uint64_t ub_size = 0;
};

} // namespace Conv
} // namespace NN
} // namespace Ops

#endif // CONV3D_BACKPROP_INPUT_V2_COMMON_H
