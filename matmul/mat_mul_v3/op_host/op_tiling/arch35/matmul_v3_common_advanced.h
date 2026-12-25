/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file matmul_v3_common_advanced.h
 * \brief
 */
#pragma once

#include <cstdint>
#include "graph/types.h"
#include "../../../op_kernel/arch35/mat_mul_tiling_data.h"

namespace optiling {
namespace matmul_v3_advanced {
constexpr uint64_t L0A_SIZE_2 = 64 * 1024UL;
constexpr uint64_t MB_SIZE = 1024 * 1024UL;
constexpr uint64_t DB_SIZE = 2UL;
constexpr uint64_t DB_OFF_SIZE = 1UL;
constexpr uint64_t BASIC_BLOCK_SIZE_128 = 128UL;
constexpr uint64_t BASIC_BLOCK_SIZE_256 = 256UL;
constexpr uint64_t BASIC_BLOCK_SIZE_32 = 32UL;
constexpr uint64_t BASIC_BLOCK_SIZE_16 = 16UL;
constexpr uint64_t BASIC_BLOCK_SIZE_8 = 8UL;
constexpr uint64_t FP32_MN_SHAPE_THRESHOLD = 65536UL; // 256 * 256
constexpr uint64_t BASIC_BLOCK_SIZE_64 = 64UL;
constexpr uint64_t BASIC_BLOCK_K_512_BYTE = 512UL;
constexpr uint64_t BASIC_BLOCK_K_256_BYTE = 256UL;
constexpr uint64_t BASIC_BLOCK_K_128_BYTE = 128UL;
constexpr uint64_t NUM_ONE = 1UL;
constexpr uint64_t NUM_TWO = 2UL;
constexpr uint64_t NUM_THREE = 3UL;
constexpr uint64_t NUM_FOUR = 4UL;
constexpr uint64_t NUM_FIVE = 5UL;
constexpr uint64_t NUM_EIGHT = 8UL;
constexpr uint64_t CACHELINE = 512UL;
constexpr uint64_t BLOCK_BYTE_SIZE = 32UL;
constexpr uint64_t BIAS_TABLE_NUM = 256UL;
constexpr uint64_t DATA_SIZE_FP32 = 4UL;
constexpr uint64_t DATA_SIZE_FP16 = 2UL;
constexpr uint64_t BASE_STEP = 1UL;
constexpr uint64_t ITER_COL_FIRST = 0UL;
constexpr uint64_t ITER_ROW_FIRST = 1UL;
constexpr uint64_t BASIC_L1_BUFFER_NUM = 4UL;
constexpr uint64_t RPC_WORKSIZE = 20UL;
constexpr uint64_t INIT_SPLIT_CNT = 1UL;
constexpr uint64_t INIT_SPLIT_VALUE = 0UL;
constexpr uint64_t ALIGN_128 = 128UL;
constexpr uint64_t L1_SINGLE_SIZE_LIMIT = 48 * 1024UL;
constexpr uint64_t THOUSAND_NUM = 1000UL;
constexpr uint64_t KB_SIZE = 1024UL;
constexpr uint64_t MIN_TATL_BLOCK_SIZE = 8192UL;
constexpr double CUBE_BOUND_RATIO_DAV_3510 = 0.85;
constexpr double CUBE_BOUND_RATIO_DAV_9201 = 0.95;
constexpr double EPSILON = 1e-9;
constexpr uint64_t FP32_SPLIT_K_BASE_FACTOR = 3UL;
constexpr double TIME_CONVERT_UNIT = 1000;
constexpr int64_t FP32_K_SWITCH_BASE = 268435456; // 1024 * 32 * 8192
constexpr uint64_t FP32_SPLIT_K_BASE1 = 1024UL;
constexpr uint64_t FP32_SPLIT_K_BASE2 = 8192UL;
constexpr uint64_t FP32_MIN_BASE_BLOCK = 64UL;

struct BatchMatMulV3RunInfo {
    uint64_t iterBatch = 0UL;
    uint64_t batchOutNum = 1UL;
    uint32_t broadcastAxisA = ITER_BROADCAST_MAX_BATCH_DIM;
    uint32_t broadcastAxisB = ITER_BROADCAST_MAX_BATCH_DIM;
};

struct MatMulV3BatchInfo {
    uint64_t batchA = 1UL;
    uint64_t batchA0 = 1UL;
    uint64_t batchA1 = 1UL;
    uint64_t batchA2 = 1UL;
    uint64_t batchA3 = 1UL;
    uint64_t batchA4 = 1UL;
    uint64_t batchA5 = 1UL;
    uint64_t batchB = 1UL;
    uint64_t batchB0 = 1UL;
    uint64_t batchB1 = 1UL;
    uint64_t batchB2 = 1UL;
    uint64_t batchB3 = 1UL;
    uint64_t batchB4 = 1UL;
    uint64_t batchB5 = 1UL;
    uint64_t batchC = 1UL;
    uint64_t batchC0 = 1UL;
    uint64_t batchC1 = 1UL;
    uint64_t batchC2 = 1UL;
    uint64_t batchC3 = 1UL;
    uint64_t batchC4 = 1UL;
    uint64_t batchC5 = 1UL;
    uint64_t batchBias = 1UL;
    bool biasWithBatch = false; // bias has batch-axis, should not merge batch into M axis

    bool IsEqualBatch() const
    {
        return batchA0 == batchB0 && batchA1 == batchB1 && batchA2 == batchB2 && batchA3 == batchB3 &&
               batchA4 == batchB4 && batchA5 == batchB5;
    }
};

struct MatMulV3Args {
    const char* opName = nullptr;
    bool isATrans = false;
    bool isBTrans = false;
    bool isHf32 = false;
    bool hasBias = false;
    bool hasScale = false;
    ge::DataType aType = ge::DT_FLOAT16;
    ge::DataType bType = ge::DT_FLOAT16;
    ge::DataType cType = ge::DT_FLOAT16;
    ge::DataType x3Type = ge::DT_FLOAT16;
    ge::DataType biasType = ge::DT_FLOAT16;
    ge::Format aFormat = ge::FORMAT_ND;
    ge::Format bFormat = ge::FORMAT_ND;
    ge::Format outFormat = ge::FORMAT_ND;
    uint64_t mValue = 0UL;
    uint64_t mOriValue = 0UL;
    uint64_t nOriValue = 0UL;
    uint64_t kValue = 0UL;
    uint64_t nValue = 0UL;
    uint64_t aDtypeSize = 1UL;
    uint64_t bDtypeSize = 1UL;
    uint64_t fusedOpType = 0UL;
    uint64_t batchX3 = 1UL;
    bool hasX3Input = false;
    bool isForceGrpAccForFp32 = false;
    // 非连续 slice 识别结果：仅 aclnn CreateView 产生的视图进入 tiling 后由 ExtractSliceDims 解析一次
    bool isOuterSliceA = false; // 3D M 轴外轴 slice
    bool isInnerSliceA = false; // K 轴内轴 slice（行 stride 大于 K）
    // 下发给 kernel 的 slice 信息，避免 tilingData 赋值处重复解析 context
    uint32_t outerSliceASize = 1U;
    uint32_t outerSliceABatchStride = 1U;
    uint32_t innerSliceARowStride = 1U;
    MatMulV3BatchInfo* batchInfo = nullptr;
};

struct MatMulV3TailInfo {
    uint64_t mCnt = 1UL;
    uint64_t nCnt = 1UL;
    uint64_t kCnt = 1UL;
    uint64_t mTailMain = 0UL;
    uint64_t nTailMain = 0UL;
};

struct MatMulV3MixInfo {
    uint64_t ubDB = 1UL;
};

struct BatchMatMulV3ToMulInfo {
    uint64_t m = 1UL;
    uint64_t n = 1UL;
    uint64_t b = 1UL;
    uint64_t usedCoreNum = 1UL;
    uint64_t singleCoreBatch = 1UL;
    uint64_t batchNum = 1UL;
    uint64_t batchNumLastRound = 1UL;
    uint64_t batchNumLastRoundTail = 1UL;
    uint64_t lastCoreNum = 1UL;
    uint64_t alignNum = 1UL;
};

struct MatMulV3ToMulInfo {
    uint64_t tileNum = 1UL;
    uint64_t baseMN = 1UL;
    uint64_t tailMN = 1UL;
    uint64_t baseK = 1UL;
    uint64_t tailK = 1UL;
    uint64_t loopK = 1UL;
    bool dataCopyMode = false;
};

struct MatMulV3RunInfo {
    uint64_t usedCoreNum = 1UL;
    uint64_t singleCoreM = 1UL;
    uint64_t singleCoreN = 1UL;
    uint64_t singleCoreK = 1UL;
    uint64_t splitKBase = 1UL;
    uint64_t baseM = 1UL;
    uint64_t baseN = 1UL;
    uint64_t baseK = 1UL;
    // basic模板L1内M/N轴切分值，baseM/baseN计算完成后同步；0表示模板未使能，tiling下发时按baseM/baseN推算
    uint64_t mL1 = 0UL;
    uint64_t nL1 = 0UL;
    // FMA模板专用: 计算体模板参数(经MatMulFmaTilingData下发), baseN=64为(MR=8,NS=1), 其余MR=4/NS=baseN/64
    uint64_t mr = 4UL;
    uint64_t ns = 1UL;
    // FMA尾波均摊: 满波tile数/尾波tile行数(经MatMulFmaTilingData下发)
    uint64_t mTileFull = 0UL;
    uint64_t baseMTail = 0UL;
    uint64_t stepKa = 1UL;
    uint64_t stepKb = 1UL;
    uint64_t depthA1 = 1UL;
    uint64_t depthB1 = 1UL;
    uint64_t stepM = 1UL;
    uint64_t stepN = 1UL;
    uint64_t iterateOrder = 0UL;
    uint64_t dbL0C = 0UL;
    uint64_t iterBatchL1 = 1UL;
    uint64_t iterBatchL0 = 1UL;
    uint64_t innerBatch = 0UL;
    uint64_t l1BufferNum = 2UL;
    uint64_t mBaseTailSplitCnt = 1UL;
    uint64_t nBaseTailSplitCnt = 1UL;
    double defaultBalance = 0.0; // 默认负载均衡率
    double redundantData = 0.0;  // 默认重复搬运量
    uint64_t totalDataAmount = 1UL;
    uint64_t mergeBatchAL1 = 1UL;
    uint64_t mergeBatchBL1 = 1UL;
    uint64_t mergeBatchL0 = 1UL;
    bool needNdDma = false;
    bool splitM = false;
    double cubeBoundParam = 0.0;
    double cubeBoundEdge = 0.0;
    MatMulV3TailInfo tailInfo;
    BatchMatMulV3RunInfo bmmRunInfo;
    MatMulV3MixInfo mixInfo;
    BatchMatMulV3ToMulInfo bmmToMulInfo;
    MatMulV3ToMulInfo mmToMulInfo;
};
} // namespace matmul_v3_advanced
} // namespace optiling
