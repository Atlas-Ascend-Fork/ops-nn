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
 * \file mat_mul_tiling_data.h
 * \brief
 */
#pragma once

#include "kernel_tiling/kernel_tiling.h"

#ifndef __CCE_AICORE__
#include <cstdint>
#endif

constexpr uint64_t TILINGDATA_OFFSET = 512;
constexpr uint64_t TILINGDATA_SPLIT_NUM = 2;
constexpr uint32_t ITER_BROADCAST_MAX_BATCH_DIM = 6UL;

enum class L2CacheMode : std::uint32_t {
    L2_CACHE_DEFAULT = 0x00,
    A_L2_CACHE_DISABLE = 0x01,
    B_L2_CACHE_DISABLE = 0x02,
    ALL_L2_CACHE_DISABLE = 0x03,
};

enum class CopyGM2L1Mode : std::uint32_t {
    ND2NZ = 0,
    MERGE_ND2NZ = 1,
    MOV_ALIGN = 2,
};

#pragma pack(push, 8)
struct MatMulV3TilingData {
    TCubeTiling tCubeTiling;
    // aswt滑窗最后一轮m或n方向的切分次数
    uint32_t mTailCnt = 0;
    uint32_t nTailCnt = 0;
    // streamk 根据核数计算的k方向切分次数
    uint32_t kTailCnt = 0;
    // 负载均衡时，若一边需要均衡，则对应尾块均衡合并后的块数
    // -----------------------------------N=4673------------------------------------
    // -------------------------------------------nTailMain=240--nBaseTailSplitCnt=8
    // --------------------------------------------|-v------nBaseTail=1857----------
    // |256|256|256|256|256|256|256|256|256|256|256|240|240|240|240|240|240|240|177|
    uint32_t mBaseTailSplitCnt = 1;
    uint32_t nBaseTailSplitCnt = 1;
    uint32_t mTailMain = 0;
    uint32_t nTailMain = 0;
    uint32_t mmadParam = 0;
    // __FIXED_POINT_ONLY_CUBE_TO_L0C__场景mmadParam含义为定点化计算使用的fixedShiftValue，其余场景为是否使能HF32的标志isHf32Flag
    uint32_t aswWindowLen = 0;
    L2CacheMode l2CacheDisable = L2CacheMode::L2_CACHE_DEFAULT;
};
#pragma pack(pop)

#pragma pack(push, 8)
struct MatMulV3TilingDataCopy {
    MatMulV3TilingData matMulTilingData;
    uint8_t reserved[TILINGDATA_OFFSET] = {}; // 申请一个空的512B大小的空间，用于tiling分块
};
#pragma pack(pop)

#pragma pack(push, 8)
struct BatchMatMulV3TilingData {
    MatMulV3TilingData matMulTilingData;
    uint32_t aBatchDimAll = 1;
    uint32_t bBatchDimAll = 1;
    uint32_t cBatchDimAll = 1;
    uint32_t biasBatchDimAll = 1;
    uint32_t aBatchDim0 = 1;
    uint32_t bBatchDim0 = 1;
    uint32_t cBatchDim0 = 1;
    uint32_t aBatchDim1 = 1;
    uint32_t bBatchDim1 = 1;
    uint32_t cBatchDim1 = 1;
    uint32_t aBatchDim2 = 1;
    uint32_t bBatchDim2 = 1;
    uint32_t cBatchDim2 = 1;
    uint32_t aBatchDim3 = 1;
    uint32_t bBatchDim3 = 1;
    uint32_t cBatchDim3 = 1;
    uint32_t iterBatch = 1;
    uint32_t batchOutNum = 1;
    uint32_t batchSplitFactor = 1;
    // 以下为tensorApi实现batchMatmul广播模板的新增变量
    uint32_t mL1 = 0;
    uint32_t nL1 = 0;
    uint32_t kL1 = 0;
    uint8_t mmadParam = 0;
    // __FIXED_POINT_ONLY_CUBE_TO_L0C__场景mmadParam含义为定点化计算使用的fixedShiftValue，其余场景为是否使能HF32的标志isHf32Flag
    uint8_t l1BufferNum = 0;
    uint8_t ubDB = 1;         // ub默认不开db为1
    uint8_t l0cDB = 1;        // ub默认不开db为1
    uint32_t sliceM = 1;      // 非连续3d slice场景m轴
    uint32_t srcNdStride = 1; // 非连续3d slice场景b轴stride
    uint32_t innerBatch = 1;  // 非连续transpose场景内轴batch值
    uint32_t iterBatchL1 = 1;
    uint32_t iterBatchL0 = 1;
    uint32_t broadcastAxisA = 6;
    uint32_t broadcastAxisB = 6;
    uint32_t splitSingleCoreKBase = 0; // 单核切K基准值
    uint32_t scaleKL1 = 0;
    uint32_t aBatchDim4 = 1;
    uint32_t bBatchDim4 = 1;
    uint32_t cBatchDim4 = 1;
    uint32_t aBatchDim5 = 1;
    uint32_t bBatchDim5 = 1;
    uint32_t cBatchDim5 = 1;
};
#pragma pack(pop)

#pragma pack(push, 8)
struct MatMulV3BasicTilingData {
    uint32_t usedCoreNum = 0;
    uint32_t m = 0;
    uint32_t n = 0;
    uint32_t k = 0;
    uint32_t mL1 = 0;
    uint32_t nL1 = 0;
    uint32_t kL1 = 0;
    uint32_t baseM = 0;
    uint32_t baseN = 0;
    uint32_t baseK = 0;
    uint32_t skSingleCoreK = 0;
    uint32_t mTailCnt = 0;
    uint32_t nTailCnt = 0;
    uint32_t mBaseTailSplitCnt = 1;
    uint32_t nBaseTailSplitCnt = 1;
    uint32_t mTailMain = 1;
    uint32_t nTailMain = 1;
    uint8_t mmadParam = 0;
    // __FIXED_POINT_ONLY_CUBE_TO_L0C__场景mmadParam含义为定点化计算使用的fixedShiftValue，其余场景为是否使能HF32的标志isHf32Flag
    uint8_t l1BufferNum = 0;
    uint8_t l0cDB = 1;                                          // 默认不开db为1
    uint8_t ubDB = 1;                                           // ub默认不开db为1
    L2CacheMode l2CacheDisable = L2CacheMode::L2_CACHE_DEFAULT; // L2Cache默认使能
    uint32_t sliceM;                                            // 非连续3d slice场景m轴
    uint32_t srcNdStride;                                       // 非连续3d slice场景b轴stride
    uint32_t rowStride = 1;                                     // 非连续场景m轴stride
    uint32_t innerBatch = 1;                                    // 非连续transpose场景内轴batch值
    uint32_t splitSingleCoreKBase = 0;
    uint8_t splitM = 0;       // fixpipe场景fp32输出m轴切分拷出标记，默认false
    uint8_t aswWindowLen = 4; // ASW滑窗长度，host按核数自适应计算下发，语义同highlevel的aswWindowLen
};
#pragma pack(pop)

#pragma pack(push, 8)
struct BatchMatMulV3BasicTilingData {
    MatMulV3BasicTilingData matMulTilingData;
    uint32_t batchDimAll = 1;
    uint32_t batchX3 = 1;
    // Full-load resident input batch stride in elements; zero means broadcast.
    uint64_t residentBatchStride = 0;
};
#pragma pack(pop)

#pragma pack(push, 8)
struct BatchMatMulV3BroadcastBasicTilingData {
    MatMulV3BasicTilingData matMulTilingData;
    uint32_t batchDimAll = 1; // 输出batch总数
    uint32_t aBatchDim0 = 1;  // A/B/C各自的batch子维，供kernel做广播寻址
    uint32_t aBatchDim1 = 1;
    uint32_t aBatchDim2 = 1;
    uint32_t aBatchDim3 = 1;
    uint32_t bBatchDim0 = 1;
    uint32_t bBatchDim1 = 1;
    uint32_t bBatchDim2 = 1;
    uint32_t bBatchDim3 = 1;
    uint32_t cBatchDim0 = 1;
    uint32_t cBatchDim1 = 1;
    uint32_t cBatchDim2 = 1;
    uint32_t cBatchDim3 = 1;
    uint32_t aBatchDim4 = 1;
    uint32_t bBatchDim4 = 1;
    uint32_t cBatchDim4 = 1;
    uint32_t aBatchDim5 = 1;
    uint32_t bBatchDim5 = 1;
    uint32_t cBatchDim5 = 1;
    uint32_t biasBatchDimAll = 1;
    uint32_t broadcastAxisA = 6;
    uint32_t broadcastAxisB = 6;
    uint32_t iterBatchL1 = 1;
    uint32_t iterBatchL0 = 1;
};
#pragma pack(pop)

#pragma pack(push, 8)
struct BatchMatMulV3IterBatchBasicTilingData {
    uint32_t m = 1;
    uint32_t n = 1;
    uint32_t k = 1;
    uint32_t b = 1;
    uint32_t iterBatchL1 = 1;
    uint32_t iterBatchL0 = 1;
    uint32_t mmadParam = 0;
    // __FIXED_POINT_ONLY_CUBE_TO_L0C__场景mmadParam含义为定点化计算使用的fixedShiftValue，其余场景为是否使能HF32的标志isHf32Flag
    uint32_t baseM = 16;
    uint32_t baseN = 16;
    uint32_t baseK = 16;
    uint32_t innerBatch = 0;
    uint32_t batchX3 = 1;
    uint32_t needNdDma = 0;
    L2CacheMode l2CacheDisable = L2CacheMode::L2_CACHE_DEFAULT;
    uint32_t aCopyGM2L1Mode = 0;
    uint32_t bCopyGM2L1Mode = 0;
    uint8_t ubDB = 1;
};
#pragma pack(pop)

#pragma pack(push, 8)
struct BatchMatMulToMulBasicTilingData {
    uint32_t m = 1;
    uint32_t n = 1;
    uint32_t b = 1;
    uint32_t usedCoreNum = 1;
    uint32_t singleCoreBatch = 1;
    uint32_t batchNum = 1;
    uint32_t batchNumLastRound = 1;
    uint32_t batchNumLastRoundTail = 1;
    uint32_t lastCoreNum = 1;
    uint32_t alignNum = 1;
};
#pragma pack(pop)

#pragma pack(push, 8)
struct BatchMatMulV3MergeBatchBasicTilingData {
    uint32_t m = 1;
    uint32_t n = 1;
    uint32_t k = 1;
    uint32_t b = 1;
    uint32_t batchAL1 = 1;
    uint32_t batchBL1 = 1;
    uint32_t batchL0 = 1;
    uint32_t kL1 = 1;
    uint32_t baseK = 16;
    uint32_t mmadParam = 0;
    // __FIXED_POINT_ONLY_CUBE_TO_L0C__场景mmadParam含义为定点化计算使用的fixedShiftValue，其余场景为是否使能HF32的标志isHf32Flag
    L2CacheMode l2CacheDisable = L2CacheMode::L2_CACHE_DEFAULT;
    uint32_t batchX3 = 1;
};
#pragma pack(pop)

#pragma pack(push, 8)
struct MatMulV3KEqZeroBasicTilingData {
    uint32_t totalDataAmount = 1;
    uint32_t aivNum = 1;
};
#pragma pack(pop)

#pragma pack(push, 8)
struct MatMulToMulBasicTilingData {
    uint32_t usedCoreNum = 1;
    uint32_t tileNum = 1;
    uint32_t m = 1;
    uint32_t n = 1;
    uint32_t k = 1;
    uint32_t baseMN = 0;
    uint32_t tailMN = 0;
    uint32_t baseK = 0;
    uint32_t tailK = 0;
    uint32_t loopK = 1;
    uint32_t dataCopyMode = 0;
};
#pragma pack(pop)

// FMA专用tilingdata: 基础切分字段 + 计算体模板参数;
// MR/NS由host的tiling策略产出下发(kernel按其分发到编译期模板实例, 多n-tile的尾tile由kernel按tailN裁剪NS):
// 尾波均摊: 满波tile[0, mTileFull)行数=baseM(buffer尺寸, UB按其分配), 其后尾波tile行数=baseMTail(末tile为余量),
// 由host计算baseMTail=ceil(剩余行数/核数)填满尾波所有核; mTileFull=0且baseMTail=baseM时退化为uniform切分;
// 分块累加链长singleCoreK: 单条工作链累计的k元素数, host取baseK的倍数(精度优先恒为baseK, 链越短越准),
// kernel折算flush周期(乒乓双链2L/baseK组, 周期末合并后经A0/A1/A2折叠, 全局累加器每8周期仅累加一次,
// 两种布局同款)
#pragma pack(push, 8)
struct MatMulFmaTilingData {
    uint32_t usedCoreNum = 1;
    uint32_t m = 1;
    uint32_t n = 1;
    uint32_t k = 1;
    uint32_t baseM = 0;
    uint32_t baseN = 0;
    uint32_t baseK = 0;
    uint32_t mr = 4;
    uint32_t ns = 1;
    uint32_t mTileFull = 0;
    uint32_t baseMTail = 0;
    uint32_t singleCoreK = 0;
};
#pragma pack(pop)

// FP32高精度emulated BF16x9模板(arch3510)tilingdata: host预算好的全部固定量平铺下发,
// kernel逐字段透传给ops-tensor各模块的Params(scheduler/mmad/epilogue), 同一值可供多个模块使用;
// kernel侧不预算任何固定量(工作区布局契约见ops-tensor block_scheduler_matmul_fp32_emu_bf16.h)
#pragma pack(push, 8)
struct MatMulEmuBf16x9TilingData {
    uint32_t m = 0;
    uint32_t n = 0;
    uint32_t k = 0;
    // tile几何
    uint32_t baseM = 0; // 输出tile M边
    uint32_t baseN = 0; // 输出tile N边
    uint32_t kL1 = 0;   // K per L1段(一次GM->L1搬运) = baseK*stepK
    // tile数与尾块
    uint32_t mCnt = 0;  // M向输出tile数 = ceil(M/baseM)
    uint32_t nCnt = 0;  // N向输出tile数 = ceil(N/baseN)
    uint32_t kCnt = 0;  // K段数 = ceil(K/kL1)
    uint32_t mTail = 0; // 末M tile行数(整除时为baseM)
    uint32_t nTail = 0; // 末N tile列数(整除时为baseN)
    uint32_t kTail = 0; // 末K段的K(整除时为kL1)
    // K分组与L0C chunk调度
    uint32_t kLen = 0;           // 每K分组的kL1段数
    uint32_t kLastLen = 0;       // 末K分组的kL1段数
    uint32_t gCnt = 0;           // K分组数
    uint32_t accCnt = 1;         // 每(bucket, group, tile)交织的GM累加链数
    uint32_t chunkSegs = 0;      // 每L0C chunk的kL1段数(已按满分组钳位)
    uint32_t chunkCount = 0;     // 满分组的L0C chunk数
    uint32_t lastChunkSegs = 0;  // 末分组每L0C chunk的kL1段数
    uint32_t lastChunkCount = 0; // 末分组的L0C chunk数
    // 合并strip
    uint32_t stripRows = 0;      // 每合并strip行数 = baseM/2
    uint64_t stripElems = 0;     // 每合并strip fp32元素数 = stripRows*baseN
    uint32_t lastStrip0Rows = 0; // 末M tile首个strip行数
    uint32_t lastStrip1Rows = 0; // 末M tile第二个strip行数(tile不足stripRows行时为0)
    // 工作区跨步(分量区bf16元素, 累加区fp32元素)
    uint64_t teA = 0;         // A分量tile元素数 = baseM*kL1
    uint64_t teB = 0;         // B分量tile元素数 = kL1*baseN
    uint64_t teC = 0;         // 累加tile元素数 = baseM*baseN
    uint64_t gSpan = 0;       // 每(链, 分组)fp32元素数 = mCnt*nCnt*teC
    uint64_t chainSpan = 0;   // 每条链fp32元素数 = gCnt*gSpan
    uint64_t compStrideA = 0; // A分量间距(bf16元素) = mCnt*kCnt*teA
    uint64_t compStrideB = 0; // B分量间距(bf16元素) = kCnt*nCnt*teB
    // 工作区区域基址
    uint64_t offA0 = 0;   // A分量0区基址(bf16元素)
    uint64_t offB0 = 0;   // B分量0区基址(bf16元素)
    uint64_t offAcc0 = 0; // scale桶0区基址(fp32元素)
    uint64_t offAcc1 = 0; // scale桶1区基址(fp32元素)
    uint64_t offAcc2 = 0; // scale桶2区基址(fp32元素)
    // L0拍几何(mmad)
    uint32_t baseK = 0; // K per L0拍(L1 -> L0A/L0B), 16倍数, 整除kL1
    uint32_t stepK = 0; // 每L1段的L0拍数 = kL1/baseK
    uint8_t hasBias = 0;
};
#pragma pack(pop)
