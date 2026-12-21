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
 * \file group_norm_grad_ra_reduce_common_tiling.h
 * \brief group_norm_grad NC->C RA reduce 公共 tiling（stage4，mode1/mode2）
 */
#ifndef OPS_NN_NORM_GROUP_NORM_GRAD_RA_REDUCE_COMMON_TILING_H
#define OPS_NN_NORM_GROUP_NORM_GRAD_RA_REDUCE_COMMON_TILING_H

#include "register/tilingdata_base.h"

namespace optiling {
// stage4（NC reduce成C）tilingdata：公共字段 + mode1/mode2专属字段
BEGIN_TILING_DATA_DEF(ra_reduce_common)
TILING_DATA_FIELD_DEF(int64_t, N);                // reduce的N数（workspace行数）
TILING_DATA_FIELD_DEF(int64_t, C);                // 输出C总长（workspace行宽）
TILING_DATA_FIELD_DEF(int32_t, CPerCore);         // 主核C数
TILING_DATA_FIELD_DEF(int32_t, CTailCore);        // 尾核C数
TILING_DATA_FIELD_DEF(int32_t, coreNum);          // 使用核数
TILING_DATA_FIELD_DEF(int32_t, CFactorAlign);     // 单次UB处理的C数（块对齐，两mode共用）
TILING_DATA_FIELD_DEF(int32_t, ReduceMode);       // 归约模式（1/2）
TILING_DATA_FIELD_DEF(int32_t, BasicBlock);       // mode2: 主块轮数
TILING_DATA_FIELD_DEF(int32_t, ResultCacheId);    // mode2: cache结果索引
TILING_DATA_FIELD_DEF(int32_t, NFactor);          // mode2: 单次N轴切分数
TILING_DATA_FIELD_DEF(int32_t, cacheBufferCount); // mode2: UpdataCache层数
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(ra_reduce_commonOp, ra_reduce_common)

// UB预算保留字节数
constexpr uint32_t UB_RESERVE_BYTES = 1024;

// NCreduceTiling入参：全量资源与双流require
struct RaReduceCommonPrepareParam {
    int64_t c = 0;               // 输出C长度
    int64_t reduceNCnt = 0;      // reduce的N数（workspace行数）
    uint32_t elemSize = 4;       // 输出dtype字节数(fp32=4, b16=2)
    uint32_t ubSize = 0;         // 平台全量可用UB字节数
    uint32_t coreNum = 0;        // 全量可用核数
    uint32_t blockSize = 0;      // UB搬运对齐块大小
    uint32_t vectorLenElems = 0; // 矢量寄存器长度（fp32元素数）
    bool isReqDgamma = false;    // dgamma流require开关
    bool isReqDbeta = false;     // dbeta流require开关
};

// NCreduceTiling计算结果载体：11字段与ra_reduce_common一一对应
struct RaReduceCommonComputeParam {
    int64_t N = 0;                // reduce的N数（workspace行数）
    int64_t C = 0;                // 输出C总长（workspace行宽）
    int64_t CPerCore = 0;         // 主核C数
    int64_t CTailCore = 0;        // 尾核C数
    int64_t coreNum = 0;          // 使用核数
    int64_t CFactorAlign = 0;     // 单次UB处理的C数（块对齐，两mode共用）
    int64_t ReduceMode = 0;       // 归约模式（1/2）
    int64_t BasicBlock = 0;       // mode2: 主块轮数
    int64_t ResultCacheId = 0;    // mode2: cache结果索引
    int64_t NFactor = 0;          // mode2: 单次N轴切分数
    int64_t cacheBufferCount = 0; // mode2: UpdataCache层数
};

// mode1专属tiling：CFactorAlign切C轴 + 一次硬件RA归约
inline void RAReduceMode1Tiling(const RaReduceCommonPrepareParam& in, RaReduceCommonComputeParam& out)
{
    constexpr uint32_t FLOAT_DTYPE_BYTES = 4;
    constexpr int64_t CONST_ONE = 1;
    const int64_t cTotal = in.c;
    const int64_t reduceNCnt = in.reduceNCnt;

    // ---------- ub预算 ----------
    const int64_t ubAllowedSize = static_cast<int64_t>(in.ubSize) - static_cast<int64_t>(UB_RESERVE_BYTES);

    // ---------- 可行性：单C元素UB占用 ----------
    int64_t ubSizePerC = 2 * reduceNCnt * FLOAT_DTYPE_BYTES + 2 * static_cast<int64_t>(in.elemSize);
    if (in.elemSize != FLOAT_DTYPE_BYTES) {
        ubSizePerC += FLOAT_DTYPE_BYTES;
    }
    const int64_t cFactor = ubAllowedSize / ubSizePerC;
    // 行宽按32B对齐（b16最多多15行）
    const int64_t cFactorStep = static_cast<int64_t>(in.blockSize) / static_cast<int64_t>(in.elemSize);
    int64_t cFactorAlign = ((cFactor * in.elemSize / in.blockSize) * in.blockSize) / in.elemSize;
    while (cFactorAlign >= CONST_ONE && cFactorAlign * ubSizePerC > ubAllowedSize) {
        cFactorAlign -= cFactorStep;
    }
    if (cFactorAlign < CONST_ONE) {
        return; // mode1不可行：不赋值
    }

    // ---------- 分核：C轴分核（CPerCore/CTailCore/coreNum，每核至少一个对齐块） ----------
    const int64_t theLeastAPerCore = in.blockSize / in.elemSize;
    int64_t cPerCore = (cTotal + in.coreNum - 1) / in.coreNum;
    cPerCore = (cPerCore < theLeastAPerCore) ? theLeastAPerCore : (cTotal + in.coreNum - 1) / in.coreNum;
    const int64_t coreUsed = (cTotal + cPerCore - 1) / cPerCore;
    const int64_t cTailCore = cTotal - cPerCore * (coreUsed - 1);

    // ---------- 赋值：公共切分 + mode1专属 ----------
    out.N = reduceNCnt;
    out.C = cTotal;
    out.CPerCore = cPerCore;
    out.CTailCore = cTailCore;
    out.coreNum = coreUsed;
    out.ReduceMode = 1;
    out.CFactorAlign = cFactorAlign;
}

// mode2专属tiling（大N）：C轴分核 + N轴NFactor分块 + 主块折叠块 + UpdataCache（cTileNum按128元素对齐）
inline void RAReduceMode2Tiling(const RaReduceCommonPrepareParam& in, RaReduceCommonComputeParam& out)
{
    constexpr uint32_t FLOAT_DTYPE_BYTES = 4;
    constexpr int16_t TILE_NUM_BASE_LEN_B32 = 512;
    constexpr int64_t CONST_ZERO = 0;
    constexpr int64_t CONST_ONE = 1;
    constexpr int64_t CONST_TWO = 2;
    constexpr int64_t CONST_THREE = 3;
    constexpr int64_t CONST_FOUR = 4;
    constexpr int64_t CONST_SIXTY_THREE = 63;
    constexpr int64_t CONST_SIXTY_FOUR = 64;

    const int64_t cTotal = in.c;
    const int64_t reduceNCnt = in.reduceNCnt;

    // ---------- ub预算（与mode1同口径） ----------
    const int64_t ubAllowedSize = static_cast<int64_t>(in.ubSize) - static_cast<int64_t>(UB_RESERVE_BYTES);

    // ---------- 分核（与mode1同款） ----------
    const int64_t theLeastAPerCore = in.blockSize / in.elemSize;
    int64_t cPerCore = (cTotal + in.coreNum - 1) / in.coreNum;
    cPerCore = (cPerCore < theLeastAPerCore) ? theLeastAPerCore : (cTotal + in.coreNum - 1) / in.coreNum;
    const int64_t coreUsed = (cTotal + cPerCore - 1) / cPerCore;
    const int64_t cTailCore = cTotal - cPerCore * (coreUsed - 1);

    // ---------- 候选切分搜索（从大到小） ----------
    // CFactorAlign按UB块对齐（与mode1同）
    const int64_t cTileNumBase = TILE_NUM_BASE_LEN_B32 / FLOAT_DTYPE_BYTES;
    const int64_t cTileNumAlignGran = static_cast<int64_t>(in.blockSize) / FLOAT_DTYPE_BYTES;
    int64_t cTileNumAlignBase = (cPerCore < cTileNumBase) ? cPerCore : cTileNumBase;
    cTileNumAlignBase = (cTileNumAlignBase / cTileNumAlignGran) * cTileNumAlignGran;
    if (cTileNumAlignBase < cTileNumAlignGran) {
        cTileNumAlignBase = cTileNumAlignGran;
    }
    int64_t cTileNum = 0;
    int64_t nTileNum = 0;
    int64_t basicBlockLoop = 0;
    int64_t resultCacheID = 0;
    int64_t cacheBufferCount = 0;
    std::vector<int64_t> nTileNumList = {128, 256, 512, 1024, 2048, 4096};
    for (const int64_t& nTileNumPossible : nTileNumList) {
        const int64_t nTileNumCur = nTileNumPossible;
        const int64_t nFullLoop = reduceNCnt / nTileNumCur;
        const int64_t nTotalLoop = (reduceNCnt + nTileNumCur - 1) / nTileNumCur;
        int64_t basicBlockLoopCur = CONST_ZERO;
        if (nTotalLoop > CONST_FOUR) {
            const int64_t num = nTotalLoop - CONST_ONE;
            const int64_t pow = CONST_SIXTY_THREE - static_cast<int64_t>(__builtin_clzl(num));
            basicBlockLoopCur = (CONST_ONE << pow);
        } else if (nTotalLoop > CONST_TWO) {
            basicBlockLoopCur = CONST_TWO;
        } else if (nTotalLoop > CONST_ONE) {
            basicBlockLoopCur = CONST_ONE;
        }
        if (basicBlockLoopCur == 0) {
            break;
        }
        int64_t cacheBufferCountCur = CONST_ONE;
        int64_t resultCacheIDCur = CONST_ZERO;
        if (basicBlockLoopCur != 0) {
            cacheBufferCountCur = CONST_SIXTY_FOUR - static_cast<int64_t>(__builtin_clzl(basicBlockLoopCur));
            resultCacheIDCur = __builtin_popcountll((basicBlockLoopCur - CONST_ONE) ^ basicBlockLoopCur) - CONST_ONE;
        }

        // 单C元素的UB占用
        const int64_t perCRowBytes = FLOAT_DTYPE_BYTES *
                                         (CONST_THREE * nTileNumCur + CONST_TWO * (cacheBufferCountCur + CONST_ONE)) +
                                     CONST_TWO * static_cast<int64_t>(in.elemSize);
        int64_t cTileNumCur = (ubAllowedSize - CONST_TWO * FLOAT_DTYPE_BYTES) / perCRowBytes;
        cTileNumCur = cTileNumCur / cTileNumAlignBase * cTileNumAlignBase;
        // 按实际行宽复核，超出则回退（对齐基为块粒度）
        while (cTileNumCur > 0 && cTileNumCur * perCRowBytes + CONST_TWO * FLOAT_DTYPE_BYTES > ubAllowedSize) {
            cTileNumCur -= cTileNumAlignBase;
        }

        if ((cTileNumCur < cPerCore && nTileNumCur != nTileNumList[0]) || cTileNumCur <= 0) {
            break;
        }

        cTileNum = cTileNumCur;
        nTileNum = nTileNumCur;
        basicBlockLoop = basicBlockLoopCur;
        resultCacheID = resultCacheIDCur;
        cacheBufferCount = cacheBufferCountCur;
    }
    if (cTileNum <= 0) {
        return; // mode2不可行：不赋值
    }

    // ---------- 赋值：公共切分 + mode2专属 ----------
    out.N = reduceNCnt;
    out.C = cTotal;
    out.CPerCore = cPerCore;
    out.CTailCore = cTailCore;
    out.coreNum = coreUsed;
    out.ReduceMode = 2;
    out.CFactorAlign = cTileNum;
    out.BasicBlock = basicBlockLoop;
    out.ResultCacheId = resultCacheID;
    out.NFactor = nTileNum;
    out.cacheBufferCount = cacheBufferCount;
}

// NC reduce成C的公共tiling
inline ge::graphStatus NCreduceTiling(const RaReduceCommonPrepareParam& in, RaReduceCommonComputeParam& out)
{
    // ---------- 前处理：入参校验 ----------
    // ubSize须大于UB_RESERVE_BYTES（否则下溢为负）
    if (in.c <= 0 || in.reduceNCnt <= 0 || in.coreNum == 0 || in.blockSize == 0 || in.ubSize <= UB_RESERVE_BYTES ||
        in.vectorLenElems == 0) {
        return ge::GRAPH_PARAM_INVALID;
    }
    // ---------- 前处理：两流全关返回全0结构体 ----------
    if (!in.isReqDgamma && !in.isReqDbeta) {
        return ge::GRAPH_SUCCESS;
    }

    // ---------- mode1：可行则置ReduceMode=1 ----------
    if (out.ReduceMode == 0) {
        RAReduceMode1Tiling(in, out);
    }

    // ---------- mode2：ReduceMode仍为0时进入 ----------
    if (out.ReduceMode == 0) {
        RAReduceMode2Tiling(in, out);
    }

    // ---------- 两mode均未锁定 ----------
    if (out.ReduceMode == 0) {
        return ge::GRAPH_PARAM_INVALID;
    }
    return ge::GRAPH_SUCCESS;
}

// 计算结果写入tilingdata（N/C为int64直传，其余int64→int32窄化）
inline void NCreduceSetTilingData(ra_reduce_common& out, const RaReduceCommonComputeParam& in)
{
    out.set_N(in.N);
    out.set_C(in.C);
    out.set_CPerCore(static_cast<int32_t>(in.CPerCore));
    out.set_CTailCore(static_cast<int32_t>(in.CTailCore));
    out.set_coreNum(static_cast<int32_t>(in.coreNum));
    out.set_CFactorAlign(static_cast<int32_t>(in.CFactorAlign));
    out.set_ReduceMode(static_cast<int32_t>(in.ReduceMode));
    out.set_BasicBlock(static_cast<int32_t>(in.BasicBlock));
    out.set_ResultCacheId(static_cast<int32_t>(in.ResultCacheId));
    out.set_NFactor(static_cast<int32_t>(in.NFactor));
    out.set_cacheBufferCount(static_cast<int32_t>(in.cacheBufferCount));
}
} // namespace optiling
#endif // OPS_NN_NORM_GROUP_NORM_GRAD_RA_REDUCE_COMMON_TILING_H
