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
 * \file lamb_brc_tiling_plan_nddma.h
 * \brief LambNextMV 私有的大分片(flat tile)广播规划(host 侧)
 *
 * 与原共用规划 lamb_apply_common/op_host/arch35/lamb_brc_tiling_plan.h 的差别只在"分片形状":
 *   - 原实现把 splitAxis 推到最外层广播轴之后, 使一个分片只剩"尾段一个行块", 再强制 rowsPerTile=1,
 *     于是每片只搬 1~39 个元素, 逐 tile 的 DMA/同步固定开销主导(见 analysis round1 §3.1)。
 *   - 本规划把 splitAxis 取到"尾段乘积仍装得下 UB 的最外层轴"(即最大行块), 一个分片攒
 *     rowsPerTile 个连续行块一次性搬运; 广播输入的 tile 内展开交给 kernel 的 2/多 维 Broadcast。
 *
 * 写回的是同一个 LambBrcTilingData<13, 4> 布局(不改结构), 只重新定义各字段在该规划下的含义:
 *   tilingKey    0=FLAT(无广播输入) / 2=TILE(行块分片) / 3=LONG(最内轴大于一个分片, 轴内切段)
 *   splitAxis    行维个数 a(TILE: 0..rc; LONG: rc-1)
 *   blockLen     TILE: 尾段乘积 prod(co[a..rc-1]); LONG: 轴内切段长度
 *   rowsPerTile  TILE: 一个分片攒的行数; LONG: 一行被切成几段
 *   innerChunk   LONG: 最内轴长度(行宽)
 *   innerChunkCnt 是否启用双缓冲(0/1)
 */

#ifndef LAMB_BRC_TILING_PLAN_NDDMA_H
#define LAMB_BRC_TILING_PLAN_NDDMA_H

#include <algorithm>
#include <vector>
#include "../../../lamb_apply_common/op_kernel/arch35/lamb_brc_tiling_data.h"
#include "exe_graph/runtime/tiling_context.h"
#include "log/log.h"

namespace optiling {

// 分片形态
constexpr uint32_t LAMB_BRC_PLAN_FLAT = 0; // 无广播输入: 纯线性分片
constexpr uint32_t LAMB_BRC_PLAN_TILE = 2; // 行块分片(建议路径)
constexpr uint32_t LAMB_BRC_PLAN_LONG = 3; // 最内轴大于一个分片

// 双缓冲开启门槛(每核分片数): 分片太少时预取无收益, 且双缓冲会让 tileLen 减半, 故不启用。
constexpr uint64_t LAMB_BRC_DB_MIN_TILES = 8;

// 读出各输入形状, 右对齐补维, 并校验可广播性。
template <uint32_t NIN>
ge::graphStatus LambBrcReadShapes(gert::TilingContext* context, size_t rank, const std::vector<int64_t>& rawOut,
                                  std::vector<std::vector<int64_t>>& rawIn)
{
    for (uint32_t i = 0; i < NIN; i++) {
        auto sp = context->GetInputShape(i);
        OP_CHECK_NULL_WITH_CONTEXT(context, sp);
        const gert::Shape& s = sp->GetStorageShape();
        size_t r = s.GetDimNum();
        OP_CHECK_IF(r > rank, OP_LOGE(context->GetNodeName(), "input %u rank %zu exceeds output rank %zu", i, r, rank),
                    return ge::GRAPH_FAILED);
        for (size_t d = 0; d < r; d++) { // 右对齐补维
            rawIn[i][rank - r + d] = s.GetDim(d);
        }
        for (size_t d = 0; d < rank; d++) {
            OP_CHECK_IF(rawIn[i][d] != 1 && rawIn[i][d] != rawOut[d],
                        OP_LOGE(context->GetNodeName(), "input %u dim %zu (%ld) not broadcastable to %ld", i, d,
                                rawIn[i][d], rawOut[d]),
                        return ge::GRAPH_FAILED);
        }
    }
    return ge::GRAPH_SUCCESS;
}

// 折叠: 丢掉输出为 1 的轴, 再合并广播状态一致的相邻轴。
template <uint32_t NIN>
void LambBrcCollapse(const std::vector<int64_t>& rawOut, const std::vector<std::vector<int64_t>>& rawIn, size_t rank,
                     std::vector<int64_t>& co, std::vector<std::vector<int64_t>>& ci)
{
    for (size_t d = 0; d < rank; d++) {
        if (rawOut[d] == 1) {
            continue;
        }
        bool merge = !co.empty();
        for (uint32_t i = 0; i < NIN && merge; i++) {
            merge = ((ci[i].back() == 1) == (rawIn[i][d] == 1));
        }
        if (merge) {
            co.back() *= rawOut[d];
            for (uint32_t i = 0; i < NIN; i++) {
                ci[i].back() *= rawIn[i][d];
            }
        } else {
            co.push_back(rawOut[d]);
            for (uint32_t i = 0; i < NIN; i++) {
                ci[i].push_back(rawIn[i][d]);
            }
        }
    }
    if (co.empty()) { // 全 1 形状
        co.push_back(1);
        for (uint32_t i = 0; i < NIN; i++) {
            ci[i].push_back(1);
        }
    }
}

// 给每个输入定性: 标量 / 与输出同形 / 需要广播。
template <uint32_t NIN, uint32_t NOUT>
bool LambBrcClassify(const std::vector<int64_t>& co, const std::vector<std::vector<int64_t>>& ci, uint32_t rc,
                     LambBrcTilingData<NIN, NOUT>& td)
{
    bool anyBrc = false;
    for (uint32_t i = 0; i < NIN; i++) {
        uint64_t numel = 1;
        bool brc = false;
        for (uint32_t d = 0; d < rc; d++) {
            td.inShape[i * LAMB_BRC_MAX_DIM + d] = static_cast<uint32_t>(ci[i][d]);
            numel *= static_cast<uint64_t>(ci[i][d]);
            if (ci[i][d] != co[d]) {
                brc = true;
            }
        }
        if (numel == 1) {
            td.inKind[i] = LAMB_BRC_KIND_SCALAR;
        } else if (!brc) {
            td.inKind[i] = LAMB_BRC_KIND_SAME;
        } else {
            td.inKind[i] = LAMB_BRC_KIND_BRC;
            anyBrc = true;
        }
    }
    return anyBrc;
}

// 由 ubSize 反解分片长度。setMul 为槽位倍数(双缓冲时为 2)。
template <uint32_t NIN, uint32_t NOUT>
uint32_t LambBrcSolveTileLen(uint64_t ubSize, uint32_t dtSize, uint32_t setMul)
{
    constexpr uint32_t slotNum = LambBrcTilingData<NIN, NOUT>::SlotNum();
    uint32_t alignElems = LAMB_BRC_VREG_BYTES / dtSize;
    uint64_t bytesPerElem = static_cast<uint64_t>(slotNum) * setMul * dtSize + 4U * sizeof(float);
    uint32_t tileLen = static_cast<uint32_t>((ubSize / bytesPerElem / alignElems) * alignElems);
    if (tileLen == 0) {
        tileLen = alignElems;
    }
    return tileLen;
}

// 无广播输入: 按元素平铺分核(与原实现一致)。
template <uint32_t NIN, uint32_t NOUT>
void LambBrcPlanFlat(uint64_t coreNum, uint32_t dtSize, uint64_t total, uint32_t tileLen,
                     LambBrcTilingData<NIN, NOUT>& td)
{
    const uint64_t gmAlign = LAMB_BRC_GM_BLOCK_BYTES / dtSize;
    td.tilingKey = LAMB_BRC_PLAN_FLAT;
    uint64_t tiles = (total + tileLen - 1) / tileLen;
    uint64_t cores = std::min<uint64_t>(coreNum, std::max<uint64_t>(tiles, 1));
    uint64_t perCore = (total + cores - 1) / cores;
    perCore = ((perCore + gmAlign - 1) / gmAlign) * gmAlign; // 对齐到 32B
    td.perCoreElems = perCore;
    td.usedCoreNum = static_cast<uint32_t>((total + perCore - 1) / perCore);
}

// 行/段维步长(广播轴为 0), 供 kernel 从行索引反解源偏移。
template <uint32_t NIN, uint32_t NOUT>
void LambBrcStrides(const std::vector<std::vector<int64_t>>& ci, uint32_t rc, uint32_t splitAxis,
                    LambBrcTilingData<NIN, NOUT>& td)
{
    for (uint32_t i = 0; i < NIN; i++) {
        uint64_t srcBlock = 1;
        for (uint32_t d = splitAxis; d < rc; d++) {
            srcBlock *= static_cast<uint64_t>(ci[i][d]);
        }
        td.srcBlockLen[i] = srcBlock;
        for (uint32_t j = 0; j < splitAxis; j++) {
            if (ci[i][j] == 1) {
                td.effStride[i * LAMB_BRC_MAX_DIM + j] = 0; // 广播轴不推进源地址
                continue;
            }
            uint64_t st = 1;
            for (uint32_t d = j + 1; d < rc; d++) {
                st *= static_cast<uint64_t>(ci[i][d]);
            }
            td.effStride[i * LAMB_BRC_MAX_DIM + j] = st;
        }
    }
}

// 尾段乘积 prod(co[k..rc-1])。
inline uint64_t LambBrcTail(const std::vector<int64_t>& co, uint32_t rc, uint32_t k)
{
    uint64_t p = 1;
    for (uint32_t d = k; d < rc; d++) {
        p *= static_cast<uint64_t>(co[d]);
    }
    return p;
}

// 选择一个分片形态并写回 tiling 字段(不改结构体布局)。
template <uint32_t NIN, uint32_t NOUT>
void LambBrcPlanTiles(uint64_t coreNum, uint32_t dtSize, uint64_t total, const std::vector<int64_t>& co,
                      const std::vector<std::vector<int64_t>>& ci, uint32_t rc, uint32_t tileLen, bool dbEnable,
                      LambBrcTilingData<NIN, NOUT>& td)
{
    // 最大行块: 取"尾段仍装得下分片"的最外层轴 a。
    uint32_t a = rc;
    uint64_t blk = 1;
    for (int32_t k = static_cast<int32_t>(rc); k >= 0; k--) {
        uint64_t len = LambBrcTail(co, rc, static_cast<uint32_t>(k));
        if (len > static_cast<uint64_t>(tileLen)) {
            break;
        }
        a = static_cast<uint32_t>(k);
        blk = len;
    }

    td.innerChunkCnt = dbEnable ? 1U : 0U;
    if (blk == 1 && rc > 0 && co[rc - 1] > 1) {
        // 最内轴自身大于一个分片: 轴内切段。段长为分片长度, 一段恒在一行内。
        uint64_t rowLen = static_cast<uint64_t>(co[rc - 1]);
        uint64_t chunks = (rowLen + tileLen - 1) / tileLen;
        td.tilingKey = LAMB_BRC_PLAN_LONG;
        td.splitAxis = rc - 1;
        td.blockLen = tileLen;
        td.innerChunk = static_cast<uint32_t>(rowLen);
        td.rowsPerTile = static_cast<uint32_t>(chunks);
        td.totalRows = (total / rowLen) * chunks;
        // 分核数恒取平台 AIV 核数, 保持 Block Num 与基线一致; 无分片的核在 kernel 内直接退出。
        td.rowsPerCore = (td.totalRows + coreNum - 1) / coreNum;
        td.usedCoreNum = static_cast<uint32_t>(coreNum);
        LambBrcStrides<NIN, NOUT>(ci, rc, static_cast<uint32_t>(td.splitAxis), td);
        return;
    }

    td.tilingKey = LAMB_BRC_PLAN_TILE;
    td.splitAxis = a;
    td.blockLen = static_cast<uint32_t>(blk);
    uint32_t rowsPerTile = static_cast<uint32_t>(std::max<uint64_t>(static_cast<uint64_t>(tileLen) / blk, 1));
    td.rowsPerTile = rowsPerTile;
    td.totalRows = total / blk;
    td.rowsPerCore = (td.totalRows + coreNum - 1) / coreNum;
    td.usedCoreNum = static_cast<uint32_t>(coreNum);
    LambBrcStrides<NIN, NOUT>(ci, rc, a, td);
}

template <uint32_t NIN, uint32_t NOUT>
ge::graphStatus BuildLambBrcPlan(gert::TilingContext* context, uint64_t coreNum, uint64_t ubSize, uint32_t dtSize,
                                 LambBrcTilingData<NIN, NOUT>& td)
{
    auto outShapePtr = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outShapePtr);
    const gert::Shape& outShape = outShapePtr->GetStorageShape();
    size_t rank = outShape.GetDimNum();
    std::vector<int64_t> rawOut(rank);
    for (size_t d = 0; d < rank; d++) {
        rawOut[d] = outShape.GetDim(d);
    }
    std::vector<std::vector<int64_t>> rawIn(NIN, std::vector<int64_t>(rank, 1));
    OP_CHECK_IF(LambBrcReadShapes<NIN>(context, rank, rawOut, rawIn) != ge::GRAPH_SUCCESS,
                OP_LOGE(context->GetNodeName(), "read input shapes failed"), return ge::GRAPH_FAILED);

    std::vector<int64_t> co;
    std::vector<std::vector<int64_t>> ci(NIN);
    LambBrcCollapse<NIN>(rawOut, rawIn, rank, co, ci);
    uint32_t rc = static_cast<uint32_t>(co.size());
    td.collapsedRank = rc;
    uint64_t total = 1;
    for (uint32_t d = 0; d < rc; d++) {
        td.outShape[d] = static_cast<uint32_t>(co[d]);
        total *= static_cast<uint64_t>(co[d]);
    }
    td.totalNum = total;

    bool anyBrc = LambBrcClassify<NIN, NOUT>(co, ci, rc, td);
    uint32_t tileLen = LambBrcSolveTileLen<NIN, NOUT>(ubSize, dtSize, 1);
    td.tileLen = tileLen;
    if (!anyBrc) {
        LambBrcPlanFlat<NIN, NOUT>(coreNum, dtSize, total, tileLen, td);
        return ge::GRAPH_SUCCESS;
    }

    // 先用单缓冲规划估一次每核分片数, 再决定是否改双缓冲(双缓冲使 tileLen 减半)。
    LambBrcPlanTiles<NIN, NOUT>(coreNum, dtSize, total, co, ci, rc, tileLen, false, td);
    // 双缓冲门槛按“每核分片数”判断: 每核只有 1 个分片时开双缓冲会把 tileLen 减半、分片翻倍而无预取收益。
    uint64_t tilesPerCore = (td.tilingKey == LAMB_BRC_PLAN_LONG) ?
                                td.rowsPerCore :
                                (td.rowsPerCore + td.rowsPerTile - 1) / td.rowsPerTile;
    bool dbEnable = (tilesPerCore >= LAMB_BRC_DB_MIN_TILES);
    if (dbEnable) {
        uint32_t tileLenDb = LambBrcSolveTileLen<NIN, NOUT>(ubSize, dtSize, 2);
        if (tileLenDb > 0) {
            td.tileLen = tileLenDb;
            LambBrcPlanTiles<NIN, NOUT>(coreNum, dtSize, total, co, ci, rc, tileLenDb, true, td);
        }
    }
    return ge::GRAPH_SUCCESS;
}
} // namespace optiling
#endif // LAMB_BRC_TILING_PLAN_NDDMA_H
