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
 * \file thnn_fused_lstm_cell_tiling_multirow.h
 * \brief DAV_3510 multi-row whole-tile tiling of ThnnFusedLstmCell.
 * Only fills the tiling fields appended after tailSize; the original tiling fields (B, H, BH, col, taskTotal,
 * taskSingle, taskSize, tailSize) keep the formula of the original per-row kernel so that the original kernel
 * stays reachable for the rows wider than one UB plane and for the other SoCs.
 */

#ifndef _THNN_FUSED_LSTM_CELL_TILING_MULTIROW_H_
#define _THNN_FUSED_LSTM_CELL_TILING_MULTIROW_H_

#include <cstdint>
#include "error_util.h"
#include "log/log.h"
#include "tiling/tiling_api.h"
#include "tiling/platform/platform_ascendc.h"

namespace optiling {
namespace ThnnFusedLstmCellMultiRowNS {

// 与 op_kernel/arch35/thnn_fused_lstm_cell_multirow.h 的 UB 模型保持一致(单位: fp32 元素 / 平面 pitch 元素)
constexpr uint32_t MR_ALIGN_ELEMS = 8;            // 32B / sizeof(float)
constexpr uint32_t MR_DATA_F32_EQ = 13;           // sRaw 4 + bPlanes 4 + idx 1 + aPlanes 4
constexpr uint32_t MR_DATA_HALF_EQ = 9;           // fp16/bf16: sHalf 4 + hHalf 4 + cxHalf 1(half 元素)
constexpr uint32_t MR_BIAS_F32_EQ = 8;            // bIh planes 4 + bHh planes 4
constexpr uint32_t MR_DMA_SLACK_BYTES = 32;       // DataCopyPad 的 UB 侧按 32B 块落盘
constexpr uint32_t MR_VEC_READ_SLACK_BYTES = 256; // 向量整 repeat 越界读余量
constexpr uint32_t MR_UB_RSV_SIZE = 8 * 1024;
// 多行路径要求一个 tile 至少容纳的整行数: 每 tile 的搬入/搬出与队列同步在单缓冲下不与计算重叠,
// 行数过少时(单 tile 的固定开销摊不薄)原 per-row kernel 更快
constexpr uint32_t MR_MIN_ROWS_PER_TILE = 5;

struct MultiRowTiling {
    uint32_t tileRows = 0;     // 一个 tile 的整行数
    uint32_t multiRowMode = 0; // 1 = 多行整 tile 路径
    uint32_t usedCores = 0;    // 多行路径的 blockDim
};

// 多行路径只在 DAV_3510 且 H <= planeElems 时启用; planeElems 为 host 侧计算的单平面容量, 单平面放不下
// MR_MIN_ROWS_PER_TILE 整行时不启用。未启用时 multiRowMode = 0, 追加字段全为 0, 原 tiling 字段与 blockDim
// 保持基线口径
// DAV_3510 架构对应 Short SoC 版本 Ascend950 与 Ascend350. 这里用 tiling 平台信息查询 SoC 版本, 不使用
// ops::IsDav3510Arch(): 后者依赖 rtGetSocSpec(libruntime), 会使本算子的 host UT 无法链接
inline bool IsDav3510SocVersion(platform_ascendc::SocVersion socVersion)
{
    return socVersion == platform_ascendc::SocVersion::ASCEND950 ||
           socVersion == platform_ascendc::SocVersion::ASCEND350;
}

inline ge::graphStatus FillMultiRowTiling(const gert::TilingContext* context, platform_ascendc::SocVersion socVersion,
                                          uint64_t batch, uint64_t hidden, uint64_t ubByteSize, uint32_t aivNum,
                                          MultiRowTiling& multiRow)
{
    multiRow = MultiRowTiling{};
    if (!IsDav3510SocVersion(socVersion) || batch == 0ULL || hidden == 0ULL || aivNum == 0U) {
        return ge::GRAPH_SUCCESS;
    }
    auto inputDesc = context->GetInputDesc(0);
    if (inputDesc == nullptr) {
        OP_LOGE_WITH_INVALID_INPUT(context->GetNodeName(), "inputGates");
        return ge::GRAPH_FAILED;
    }
    ge::DataType dtype = inputDesc->GetDataType();
    bool isHalf = (dtype == ge::DT_FLOAT16) || (dtype == ge::DT_BF16);
    if (!isHalf && dtype != ge::DT_FLOAT) {
        return ge::GRAPH_SUCCESS;
    }
    // 每平面 pitch 元素的 UB 开销: 数据队列 + 常驻 bias 门平面; 两个队列各留 32B 搬运余量与 256B 向量越界读余量
    uint64_t planeBytes = (MR_DATA_F32_EQ + MR_BIAS_F32_EQ) * sizeof(float) + (isHalf ? MR_DATA_HALF_EQ * 2U : 0ULL);
    uint64_t baseBytes = 2U * (MR_DMA_SLACK_BYTES + MR_VEC_READ_SLACK_BYTES);
    uint64_t usableUb = ubByteSize > static_cast<uint64_t>(MR_UB_RSV_SIZE) ? ubByteSize - MR_UB_RSV_SIZE : 0ULL;
    if (usableUb <= baseBytes) {
        OP_LOGE(context->GetNodeName(), "UB size %llu is too small for multi-row tiling.",
                static_cast<unsigned long long>(ubByteSize));
        return ge::GRAPH_FAILED;
    }
    uint64_t maxPlaneElems = (usableUb - baseBytes) / planeBytes / MR_ALIGN_ELEMS * MR_ALIGN_ELEMS;
    if (hidden > maxPlaneElems) {
        return ge::GRAPH_SUCCESS; // 宽行: 单平面放不下一整行, 保持原 kernel
    }
    // 紧凑 bias 落地区: bIh[4H] + bHh[4H] 的 fp32(各向上取整到 32B), fp16/bf16 再加各自的原始 dtype 副本
    uint64_t compactCpF = (hidden * 4U + MR_ALIGN_ELEMS - 1U) / MR_ALIGN_ELEMS * MR_ALIGN_ELEMS;
    uint64_t compactCpH = (hidden * 4U + 2U * MR_ALIGN_ELEMS - 1U) / (2U * MR_ALIGN_ELEMS) * (2U * MR_ALIGN_ELEMS);
    uint64_t fixedBytes = baseBytes + compactCpF * 2U * sizeof(float) + (isHalf ? compactCpH * 2U * 2U : 0ULL);
    uint64_t planeElems = usableUb > fixedBytes ?
                              (usableUb - fixedBytes) / planeBytes / MR_ALIGN_ELEMS * MR_ALIGN_ELEMS :
                              0ULL;
    if (planeElems > static_cast<uint64_t>(0xFFFFFFFFULL)) {
        planeElems = 0xFFFFFFFFULL / MR_ALIGN_ELEMS * MR_ALIGN_ELEMS;
    }
    // 整行 tile: tileRows 行 x H 列, pitch = align8(tileRows*H) <= planeElems(planeElems 为 8 的倍数)
    uint64_t tileRows = planeElems / hidden; // hidden <= planeElems 时恒 >= 1
    if (tileRows >= static_cast<uint64_t>(MR_MIN_ROWS_PER_TILE)) {
        // 每核处理一段连续的行 [idx*rowsPerCore, min((idx+1)*rowsPerCore, batch)), rowsPerCore 与 tail 的切分由 kernel
        // 按 batch / usedCores 自行计算; 这里只下发 tileRows 与 usedCores
        uint64_t usedCores = batch < static_cast<uint64_t>(aivNum) ? batch : static_cast<uint64_t>(aivNum);
        multiRow.tileRows = static_cast<uint32_t>(tileRows);
        multiRow.multiRowMode = 1U;
        multiRow.usedCores = static_cast<uint32_t>(usedCores);
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace ThnnFusedLstmCellMultiRowNS
} // namespace optiling

#endif // _THNN_FUSED_LSTM_CELL_TILING_MULTIROW_H_
