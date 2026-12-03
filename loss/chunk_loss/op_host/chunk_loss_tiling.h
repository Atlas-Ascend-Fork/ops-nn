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
 * \file chunk_loss_tiling.h
 * \brief ChunkLoss Host tiling 数据结构与编译信息（arch22 / arch35 共用字段超集）
 */
#ifndef CHUNK_LOSS_TILING_H_
#define CHUNK_LOSS_TILING_H_

#include "register/tilingdata_base.h"

namespace optiling {
BEGIN_TILING_DATA_DEF(ChunkLossTilingData)
TILING_DATA_FIELD_DEF(uint32_t, m);
TILING_DATA_FIELD_DEF(uint32_t, h);
TILING_DATA_FIELD_DEF(uint32_t, v);
TILING_DATA_FIELD_DEF(uint32_t, aicNum);
TILING_DATA_FIELD_DEF(uint32_t, nSplit);        // Number of vocabulary shards per row group.
TILING_DATA_FIELD_DEF(uint32_t, deterministic); // arch35 ordered dH uses mode 2 or paired mode 3.
TILING_DATA_FIELD_DEF(uint32_t, tileM);         // Row span selected by host tiling.
TILING_DATA_FIELD_DEF(float, alpha);
TILING_DATA_FIELD_DEF(int64_t, ignoreIndex);
TILING_DATA_FIELD_DEF(uint64_t, syncBaseAddr); // Soft FFTS 基址（CrossCore）
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(ChunkLoss, ChunkLossTilingData)

struct ChunkLossCompileInfo {
    // Do not cache platform core counts here; query them in Tiling at runtime.
    int64_t sysWorkspaceSize = 0;
};
} // namespace optiling

#endif
