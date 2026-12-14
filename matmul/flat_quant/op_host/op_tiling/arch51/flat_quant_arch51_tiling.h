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
 * \file flat_quant_arch51_tiling.h
 * \brief FlatQuant arch51 (DAV_5162) tiling entry, dispatched from flat_quant_tiling.cpp.
 */
#ifndef FLAT_QUANT_ARCH51_TILING_H
#define FLAT_QUANT_ARCH51_TILING_H

#include "../flat_quant_tiling.h"
#include "exe_graph/runtime/tiling_context.h"

namespace optiling {
constexpr uint32_t FLATQUANT_ARCH51_TILING_KEY = 7;
constexpr uint32_t FLATQUANT_ARCH51_DECODE_KEY = 8;

BEGIN_TILING_DATA_DEF(FlatQuantArch51TilingData)
// x shape: [totalTokens, n1, n2] (repo convention K/M/N: K=token count, M=n1, N=n2)
TILING_DATA_FIELD_DEF(uint64_t, totalTokens);
TILING_DATA_FIELD_DEF(uint64_t, n1);
TILING_DATA_FIELD_DEF(uint64_t, n2);
TILING_DATA_FIELD_DEF(uint64_t, tokensPerCore);
TILING_DATA_FIELD_DEF(uint64_t, kChunk1);      // round1 (x @ P2) K-chunk, divides n2
TILING_DATA_FIELD_DEF(uint64_t, kChunk2);      // round2 (P1 @ tmp) K-chunk, divides n1
TILING_DATA_FIELD_DEF(float, clipRatio);       // (0, 1]
TILING_DATA_FIELD_DEF(float, dstTypeMax);      // 127.0f (int8)
TILING_DATA_FIELD_DEF(float, typeMaxOverClip); // dstTypeMax / clipRatio, host-precomputed
TILING_DATA_FIELD_DEF(float, clipOverTypeMax); // clipRatio / dstTypeMax, host-precomputed
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(FlatQuant_7, FlatQuantArch51TilingData)
REGISTER_TILING_DATA_CLASS(FlatQuant_8, FlatQuantArch51TilingData)

ge::graphStatus RunFlatQuantArch51Tiling(gert::TilingContext* context);
} // namespace optiling

#endif // FLAT_QUANT_ARCH51_TILING_H
