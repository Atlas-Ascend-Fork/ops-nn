/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef INDEX_FAST_TILING_H
#define INDEX_FAST_TILING_H

#include <cstdint>

namespace Index {
constexpr uint32_t kModeWideGather = 1;
constexpr uint32_t kModeRowGather = 2;
constexpr uint32_t kModePointGather = 3;
constexpr uint32_t kModeBatchGather = 4;
constexpr uint32_t kPointThreads = 128;

struct IndexFastTilingData {
    int64_t extent;
    int64_t width; // Zero for one index tensor.
    int64_t rowBytes;
    int64_t tilesPerRow;
    uint32_t rows;
    uint32_t tileBytes;
    uint32_t slices;
    uint32_t mode;
};
} // namespace Index
#endif // INDEX_FAST_TILING_H
