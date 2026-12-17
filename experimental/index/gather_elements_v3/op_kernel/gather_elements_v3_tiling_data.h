/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * This file is part of the OpenBOAT project at Harbin Institute of Technology (HIT)
 * and is contributed to the CANN Open Software.
 * Copyright (c) 2025 AISS Group, Harbin Institute of Technology (HIT).
 * All Rights Reserved.
 * Authors (accounts):
 * - Cao Xiaojuan
 * - Su Tonghua <@sutonghua>
 */
/*!
 * \file gather_elements_v3_tiling_data.h
 * \brief tiling data struct
 */

#ifndef __GATHER_ELEMENTS_V3_TILLING_DATA_H__
#define __GATHER_ELEMENTS_V3_TILLING_DATA_H__

constexpr uint32_t GATHER_ELEMENTS_V3_MAX_DIM = 25;

struct GatherElementsV3TilingData {
    uint64_t xPreDim;
    uint64_t xPostDim;
    uint64_t xPreStrides[GATHER_ELEMENTS_V3_MAX_DIM];
    uint64_t xPostStrides[GATHER_ELEMENTS_V3_MAX_DIM];
    uint32_t xGatherDim;
    uint32_t idxPreDim;
    uint32_t idxGatherDim;
    uint32_t idxPostDim;
    uint32_t usedCores;
    uint32_t tileSize;
    uint32_t preDimNum;
    uint32_t postDimNum;
    uint32_t idxPreDims[GATHER_ELEMENTS_V3_MAX_DIM];
    uint32_t idxPostDims[GATHER_ELEMENTS_V3_MAX_DIM];
};
#endif
