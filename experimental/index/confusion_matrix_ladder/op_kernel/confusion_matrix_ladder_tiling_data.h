/**
 * Copyright (c) 2026 sohnkee and dhltat.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file confusion_matrix_ladder_tiling_data.h
 * \brief tiling data struct
 */

#ifndef _CONFUSIONMATRIXLADDER_TILING_DATA_H_
#define _CONFUSIONMATRIXLADDER_TILING_DATA_H_

#include <cstdint>

constexpr int32_t CONFUSION_MATRIX_LADDER_DTYPE_INT32 = 0;
constexpr int32_t CONFUSION_MATRIX_LADDER_DTYPE_INT64 = 1;
constexpr int32_t CONFUSION_MATRIX_LADDER_DTYPE_FLOAT32 = 2;
constexpr int32_t CONFUSION_MATRIX_LADDER_RESERVED_SPLIT_OUTPUT = 1;
constexpr int32_t CONFUSION_MATRIX_LADDER_RESERVED_VECTOR_FILTER_SPARSE = 2;

struct ConfusionMatrixLadderTilingData {
    int64_t totalNum = 0;
    int64_t blockFactor = 1;
    int64_t numClasses = 0;
    int32_t labelsDtype = 0;
    int32_t predictionsDtype = 0;
    int32_t weightsDtype = 0;
    int32_t outputDtype = 0;
    int32_t hasWeights = 0;
    int32_t reserved = 0;
};

#endif
