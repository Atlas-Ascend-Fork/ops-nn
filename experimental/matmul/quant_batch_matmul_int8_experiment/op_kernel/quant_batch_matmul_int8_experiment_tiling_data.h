/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 *
 * Copyright (c) 2026 dhltat.
 */

/*!
 * \file quant_batch_matmul_int8_experiment_tiling_data.h
 * \brief Tiling data for QuantBatchMatmulInt8Experiment.
 */

#ifndef _QUANTBATCHMATMULINT8EXPERIMENT_TILING_DATA_H_
#define _QUANTBATCHMATMULINT8EXPERIMENT_TILING_DATA_H_

#include "register/tilingdata_base.h"
#if __has_include("tiling/tiling_api.h")
#include "tiling/tiling_api.h"
#else
#include "tiling_api.h"
#endif

namespace optiling {
BEGIN_TILING_DATA_DEF(QuantBatchMatmulInt8ExperimentTilingData)
TILING_DATA_FIELD_DEF(int64_t, totalNum);
TILING_DATA_FIELD_DEF(int64_t, blockFactor);
TILING_DATA_FIELD_DEF(int64_t, ubFactor);
TILING_DATA_FIELD_DEF(int64_t, m);
TILING_DATA_FIELD_DEF(int64_t, n);
TILING_DATA_FIELD_DEF(int64_t, k);
TILING_DATA_FIELD_DEF(int64_t, x1Dim0);
TILING_DATA_FIELD_DEF(int64_t, x1Dim1);
TILING_DATA_FIELD_DEF(int64_t, x2Dim0);
TILING_DATA_FIELD_DEF(int64_t, x2Dim1);
TILING_DATA_FIELD_DEF(int64_t, scaleLen);
TILING_DATA_FIELD_DEF(int64_t, transposeX1);
TILING_DATA_FIELD_DEF(int64_t, transposeX2);
TILING_DATA_FIELD_DEF(int64_t, nTileNum);
TILING_DATA_FIELD_DEF(int64_t, colTile);
TILING_DATA_FIELD_DEF(uint64_t, workspacePerCore);
TILING_DATA_FIELD_DEF_STRUCT(TCubeTiling, matmulTiling);
END_TILING_DATA_DEF;

REGISTER_TILING_DATA_CLASS(QuantBatchMatmulInt8Experiment, QuantBatchMatmulInt8ExperimentTilingData)
} // namespace optiling

#endif
