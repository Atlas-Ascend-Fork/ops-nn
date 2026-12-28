/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_CONV3D_V2_TM_TILING_TYPES_H
#define OPS_CONV3D_V2_TM_TILING_TYPES_H

#include <cstdint>
#include "../conv3d_common_utils.h"
#include "conv/common/op_host/op_tiling/arch35/conv_api_tiling_util.h"
#include "conv/common/op_host/op_tiling/arch35/conv_template_utils.h"

namespace optiling {
namespace conv_ops_tiling {
namespace w5hd_mmode_9201 {
int64_t CeilDiv(int64_t value, int64_t divisor);
int64_t AlignUp(int64_t value, int64_t divisor);

namespace detail {
constexpr int64_t FILTER_DEPTH = 3;
constexpr int64_t FILTER_HEIGHT = 3;
constexpr int64_t FILTER_WIDTH = 3;
constexpr int64_t FILTER_HW = conv_tiling::KERNEL_3X3;
constexpr int64_t HALO_ROWS = FILTER_HEIGHT - 1;
// Keep resource arithmetic signed, including differences at padded boundaries.
constexpr int64_t BLOCK = Conv3dCommon::CUBE_UNIT;
constexpr int64_t ROW_BYTES = Conv3dCommon::C0_BYTE_SIZE;
constexpr int64_t TRANS_ALIGN = conv_tiling::WEIGHT_5HD_K_ALIGNED;
constexpr int64_t L0C_ELEM_BYTES = sizeof(float);
constexpr int64_t BIAS_BT_ELEM_BYTES = sizeof(float);
constexpr int64_t DOUBLE_BUFFER = conv_tiling::DOUBLE_BUFFER_NUM;
constexpr int64_t MAX_M_L0 = 512;
constexpr int64_t MAX_N_L0 = 256;
} // namespace detail

struct PlanParams {
    static constexpr int64_t KERNEL_VOLUME = detail::FILTER_DEPTH * detail::FILTER_HW;
    int64_t batch;
    int64_t cin;
    int64_t cout;
    int64_t din;
    int64_t hin;
    int64_t win;
    int64_t dout;
    int64_t hout;
    int64_t wout;
    int64_t padHead;
    int64_t padTop;
    int64_t biasSize;
    bool biasFull;
    int64_t cores;
    int64_t ubSize;
    int64_t l1Size;
    int64_t l0aSize;
    int64_t l0bSize;
    int64_t l0cSize;
    ConvDtype weightDtype = ConvDtype::FLOAT16;
    int64_t elem = conv_tiling::FP16_DTYPE_SIZE; // Matched input/weight/output element size in bytes.
    bool hf32 = false;

    int64_t K0() const;
    int64_t TotalK() const;
};

// L1 and L0 use the same two-bit encoding; L0C has its own flag.
enum BufferMode : int64_t { DB_NONE = 0, DB_A = 1, DB_B = 2, DB_BOTH = DB_A | DB_B };

struct TileConfig {
    int64_t batchDim;
    int64_t doDim;
    int64_t mDim;
    int64_t nDim;
    int64_t mAl1;
    int64_t mL0;
    int64_t nBl1;
    int64_t nL0;
    int64_t kAl1;
    int64_t kBl1;
    int64_t kL0;
    BufferMode l1Pingpong;
    BufferMode l0Pingpong;
    int64_t l0cPingpong;
    int64_t iterateMnOrder;

    bool IsSingleSidedL0() const;
    int64_t SingleSidedOrder() const;
    bool A1Db() const;
    bool B1Db() const;
    bool Al0Db() const;
    bool Bl0Db() const;
    bool Cl0Db() const;
    uint32_t GetBufferFlag() const;
};

} // namespace w5hd_mmode_9201
} // namespace conv_ops_tiling
} // namespace optiling
#endif // OPS_CONV3D_V2_TM_TILING_TYPES_H
