/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "conv3d_v2_tm_tiling_types.h"
#include "../arch35/conv3d_v2_tiling_utils.h"

namespace optiling {
namespace conv_ops_tiling {
namespace w5hd_mmode_9201 {
// The search uses nonnegative sizes but subtracts signed padding from the results.
int64_t CeilDiv(int64_t value, int64_t divisor) { return static_cast<int64_t>(Conv3dCommon::CeilDiv(value, divisor)); }

int64_t AlignUp(int64_t value, int64_t divisor) { return static_cast<int64_t>(Conv3dCommon::AlignUp(value, divisor)); }

int64_t PlanParams::K0() const { return CUBE_MKN_MAP.GetMKN(weightDtype, MKN_K_IDX); }

int64_t PlanParams::TotalK() const { return AlignUp(cin, K0()) * KERNEL_VOLUME; }

bool TileConfig::IsSingleSidedL0() const { return l0Pingpong == DB_A || l0Pingpong == DB_B; }

// ReduceOneK requires M-first for A buffering and N-first for B buffering.
int64_t TileConfig::SingleSidedOrder() const { return l0Pingpong == DB_A ? 0 : 1; }

int64_t TileConfig::A1Db() const { return (l1Pingpong & DB_A) != 0; }

int64_t TileConfig::B1Db() const { return (l1Pingpong & DB_B) != 0; }

int64_t TileConfig::Al0Db() const { return (l0Pingpong & DB_A) != 0; }

int64_t TileConfig::Bl0Db() const { return (l0Pingpong & DB_B) != 0; }

int64_t TileConfig::Cl0Db() const { return l0cPingpong; }

uint32_t TileConfig::GetBufferFlag() const
{
    return (A1Db() ? PB_AL1_IDX : 0U) | (B1Db() ? PB_BL1_IDX : 0U) | (Cl0Db() ? PB_CL0_IDX : 0U) |
           (Al0Db() ? PB_AL0_IDX : 0U) | (Bl0Db() ? PB_BL0_IDX : 0U);
}

} // namespace w5hd_mmode_9201
} // namespace conv_ops_tiling
} // namespace optiling
