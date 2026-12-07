/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_batch_matmul_v4_arch31_constants.h
 * \brief KirinX90/Kirin9030 arch31 S8S4 shared constants
 */

#ifndef QUANT_BATCH_MATMUL_V4_ARCH31_CONSTANTS_H
#define QUANT_BATCH_MATMUL_V4_ARCH31_CONSTANTS_H

#include <cstdint>

namespace qbmm_arch31 {

constexpr uint32_t A_FRAC_M = 16U;
constexpr uint32_t A_FRAC_K = 32U;
constexpr uint32_t B_FRAC_N = 16U;
constexpr uint32_t B_FRAC_K = 64U;
constexpr uint32_t A_FRAC_BYTES = A_FRAC_M * A_FRAC_K;
constexpr uint32_t B_FRAC_BYTES = 512U;
constexpr uint32_t INT4_NUMS_IN_INT32 = 8U;
constexpr uint32_t INT32_PER_B_FRAC = B_FRAC_BYTES / sizeof(int32_t);
constexpr uint32_t PER_VEG_NUM = 64U;
constexpr uint32_t L1_K_M1 = 256U;
constexpr uint32_t M1_TILE_N = 128U;
constexpr uint32_t UB_BLOCK_BYTES = 32U;
constexpr int64_t UB_BYTES_PER_ELEM = 10;
constexpr int64_t UB_FIXED_EXTRA_BYTES = 512;

} // namespace qbmm_arch31

#endif // QUANT_BATCH_MATMUL_V4_ARCH31_CONSTANTS_H
