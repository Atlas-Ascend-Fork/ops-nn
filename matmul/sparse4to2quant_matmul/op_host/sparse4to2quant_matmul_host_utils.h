/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef SPARSE4TO2QUANT_MATMUL_HOST_UTILS_H
#define SPARSE4TO2QUANT_MATMUL_HOST_UTILS_H

#include <cstdint>
#include <limits>

namespace Sparse4to2QuantMatmulHostUtils {
// On A2/A3 the ND-to-NZ copy uses the unpadded K as a uint16_t source row stride.
constexpr int64_t MAX_K = std::numeric_limits<uint16_t>::max();
constexpr int64_t WEIGHTS_PER_INDEX = 8;
constexpr int64_t PACKED_WEIGHTS_PER_INDEX = WEIGHTS_PER_INDEX / 2;

constexpr bool IsValidK(int64_t k) { return k > 0 && k <= MAX_K; }

constexpr int64_t CompressedK(int64_t k)
{
    return (k + WEIGHTS_PER_INDEX - 1) / WEIGHTS_PER_INDEX * PACKED_WEIGHTS_PER_INDEX;
}

constexpr bool IsValidCompressedK(int64_t compressedK)
{
    return compressedK > 0 && compressedK <= CompressedK(MAX_K) && compressedK % PACKED_WEIGHTS_PER_INDEX == 0;
}
} // namespace Sparse4to2QuantMatmulHostUtils

#endif // SPARSE4TO2QUANT_MATMUL_HOST_UTILS_H
