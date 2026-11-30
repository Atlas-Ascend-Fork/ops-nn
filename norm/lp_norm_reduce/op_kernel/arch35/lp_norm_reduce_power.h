/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef LP_NORM_REDUCE_POWER_H_
#define LP_NORM_REDUCE_POWER_H_

#include "kernel_operator.h"
#include "simt_api/common_functions.h"
#include "simt_api/device_functions.h"
#include "simt_api/math_functions.h"

namespace NsLpNormReduce {
struct PowerPair {
    float high;
    float low;
};

// Preserve the compensated binary-power products and the overflow-boundary rescaling.
__simt_callee__ inline PowerPair Times(PowerPair a, PowerPair b)
{
    constexpr float inf = __builtin_huge_valf();
    float product = a.high * b.high;
    const bool scale = product == inf;
    if (scale) {
        a.high *= 0.5f;
        a.low *= 0.5f;
        product = a.high * b.high;
    }
    if (!(product < inf)) {
        return {product, 0.0f};
    }
    float error = fmaf(a.high, b.high, -product);
    error = fmaf(a.high, b.low, error);
    error = fmaf(a.low, b.high, error);
    float high = product + error;
    float low = error - (high - product);
    if (scale) {
        high *= 2.0f;
        low *= 2.0f;
    }
    return {high, high < inf ? low : 0.0f};
}

// With |x|^p below 2^126, every intermediate positive power is finite.
__simt_callee__ inline PowerPair TimesFinite(PowerPair a, PowerPair b)
{
    float product = a.high * b.high;
    float error = fmaf(a.high, b.high, -product);
    error = fmaf(a.high, b.low, error);
    error = fmaf(a.low, b.high, error);
    float high = product + error;
    return {high, error - (high - product)};
}

template <typename T>
__simt_callee__ inline float IntegerPower(float x, uint32_t exponent, float lower, float safe, float upper)
{
    if (x <= lower) {
        return 0.0f;
    } else if (x >= upper) {
        return __builtin_huge_valf();
    } else if (!(x < 1.0f || x > 1.0f)) {
        return x; // one or NaN
    } else {
        PowerPair base{x, 0.0f}, result{1.0f, 0.0f};
        for (uint32_t p = exponent; p != 0; p >>= 1U) {
            if ((p & 1U) != 0) {
                if constexpr (std::is_same_v<T, float>) {
                    result = x <= safe ? TimesFinite(result, base) : Times(result, base);
                } else {
                    result.high *= base.high;
                }
            }
            if (p > 1) {
                if constexpr (std::is_same_v<T, float>) {
                    base = x <= safe ? TimesFinite(base, base) : Times(base, base);
                } else {
                    base.high *= base.high;
                }
            }
        }
        return result.high;
    }
}

constexpr uint32_t POWER_THREADS = 256;
template <typename T>
__simt_vf__ __aicore__ LAUNCH_BOUND(POWER_THREADS) inline void IntegerPowerTile(__ubuf__ T* src, __ubuf__ float* dst,
                                                                                uint32_t count, uint32_t exponent,
                                                                                float lower, float safe, float upper)
{
    for (uint32_t i = AscendC::Simt::GetThreadIdx(); i < count; i += POWER_THREADS) {
        float x;
        if constexpr (std::is_same_v<T, bfloat16_t>) {
            x = __uint_as_float(static_cast<uint32_t>(reinterpret_cast<__ubuf__ uint16_t*>(src)[i]) << 16U);
        } else {
            x = static_cast<float>(src[i]);
        }
        x = fabsf(x);
        dst[i] = IntegerPower<T>(x, exponent, lower, safe, upper);
    }
}
// The eight positions belong to a single output. If one necessarily overflows,
// their sum is +Inf unless some position is NaN. Preserve NaNs explicitly.
// Use this only on complete groups of valid reduction lanes (no R padding).
constexpr uint32_t POWER_GROUP = 8;
__simt_vf__ __aicore__ LAUNCH_BOUND(POWER_THREADS) inline void GroupPowerTile(__local_mem__ float* src,
                                                                              __local_mem__ float* dst, uint32_t rows,
                                                                              uint32_t stride, uint32_t exponent,
                                                                              float lower, float safe, float upper)
{
    uint32_t groups = ((rows + POWER_GROUP - 1) / POWER_GROUP) * stride;
    for (uint32_t g = AscendC::Simt::GetThreadIdx(); g < groups; g += POWER_THREADS) {
        const uint32_t row = (g / stride) * POWER_GROUP;
        const uint32_t base = row * stride + g % stride;
        float values[POWER_GROUP];
        const uint32_t len = rows - row < POWER_GROUP ? rows - row : POWER_GROUP;
        bool overflow = false;
        for (uint32_t k = 0; k < len; ++k) {
            values[k] = fabsf(src[base + k * stride]);
            overflow |= values[k] >= upper;
        }
        for (uint32_t k = 0; k < len; ++k) {
            const float x = values[k];
            dst[base + k * stride] = overflow ? (x == x ? __builtin_huge_valf() : x) :
                                                IntegerPower<float>(x, exponent, lower, safe, upper);
        }
    }
}
} // namespace NsLpNormReduce
#endif
