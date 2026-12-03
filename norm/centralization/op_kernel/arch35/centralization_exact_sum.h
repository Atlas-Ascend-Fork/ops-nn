/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef OPS_NORM_CENTRALIZATION_EXACT_SUM_H_
#define OPS_NORM_CENTRALIZATION_EXACT_SUM_H_

#include "kernel_operator.h"

namespace Centralization {

// Accumulate FP32 values as signed integers in units of 2^-149. The largest finite value uses
// 277 bits. Eleven 32-bit words also cover an INT64_MAX reduction count and the sign.
class CentralizationExactSum {
public:
    __aicore__ inline void Add(float value)
    {
        uint32_t bits;
        __builtin_memcpy(&bits, &value, sizeof(bits));
        const uint32_t exponent = (bits >> kFractionBits) & 0xffU;
        if (exponent == 0xffU) {
            nonFinite_ += value;
            return;
        }
        AddFinite(bits, 0);
    }

    __aicore__ inline void Mean(int64_t count, float& high, float& low)
    {
        if (nonFinite_ != 0.0f) {
            high = nonFinite_;
            low = 0.0f;
            return;
        }
        const uint64_t divisor = static_cast<uint64_t>(count);
        const uint32_t highBits = RoundedQuotient(divisor);
        high = FromBits(highBits);
        low = 0.0f;
        if ((highBits & ~kSign) == 0) {
            return;
        }
        // Subtract high * count in the same integer units before rounding the residual.
        uint64_t multiplier = divisor;
        for (uint32_t shift = 0; multiplier != 0; ++shift, multiplier >>= 1) {
            if (multiplier & 1U) {
                AddFinite(highBits ^ kSign, shift);
            }
        }
        low = FromBits(RoundedQuotient(divisor));
    }

private:
    static constexpr uint32_t kFractionBits = 23;
    static constexpr uint32_t kHiddenBit = 1U << kFractionBits;
    static constexpr uint32_t kSign = 1U << 31;
    static constexpr int32_t kWords = 11;

    __aicore__ static inline float FromBits(uint32_t bits)
    {
        float value;
        __builtin_memcpy(&value, &bits, sizeof(value));
        return value;
    }

    __aicore__ inline void AddFinite(uint32_t bits, uint32_t extraShift)
    {
        const uint32_t exponent = (bits >> kFractionBits) & 0xffU;
        const uint32_t mantissa = (bits & (kHiddenBit - 1)) | (exponent == 0 ? 0U : kHiddenBit);
        const uint32_t shift = (exponent == 0 ? 0U : exponent - 1) + extraShift;
        int64_t carry = static_cast<int64_t>(mantissa) << (shift % 32);
        if ((bits & kSign) != 0) {
            carry = -carry;
        }
        for (uint32_t i = shift / 32; i < kWords && carry != 0; ++i) {
            carry += words_[i];
            words_[i] = static_cast<uint32_t>(carry);
            carry >>= 32;
        }
    }

    __aicore__ inline void Negate()
    {
        uint64_t carry = 1;
        for (int32_t i = 0; i < kWords; ++i) {
            carry += ~words_[i];
            words_[i] = static_cast<uint32_t>(carry);
            carry >>= 32;
        }
    }

    __aicore__ inline uint32_t RoundedQuotient(uint64_t divisor)
    {
        const bool negative = (words_[kWords - 1] & kSign) != 0;
        if (negative) {
            Negate();
        }
        uint64_t remainder = 0;
        uint32_t mantissa = 0;
        uint32_t discarded = 0;
        bool guard = false;
        bool sticky = false;
        // Binary long division. The remainder stays below the positive int64 divisor, so
        // shifting it by one fits in uint64. Keep 24 significant bits and the rounding bits.
        for (int32_t bit = kWords * 32 - 1; bit >= 0; --bit) {
            remainder = (remainder << 1) | ((words_[bit / 32] >> (bit % 32)) & 1U);
            const bool quotientBit = remainder >= divisor;
            if (quotientBit) {
                remainder -= divisor;
            }
            if (mantissa < kHiddenBit) {
                mantissa = (mantissa << 1) | static_cast<uint32_t>(quotientBit);
            } else if (discarded++ == 0) {
                guard = quotientBit;
            } else {
                sticky |= quotientBit;
            }
        }
        if (negative) {
            Negate();
        }
        const bool odd = (mantissa & 1U) != 0;
        const uint64_t twiceRemainder = remainder << 1;
        const bool roundUp = discarded == 0 ? twiceRemainder > divisor || (twiceRemainder == divisor && odd) :
                                              guard && (sticky || remainder != 0 || odd);
        // In subnormal units the last retained bit is 2^discarded. Adding the hidden bit
        // already present in mantissa produces the biased exponent for normal results.
        return (negative ? kSign : 0U) | ((discarded << kFractionBits) + mantissa + static_cast<uint32_t>(roundUp));
    }

    uint32_t words_[kWords]{};
    float nonFinite_ = 0.0f;
};

} // namespace Centralization
#endif
