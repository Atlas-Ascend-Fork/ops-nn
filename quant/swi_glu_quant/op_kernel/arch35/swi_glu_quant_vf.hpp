/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file swi_glu_quant_vf.hpp
 * \brief RegBase (VF) silu(gate)*up for SwiGluQuant. gate/up are loaded once and the
 *        product is produced as FP32 in registers, eliminating the intermediate UB
 *        round-trips and PipeBarriers of the MemBase path. Operation order mirrors
 *        swi_glu_quant.h::Compute: silu(x) = x / (1 + exp(-x)).
 */
#ifndef SWI_GLU_QUANT_VF_HPP
#define SWI_GLU_QUANT_VF_HPP

#include "kernel_operator.h"

namespace SwiGluQuantVf {
using namespace AscendC;

constexpr Reg::CastTrait CAST_TO_FLOAT = {
    Reg::RegLayout::ZERO,
    Reg::SatMode::UNKNOWN,
    Reg::MaskMergeMode::ZEROING,
    RoundMode::UNKNOWN,
};

// out(fp32) = up * silu(gate); storage may be 16-bit (half/bf16) or 32-bit (fp32),
// compute is always FP32.
template <typename inType, typename calcType>
__simd_vf__ inline void SwiGluQuantMulVf(__ubuf__ calcType* outAddr, __ubuf__ inType* gateAddr, __ubuf__ inType* upAddr,
                                         uint32_t dataCount)
{
    static_assert(sizeof(calcType) == 4, "VF path expects FP32 compute");
    constexpr uint32_t VL = VECTOR_REG_WIDTH / sizeof(calcType);
    uint16_t repeatTimes = static_cast<uint16_t>(CeilDivision(dataCount, VL));
    uint32_t remain = dataCount;
    Reg::MaskReg mask;
    Reg::RegTensor<calcType, Reg::RegTraitNumOne> gateFloat;
    Reg::RegTensor<calcType, Reg::RegTraitNumOne> upFloat;
    Reg::RegTensor<calcType, Reg::RegTraitNumOne> denom;
    Reg::RegTensor<calcType, Reg::RegTraitNumOne> silu;
    if constexpr (sizeof(inType) == 2) {
        Reg::RegTensor<inType, Reg::RegTraitNumOne> gateStorage;
        Reg::RegTensor<inType, Reg::RegTraitNumOne> upStorage;
        for (uint16_t repeatIdx = 0; repeatIdx < repeatTimes; ++repeatIdx) {
            mask = Reg::UpdateMask<calcType, Reg::RegTraitNumOne>(remain);
            Reg::LoadAlign<inType, Reg::LoadDist::DIST_UNPACK_B16>(gateStorage, gateAddr + repeatIdx * VL);
            Reg::LoadAlign<inType, Reg::LoadDist::DIST_UNPACK_B16>(upStorage, upAddr + repeatIdx * VL);
            Reg::Cast<calcType, inType, CAST_TO_FLOAT>(gateFloat, gateStorage, mask);
            Reg::Cast<calcType, inType, CAST_TO_FLOAT>(upFloat, upStorage, mask);
            Reg::Muls(denom, gateFloat, calcType(-1.0), mask);
            Reg::Exp(denom, denom, mask);
            Reg::Adds(denom, denom, calcType(1.0), mask);
            Reg::Div(silu, gateFloat, denom, mask);
            Reg::Mul(silu, silu, upFloat, mask);
            Reg::StoreAlign<calcType, Reg::StoreDist::DIST_NORM_B32>(outAddr + repeatIdx * VL, silu, mask);
        }
    } else {
        for (uint16_t repeatIdx = 0; repeatIdx < repeatTimes; ++repeatIdx) {
            mask = Reg::UpdateMask<calcType, Reg::RegTraitNumOne>(remain);
            Reg::LoadAlign<inType, Reg::LoadDist::DIST_NORM>(gateFloat, gateAddr + repeatIdx * VL);
            Reg::LoadAlign<inType, Reg::LoadDist::DIST_NORM>(upFloat, upAddr + repeatIdx * VL);
            Reg::Muls(denom, gateFloat, calcType(-1.0), mask);
            Reg::Exp(denom, denom, mask);
            Reg::Adds(denom, denom, calcType(1.0), mask);
            Reg::Div(silu, gateFloat, denom, mask);
            Reg::Mul(silu, silu, upFloat, mask);
            Reg::StoreAlign<calcType, Reg::StoreDist::DIST_NORM_B32>(outAddr + repeatIdx * VL, silu, mask);
        }
    }
}

} // namespace SwiGluQuantVf
#endif // SWI_GLU_QUANT_VF_HPP
