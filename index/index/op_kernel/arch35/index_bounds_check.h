/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef ASCENDC_INDEX_BOUNDS_CHECK_H_
#define ASCENDC_INDEX_BOUNDS_CHECK_H_

#include "kernel_operator.h"
#include "utils/debug/asc_assert.h"
#include "index_tiling_data.h"

namespace Index {
using namespace AscendC;

constexpr Reg::CastTrait INDEX_I64_TO_I32_CAST_TRAIT = {Reg::RegLayout::ZERO, Reg::SatMode::SAT,
                                                        Reg::MaskMergeMode::ZEROING, RoundMode::CAST_NONE};

template <typename P, const Reg::RegTrait& regTrait = Reg::RegTraitNumOne>
__simd_vf__ inline void CheckIndicesAndCastVF(__ubuf__ P* src, __ubuf__ int32_t* dst, P lowerBound, P upperBound,
                                              uint32_t count, __ubuf__ uint32_t* result)
{
    constexpr uint32_t regNum = std::is_same<P, int64_t>::value ? INDEX_I64_REG_NUM : 1;
    constexpr uint32_t repeatElm = regNum * GetVecLen() / sizeof(P);
    const uint16_t repeatTimes = (count + repeatElm - 1) / repeatElm;
    Reg::RegTensor<P, regTrait> indices;
    Reg::MaskReg lowerMask;
    Reg::MaskReg upperMask;
    Reg::MaskReg invalidMask = Reg::CreateMask<P, Reg::MaskPattern::ALLF, regTrait>();
    Reg::MaskReg allMask = Reg::CreateMask<P, Reg::MaskPattern::ALL, regTrait>();
    uint32_t remaining = count;
    for (uint16_t i = 0; i < repeatTimes; ++i) {
        Reg::MaskReg validMask = Reg::UpdateMask<P, regTrait>(remaining);
        Reg::LoadAlign(indices, src + i * repeatElm);
        Reg::Compares<P, CMPMODE::LT>(lowerMask, indices, lowerBound, validMask);
        Reg::Compares<P, CMPMODE::GT>(upperMask, indices, upperBound, validMask);
        Reg::Or(lowerMask, lowerMask, upperMask, validMask);
        Reg::Or(invalidMask, invalidMask, lowerMask, allMask);
        Reg::RegTensor<P, regTrait> safeIndices;
        Reg::Duplicate(safeIndices, static_cast<P>(0), allMask);
        Reg::Select(indices, safeIndices, indices, lowerMask);
        if constexpr (std::is_same<P, int64_t>::value) {
            Reg::RegTensor<int32_t> converted;
            Reg::Cast<int32_t, int64_t, INDEX_I64_TO_I32_CAST_TRAIT>(converted, indices, validMask);
            Reg::StoreAlign(dst + i * repeatElm, converted, validMask);
        } else {
            Reg::StoreAlign(dst + i * repeatElm, indices, validMask);
        }
    }
    Reg::RegTensor<uint32_t> flags;
    Reg::Duplicate(flags, static_cast<uint32_t>(1), invalidMask);
    Reg::MaskReg all32 = Reg::CreateMask<uint32_t, Reg::MaskPattern::ALL>();
    Reg::Reduce<Reg::ReduceType::MAX>(flags, flags, all32);
    Reg::StoreAlign<uint32_t, Reg::StoreDist::DIST_FIRST_ELEMENT_B32>(result, flags, all32);
}

} // namespace Index

#endif // ASCENDC_INDEX_BOUNDS_CHECK_H_
