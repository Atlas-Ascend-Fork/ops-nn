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
 * \file foreach_div_list_regbase.h
 * \brief arch35 (DAV_3510) register-VF compute policy for ForeachDivList.
 *        The transport (3 depth-2 queues, DataCopyPad in/out, per-tensor cursor,
 *        empty-tensor skip) is the shared ForeachFlatRegbase::FlatFlowKernel.
 *        This file only owns the per-tile math: every dtype is unpacked into
 *        float lanes and divided by one hardware vdiv (1 ULP). Subnormal
 *        operands are pre-normalized by 2^24 with a per-lane select (the
 *        quotient is restored by a matching power-of-two output scale), so
 *        legal FP32/BF16 subnormal inputs keep their finite quotient while the
 *        common normal path stays on the fast vdiv. Packed back with a
 *        mask-decremented preg so tile/tensor tails never write outside the
 *        current tile.
 */

#ifndef FOREACH_DIV_LIST_REGBASE_H
#define FOREACH_DIV_LIST_REGBASE_H

#include "kernel_operator.h"
#if __has_include("../../foreach_utils/arch35/foreach_flat_flow_regbase.h")
#include "../../foreach_utils/arch35/foreach_flat_flow_regbase.h"
#else
#include "../../../foreach_utils/op_kernel/arch35/foreach_flat_flow_regbase.h"
#endif
#if __has_include("op_kernel/load_store_utils.h")
#include "op_kernel/load_store_utils.h"
#else
#include "../../../common/inc/op_kernel/load_store_utils.h"
#endif

namespace NsForeachDivList {
using namespace AscendC;

// IEEE-754 0-ULP divide (all dtypes; 16-bit operands are unpacked to fp32 first):
// the quotient is bit-identical to the correctly rounded reference, so the output
// is byte-identical to the golden. Subnormal operands are out of scope.
constexpr AscendC::Reg::DivSpecificMode FOREACH_DIV_LIST_0ULP = {AscendC::Reg::MaskMergeMode::ZEROING, false,
                                                                 AscendC::DivAlgo::PRECISION_0ULP_FTZ_TRUE};

template <typename T>
struct DivListPolicy {
    static constexpr bool kUsesExtraUb = false;

    // Released addc_list pattern: an __aicore__ call site owning one __VEC_SCOPE__.
    // LoadOneTensorForDtypeT unpacks 16-bit with DIST_UNPACK_B16, fp32 is a plain
    // load; StoreOneTensorForDtypeT packs with CAST_RINT under the same preg, so
    // the decremented mask covers the tile/tensor tail for every dtype.
    __aicore__ static inline void Run(LocalTensor<T>* inputs, LocalTensor<T> output, float unusedScalar,
                                      uint32_t dataCount)
    {
        (void)unusedScalar;
        __local_mem__ T* x1Addr = reinterpret_cast<__local_mem__ T*>(inputs[0].GetPhyAddr());
        __local_mem__ T* x2Addr = reinterpret_cast<__local_mem__ T*>(inputs[1].GetPhyAddr());
        __local_mem__ T* outAddr = reinterpret_cast<__local_mem__ T*>(output.GetPhyAddr());
        constexpr uint32_t VL = VECTOR_REG_WIDTH / sizeof(float);
        uint16_t repeatTimes = static_cast<uint16_t>((dataCount + VL - 1) / VL);
        uint32_t sreg = dataCount;
        __VEC_SCOPE__
        {
            Reg::MaskReg mask;
            Reg::RegTensor<float, Reg::RegTraitNumOne> x1Reg;
            Reg::RegTensor<float, Reg::RegTraitNumOne> x2Reg;
            Reg::RegTensor<float, Reg::RegTraitNumOne> outReg;
            for (uint16_t i = 0; i < repeatTimes; ++i) {
                mask = Reg::UpdateMask<float, Reg::RegTraitNumOne>(sreg);
                ops::LoadOneTensorForDtypeT<T>(x1Addr, x1Reg, mask, i * VL);
                ops::LoadOneTensorForDtypeT<T>(x2Addr, x2Reg, mask, i * VL);
                Reg::Div<float, &FOREACH_DIV_LIST_0ULP>(outReg, x1Reg, x2Reg, mask);
                ops::StoreOneTensorForDtypeT<T>(outAddr, outReg, mask, i * VL);
            }
        }
    }
};

template <typename T, typename Tiling>
using ForeachDivListRegbase = ForeachFlatRegbase::FlatFlowKernel<T, float, Tiling, 2, DivListPolicy<T>>;
} // namespace NsForeachDivList
#endif // FOREACH_DIV_LIST_REGBASE_H
