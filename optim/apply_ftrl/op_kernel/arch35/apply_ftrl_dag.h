/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file apply_ftrl_dag.h
 * \brief
 */

#ifndef CANN_CUSTOM_OPS_APPLY_FTRL_DAG_H
#define CANN_CUSTOM_OPS_APPLY_FTRL_DAG_H

#include "atvoss/util/dag.h"
#include "atvoss/util/vec.h"
#include "atvoss/util/placeholder.h"

#ifdef __CCE_AICORE__
#include "kernel_operator.h"
#endif

namespace ApplyFtrlOp {
using namespace Ops::Base;

#ifdef __CCE_AICORE__
// Scalar widening that is bit-identical to Vec::Cast<T, U, CAST_MODE_NONE> applied to a
// broadcast tile: bf16 must go through ToFloat (bisheng rejects the direct static_cast),
// while half -> float and float -> float are exact.
template <typename T, typename U>
__aicore__ inline T ScalarToCompute(U value)
{
    if constexpr (AscendC::IsSameType<bfloat16_t, U>::value) {
        return AscendC::ToFloat(value);
    } else {
        return static_cast<T>(value);
    }
}
#endif

// ---------------------------------------------------------------------------
// Fused hand-written VF nodes (register-resident, no intermediate LocalTensor).
//
// Each node reproduces the *exact* instruction sequence of the framework node
// chain it replaces; only the intermediate UB materialization is removed. All
// arithmetic instructions are IEEE-exact single operations, so the per-element
// result is bit-identical (0-ULP) to the unfused DAG. The precision-sensitive
// ops (Vec::Power, Vec::Div, Vec::Cast) intentionally stay as
// regular DAG nodes.
//
// Formula order is preserved end to end:
//   accum_new = accum + grad * grad
//   correction = ((accum_new^-lr_power - accum^-lr_power) * var) / lr
//   linear_new = linear + (grad - correction)
//   x_res      = sign(linear_new) * l1 - linear_new
//   quadratic  = accum_new^-lr_power / lr + 2 * l2
//   var        = |linear_new| > l1 ? x_res / quadratic : 0
// ---------------------------------------------------------------------------

// accum_new = accum + grad * grad
// replaces: Mul(grad, grad) + Add(accum, ...)              [2 nodes -> 1 node]
template <typename T>
struct CalcAccumNew : public Vec::ElemwiseBinaryOP<T, T, T> {
    __aicore__ inline CalcAccumNew(LocalTensor<T>& accumNew, LocalTensor<T>& accum, LocalTensor<T>& grad, int32_t count)
    {
#ifdef __CCE_AICORE__
        constexpr uint32_t LANES = AscendC::GetVecLen() / sizeof(T);
        const uint32_t totalLen = static_cast<uint32_t>(count);
        const uint16_t repeats = static_cast<uint16_t>((totalLen + LANES - 1) / LANES);
        static_assert(std::is_same<T, float>::value, "ApplyFtrl fused VF nodes run in FP32");
        __ubuf__ T* accumAddr = (__ubuf__ T*)accum.GetPhyAddr();
        __ubuf__ T* gradAddr = (__ubuf__ T*)grad.GetPhyAddr();
        __ubuf__ T* outAddr = (__ubuf__ T*)accumNew.GetPhyAddr();
        __VEC_SCOPE__
        {
            AscendC::Reg::MaskReg preg;
            AscendC::Reg::RegTensor<T> accumReg, gradReg, gradSquareReg, accumNewReg;
            for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
                const uint32_t offset = repeat * LANES;
                uint32_t remaining = totalLen - offset;
                preg = AscendC::Reg::UpdateMask<T>(remaining);
                AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_NORM>(accumReg, accumAddr + offset);
                AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_NORM>(gradReg, gradAddr + offset);
                AscendC::Reg::Mul(gradSquareReg, gradReg, gradReg, preg);
                AscendC::Reg::Add(accumNewReg, accumReg, gradSquareReg, preg);
                AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_NORM>(outAddr + offset, accumNewReg, preg);
            }
        }
#endif
    }
};

// linear_new = linear + (grad - correction)
// replaces: Sub(grad, correction) + Add(linear, ...)            [2 nodes -> 1 node]
template <typename T>
struct CalcLinearNew : public Vec::ElemwiseTernaryOP<T, T, T, T> {
    __aicore__ inline CalcLinearNew(LocalTensor<T>& linearNew, LocalTensor<T>& linear, LocalTensor<T>& grad,
                                    LocalTensor<T>& correction, int32_t count)
    {
#ifdef __CCE_AICORE__
        constexpr uint32_t LANES = AscendC::GetVecLen() / sizeof(T);
        const uint32_t totalLen = static_cast<uint32_t>(count);
        const uint16_t repeats = static_cast<uint16_t>((totalLen + LANES - 1) / LANES);
        static_assert(std::is_same<T, float>::value, "ApplyFtrl fused VF nodes run in FP32");
        __ubuf__ T* linAddr = (__ubuf__ T*)linear.GetPhyAddr();
        __ubuf__ T* gradAddr = (__ubuf__ T*)grad.GetPhyAddr();
        __ubuf__ T* correctionAddr = (__ubuf__ T*)correction.GetPhyAddr();
        __ubuf__ T* outAddr = (__ubuf__ T*)linearNew.GetPhyAddr();
        __VEC_SCOPE__
        {
            AscendC::Reg::MaskReg preg;
            AscendC::Reg::RegTensor<T> linReg, gradReg, correctionReg, gradSubReg, linearNewReg;
            for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
                const uint32_t offset = repeat * LANES;
                uint32_t remaining = totalLen - offset;
                preg = AscendC::Reg::UpdateMask<T>(remaining);
                AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_NORM>(linReg, linAddr + offset);
                AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_NORM>(gradReg, gradAddr + offset);
                AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_NORM>(correctionReg, correctionAddr + offset);
                AscendC::Reg::Sub(gradSubReg, gradReg, correctionReg, preg);
                AscendC::Reg::Add(linearNewReg, linReg, gradSubReg, preg);
                AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_NORM>(outAddr + offset, linearNewReg, preg);
            }
        }
#endif
    }
};

// x_res = sign(linearNew) * l1 - linearNew
// replaces: Duplicate(0) + Compare(Pos) + Compare(Neg) + Select(Pos) + Select(Neg)
//           + Sub(sign) + Mul(sign*l1) + Sub(x_res)             [8 nodes -> 1 node]
template <typename T, typename U = float>
struct CalcXRes : public Vec::ElemwiseBinaryOP<T, T, U> {
    __aicore__ inline CalcXRes(LocalTensor<T>& xRes, LocalTensor<T>& linearNew, U l1, int32_t count)
    {
#ifdef __CCE_AICORE__
        constexpr uint32_t LANES = AscendC::GetVecLen() / sizeof(T);
        const uint32_t totalLen = static_cast<uint32_t>(count);
        const uint16_t repeats = static_cast<uint16_t>((totalLen + LANES - 1) / LANES);
        static_assert(std::is_same<T, float>::value, "ApplyFtrl fused VF nodes run in FP32");
        const T l1Up = ScalarToCompute<T, U>(l1);
        __ubuf__ T* linAddr = (__ubuf__ T*)linearNew.GetPhyAddr();
        __ubuf__ T* resAddr = (__ubuf__ T*)xRes.GetPhyAddr();
        __VEC_SCOPE__
        {
            AscendC::Reg::MaskReg preg, cmpPos, cmpNeg;
            AscendC::Reg::RegTensor<T> lin, one, zero, signPos, signNeg, sign, res;
            for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
                const uint32_t offset = repeat * LANES;
                uint32_t remaining = totalLen - offset;
                preg = AscendC::Reg::UpdateMask<T>(remaining);
                AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_NORM>(lin, linAddr + offset);
                AscendC::Reg::CompareScalar<T, AscendC::CMPMODE::GT>(cmpPos, lin, 0.0f, preg);
                AscendC::Reg::CompareScalar<T, AscendC::CMPMODE::LT>(cmpNeg, lin, 0.0f, preg);
                AscendC::Reg::Duplicate(one, static_cast<T>(1), preg);
                AscendC::Reg::Duplicate(zero, static_cast<T>(0), preg);
                AscendC::Reg::Select(signPos, one, zero, cmpPos);
                AscendC::Reg::Select(signNeg, one, zero, cmpNeg);
                AscendC::Reg::Sub(sign, signPos, signNeg, preg);
                AscendC::Reg::Muls(sign, sign, l1Up, preg);
                AscendC::Reg::Sub(res, sign, lin, preg);
                AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_NORM>(resAddr + offset, res, preg);
            }
        }
#endif
    }
};

// quadratic = powNewDivLr + 2 * l2
// replaces: Muls(l2, 2) + Add(...)                          [2 nodes -> 1 node]
template <typename T, typename U = float>
struct CalcQuad : public Vec::ElemwiseBinaryOP<T, T, U> {
    __aicore__ inline CalcQuad(LocalTensor<T>& quad, LocalTensor<T>& powNewDivLr, U l2, int32_t count)
    {
#ifdef __CCE_AICORE__
        constexpr uint32_t LANES = AscendC::GetVecLen() / sizeof(T);
        const uint32_t totalLen = static_cast<uint32_t>(count);
        const uint16_t repeats = static_cast<uint16_t>((totalLen + LANES - 1) / LANES);
        static_assert(std::is_same<T, float>::value, "ApplyFtrl fused VF nodes run in FP32");
        const T l2Up = ScalarToCompute<T, U>(l2);
        __ubuf__ T* divAddr = (__ubuf__ T*)powNewDivLr.GetPhyAddr();
        __ubuf__ T* quadAddr = (__ubuf__ T*)quad.GetPhyAddr();
        __VEC_SCOPE__
        {
            AscendC::Reg::MaskReg preg;
            AscendC::Reg::RegTensor<T> divReg, l2Reg, quadReg;
            for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
                const uint32_t offset = repeat * LANES;
                uint32_t remaining = totalLen - offset;
                preg = AscendC::Reg::UpdateMask<T>(remaining);
                AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_NORM>(divReg, divAddr + offset);
                AscendC::Reg::Duplicate(l2Reg, l2Up, preg);
                AscendC::Reg::Muls(l2Reg, l2Reg, static_cast<T>(2), preg);
                AscendC::Reg::Add(quadReg, divReg, l2Reg, preg);
                AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_NORM>(quadAddr + offset, quadReg, preg);
            }
        }
#endif
    }
};

// var = (|linearNew| > l1) ? varTrue : 0
// replaces: Abs + CompareScalar(GT) + Select                  [3 nodes -> 1 node]
template <typename T, typename U = float>
struct CalcVarGate : public Vec::ElemwiseTernaryOP<T, T, T, U> {
    __aicore__ inline CalcVarGate(LocalTensor<T>& varOut, LocalTensor<T>& varTrue, LocalTensor<T>& linearNew, U l1,
                                  int32_t count)
    {
#ifdef __CCE_AICORE__
        constexpr uint32_t LANES = AscendC::GetVecLen() / sizeof(T);
        const uint32_t totalLen = static_cast<uint32_t>(count);
        const uint16_t repeats = static_cast<uint16_t>((totalLen + LANES - 1) / LANES);
        static_assert(std::is_same<T, float>::value, "ApplyFtrl fused VF nodes run in FP32");
        const T l1Up = ScalarToCompute<T, U>(l1);
        __ubuf__ T* trueAddr = (__ubuf__ T*)varTrue.GetPhyAddr();
        __ubuf__ T* linAddr = (__ubuf__ T*)linearNew.GetPhyAddr();
        __ubuf__ T* outAddr = (__ubuf__ T*)varOut.GetPhyAddr();
        __VEC_SCOPE__
        {
            AscendC::Reg::MaskReg preg, gate;
            AscendC::Reg::RegTensor<T> trueReg, lin, absLin, zero, out;
            for (uint16_t repeat = 0; repeat < repeats; ++repeat) {
                const uint32_t offset = repeat * LANES;
                uint32_t remaining = totalLen - offset;
                preg = AscendC::Reg::UpdateMask<T>(remaining);
                AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_NORM>(trueReg, trueAddr + offset);
                AscendC::Reg::LoadAlign<T, AscendC::Reg::LoadDist::DIST_NORM>(lin, linAddr + offset);
                AscendC::Reg::Abs(absLin, lin, preg);
                AscendC::Reg::CompareScalar<T, AscendC::CMPMODE::GT>(gate, absLin, l1Up, preg);
                AscendC::Reg::Duplicate(zero, static_cast<T>(0), preg);
                AscendC::Reg::Select(out, trueReg, zero, gate);
                AscendC::Reg::StoreAlign<T, AscendC::Reg::StoreDist::DIST_NORM>(outAddr + offset, out, preg);
            }
        }
#endif
    }
};

template <typename U, typename T = float>
struct ApplyFtrlDag {
    using OpCopyInVar = Bind<Vec::CopyIn<U>, Placeholder::In0<U>>;
    using OpCopyInAccum = Bind<Vec::CopyIn<U>, Placeholder::In1<U>>;
    using OpCopyInLinear = Bind<Vec::CopyIn<U>, Placeholder::In2<U>>;
    using OpCopyInGrad = Bind<Vec::CopyIn<U>, Placeholder::In3<U>>;
    using OpCopyInLr = Bind<Vec::Duplicate<U>, Placeholder::In4<U, Placeholder::ScalarAttr<true>>>;
    using OpCopyInLrPower = std::conditional_t<
        std::is_same<U, bfloat16_t>::value, Bind<Vec::Duplicate<U>, Placeholder::In7<U, Placeholder::ScalarAttr<true>>>,
        Bind<Vec::CopyIn<U>, Placeholder::In7<U, Placeholder::ScalarAttr<true>>>>;
    // lr and lr_power are converted to FP32 for the divide and power nodes.
    // l1 and l2 are widened inside their fused VF nodes.

    using OpVarCast = Bind<Vec::Cast<T, U, 0>, OpCopyInVar>;
    using OpAccumCast = Bind<Vec::Cast<T, U, 0>, OpCopyInAccum>;
    using OpLinearCast = Bind<Vec::Cast<T, U, 0>, OpCopyInLinear>;
    using OpGradCast = Bind<Vec::Cast<T, U, 0>, OpCopyInGrad>;
    using OpLrCast = Bind<Vec::Cast<T, U, 0>, OpCopyInLr>;
    using OpLrPowerCast = Bind<Vec::Cast<T, U, 0>, OpCopyInLrPower>;

    using OpAccumNew = Bind<CalcAccumNew<T>, OpAccumCast, OpGradCast>;
    using OpAccumOutCast = Bind<Vec::Cast<U, T, 1>, OpAccumNew>;
    using OpCopyOutAccum = Bind<Vec::CopyOut<U>, Placeholder::Out1<U>, OpAccumOutCast>; // update input1: accum

    using OpNegOne = MAKE_CONST(T, -1);
    using OpIndex = Bind<Vec::Muls<T>, OpLrPowerCast, OpNegOne>;
    using OpAccNewPower = Bind<Vec::Power<T>, OpAccumNew, OpIndex>;
    using OpAccPower = Bind<Vec::Power<T>, OpAccumCast, OpIndex>;
    using OpAccSub = Bind<Vec::Sub<T>, OpAccNewPower, OpAccPower>;
    using OpAccSMulVar = Bind<Vec::Mul<T>, OpAccSub, OpVarCast>;
    using OpCorrection = Bind<Vec::Div<T>, OpAccSMulVar, OpLrCast>;
    using OpLinearNew = Bind<CalcLinearNew<T>, OpLinearCast, OpGradCast, OpCorrection>;
    using OpLinearOutCast = Bind<Vec::Cast<U, T, 1>, OpLinearNew>;
    using OpCopyOutLinear = Bind<Vec::CopyOut<U>, Placeholder::Out2<U>, OpLinearOutCast>; // update input2: linear

    // x_res = sign(linearNew) * l1 - linearNew  (was 8 separate DAG nodes)
    using OpXRes = Bind<CalcXRes<T, U>, OpLinearNew, Placeholder::In5<U, Placeholder::ScalarAttr<true>>>;
    using OpAccNewPowerDiv = Bind<Vec::Div<T>, OpAccNewPower, OpLrCast>;
    // quadratic = powNew / lr + 2 * l2  (was 2 separate DAG nodes)
    using OpQuad = Bind<CalcQuad<T, U>, OpAccNewPowerDiv, Placeholder::In6<U, Placeholder::ScalarAttr<true>>>;
    using OpVarSelectTrue = Bind<Vec::Div<T>, OpXRes, OpQuad>;
    // var = (|linearNew| > l1) ? varTrue : 0  (was 3 separate DAG nodes)
    using OpVarNew = Bind<CalcVarGate<T, U>, OpVarSelectTrue, OpLinearNew,
                          Placeholder::In5<U, Placeholder::ScalarAttr<true>>>;

    using OpVarOutCast = Bind<Vec::Cast<U, T, 1>, OpVarNew>;
    using OpCopyOutVar = Bind<Vec::CopyOut<U>, Placeholder::Out0<U>, OpVarOutCast>; // output: var

    using Outputs = Elems<OpCopyOutVar, OpCopyOutAccum, OpCopyOutLinear>;
    using MemCfg = MemOptCfg<MemLevel::LEVEL_2>;
    using OpDag = DAGSch<Outputs, void, MemCfg>;
};
} // namespace ApplyFtrlOp

#endif // CANN_CUSTOM_OPS_APPLY_FTRL_DAG_H
