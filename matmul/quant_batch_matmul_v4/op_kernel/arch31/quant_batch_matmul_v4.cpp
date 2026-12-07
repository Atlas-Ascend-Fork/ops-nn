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
 * \file quant_batch_matmul_v4.cpp
 * \brief KirinX90/Kirin9030 arch31 S8S4 kernel
 */

#include "kernel_operator.h"
#include "quant_batch_matmul_v4_tiling_data.h"
#include "quant_batch_matmul_v4_arch31_constants.h"
#include "impl/utils/std/cmath/ceil_division.h"
#include "impl/utils/std/algorithm/min.h"

using namespace AscendC;
using AscendC::Std::ceil_div;
using AscendC::Std::min;

namespace {
using namespace qbmm_arch31;

constexpr uint8_t EVT_L1 = 4;
constexpr uint8_t EVT_L0AB = 0;
constexpr uint8_t EVT_L0A_FREE = 3;
constexpr uint8_t EVT_L0A_FREE_PONG = 4;
constexpr uint8_t EVT_L0B_FREE = 0;
constexpr uint8_t EVT_L0B_FREE_PONG = 1;
constexpr uint8_t EVT_B_READY = 0;
constexpr uint8_t EVT_A_READY = 2;
constexpr uint8_t EVT_L0C = 0;
constexpr uint8_t EVT_S_SYNC = 0;
constexpr uint8_t EVT_S1_0 = 0;
constexpr uint8_t EVT_S1_1 = 1;
constexpr uint8_t EVT_SCALEC = 5;
constexpr uint8_t EVT_SCALEC_PONG = 6;
constexpr uint8_t EVT_PAR0 = 0;
constexpr uint8_t EVT_PAR1 = 1;
constexpr uint8_t EVT_OUT0 = 0;
constexpr uint8_t EVT_OUT1 = 1;
constexpr uint8_t EVT_YOUT = 0;
constexpr uint8_t EVT_X1S = 2;
constexpr uint8_t EVT_BIAS = 4;
constexpr uint8_t EVT_FIXDRAIN = 0;
constexpr uint8_t EVT_X1FULL = 3;

constexpr AscendC::FixpipeConfig CFG_ROW_MAJOR_UB = {AscendC::CO2Layout::ROW_MAJOR, true};

constexpr uint8_t EVT_NV_L1AB = 0;
constexpr uint8_t EVT_NV_L1AB_PONG = 1;
constexpr uint8_t EVT_NV_L0A = 3;
constexpr uint8_t EVT_NV_L0A_PONG = 4;
constexpr uint8_t EVT_NV_L1 = 1;
constexpr uint8_t EVT_NV_L1_PONG = 0;
constexpr uint8_t EVT_NV_DEQ_REL = 0;
constexpr uint8_t EVT_NV_DEQ_REL_PONG = 1;
constexpr uint8_t EVT_NV_L0C = 0;
constexpr uint8_t EVT_NV_L0C_PONG = 1;
constexpr uint8_t EVT_NV_YOUT = 0;
constexpr uint8_t EVT_NV_YOUT_PONG = 1;
constexpr uint8_t EVT_NV_PGD = 1;
constexpr uint8_t EVT_NV_PVU = 1;
constexpr uint8_t EVT_NV_PVU_PONG = 0;
constexpr uint8_t EVT_NV_FXM = 0;
constexpr uint8_t EVT_NV_MFX = 0;
constexpr uint8_t EVT_NV_MFX_PONG = 1;
constexpr uint8_t EVT_NV_X1S = 2;
constexpr uint8_t EVT_NV_BIAS = 4;
constexpr uint8_t EVT_NV_BIAS_PONG = 3;

__aicore__ inline uint8_t SlotEvt(uint8_t evtEven, uint8_t evtOdd, uint32_t slot)
{
    return (slot == 0U) ? evtEven : evtOdd;
}

// 新 fixpipe 参数结构（Arch3003/3113），按目标架构选择。
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3113)
template <CO2Layout F = CO2Layout::ROW_MAJOR>
using FixpipeParamsArch31 = FixpipeParamsArch3113<F>;
#elif defined(__NPU_ARCH__) && ((__NPU_ARCH__ == 3003) || (__NPU_ARCH__ == 3103))
template <CO2Layout F = CO2Layout::ROW_MAJOR>
using FixpipeParamsArch31 = FixpipeParamsArch3003<F>;
#endif

// 由 ROW_MAJOR 参数 + eltwise 选择子构造目标 format 的参数结构。
template <CO2Layout F>
__aicore__ inline FixpipeParamsArch31<F> MakeFixpipeArch(const FixpipeParamsArch31<CO2Layout::ROW_MAJOR>& v,
                                                         uint8_t eltwiseOp)
{
    FixpipeParamsArch31<F> p;
    p.nSize = v.nSize;
    p.mSize = v.mSize;
    p.srcStride = v.srcStride;
    p.dstStride = v.dstStride;
    p.quantPre = v.quantPre;
    p.eltwiseOp = eltwiseOp;
    if constexpr (F == CO2Layout::ROW_MAJOR) {
        p.params = v.params;
    } else {
        p.params = 0;
    }
    return p;
}
constexpr Reg::CastTrait CAST_F32_F16 = {
    Reg::RegLayout::ZERO,
    Reg::SatMode::SAT,
    Reg::MaskMergeMode::ZEROING,
    RoundMode::CAST_RINT,
};
constexpr Reg::CastTrait CAST_F16_F32 = {
    Reg::RegLayout::ZERO,
    Reg::SatMode::SAT,
    Reg::MaskMergeMode::ZEROING,
    RoundMode::CAST_NONE,
};

template <bool FIRST>
__simd_vf__ inline void AccumulateTileVF(__ubuf__ half* partialAddr, __ubuf__ float* accAddr, uint32_t elems)
{
    uint32_t remaining = elems;
    const uint16_t loops = static_cast<uint16_t>((elems + PER_VEG_NUM - 1U) / PER_VEG_NUM);
    for (uint16_t i = 0; i < loops; i++) {
        Reg::MaskReg preg = Reg::UpdateMask<float>(remaining);
        Reg::RegTensor<half> partialReg;
        Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(partialReg, partialAddr + i * PER_VEG_NUM);
        Reg::RegTensor<float> accReg;
        Reg::Cast<float, half, CAST_F16_F32>(accReg, partialReg, preg);
        if constexpr (!FIRST) {
            Reg::RegTensor<float> preReg;
            Reg::DataCopy(preReg, accAddr + i * PER_VEG_NUM);
            Reg::Add<float>(accReg, accReg, preReg, preg);
        }
        Reg::DataCopy(accAddr + i * PER_VEG_NUM, accReg, preg);
    }
}

template <bool HAS_BIAS>
__simd_vf__ inline void EpilogueVF(__ubuf__ float* accAddr, __ubuf__ float* scaleAddr, __ubuf__ half* biasAddr,
                                   __ubuf__ half* yOutAddr, uint32_t rows, uint32_t cols, uint32_t rowStride,
                                   uint32_t biasOffset)
{
    const uint16_t perRowLoopNum = static_cast<uint16_t>((cols + PER_VEG_NUM - 1U) / PER_VEG_NUM);
    const uint16_t mRows = static_cast<uint16_t>(rows);
    for (uint16_t rowIdx = 0; rowIdx < mRows; rowIdx++) {
        Reg::RegTensor<float> bcastReg;
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(bcastReg, scaleAddr + rowIdx);
        uint32_t remaining = cols;
        for (uint16_t j = 0; j < perRowLoopNum; j++) {
            Reg::MaskReg preg = Reg::UpdateMask<float>(remaining);
            Reg::RegTensor<float> accReg;
            Reg::DataCopy(accReg, accAddr + rowIdx * rowStride + j * PER_VEG_NUM);
            Reg::Mul<float>(accReg, accReg, bcastReg, preg);
            if constexpr (HAS_BIAS) {
                Reg::RegTensor<half> biasH;
                Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(
                    biasH, biasAddr + static_cast<uint16_t>(biasOffset) + j * PER_VEG_NUM);
                Reg::RegTensor<float> biasF;
                Reg::Cast<float, half, CAST_F16_F32>(biasF, biasH, preg);
                Reg::Add<float>(accReg, accReg, biasF, preg);
            }
            Reg::RegTensor<half> yReg;
            Reg::Cast<half, float, CAST_F32_F16>(yReg, accReg, preg);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(yOutAddr + rowIdx * rowStride + j * PER_VEG_NUM, yReg,
                                                               preg);
        }
    }
}

template <bool HAS_BIAS>
__simd_vf__ inline void EpilogueFromHalfVF(__ubuf__ half* accAddr, __ubuf__ float* scaleAddr, __ubuf__ half* biasAddr,
                                           __ubuf__ half* yOutAddr, uint32_t rows, uint32_t cols, uint32_t rowStride,
                                           uint32_t biasOffset)
{
    const uint16_t perRowLoopNum = static_cast<uint16_t>((cols + PER_VEG_NUM - 1U) / PER_VEG_NUM);
    const uint16_t mRows = static_cast<uint16_t>(rows);
    for (uint16_t rowIdx = 0; rowIdx < mRows; rowIdx++) {
        Reg::RegTensor<float> bcastReg;
        Reg::DataCopy<float, Reg::LoadDist::DIST_BRC_B32>(bcastReg, scaleAddr + rowIdx);
        uint32_t remaining = cols;
        for (uint16_t j = 0; j < perRowLoopNum; j++) {
            Reg::MaskReg preg = Reg::UpdateMask<float>(remaining);
            Reg::RegTensor<half> accH;
            Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(accH, accAddr + rowIdx * rowStride + j * PER_VEG_NUM);
            Reg::RegTensor<float> accReg;
            Reg::Cast<float, half, CAST_F16_F32>(accReg, accH, preg);
            Reg::Mul<float>(accReg, accReg, bcastReg, preg);
            if constexpr (HAS_BIAS) {
                Reg::RegTensor<half> biasH;
                Reg::DataCopy<half, Reg::LoadDist::DIST_UNPACK_B16>(
                    biasH, biasAddr + static_cast<uint16_t>(biasOffset) + j * PER_VEG_NUM);
                Reg::RegTensor<float> biasF;
                Reg::Cast<float, half, CAST_F16_F32>(biasF, biasH, preg);
                Reg::Add<float>(accReg, accReg, biasF, preg);
            }
            Reg::RegTensor<half> yReg;
            Reg::Cast<half, float, CAST_F32_F16>(yReg, accReg, preg);
            Reg::DataCopy<half, Reg::StoreDist::DIST_PACK_B32>(yOutAddr + rowIdx * rowStride + j * PER_VEG_NUM, yReg,
                                                               preg);
        }
    }
}
} // namespace

class QuantBatchMatmulV4Arch31Base {
public:
    __aicore__ inline QuantBatchMatmulV4Arch31Base() {}

protected:
    __aicore__ inline void InitCommon(GM_ADDR x1GmAddr, GM_ADDR x2GmAddr, GM_ADDR biasGmAddr, GM_ADDR x1ScaleGmAddr,
                                      GM_ADDR x2ScaleGmAddr, GM_ADDR yGmAddr,
                                      const QuantBatchMatmulV4Arch31TilingData& tiling)
    {
        m_ = static_cast<uint32_t>(tiling.m);
        n_ = static_cast<uint32_t>(tiling.n);
        k_ = static_cast<uint32_t>(tiling.k);
        gs_ = static_cast<uint32_t>(tiling.groupSize);
        tileM_ = static_cast<uint32_t>(tiling.tilingM);
        tileN_ = static_cast<uint32_t>(tiling.tilingN);
        hasBias_ = (tiling.hasBias != 0);
        l1Size_ = (tiling.l1Size > 0) ? static_cast<uint32_t>(tiling.l1Size) : 0U;
        kChunk_ = (tiling.kChunk > 0) ? static_cast<uint32_t>(tiling.kChunk) : 0U;
        useChunk_ = (kChunk_ >= gs_) && ((kChunk_ % gs_) == 0U) && ((k_ % kChunk_) == 0U);
        n1Total_ = ceil_div(n_, B_FRAC_N);
        gt_ = ceil_div(k_, gs_);
        mt_ = ceil_div(m_, tileM_);
        nt_ = ceil_div(n_, tileN_);
        x1Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int8_t*>(x1GmAddr));
        x2Gm_.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(x2GmAddr));
        biasGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(biasGmAddr));
        x1ScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(x1ScaleGmAddr));
        x2ScaleGm_.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t*>(x2ScaleGmAddr));
        yGm_.SetGlobalBuffer(reinterpret_cast<__gm__ half*>(yGmAddr));
    }

    __aicore__ inline void LoadX1ToL1(LocalTensor<int8_t> dst, uint32_t m0, uint32_t k0, uint32_t rows, uint32_t kAct)
    {
        const uint32_t rowFracs = ceil_div(rows, A_FRAC_M);
        Nd2NzParams nd2nz;
        nd2nz.ndNum = 1;
        nd2nz.nValue = static_cast<uint16_t>(rows);
        nd2nz.dValue = static_cast<uint16_t>(kAct);
        nd2nz.srcNdMatrixStride = 0;
        nd2nz.srcDValue = static_cast<uint16_t>(k_);
        nd2nz.dstNzC0Stride = static_cast<uint16_t>(rowFracs * A_FRAC_M);
        nd2nz.dstNzNStride = 1;
        nd2nz.dstNzMatrixStride = 0;
        DataCopy(dst, x1Gm_[static_cast<uint64_t>(m0) * k_ + k0], nd2nz);
    }

    __aicore__ inline void LoadX2ToL1(LocalTensor<int32_t> dst, uint32_t j0, uint32_t n0, uint32_t tAct,
                                      uint32_t jTotal)
    {
        const uint32_t t0 = n0 / B_FRAC_N;
        const uint64_t srcBase = static_cast<uint64_t>(j0 * n1Total_ + t0) * INT32_PER_B_FRAC;
        DataCopyExtParams bParams;
        bParams.blockCount = static_cast<uint16_t>(jTotal);
        bParams.blockLen = static_cast<uint32_t>(tAct * B_FRAC_BYTES);
        bParams.srcStride = static_cast<uint32_t>((n1Total_ - tAct) * B_FRAC_BYTES);
        bParams.dstStride = 0;
        bParams.rsv = 0;
        DataCopyPad(dst, x2Gm_[srcBase], bParams, DataCopyPadExtParams<int32_t>());
    }

    __aicore__ inline void LoadX2GMToL0B(LocalTensor<int8_t> bL0, uint32_t bSlot, uint32_t j0Start, uint32_t t0,
                                         uint32_t tAct, uint32_t jTotal)
    {
        __gm__ int8_t* gmByteBase = reinterpret_cast<__gm__ int8_t*>(const_cast<__gm__ int32_t*>(x2Gm_.GetPhyAddr()));
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3113)
        const uint64_t srcByteOffset = (static_cast<uint64_t>(j0Start) * n1Total_ + t0) * B_FRAC_BYTES;
        GlobalTensor<int8_t> srcView;
        srcView.SetGlobalBuffer(gmByteBase + srcByteOffset);
        LoadData2DParamsV2 params;
        params.mStartPosition = 0;
        params.kStartPosition = 0;
        params.mStep = static_cast<uint16_t>(tAct);
        params.kStep = static_cast<uint16_t>(jTotal);
        params.srcStride = static_cast<int32_t>(n1Total_);
        params.dstStride = static_cast<uint16_t>(tAct);
        params.ifTranspose = false;
        params.sid = 0;
        LoadData(bL0[bSlot], srcView, params);
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        const uint32_t bytesPerRow = tAct * B_FRAC_BYTES;
        for (uint32_t j = 0; j < jTotal; ++j) {
            const uint32_t j0 = j0Start + j;
            const uint64_t srcByteOffset = (static_cast<uint64_t>(j0) * n1Total_ + t0) * B_FRAC_BYTES;
            const uint32_t dstByteOffset = bSlot + j * bytesPerRow;

            GlobalTensor<int8_t> srcView;
            srcView.SetGlobalBuffer(gmByteBase + srcByteOffset);
            LoadData2DParams params;
            params.startIndex = 0;
            params.repeatTimes = static_cast<uint8_t>(tAct);
            params.srcStride = 1;
            params.dstGap = 0;
            params.sid = 0;
            params.ifTranspose = false;
            params.addrMode = 0;
            LoadData(bL0[dstByteOffset], srcView, params);
        }
#endif
    }

    __aicore__ inline void LoadX2ScaleToL1(LocalTensor<int64_t> dst, uint32_t g, uint32_t n0, uint32_t nAct)
    {
        DataCopyParams gm2l1;
        gm2l1.blockCount = 1;
        gm2l1.blockLen = static_cast<uint16_t>(nAct * sizeof(uint64_t) / UB_BLOCK_BYTES);
        gm2l1.srcStride = 0;
        gm2l1.dstStride = 0;
        DataCopy(dst, x2ScaleGm_[static_cast<uint64_t>(g) * n_ + n0], gm2l1);
    }

    // 一次搬入一个 K1 段的全部组的 x2_scale（按组行存到 L1，行步长 TileN）。
    __aicore__ inline void LoadX2ScaleChunk(LocalTensor<int64_t> dst, uint32_t gBase, uint32_t n0, uint32_t nAct,
                                            uint32_t groups, uint32_t rowStride)
    {
        DataCopyParams gm2l1;
        gm2l1.blockCount = static_cast<uint16_t>(groups);
        gm2l1.blockLen = static_cast<uint16_t>(nAct * sizeof(uint64_t) / UB_BLOCK_BYTES);
        gm2l1.srcStride = static_cast<uint16_t>((n_ - nAct) * sizeof(uint64_t) / UB_BLOCK_BYTES);
        gm2l1.dstStride = static_cast<uint16_t>((rowStride - nAct) * sizeof(uint64_t) / UB_BLOCK_BYTES);
        DataCopy(dst, x2ScaleGm_[static_cast<uint64_t>(gBase) * n_ + n0], gm2l1);
    }

    __aicore__ inline void LoadL1ToL0A(LocalTensor<int8_t> aL0, LocalTensor<int8_t> aL1, uint32_t aSlot,
                                       uint32_t rowFracs, uint32_t kFracs)
    {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3113)
        const uint32_t totalFracs = rowFracs * kFracs;
        LoadData2DParamsV2 params;
        params.mStartPosition = 0;
        params.kStartPosition = 0;
        params.mStep = 1;
        params.kStep = static_cast<uint16_t>(totalFracs);
        params.srcStride = 1;
        params.dstStride = 1;
        params.ifTranspose = false;
        LoadData(aL0[0], aL1[aSlot], params);
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        for (uint32_t m1 = 0; m1 < rowFracs; ++m1) {
            LoadData2DParams params;
            params.startIndex = 0;
            params.repeatTimes = static_cast<uint8_t>(kFracs);
            params.srcStride = static_cast<uint16_t>(rowFracs);
            params.dstGap = 0;
            params.ifTranspose = false;
            LoadData(aL0[m1 * kFracs * A_FRAC_BYTES], aL1[aSlot + m1 * A_FRAC_BYTES], params);
        }
#endif
    }

    __aicore__ inline void LoadL1ToL0B(LocalTensor<int8_t> bL0, LocalTensor<int8_t> bL1, uint32_t bSlot, uint32_t tAct,
                                       uint32_t jTotal)
    {
        const uint32_t totalFracs = jTotal * tAct;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        LoadData2DParams params;
        params.startIndex = 0;
        params.repeatTimes = static_cast<uint8_t>(totalFracs);
        params.srcStride = 1;
        params.dstGap = 0;
        params.ifTranspose = false;
        LoadData(bL0[0], bL1[bSlot], params);
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3113)
        LoadData2DParamsV2 params;
        params.mStartPosition = 0;
        params.kStartPosition = 0;
        params.mStep = 1;
        params.kStep = static_cast<uint16_t>(totalFracs);
        params.srcStride = 1;
        params.dstStride = 1;
        params.ifTranspose = false;
        LoadData(bL0[0], bL1[bSlot], params);
#endif
    }

    static __aicore__ inline FixpipeParamsArch31<CO2Layout::ROW_MAJOR> MakeFixpipe(uint32_t mSize, uint32_t nSize,
                                                                                   uint32_t srcStride,
                                                                                   uint32_t dstStride)
    {
        FixpipeParamsArch31<CO2Layout::ROW_MAJOR> fixParams;
        fixParams.mSize = static_cast<uint16_t>(mSize);
        fixParams.nSize = static_cast<uint16_t>(nSize);
        fixParams.srcStride = static_cast<uint16_t>(srcStride);
        fixParams.dstStride = static_cast<uint16_t>(dstStride);
        fixParams.params.ndNum = 1;
        fixParams.quantPre = QuantMode_t::VDEQF16;
        return fixParams;
    }

    __aicore__ inline void AccumulateTile(LocalTensor<float> acc, LocalTensor<half> partial, bool first, uint32_t elems)
    {
        __ubuf__ half* partialAddr = reinterpret_cast<__ubuf__ half*>(partial.GetPhyAddr());
        __ubuf__ float* accAddr = reinterpret_cast<__ubuf__ float*>(acc.GetPhyAddr());
        if (first) {
            AccumulateTileVF<true>(partialAddr, accAddr, elems);
        } else {
            AccumulateTileVF<false>(partialAddr, accAddr, elems);
        }
    }

    __aicore__ inline void LoadX1ScaleToUb(LocalTensor<float> dst, uint32_t m0, uint32_t rows, uint8_t evt)
    {
        WaitFlag<HardEvent::V_MTE2>(evt);
        DataCopyExtParams x1sParams;
        x1sParams.blockCount = 1;
        x1sParams.blockLen = static_cast<uint16_t>(rows * sizeof(float));
        x1sParams.srcStride = 0;
        x1sParams.dstStride = 0;
        DataCopyPad(dst, x1ScaleGm_[m0], x1sParams, DataCopyPadExtParams<float>());
        SetFlag<HardEvent::MTE2_V>(evt);
        WaitFlag<HardEvent::MTE2_V>(evt);
    }

    __aicore__ inline void PrefetchX1ScaleToUb(LocalTensor<float> dst, uint32_t m0, uint32_t rows, uint8_t evt)
    {
        WaitFlag<HardEvent::V_MTE2>(evt);
        DataCopyExtParams x1sParams;
        x1sParams.blockCount = 1;
        x1sParams.blockLen = static_cast<uint16_t>(rows * sizeof(float));
        x1sParams.srcStride = 0;
        x1sParams.dstStride = 0;
        DataCopyPad(dst, x1ScaleGm_[m0], x1sParams, DataCopyPadExtParams<float>());
        SetFlag<HardEvent::MTE2_V>(evt);
    }

    __aicore__ inline void LoadBiasToUb(LocalTensor<half> dst, uint32_t n0, uint32_t& biasOffset, uint8_t evt)
    {
        WaitFlag<HardEvent::V_MTE2>(evt);
        uint32_t winStart = (n_ >= tileN_) ? (n_ - tileN_) : 0U;
        winStart = min(n0, winStart);
        const uint32_t winLen = min(tileN_, n_ - winStart);
        biasOffset = n0 - winStart;
        DataCopyExtParams biasParams;
        biasParams.blockCount = 1;
        biasParams.blockLen = static_cast<uint16_t>(winLen * sizeof(half));
        biasParams.srcStride = 0;
        biasParams.dstStride = 0;
        DataCopyPad(dst, biasGm_[winStart], biasParams, DataCopyPadExtParams<half>());
        SetFlag<HardEvent::MTE2_V>(evt);
        WaitFlag<HardEvent::MTE2_V>(evt);
    }

    // 一次搬入一段连续 N 列（用于 epilogue 合并 2 个 cutN，bias 一次大 burst）。
    __aicore__ inline void LoadBiasRange(LocalTensor<half> dst, uint32_t nStart, uint32_t cols, uint8_t evt)
    {
        WaitFlag<HardEvent::V_MTE2>(evt);
        DataCopyExtParams biasParams;
        biasParams.blockCount = 1;
        biasParams.blockLen = static_cast<uint32_t>(cols * sizeof(half));
        biasParams.srcStride = 0;
        biasParams.dstStride = 0;
        DataCopyPad(dst, biasGm_[nStart], biasParams, DataCopyPadExtParams<half>());
        SetFlag<HardEvent::MTE2_V>(evt);
        WaitFlag<HardEvent::MTE2_V>(evt);
    }

    __aicore__ inline void PrefetchBiasToUb(LocalTensor<half> dst, uint32_t n0, uint32_t tileN, uint8_t evt)
    {
        WaitFlag<HardEvent::V_MTE2>(evt);
        uint32_t winStart = (n_ >= tileN) ? (n_ - tileN) : 0U;
        winStart = min(n0, winStart);
        const uint32_t winLen = min(tileN, n_ - winStart);
        DataCopyExtParams biasParams;
        biasParams.blockCount = 1;
        biasParams.blockLen = static_cast<uint16_t>(winLen * sizeof(half));
        biasParams.srcStride = 0;
        biasParams.dstStride = 0;
        DataCopyPad(dst, biasGm_[winStart], biasParams, DataCopyPadExtParams<half>());
        SetFlag<HardEvent::MTE2_V>(evt);
    }

    __aicore__ inline void Epilogue(LocalTensor<float> acc, LocalTensor<float> scaleUb, LocalTensor<half> biasUb,
                                    LocalTensor<half> yOut, uint32_t rows, uint32_t cols, uint32_t rowStride,
                                    bool hasBias, uint32_t biasOffset)
    {
        __ubuf__ float* accAddr = reinterpret_cast<__ubuf__ float*>(acc.GetPhyAddr());
        __ubuf__ float* scaleAddr = reinterpret_cast<__ubuf__ float*>(scaleUb.GetPhyAddr());
        __ubuf__ half* biasAddr = reinterpret_cast<__ubuf__ half*>(biasUb.GetPhyAddr());
        __ubuf__ half* yOutAddr = reinterpret_cast<__ubuf__ half*>(yOut.GetPhyAddr());
        if (hasBias) {
            EpilogueVF<true>(accAddr, scaleAddr, biasAddr, yOutAddr, rows, cols, rowStride, biasOffset);
        } else {
            EpilogueVF<false>(accAddr, scaleAddr, biasAddr, yOutAddr, rows, cols, rowStride, biasOffset);
        }
    }

    // 输入为 fixpipe 已反量化并完成 K 方向 eltwise 累加的 half 结果（NZ→ND 后的 UB 行主序）。
    __aicore__ inline void EpilogueFromHalf(LocalTensor<half> accHalf, LocalTensor<float> scaleUb,
                                            LocalTensor<half> biasUb, LocalTensor<half> yOut, uint32_t rows,
                                            uint32_t cols, uint32_t rowStride, bool hasBias, uint32_t biasOffset)
    {
        __ubuf__ half* accAddr = reinterpret_cast<__ubuf__ half*>(accHalf.GetPhyAddr());
        __ubuf__ float* scaleAddr = reinterpret_cast<__ubuf__ float*>(scaleUb.GetPhyAddr());
        __ubuf__ half* biasAddr = reinterpret_cast<__ubuf__ half*>(biasUb.GetPhyAddr());
        __ubuf__ half* yOutAddr = reinterpret_cast<__ubuf__ half*>(yOut.GetPhyAddr());
        if (hasBias) {
            EpilogueFromHalfVF<true>(accAddr, scaleAddr, biasAddr, yOutAddr, rows, cols, rowStride, biasOffset);
        } else {
            EpilogueFromHalfVF<false>(accAddr, scaleAddr, biasAddr, yOutAddr, rows, cols, rowStride, biasOffset);
        }
    }

    __aicore__ inline void StoreTile(LocalTensor<half> yOut, uint32_t m0, uint32_t n0, uint32_t rows, uint32_t cols,
                                     uint32_t tileN)
    {
        if (cols == tileN && n_ == tileN) {
            DataCopyParams outCopyParams;
            outCopyParams.blockCount = static_cast<uint16_t>(rows);
            outCopyParams.blockLen = static_cast<uint16_t>(cols * sizeof(half) / UB_BLOCK_BYTES);
            outCopyParams.srcStride = 0;
            outCopyParams.dstStride = 0;
            DataCopy(yGm_[static_cast<uint64_t>(m0) * n_ + n0], yOut, outCopyParams);
            return;
        }
        DataCopyExtParams outParams;
        outParams.blockCount = static_cast<uint16_t>(rows);
        outParams.blockLen = static_cast<uint16_t>(cols * sizeof(half));
        outParams.srcStride = static_cast<uint32_t>((tileN - cols) * sizeof(half));
        outParams.dstStride = static_cast<uint32_t>((n_ - cols) * sizeof(half));
        DataCopyPad(yGm_[static_cast<uint64_t>(m0) * n_ + n0], yOut, outParams);
    }

protected:
    GlobalTensor<int8_t> x1Gm_;
    GlobalTensor<int32_t> x2Gm_;
    GlobalTensor<half> biasGm_;
    GlobalTensor<float> x1ScaleGm_;
    GlobalTensor<int64_t> x2ScaleGm_;
    GlobalTensor<half> yGm_;

    uint32_t m_ = 0;
    uint32_t n_ = 0;
    uint32_t k_ = 0;
    uint32_t gs_ = 0;
    uint32_t tileM_ = 0;
    uint32_t tileN_ = 0;
    uint32_t n1Total_ = 0;
    uint32_t gt_ = 0;
    uint32_t mt_ = 0;
    uint32_t nt_ = 0;
    uint32_t l1Size_ = 0;
    uint32_t kChunk_ = 0;
    bool useChunk_ = false;
    bool hasBias_ = false;
};

template <uint32_t FixedM, uint32_t FixedN>
class QuantBatchMatmulV4Arch31TileKernel : public QuantBatchMatmulV4Arch31Base {
public:
    static constexpr bool kPipeline = (FixedM == 64U && FixedN == 128U);
    __aicore__ inline QuantBatchMatmulV4Arch31TileKernel() {}

protected:
    __aicore__ inline uint32_t TileM() const { return (FixedM != 0U) ? FixedM : tileM_; }

    __aicore__ inline uint32_t TileN() const { return (FixedN != 0U) ? FixedN : tileN_; }

    __aicore__ inline void InitTilePipeline(bool tryCacheA)
    {
        mt_ = ceil_div(m_, TileM());
        nt_ = ceil_div(n_, TileN());
        aCached_ = tryCacheA && CanCacheA();
        useNBlock_ = kPipeline && useChunk_ && !aCached_;
        InitBuffers();
        InitTokens();
    }

    __aicore__ inline bool CanCacheA() const
    {
        if (l1Size_ == 0U) {
            return false;
        }
        const uint64_t aBytes = static_cast<uint64_t>(TileM()) * k_;
        const uint64_t bBytes = kPipeline ? 0ULL : 2ULL * (gs_ / B_FRAC_K) * (TileN() / B_FRAC_N) * B_FRAC_BYTES;
        const uint32_t bGScaleC = useChunk_ ? (kChunk_ / gs_) : 1U;
        const uint64_t sBytes = 2ULL * (bGScaleC > 1U ? bGScaleC : 1U) * TileN() * sizeof(uint64_t);
        const uint64_t oBytes = 2ULL * TileM() * TileN() * sizeof(half);
        return (aBytes + bBytes + sBytes + oBytes) <= l1Size_;
    }

    __aicore__ inline void InitBuffers()
    {
        const uint32_t jMax = gs_ / B_FRAC_K;
        const uint32_t tFracs = TileN() / B_FRAC_N;
        const uint32_t bGScale = useChunk_ ? (kChunk_ / gs_) : 1U;
        // 分段路径按 kc ping-pong × nBlock(2) 个 N tile 分槽；其余路径 2 槽奇偶。
        const uint32_t scaleRows = (bGScale > 1U) ? bGScale : 1U;
        const uint32_t scaleSets = useNBlock_ ? (4U * scaleRows) : (2U * scaleRows);
        const uint32_t sBytes = scaleSets * TileN() * static_cast<uint32_t>(sizeof(uint64_t));
        const uint32_t accSlotBytes = TileM() * TileN() * static_cast<uint32_t>(sizeof(half));
        const uint32_t aL1Bytes = useNBlock_ ? (TileM() * kChunk_) : (aCached_ ? (TileM() * k_) : (2U * TileM() * gs_));
        const uint32_t accFront = (useNBlock_ ? 2U : 1U) * accSlotBytes;
        const uint32_t accBack = accFront;
        const bool twoEnd = (kPipeline && l1Size_ > accBack && (accFront + aL1Bytes + sBytes) <= l1Size_ - accBack);
        if (twoEnd) {
            // acc 分放 L1 两端：outL1[0](+[2]) 在前半 bank、outL1[1](+[3]) 在后半 bank，
            // 使 fixp 写 dst 与 eltwise 读 src 永远分属两个 bank（与 A 大小无关）。
            pipe_.InitBufPool(l1PingPool_, l1Size_ - accBack);
            l1PingPool_.InitBuffer(outBufL1_[0], accSlotBytes);
            if (useNBlock_) {
                l1PingPool_.InitBuffer(outBufL1_[2], accSlotBytes);
            }
            l1PingPool_.InitBuffer(aBufL1_, aL1Bytes);
            l1PingPool_.InitBuffer(sBufL1_, sBytes);
            pipe_.InitBufPool(l1PongPool_, accBack);
            l1PongPool_.InitBuffer(outBufL1_[1], accSlotBytes);
            if (useNBlock_) {
                l1PongPool_.InitBuffer(outBufL1_[3], accSlotBytes);
            }
        } else {
            pipe_.InitBuffer(aBufL1_, aL1Bytes);
            pipe_.InitBuffer(sBufL1_, sBytes);
            pipe_.InitBuffer(outBufL1_[0], accSlotBytes);
            pipe_.InitBuffer(outBufL1_[1], accSlotBytes);
            if (useNBlock_) {
                pipe_.InitBuffer(outBufL1_[2], accSlotBytes);
                pipe_.InitBuffer(outBufL1_[3], accSlotBytes);
            }
        }
        if constexpr (!kPipeline) {
            pipe_.InitBuffer(bBufL1_, 2U * jMax * tFracs * B_FRAC_BYTES);
        }
        const uint32_t slots = kPipeline ? 2U : 1U;
        const uint32_t bChunk = useChunk_ ? kChunk_ : gs_;
        const uint32_t bChunkSlotBytes = (bChunk / B_FRAC_K) * tFracs * B_FRAC_BYTES;
        pipe_.InitBuffer(aBufL0_, slots * TileM() * gs_);
        pipe_.InitBuffer(bBufL0_, slots * bChunkSlotBytes);
        pipe_.InitBuffer(cBufL0_, slots * TileM() * TileN() * sizeof(int32_t));
        // fixpipe 反量化 deq tensor 在 FB 的暂存区（L1 -> FB），每 tile 至多 TileN 个 uint64。
        pipe_.InitBuffer(fbBuf_, TileN() * static_cast<uint32_t>(sizeof(uint64_t)));
        if constexpr (!kPipeline) {
            pipe_.InitBuffer(accUb_, TileM() * TileN() * sizeof(float));
        }
        pipe_.InitBuffer(partialUb_, 2U * TileM() * TileN() * sizeof(half));
        // 分段路径 epilogue 合并 2 个 cutN，需要 2 个 yOut 槽；其余路径 1 个。
        pipe_.InitBuffer(yOutUb_, (kPipeline ? 2U : 1U) * TileM() * TileN() * sizeof(half));
        pipe_.InitBuffer(x1ScaleUb_, TileM() * sizeof(float));
        pipe_.InitBuffer(biasUb_, 512U);
    }

    __aicore__ inline void InitTokens()
    {
        // 场景 A（全载 & !useNBlock）由 ProcessCachedLoop 自行按 loopn seed/drain，这里不 seed。
        if constexpr (kPipeline) {
            if (!useNBlock_) {
                return;
            }
        }
        SetFlag<HardEvent::MTE1_MTE2>(EVT_L1);
        SetFlag<HardEvent::FIX_M>(EVT_L0C);
        SetFlag<HardEvent::MTE1_FIX>(EVT_OUT0);
        SetFlag<HardEvent::MTE1_FIX>(EVT_OUT1);
        SetFlag<HardEvent::FIX_MTE2>(EVT_S1_0);
        if constexpr (kPipeline) {
            SetFlag<HardEvent::V_FIX>(EVT_PAR0);
            SetFlag<HardEvent::V_FIX>(EVT_PAR1);
            SetFlag<HardEvent::FIX_M>(EVT_L0C + 1U);
            SetFlag<HardEvent::FIX_MTE2>(EVT_S1_1);
            SetFlag<HardEvent::FIX_MTE2>(EVT_SCALEC);
            SetFlag<HardEvent::FIX_MTE2>(EVT_SCALEC_PONG);
            SetFlag<HardEvent::M_MTE1>(EVT_L0A_FREE);
            SetFlag<HardEvent::M_MTE1>(EVT_L0A_FREE_PONG);
            SetFlag<HardEvent::M_MTE2>(EVT_L0B_FREE);
            SetFlag<HardEvent::M_MTE2>(EVT_L0B_FREE_PONG);
            SetFlag<HardEvent::MTE3_V>(EVT_YOUT + 1U); // eventV 第二槽（分段 epilogue / 场景 A 2 槽）
            SetFlag<HardEvent::V_MTE2>(EVT_BIAS + 1U); // bias 第二槽（场景 A 双缓冲）
        } else {
            SetFlag<HardEvent::V_MTE1>(EVT_PAR0);
            SetFlag<HardEvent::V_MTE1>(EVT_PAR1);
            if (gt_ > 1U) {
                SetFlag<HardEvent::FIX_MTE2>(EVT_S1_1);
            }
        }
        SetFlag<HardEvent::V_MTE2>(EVT_X1S);
        SetFlag<HardEvent::V_MTE2>(EVT_BIAS);
        SetFlag<HardEvent::MTE3_V>(EVT_YOUT);
    }

    __aicore__ inline void DrainTokens()
    {
        // 场景 A 由 ProcessCachedLoop 自行 drain。
        if constexpr (kPipeline) {
            if (!useNBlock_) {
                return;
            }
        }
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_L1);
        WaitFlag<HardEvent::FIX_M>(EVT_L0C);
        if constexpr (kPipeline) {
            WaitFlag<HardEvent::FIX_M>(EVT_L0C + 1U);
        }
        WaitFlag<HardEvent::MTE1_FIX>(EVT_OUT0);
        WaitFlag<HardEvent::MTE1_FIX>(EVT_OUT1);
        WaitFlag<HardEvent::FIX_MTE2>(EVT_S1_0);
        if constexpr (kPipeline) {
            WaitFlag<HardEvent::FIX_MTE2>(EVT_S1_1);
            WaitFlag<HardEvent::FIX_MTE2>(EVT_SCALEC);
            WaitFlag<HardEvent::FIX_MTE2>(EVT_SCALEC_PONG);
            WaitFlag<HardEvent::M_MTE1>(EVT_L0A_FREE);
            WaitFlag<HardEvent::M_MTE1>(EVT_L0A_FREE_PONG);
            WaitFlag<HardEvent::M_MTE2>(EVT_L0B_FREE);
            WaitFlag<HardEvent::M_MTE2>(EVT_L0B_FREE_PONG);
            WaitFlag<HardEvent::V_FIX>(EVT_PAR0);
            WaitFlag<HardEvent::V_FIX>(EVT_PAR1);
            WaitFlag<HardEvent::MTE3_V>(EVT_YOUT + 1U);
            WaitFlag<HardEvent::V_MTE2>(EVT_BIAS + 1U);
        } else {
            WaitFlag<HardEvent::V_MTE1>(EVT_PAR0);
            WaitFlag<HardEvent::V_MTE1>(EVT_PAR1);
            if (gt_ > 1U) {
                WaitFlag<HardEvent::FIX_MTE2>(EVT_S1_1);
            }
        }
        WaitFlag<HardEvent::V_MTE2>(EVT_X1S);
        WaitFlag<HardEvent::V_MTE2>(EVT_BIAS);
        WaitFlag<HardEvent::MTE3_V>(EVT_YOUT);
    }

    __aicore__ inline void ProcessTiles()
    {
        if constexpr (kPipeline) {
            if (useNBlock_) {
                ProcessNBlocked();
            } else {
                ProcessCachedLoop();
            }
        } else {
            for (uint32_t mt = 0; mt < mt_; ++mt) {
                for (uint32_t nt = 0; nt < nt_; ++nt) {
                    ProcessTile(mt, nt);
                }
            }
            DrainTokens();
        }
    }

    __aicore__ inline void LoadX1FullToL1()
    {
        LoadX1ToL1(aBufL1_.Get<int8_t>(), 0U, 0U, TileM(), k_);
        SetFlag<HardEvent::MTE2_MTE1>(EVT_X1FULL);
        WaitFlag<HardEvent::MTE2_MTE1>(EVT_X1FULL);
    }

    __aicore__ inline void ProcessTile(uint32_t mt, uint32_t nt)
    {
        if constexpr (kPipeline) {
            ProcessTilePipelined(mt, nt);
            return;
        }
        const uint32_t m0 = mt * TileM();
        const uint32_t n0 = nt * TileN();
        const uint32_t mAct = min(TileM(), m_ - m0);
        const uint32_t nAct = min(TileN(), n_ - n0);
        const uint32_t tAct = ceil_div(nAct, B_FRAC_N);
        const uint32_t nFracAligned = tAct * B_FRAC_N;
        const uint32_t rowFracs = ceil_div(mAct, A_FRAC_M);
        const uint32_t mFracAligned = rowFracs * A_FRAC_M;
        const uint32_t jMax = gs_ / B_FRAC_K;
        const uint32_t tFracs = TileN() / B_FRAC_N;

        LocalTensor<float> acc = accUb_.Get<float>();
        LocalTensor<half> yOut = yOutUb_.Get<half>();
        LocalTensor<int8_t> aL1 = aBufL1_.Get<int8_t>();
        LocalTensor<int8_t> bL1 = bBufL1_.Get<int8_t>();
        LocalTensor<int32_t> bL1I32 = bBufL1_.Get<int32_t>();
        LocalTensor<int64_t> sL1I64 = sBufL1_.Get<int64_t>();
        LocalTensor<int8_t> aL0 = aBufL0_.Get<int8_t>();
        LocalTensor<int8_t> bL0 = bBufL0_.Get<int8_t>();
        LocalTensor<int32_t> cL0 = cBufL0_.Get<int32_t>();
        LocalTensor<half> partial = partialUb_.Get<half>();
        LocalTensor<uint64_t> sL1U64 = sBufL1_.Get<uint64_t>();
        LocalTensor<half> outL1[2] = {outBufL1_[0].Get<half>(), outBufL1_[1].Get<half>()};
        FixpipeParamsArch31<CO2Layout::ROW_MAJOR> fixParams = MakeFixpipe(mAct, nAct, mFracAligned, TileN());
        DataCopyParams l12ub;
        l12ub.blockCount = 1;
        l12ub.blockLen = static_cast<uint16_t>(mAct * TileN() * sizeof(half) / UB_BLOCK_BYTES);
        l12ub.srcStride = 0;
        l12ub.dstStride = 0;

        for (uint32_t g = 0; g < gt_; ++g) {
            const uint32_t p = g % 2U;
            const uint32_t k0 = g * gs_;
            const uint32_t kAct = min(gs_, k_ - k0);
            const uint32_t kFracs = kAct / A_FRAC_K;
            const uint32_t jTotal = kAct / B_FRAC_K;
            const uint32_t j0 = g * jMax;

            const uint32_t aSlot = aCached_ ? (g * gs_ * TileM()) : (p * gs_ * TileM());
            const uint32_t bSlot = p * jMax * tFracs * B_FRAC_BYTES;
            const uint32_t s1Base = p * nAct;

            WaitFlag<HardEvent::MTE1_MTE2>(EVT_L1);
            if (!aCached_) {
                LoadX1ToL1(aL1[aSlot], m0, k0, mAct, kAct);
            }
            LoadX2ToL1(bL1I32[bSlot / sizeof(int32_t)], j0, n0, tAct, jTotal);
            WaitFlag<HardEvent::FIX_MTE2>(EVT_S1_0 + p);
            LoadX2ScaleToL1(sL1I64[s1Base], g, n0, nAct);
            SetFlag<HardEvent::MTE2_MTE1>(EVT_L1);
            SetFlag<HardEvent::MTE2_FIX>(EVT_S1_0 + p);

            if (g != 0U) {
                WaitFlag<HardEvent::M_MTE1>(EVT_S_SYNC);
            }
            WaitFlag<HardEvent::MTE2_MTE1>(EVT_L1);
            LoadL1ToL0A(aL0, aL1, aSlot, rowFracs, kFracs);
            LoadL1ToL0B(bL0, bL1, bSlot, tAct, jTotal);
            SetFlag<HardEvent::MTE1_M>(EVT_L0AB);
            SetFlag<HardEvent::MTE1_MTE2>(EVT_L1);
            WaitFlag<HardEvent::MTE1_M>(EVT_L0AB);
            WaitFlag<HardEvent::FIX_M>(EVT_L0C);
            Mmad(cL0, aL0, bL0.ReinterpretCast<int4b_t>(),
                 MmadParams(mFracAligned, nFracAligned, kAct, 0U, false, true));
            PipeBarrier<PIPE_M>();
            SetFlag<HardEvent::M_MTE1>(EVT_S_SYNC);
            SetFlag<HardEvent::M_FIX>(EVT_L0C);
            WaitFlag<HardEvent::M_FIX>(EVT_L0C);

            WaitFlag<HardEvent::MTE1_FIX>(EVT_OUT0 + p);
            WaitFlag<HardEvent::MTE2_FIX>(EVT_S1_0 + p);
            {
                // x2_scale（deq tensor）L1 -> FB，设 FPC 指向 FB 基址，再走新 fixpipe API。
                LocalTensor<uint64_t> fb = fbBuf_.Get<uint64_t>();
                DataCopyParams deqCopy;
                deqCopy.blockCount = 1;
                deqCopy.blockLen = static_cast<uint16_t>(
                    DivCeil(nAct * static_cast<uint32_t>(sizeof(uint64_t)), UB_BLOCK_BYTES));
                deqCopy.srcStride = 0;
                deqCopy.dstStride = 0;
                DataCopy(fb, sL1U64[s1Base], deqCopy);
                SetFixpipeConfig(0);
                SetFixpipeNz2ndFlag(1U, 0U, 0U);
                PipeBarrier<PIPE_FIX>();
                FixpipeParamsArch31<CO2Layout::ROW_MAJOR> params = MakeFixpipeArch<CO2Layout::ROW_MAJOR>(fixParams, 0U);
                Fixpipe<half, int32_t, CFG_ROW_MAJOR>(outL1[p], cL0, params);
            }
            SetFlag<HardEvent::FIX_MTE1>(EVT_FIXDRAIN);
            WaitFlag<HardEvent::FIX_MTE1>(EVT_FIXDRAIN);
            SetFlag<HardEvent::FIX_M>(EVT_L0C);
            SetFlag<HardEvent::FIX_MTE2>(EVT_S1_0 + p);
            WaitFlag<HardEvent::V_MTE1>(EVT_PAR0 + p);

            DataCopy(partial[p * TileM() * TileN()], outL1[p], l12ub);
            SetFlag<HardEvent::MTE1_FIX>(EVT_OUT0 + p);
            SetFlag<HardEvent::MTE1_V>(EVT_PAR0 + p);
            WaitFlag<HardEvent::MTE1_V>(EVT_PAR0 + p);

            AccumulateTile(acc, partial[p * TileM() * TileN()], g == 0U, mAct * TileN());
            SetFlag<HardEvent::V_MTE1>(EVT_PAR0 + p);
        }
        WaitFlag<HardEvent::M_MTE1>(EVT_S_SYNC);
        WaitFlag<HardEvent::MTE3_V>(EVT_YOUT);
        LoadX1ScaleToUb(x1ScaleUb_.Get<float>(), m0, mAct, EVT_X1S);
        uint32_t biasOffset = 0;
        if (hasBias_) {
            LoadBiasToUb(biasUb_.Get<half>(), n0, biasOffset, EVT_BIAS);
        }
        Epilogue(acc, x1ScaleUb_.Get<float>(), biasUb_.Get<half>(), yOut, mAct, nAct, TileN(), hasBias_, biasOffset);
        SetFlag<HardEvent::V_MTE2>(EVT_X1S);
        if (hasBias_) {
            SetFlag<HardEvent::V_MTE2>(EVT_BIAS);
        }
        SetFlag<HardEvent::V_MTE3>(EVT_YOUT);
        WaitFlag<HardEvent::V_MTE3>(EVT_YOUT);
        StoreTile(yOut, m0, n0, mAct, nAct, TileN());
        SetFlag<HardEvent::MTE3_V>(EVT_YOUT);
    }

    __aicore__ inline void ProcessTilePipelined(uint32_t mt, uint32_t nt)
    {
        const uint32_t m0 = mt * TileM();
        const uint32_t n0 = nt * TileN();
        const uint32_t mAct = min(TileM(), m_ - m0);
        const uint32_t nAct = min(TileN(), n_ - n0);
        const uint32_t tAct = ceil_div(nAct, B_FRAC_N);
        const uint32_t nFracAligned = tAct * B_FRAC_N;
        const uint32_t rowFracs = ceil_div(mAct, A_FRAC_M);
        const uint32_t mFracAligned = rowFracs * A_FRAC_M;
        const uint32_t jMax = gs_ / B_FRAC_K;
        const uint32_t tFracs = TileN() / B_FRAC_N;
        const uint32_t aL0SlotBytes = TileM() * gs_;
        const uint32_t bGroupStep = jMax * tAct * B_FRAC_BYTES;
        const uint32_t bChunk = useChunk_ ? kChunk_ : gs_;
        const uint32_t bChunkSlotBytes = (bChunk / B_FRAC_K) * tFracs * B_FRAC_BYTES;
        const uint32_t bChunkFracs = bChunk / B_FRAC_K;
        const uint32_t bGroupLoops = bChunk / gs_;
        const uint32_t chunkScaleElems = bGroupLoops * TileN();
        const uint32_t cSlotElems = TileM() * TileN();
        const uint32_t ppN = nt & 1U;

        LocalTensor<half> yOut = yOutUb_.Get<half>();
        LocalTensor<int8_t> aL1 = aBufL1_.Get<int8_t>();
        LocalTensor<int64_t> sL1I64 = sBufL1_.Get<int64_t>();
        LocalTensor<int8_t> aL0 = aBufL0_.Get<int8_t>();
        LocalTensor<int8_t> bL0 = bBufL0_.Get<int8_t>();
        LocalTensor<int32_t> cL0 = cBufL0_.Get<int32_t>();
        LocalTensor<half> partial = partialUb_.Get<half>();
        LocalTensor<uint64_t> sL1U64 = sBufL1_.Get<uint64_t>();
        LocalTensor<half> accL1A = outBufL1_[0].Get<half>();
        LocalTensor<half> accL1B = outBufL1_[1].Get<half>();
        const uint32_t eltC0Stride = mFracAligned;
        FixpipeParamsArch31<CO2Layout::ROW_MAJOR> fixParams = MakeFixpipe(mAct, nAct, mFracAligned, TileN());

        // 第 0 个 K1 段的 B：若上一个 tile 末尾已预取则直接复用，否则在此装载。
        if (!bChunk0Ready_) {
            WaitFlag<HardEvent::M_MTE2>(EVT_L0B_FREE);
            LoadX2GMToL0B(bL0, 0U, 0U, n0 / B_FRAC_N, tAct, bChunkFracs);
            SetFlag<HardEvent::MTE2_M>(EVT_B_READY);
        }
        bChunk0Ready_ = false;
        // x2_scale 第 0 段：承接上一 tile 预取；首个 tile 在此装载（item5）。
        if (!scaleChunk0Ready_) {
            WaitFlag<HardEvent::FIX_MTE2>(EVT_SCALEC);
            LoadX2ScaleChunk(sL1I64[0], 0U, n0, nAct, bGroupLoops, TileN());
            SetFlag<HardEvent::MTE2_FIX>(EVT_SCALEC);
        }
        scaleChunk0Ready_ = false;

        // x1_scale 与 N 无关：仅在首个 tile 搬一次，之后只周转令牌不再搬（item1）。
        WaitFlag<HardEvent::V_MTE2>(EVT_X1S);
        if (nt == 0U) {
            DataCopyExtParams x1sParams;
            x1sParams.blockCount = 1;
            x1sParams.blockLen = static_cast<uint16_t>(mAct * sizeof(float));
            x1sParams.srcStride = 0;
            x1sParams.dstStride = 0;
            DataCopyPad(x1ScaleUb_.Get<float>(), x1ScaleGm_[m0], x1sParams, DataCopyPadExtParams<float>());
        }
        SetFlag<HardEvent::MTE2_V>(EVT_X1S);
        uint32_t biasOffset = 0;
        if (hasBias_) {
            const uint32_t bWinStart = (n_ >= TileN()) ? (n_ - TileN()) : 0U;
            biasOffset = n0 - min(n0, bWinStart);
            // bias 双槽：当前 tile 用 ppN，下一 tile 预取到 1-ppN（item4）。
            if (!biasCarry_) {
                PrefetchBiasToUb(biasUb_.Get<half>()[ppN * TileN()], n0, TileN(), EVT_BIAS + ppN);
            }
            if (nt + 1U < nt_) {
                PrefetchBiasToUb(biasUb_.Get<half>()[(1U - ppN) * TileN()], n0 + TileN(), TileN(),
                                 EVT_BIAS + (1U - ppN));
            }
        }
        biasCarry_ = true;

        for (uint32_t g = 0; g < gt_; ++g) {
            const uint32_t p = g & 1U;
            const uint32_t k0 = g * gs_;
            const uint32_t kAct = min(gs_, k_ - k0);
            const uint32_t kFracs = kAct / A_FRAC_K;
            const uint32_t aSlotL1 = aCached_ ? (g * gs_ * TileM()) : (p * gs_ * TileM());
            const uint32_t kc = useChunk_ ? (g / bGroupLoops) : g;
            const uint32_t cp = kc & 1U;
            const uint32_t groupIdx = useChunk_ ? (g % bGroupLoops) : 0U;
            const bool chunkStart = useChunk_ ? (groupIdx == 0U) : true;
            const uint32_t bSlotL0 = useChunk_ ? (cp * bChunkSlotBytes + groupIdx * bGroupStep) : (p * bGroupStep);

            WaitFlag<HardEvent::MTE1_MTE2>(EVT_L1);
            if (!aCached_) {
                LoadX1ToL1(aL1[aSlotL1], m0, k0, mAct, kAct);
                SetFlag<HardEvent::MTE2_MTE1>(EVT_L1);
            }

            WaitFlag<HardEvent::M_MTE1>(EVT_L0A_FREE + p);
            LocalTensor<int8_t> aL0Local = aL0[p * aL0SlotBytes];
            LocalTensor<int8_t> bL0Local = bL0[bSlotL0];
            LocalTensor<int32_t> cSlot = cL0[p * cSlotElems];
            if (!aCached_) {
                WaitFlag<HardEvent::MTE2_MTE1>(EVT_L1);
            }
            LoadL1ToL0A(aL0Local, aL1, aSlotL1, rowFracs, kFracs);
            SetFlag<HardEvent::MTE1_M>(EVT_L0AB + p);
            if (!useChunk_ || chunkStart) {
                const uint32_t bSlot = useChunk_ ? cp : p;
                // 当前 K1 段的 B 已预取，等到就绪再算。
                WaitFlag<HardEvent::MTE2_M>(EVT_B_READY + bSlot);
                // 预取下一个 K1 段的 B 与 x2_scale 到另一槽（不与本段 cube 同步，item5）。
                const uint32_t kcNext = kc + 1U;
                if (kcNext < k_ / bChunk) {
                    const uint32_t nbSlot = kcNext & 1U;
                    const uint32_t nbOff = useChunk_ ? (nbSlot * bChunkSlotBytes) : (nbSlot * bGroupStep);
                    const uint32_t jFracNext = min(bChunk, k_ - kcNext * bChunk) / B_FRAC_K;
                    WaitFlag<HardEvent::M_MTE2>(EVT_L0B_FREE + nbSlot);
                    LoadX2GMToL0B(bL0, nbOff, kcNext * bChunkFracs, n0 / B_FRAC_N, tAct, jFracNext);
                    SetFlag<HardEvent::MTE2_M>(EVT_B_READY + nbSlot);
                    WaitFlag<HardEvent::FIX_MTE2>(EVT_SCALEC + nbSlot);
                    LoadX2ScaleChunk(sL1I64[nbSlot * chunkScaleElems], kcNext * bGroupLoops, n0, nAct, bGroupLoops,
                                     TileN());
                    SetFlag<HardEvent::MTE2_FIX>(EVT_SCALEC + nbSlot);
                }
            }
            SetFlag<HardEvent::MTE1_MTE2>(EVT_L1);
            WaitFlag<HardEvent::MTE1_M>(EVT_L0AB + p);
            WaitFlag<HardEvent::FIX_M>(EVT_L0C + p);
            Mmad(cSlot, aL0Local, bL0Local.ReinterpretCast<int4b_t>(),
                 MmadParams(mFracAligned, nFracAligned, kAct, 0U, false, true));
            SetFlag<HardEvent::M_FIX>(EVT_L0C + p);
            SetFlag<HardEvent::M_MTE1>(EVT_L0A_FREE + p);
            if (!useChunk_ || (groupIdx + 1U == bGroupLoops)) {
                SetFlag<HardEvent::M_MTE2>(EVT_L0B_FREE + (useChunk_ ? cp : p));
            }

            // 同组即时 fixp（item3）；末组用 eventS[ppN] 与 vector 做 partial 双向握手（item8）。
            const uint32_t pg = g & 1U;
            const bool first = (g == 0U);
            const bool last = (g + 1U == gt_);
            const uint32_t s1 = cp * chunkScaleElems + groupIdx * TileN();
            LocalTensor<half> accDst = (pg == 0U) ? accL1A : accL1B;
            LocalTensor<half> accSrc = (pg == 0U) ? accL1B : accL1A;
            if (groupIdx == 0U) {
                WaitFlag<HardEvent::MTE2_FIX>(EVT_SCALEC + cp);
            }
            if (last) {
                WaitFlag<HardEvent::V_FIX>(EVT_PAR0 + ppN);
            }
            FinishGroupEltwise(pg, s1, first, last, false, ppN, false, mAct, nAct, partial, cL0[pg * cSlotElems],
                               sL1U64, fixParams, accDst, accSrc, eltC0Stride);
            if (last) {
                SetFlag<HardEvent::FIX_V>(EVT_PAR0 + ppN);
            }
            if (groupIdx + 1U == bGroupLoops) {
                SetFlag<HardEvent::FIX_MTE2>(EVT_SCALEC + cp);
            }
        }

        // 跨 tile 预取下一个 N tile 的第 0 个 K1 段 B 与 x2_scale（item5）。
        if (nt + 1U < nt_) {
            const uint32_t n0n = (nt + 1U) * TileN();
            const uint32_t nActN = min(TileN(), n_ - n0n);
            const uint32_t tActN = ceil_div(nActN, B_FRAC_N);
            WaitFlag<HardEvent::M_MTE2>(EVT_L0B_FREE);
            LoadX2GMToL0B(bL0, 0U, 0U, n0n / B_FRAC_N, tActN, bChunkFracs);
            SetFlag<HardEvent::MTE2_M>(EVT_B_READY);
            bChunk0Ready_ = true;
            WaitFlag<HardEvent::FIX_MTE2>(EVT_SCALEC);
            LoadX2ScaleChunk(sL1I64[0], 0U, n0n, nActN, bGroupLoops, TileN());
            SetFlag<HardEvent::MTE2_FIX>(EVT_SCALEC);
            scaleChunk0Ready_ = true;
        }

        // epilogue：yOut/eventV 按 ppN 双槽（item7）；partial 用 eventS[ppN] 一次（item8）。
        WaitFlag<HardEvent::MTE3_V>(EVT_YOUT + ppN);
        WaitFlag<HardEvent::MTE2_V>(EVT_X1S);
        if (hasBias_) {
            WaitFlag<HardEvent::MTE2_V>(EVT_BIAS + ppN);
        }
        WaitFlag<HardEvent::FIX_V>(EVT_PAR0 + ppN); // 末组 fixp 写完 partial
        EpilogueFromHalf(partial[ppN * TileM() * TileN()], x1ScaleUb_.Get<float>(), biasUb_.Get<half>()[ppN * TileN()],
                         yOut[ppN * TileM() * TileN()], mAct, nAct, TileN(), hasBias_, biasOffset);
        SetFlag<HardEvent::V_MTE2>(EVT_X1S);
        if (hasBias_) {
            SetFlag<HardEvent::V_MTE2>(EVT_BIAS + ppN);
        }
        SetFlag<HardEvent::V_FIX>(EVT_PAR0 + ppN); // vector 读完 partial，释放给后续 tile
        SetFlag<HardEvent::V_MTE3>(EVT_YOUT + ppN);
        WaitFlag<HardEvent::V_MTE3>(EVT_YOUT + ppN);
        StoreTile(yOut[ppN * TileM() * TileN()], m0, n0, mAct, nAct, TileN());
        SetFlag<HardEvent::MTE3_V>(EVT_YOUT + ppN);
    }

    // 场景 A（M64 全载 / !useNBlock）：严格按伪代码的单 loopN 驱动。
    // 事件为 per-loopn seed/drain（同槽 2 拍：A1/K0/eventV seed 两槽；shift：B/scale/bias seed free[1-pp]）。
    // x1_scale 全载一次；fixp 同组即时（item3）；eventS[ppN] 一次（item8）。
    __aicore__ inline void ProcessCachedLoop()
    {
        const uint32_t bChunk = useChunk_ ? kChunk_ : gs_;
        const uint32_t bChunkSlotBytes = (bChunk / B_FRAC_K) * (TileN() / B_FRAC_N) * B_FRAC_BYTES;
        const uint32_t bChunkFracs = bChunk / B_FRAC_K;
        const uint32_t bGroupLoops = bChunk / gs_;
        const uint32_t chunkScaleElems = bGroupLoops * TileN();
        const uint32_t cSlotElems = TileM() * TileN();
        const uint32_t nChunk = ceil_div(k_, bChunk); // !useChunk 时含尾组
        const uint32_t aL0SlotBytes = TileM() * gs_;
        const uint32_t m0 = 0U;
        const uint32_t mAct = min(TileM(), m_);
        const uint32_t rowFracs = ceil_div(mAct, A_FRAC_M);
        const uint32_t mFracAligned = rowFracs * A_FRAC_M;
        const uint32_t eltC0Stride = mFracAligned;

        LocalTensor<half> yOut = yOutUb_.Get<half>();
        LocalTensor<int8_t> aL1 = aBufL1_.Get<int8_t>();
        LocalTensor<int64_t> sL1I64 = sBufL1_.Get<int64_t>();
        LocalTensor<int8_t> aL0 = aBufL0_.Get<int8_t>();
        LocalTensor<int8_t> bL0 = bBufL0_.Get<int8_t>();
        LocalTensor<int32_t> cL0 = cBufL0_.Get<int32_t>();
        LocalTensor<half> partial = partialUb_.Get<half>();
        LocalTensor<uint64_t> sL1U64 = sBufL1_.Get<uint64_t>();
        LocalTensor<half> accL1[2] = {outBufL1_[0].Get<half>(), outBufL1_[1].Get<half>()};

        // ---------------- prologue ----------------
        SetFlag<HardEvent::MTE1_MTE2>(EVT_L1);
        // x1_scale：全载一次（item1）
        {
            DataCopyExtParams x1sParams;
            x1sParams.blockCount = 1;
            x1sParams.blockLen = static_cast<uint16_t>(mAct * sizeof(float));
            x1sParams.srcStride = 0;
            x1sParams.dstStride = 0;
            DataCopyPad(x1ScaleUb_.Get<float>(), x1ScaleGm_[m0], x1sParams, DataCopyPadExtParams<float>());
            SetFlag<HardEvent::MTE2_V>(EVT_X1S);
            WaitFlag<HardEvent::MTE2_V>(EVT_X1S);
        }
        // eventV / eventS(V_FIX) seed 两槽
        SetFlag<HardEvent::MTE3_V>(EVT_YOUT);
        SetFlag<HardEvent::MTE3_V>(EVT_YOUT + 1U);
        SetFlag<HardEvent::V_FIX>(EVT_PAR0);
        SetFlag<HardEvent::V_FIX>(EVT_PAR1);
        if (hasBias_) {
            SetFlag<HardEvent::V_MTE2>(EVT_BIAS);
            SetFlag<HardEvent::V_MTE2>(EVT_BIAS + 1U);
        }

        uint32_t ppK1 = 0U;
        SetFlag<HardEvent::M_MTE2>(EVT_L0B_FREE);
        SetFlag<HardEvent::M_MTE2>(EVT_L0B_FREE_PONG);
        SetFlag<HardEvent::FIX_MTE2>(EVT_SCALEC);
        SetFlag<HardEvent::FIX_MTE2>(EVT_SCALEC_PONG);
        SetFlag<HardEvent::M_MTE1>(EVT_L0A_FREE);
        SetFlag<HardEvent::M_MTE1>(EVT_L0A_FREE_PONG);
        SetFlag<HardEvent::FIX_M>(EVT_L0C);
        SetFlag<HardEvent::FIX_M>(EVT_L0C + 1U);
        for (uint32_t nt = 0; nt < nt_; ++nt) {
            const uint32_t ppN = nt & 1U;
            const uint32_t n0 = nt * TileN();
            const uint32_t nAct = min(TileN(), n_ - n0);
            const uint32_t tAct = ceil_div(nAct, B_FRAC_N);
            const uint32_t nFracAligned = tAct * B_FRAC_N;
            const uint32_t bGroupStepBytes = (gs_ / B_FRAC_K) * tAct * B_FRAC_BYTES;
            FixpipeParamsArch31<CO2Layout::ROW_MAJOR> fixParams = MakeFixpipe(mAct, nAct, mFracAligned, TileN());
            WaitFlag<HardEvent::MTE3_V>(EVT_YOUT + ppN); // 上上一次结果已搬出

            for (uint32_t kc = 0; kc < nChunk; ++kc) {
                const uint32_t jFrac = min(bChunk, k_ - kc * bChunk) / B_FRAC_K;
                WaitFlag<HardEvent::M_MTE2>(EVT_L0B_FREE + ppK1);
                LoadX2GMToL0B(bL0, ppK1 * bChunkSlotBytes, kc * bChunkFracs, n0 / B_FRAC_N, tAct, jFrac);
                SetFlag<HardEvent::MTE2_M>(EVT_B_READY + ppK1);
                WaitFlag<HardEvent::FIX_MTE2>(EVT_SCALEC + ppK1);
                LoadX2ScaleChunk(sL1I64[ppK1 * chunkScaleElems], kc * bGroupLoops, n0, nAct, bGroupLoops, TileN());
                SetFlag<HardEvent::MTE2_FIX>(EVT_SCALEC + ppK1);
                WaitFlag<HardEvent::MTE2_M>(EVT_B_READY + ppK1);
                WaitFlag<HardEvent::MTE2_FIX>(EVT_SCALEC + ppK1);

                for (uint32_t i0 = 0; i0 < bGroupLoops; ++i0) {
                    const uint32_t g = kc * bGroupLoops + i0;
                    const uint32_t par = g & 1U;
                    const uint32_t k0 = g * gs_;
                    const uint32_t kAct = min(gs_, k_ - k0);
                    const uint32_t kFracs = kAct / A_FRAC_K;
                    const uint32_t aSlot = aCached_ ? (g * gs_ * TileM()) : (par * gs_ * TileM());
                    const uint32_t bSlot = ppK1 * bChunkSlotBytes + i0 * bGroupStepBytes;

                    if (!aCached_) {
                        WaitFlag<HardEvent::MTE1_MTE2>(EVT_L1);
                        LoadX1ToL1(aL1[aSlot], m0, k0, mAct, kAct);
                        SetFlag<HardEvent::MTE2_MTE1>(EVT_L1);
                    }
                    WaitFlag<HardEvent::M_MTE1>(EVT_L0A_FREE + par);
                    LocalTensor<int8_t> aL0Local = aL0[par * aL0SlotBytes];
                    if (!aCached_) {
                        WaitFlag<HardEvent::MTE2_MTE1>(EVT_L1);
                    }
                    LoadL1ToL0A(aL0Local, aL1, aSlot, rowFracs, kFracs);
                    SetFlag<HardEvent::MTE1_M>(EVT_L0AB + par);
                    if (!aCached_) {
                        SetFlag<HardEvent::MTE1_MTE2>(EVT_L1);
                    }
                    WaitFlag<HardEvent::MTE1_M>(EVT_L0AB + par);
                    WaitFlag<HardEvent::FIX_M>(EVT_L0C + par);
                    Mmad(cL0[par * cSlotElems], aL0Local, bL0[bSlot].ReinterpretCast<int4b_t>(),
                         MmadParams(mFracAligned, nFracAligned, kAct, 0U, false, true));
                    SetFlag<HardEvent::M_FIX>(EVT_L0C + par);

                    // 同组即时 fixp（item3）；末组 eventS[ppN] 双向握手（item8）
                    const bool first = (g == 0U);
                    const bool last = (g + 1U == gt_);
                    const uint32_t s1 = ppK1 * chunkScaleElems + i0 * TileN();
                    LocalTensor<half> accDst = (par == 0U) ? accL1[0] : accL1[1];
                    LocalTensor<half> accSrc = (par == 0U) ? accL1[1] : accL1[0];
                    if (last) {
                        WaitFlag<HardEvent::V_FIX>(EVT_PAR0 + ppN);
                    }
                    FinishGroupEltwise(par, s1, first, last, false, ppN, false, mAct, nAct, partial,
                                       cL0[par * cSlotElems], sL1U64, fixParams, accDst, accSrc, eltC0Stride);
                    if (last) {
                        SetFlag<HardEvent::FIX_V>(EVT_PAR0 + ppN);
                    }
                    SetFlag<HardEvent::M_MTE1>(EVT_L0A_FREE + par);
                }
                // 本段用完，释放当前槽并翻转 ppK1
                SetFlag<HardEvent::M_MTE2>(EVT_L0B_FREE + ppK1);
                SetFlag<HardEvent::FIX_MTE2>(EVT_SCALEC + ppK1);
                ppK1 = 1U - ppK1;
            }

            // epilogue
            uint32_t biasOffset = 0U;
            if (hasBias_) {
                const uint32_t bWinStart = (n_ >= TileN()) ? (n_ - TileN()) : 0U;
                biasOffset = n0 - min(n0, bWinStart);
                PrefetchBiasToUb(biasUb_.Get<half>()[ppN * TileN()], n0, TileN(), EVT_BIAS + ppN);
                WaitFlag<HardEvent::MTE2_V>(EVT_BIAS + ppN);
            }
            WaitFlag<HardEvent::FIX_V>(EVT_PAR0 + ppN);
            EpilogueFromHalf(partial[ppN * TileM() * TileN()], x1ScaleUb_.Get<float>(),
                             biasUb_.Get<half>()[ppN * TileN()], yOut[ppN * TileM() * TileN()], mAct, nAct, TileN(),
                             hasBias_, biasOffset);
            if (hasBias_) {
                SetFlag<HardEvent::V_MTE2>(EVT_BIAS + ppN);
            }
            SetFlag<HardEvent::V_FIX>(EVT_PAR0 + ppN);
            SetFlag<HardEvent::V_MTE3>(EVT_YOUT + ppN);
            WaitFlag<HardEvent::V_MTE3>(EVT_YOUT + ppN);
            StoreTile(yOut[ppN * TileM() * TileN()], m0, n0, mAct, nAct, TileN());
            SetFlag<HardEvent::MTE3_V>(EVT_YOUT + ppN);
        }

        // ---------------- final drain ----------------
        if (hasBias_) {
            WaitFlag<HardEvent::V_MTE2>(EVT_BIAS);
            WaitFlag<HardEvent::V_MTE2>(EVT_BIAS + 1U);
        }
        WaitFlag<HardEvent::M_MTE1>(EVT_L0A_FREE);
        WaitFlag<HardEvent::M_MTE1>(EVT_L0A_FREE_PONG);
        WaitFlag<HardEvent::FIX_M>(EVT_L0C);
        WaitFlag<HardEvent::FIX_M>(EVT_L0C + 1U);
        WaitFlag<HardEvent::M_MTE2>(EVT_L0B_FREE);
        WaitFlag<HardEvent::M_MTE2>(EVT_L0B_FREE_PONG);
        WaitFlag<HardEvent::FIX_MTE2>(EVT_SCALEC);
        WaitFlag<HardEvent::FIX_MTE2>(EVT_SCALEC_PONG);
        WaitFlag<HardEvent::MTE3_V>(EVT_YOUT);
        WaitFlag<HardEvent::MTE3_V>(EVT_YOUT + 1U);
        WaitFlag<HardEvent::V_FIX>(EVT_PAR0);
        WaitFlag<HardEvent::V_FIX>(EVT_PAR1);
        WaitFlag<HardEvent::MTE1_MTE2>(EVT_L1);
    }

    // M64 流水路径：K 方向累加由 fixpipe 随路 eltwise 完成。
    // - 第 0 组：不使能 eltwise，结果写 L1 累积槽 p。
    // - 中间组：eltwise add 上一槽累积值，结果写另一 L1 槽。
    // - 末组：eltwise add 上一槽累积值，结果写 UB，随后 vector 只做 x1_scale 反量化。
    __aicore__ inline void FinishGroupEltwise(uint32_t p, uint32_t s1Base, bool first, bool last, bool scaleEvt,
                                              uint32_t partialSlot, bool parEvt, uint32_t mAct, uint32_t nAct,
                                              LocalTensor<half> partial, LocalTensor<int32_t> cSlot,
                                              LocalTensor<uint64_t> sU64,
                                              const FixpipeParamsArch31<CO2Layout::ROW_MAJOR>& fixParams,
                                              LocalTensor<half> accDst, LocalTensor<half> accSrc, uint32_t eltC0Stride)
    {
        WaitFlag<HardEvent::M_FIX>(EVT_L0C + p);
        if (parEvt) {
            WaitFlag<HardEvent::V_FIX>(EVT_PAR0 + p);
        }
        if (scaleEvt) {
            WaitFlag<HardEvent::MTE2_FIX>(EVT_S1_0 + p);
        }
        const uint8_t eltwiseOp = first ? 0U : 1U;
        // x2_scale（deq tensor）在 L1，先搬到 FB 作为 fixpipe 反量化源，再设 FPC 指向 FB 基址。
        LocalTensor<uint64_t> fb = fbBuf_.Get<uint64_t>();
        DataCopyParams deqCopy;
        deqCopy.blockCount = 1;
        deqCopy.blockLen = static_cast<uint16_t>(
            DivCeil(nAct * static_cast<uint32_t>(sizeof(uint64_t)), UB_BLOCK_BYTES));
        deqCopy.srcStride = 0;
        deqCopy.dstStride = 0;
        DataCopy(fb, sU64[s1Base], deqCopy);
        SetFixpipeConfig(0);
        if (!first) {
            // L0C→UB/L1 的随路 eltwise（K 方向累加）源：L300/L310/L311 通过 ELT_SRC_PARA 配置
            // （bits[15:0]=C0 通道 stride，bits[31:16]=L1 地址>>5），源须位于 L1。
            SetFixPipeAddr(accSrc, static_cast<uint16_t>(eltC0Stride));
        }
        PipeBarrier<PIPE_FIX>();
        if (last) {
            // NZ→ND 需要 LOOP3_PARA（ndNum=1）。
            SetFixpipeNz2ndFlag(1U, 0U, 0U);
            FixpipeParamsArch31<CO2Layout::ROW_MAJOR> params = MakeFixpipeArch<CO2Layout::ROW_MAJOR>(fixParams,
                                                                                                     eltwiseOp);
            Fixpipe<half, int32_t, CFG_ROW_MAJOR_UB>(partial[partialSlot * TileM() * TileN()], cSlot, params);
        } else {
            // NZ 输出：dstStride 为 n1 块步长（元素），与 eltwise 的 C0 步长一致。
            constexpr uint32_t kCube = 16U;
            const uint32_t mAligned = ceil_div(mAct, kCube) * kCube;
            FixpipeParamsArch31<CO2Layout::NZ> params = MakeFixpipeArch<CO2Layout::NZ>(fixParams, eltwiseOp);
            params.dstStride = mAligned * kCube;
            Fixpipe<half, int32_t, CFG_NZ>(accDst, cSlot, params);
        }

        SetFlag<HardEvent::FIX_M>(EVT_L0C + p);
        if (scaleEvt) {
            SetFlag<HardEvent::FIX_MTE2>(EVT_S1_0 + p);
        }
        if (parEvt) {
            SetFlag<HardEvent::FIX_V>(EVT_PAR0 + p);
            WaitFlag<HardEvent::FIX_V>(EVT_PAR0 + p);
            SetFlag<HardEvent::V_FIX>(EVT_PAR0 + p);
        }
    }

    __aicore__ inline void ProcessNBlocked()
    {
        // x1_scale 只与 M 行相关（M64 下 m0 恒 0），全载一次常驻，各 N-block 复用。
        LocalTensor<float> x1ScaleUb = x1ScaleUb_.Get<float>();
        DataCopyExtParams x1sParams;
        x1sParams.blockCount = 1;
        x1sParams.blockLen = static_cast<uint16_t>(TileM() * sizeof(float));
        x1sParams.srcStride = 0;
        x1sParams.dstStride = 0;
        DataCopyPad(x1ScaleUb, x1ScaleGm_[0], x1sParams, DataCopyPadExtParams<float>());
        SetFlag<HardEvent::MTE2_V>(EVT_X1S);
        WaitFlag<HardEvent::MTE2_V>(EVT_X1S);
        for (uint32_t nb = 0; nb * 2U < nt_; ++nb) {
            ProcessNBlock(nb);
        }
        DrainTokens();
    }

    __aicore__ inline void ProcessNBlock(uint32_t nb)
    {
        const uint32_t tCount = min(2U, nt_ - nb * 2U);
        const uint32_t nStart = nb * 2U * TileN();
        const uint32_t totalCols = min(tCount * TileN(), n_ - nStart);
        const uint32_t aL0GroupBytes = TileM() * gs_;
        const uint32_t bChunkFracs = kChunk_ / B_FRAC_K;
        const uint32_t bChunkSlotBytes = (kChunk_ / B_FRAC_K) * (TileN() / B_FRAC_N) * B_FRAC_BYTES;
        const uint32_t cSlotElems = TileM() * TileN();

        const uint32_t nKc = k_ / kChunk_;
        const uint32_t nI0 = kChunk_ / gs_;
        const uint32_t lastKc = nKc - 1U;
        const uint32_t lastI0 = nI0 - 1U;
        const uint32_t eltC0Stride = TileM();
        // 按 kc 段整体预载 x2_scale：单次 copy，布局 [cp][i0][t][TileN]
        const uint32_t chunkScaleElems = nI0 * TileN();
        const uint32_t cpScaleStride = 2U * chunkScaleElems;
        LocalTensor<half> accL1[4] = {outBufL1_[0].Get<half>(), outBufL1_[1].Get<half>(), outBufL1_[2].Get<half>(),
                                      outBufL1_[3].Get<half>()};
        uint32_t accSlotT[2] = {0U, 0U};
        uint32_t lastPartSlot[2] = {0U, 0U};
        LocalTensor<half> yOut = yOutUb_.Get<half>();
        LocalTensor<int8_t> aL1 = aBufL1_.Get<int8_t>();
        LocalTensor<int64_t> sL1I64 = sBufL1_.Get<int64_t>();
        LocalTensor<int8_t> aL0 = aBufL0_.Get<int8_t>();
        LocalTensor<int8_t> bL0 = bBufL0_.Get<int8_t>();
        LocalTensor<int32_t> cL0 = cBufL0_.Get<int32_t>();
        LocalTensor<half> partial = partialUb_.Get<half>();
        LocalTensor<uint64_t> sL1U64 = sBufL1_.Get<uint64_t>();

        // 每 tile 的 n 相关量只与 t 有关，提到循环外，避免重复计算。
        const uint32_t gsFrac = gs_ / B_FRAC_K;
        uint32_t n0Tile[2U];
        uint32_t nActTile[2U];
        uint32_t tActTile[2U];
        uint32_t nFracTile[2U];
        uint32_t bGroupStepTile[2U];
        FixpipeParamsArch31<CO2Layout::ROW_MAJOR> pfixT[2U];
        for (uint32_t t = 0; t < tCount; ++t) {
            const uint32_t n0t = (nb * 2U + t) * TileN();
            const uint32_t nActt = min(TileN(), n_ - n0t);
            const uint32_t tActt = ceil_div(nActt, B_FRAC_N);
            n0Tile[t] = n0t;
            nActTile[t] = nActt;
            tActTile[t] = tActt;
            nFracTile[t] = tActt * B_FRAC_N;
            bGroupStepTile[t] = gsFrac * tActt * B_FRAC_BYTES;
            pfixT[t] = MakeFixpipe(TileM(), nActt, TileM(), TileN());
        }

        uint32_t gp = 0;
        bool hasPrev = false;
        uint32_t prevP = 0;
        uint32_t prevS1 = 0;
        uint32_t prevT = 0;
        uint32_t prevKc = 0;
        uint32_t prevGroup = 0;
        bool prevFirst = false;
        bool prevLast = false;
        for (uint32_t kc = 0; kc < k_ / kChunk_; ++kc) {
            WaitFlag<HardEvent::MTE1_MTE2>(EVT_L1);
            LoadX1ToL1(aL1, 0U, kc * kChunk_, TileM(), kChunk_);
            SetFlag<HardEvent::MTE2_MTE1>(EVT_L1);

            // 两个 N tile 的 B 分别落到各自 L0B 槽（FRACTAL_Z + 尾块 tAct 不同，无法合成一次 copy）；
            // 先把两个 copy 都发出去，再统一等就绪，避免逐 tile 阻塞。
            for (uint32_t t = 0; t < tCount; ++t) {
                WaitFlag<HardEvent::M_MTE2>(EVT_L0B_FREE + t);
                LoadX2GMToL0B(bL0, t * bChunkSlotBytes, kc * bChunkFracs, n0Tile[t] / B_FRAC_N, tActTile[t],
                              bChunkFracs);
                SetFlag<HardEvent::MTE2_M>(EVT_B_READY + t);
            }
            for (uint32_t t = 0; t < tCount; ++t) {
                WaitFlag<HardEvent::MTE2_M>(EVT_B_READY + t);
            }

            // x2_scale：按本次 kc 段整块预载，两个 N tile 一次 copy（N 上相邻）。
            // kc ping-pong 避免覆盖延迟一拍的末组。
            const uint32_t cp = kc & 1U;
            WaitFlag<HardEvent::FIX_MTE2>(EVT_SCALEC + cp);
            LoadX2ScaleChunk(sL1I64[cp * cpScaleStride], kc * nI0, nStart, totalCols, nI0, 2U * TileN());
            SetFlag<HardEvent::MTE2_FIX>(EVT_SCALEC + cp);
            WaitFlag<HardEvent::MTE2_FIX>(EVT_SCALEC + cp);

            WaitFlag<HardEvent::MTE2_MTE1>(EVT_L1);
            for (uint32_t i0 = 0; i0 < kChunk_ / gs_; ++i0) {
                const uint32_t ap = i0 & 1U;
                WaitFlag<HardEvent::M_MTE1>(EVT_L0A_FREE + ap);
                LoadL1ToL0A(aL0[ap * aL0GroupBytes], aL1, i0 * gs_ * TileM(), static_cast<uint32_t>(TileM() / A_FRAC_M),
                            static_cast<uint32_t>(gs_ / A_FRAC_K));
                SetFlag<HardEvent::MTE1_M>(EVT_A_READY + ap);
                WaitFlag<HardEvent::MTE1_M>(EVT_A_READY + ap);

                for (uint32_t t = 0; t < tCount; ++t) {
                    const uint32_t p = gp & 1U;
                    WaitFlag<HardEvent::FIX_M>(EVT_L0C + p);
                    Mmad(cL0[p * cSlotElems], aL0[ap * aL0GroupBytes],
                         bL0[t * bChunkSlotBytes + i0 * bGroupStepTile[t]].ReinterpretCast<int4b_t>(),
                         MmadParams(TileM(), nFracTile[t], gs_, 0U, false, true));
                    SetFlag<HardEvent::M_FIX>(EVT_L0C + p);
                    if (hasPrev) {
                        const uint32_t cs = accSlotT[prevT];
                        FinishGroupEltwise(prevP, prevS1, prevFirst, prevLast, false, prevP, true, TileM(),
                                           nActTile[prevT], partial, cL0[prevP * cSlotElems], sL1U64, pfixT[prevT],
                                           accL1[2U * prevT + cs], accL1[2U * prevT + (cs ^ 1U)], eltC0Stride);
                        accSlotT[prevT] = cs ^ 1U;
                        if (prevLast) {
                            lastPartSlot[prevT] = prevP;
                        }
                        // 末组（最后一个 N tile）fixp 完成后，才释放该 kc 的 scale 槽。
                        if (prevGroup == lastI0 && prevT + 1U == tCount) {
                            SetFlag<HardEvent::FIX_MTE2>(EVT_SCALEC + (prevKc & 1U));
                        }
                    }
                    prevP = p;
                    prevS1 = cp * cpScaleStride + i0 * (2U * TileN()) + t * TileN();
                    prevT = t;
                    prevKc = kc;
                    prevGroup = i0;
                    prevFirst = (kc == 0U && i0 == 0U);
                    prevLast = (kc == lastKc && i0 == lastI0);
                    hasPrev = true;
                    ++gp;
                }
                SetFlag<HardEvent::M_MTE1>(EVT_L0A_FREE + ap);
            }
            SetFlag<HardEvent::MTE1_MTE2>(EVT_L1);
            for (uint32_t t = 0; t < tCount; ++t) {
                SetFlag<HardEvent::M_MTE2>(EVT_L0B_FREE + t);
            }
        }

        if (hasPrev) {
            const uint32_t cs = accSlotT[prevT];
            FinishGroupEltwise(prevP, prevS1, prevFirst, prevLast, false, prevP, true, TileM(), nActTile[prevT],
                               partial, cL0[prevP * cSlotElems], sL1U64, pfixT[prevT], accL1[2U * prevT + cs],
                               accL1[2U * prevT + (cs ^ 1U)], eltC0Stride);
            if (prevLast) {
                lastPartSlot[prevT] = prevP;
            }
            if (prevGroup == lastI0 && prevT + 1U == tCount) {
                SetFlag<HardEvent::FIX_MTE2>(EVT_SCALEC + (prevKc & 1U));
            }
        }

        // epilogue：2 个 cutN 合并——x1_scale 共享、bias 一次搬 tCount*cutN、同步一次；
        // vector/store 因 partial/yOut 按 tile 分块，仍按 t 各做一次。
        LocalTensor<float> x1ScaleUb = x1ScaleUb_.Get<float>();
        LocalTensor<half> biasUb = biasUb_.Get<half>();
        WaitFlag<HardEvent::MTE3_V>(EVT_YOUT);
        if (hasBias_) {
            LoadBiasRange(biasUb, nStart, totalCols, EVT_BIAS);
        }
        for (uint32_t t = 0; t < tCount; ++t) {
            EpilogueFromHalf(partial[lastPartSlot[t] * TileM() * TileN()], x1ScaleUb, biasUb,
                             yOut[t * TileM() * TileN()], TileM(), nActTile[t], TileN(), hasBias_, t * TileN());
        }
        if (hasBias_) {
            SetFlag<HardEvent::V_MTE2>(EVT_BIAS);
        }
        SetFlag<HardEvent::V_MTE3>(EVT_YOUT);
        WaitFlag<HardEvent::V_MTE3>(EVT_YOUT);
        for (uint32_t t = 0; t < tCount; ++t) {
            StoreTile(yOut[t * TileM() * TileN()], 0U, n0Tile[t], TileM(), nActTile[t], TileN());
        }
        SetFlag<HardEvent::MTE3_V>(EVT_YOUT);
    }

    TPipe pipe_;
    TBufPool<TPosition::A1, 4> l1PingPool_;
    TBufPool<TPosition::A1, 4> l1PongPool_;
    TBuf<TPosition::A1> aBufL1_;
    TBuf<TPosition::A1> bBufL1_;
    TBuf<TPosition::A1> sBufL1_;
    TBuf<TPosition::C1> outBufL1_[4];
    TBuf<TPosition::A2> aBufL0_;
    TBuf<TPosition::B2> bBufL0_;
    TBuf<TPosition::CO1> cBufL0_;
    TBuf<TPosition::C2PIPE2GM> fbBuf_;
    TBuf<TPosition::VECCALC> accUb_;
    TBuf<TPosition::VECCALC> partialUb_;
    TBuf<TPosition::VECCALC> yOutUb_;
    TBuf<TPosition::VECCALC> x1ScaleUb_;
    TBuf<TPosition::VECCALC> biasUb_;
    bool aCached_ = false;
    bool useNBlock_ = false;
    bool bChunk0Ready_ = false;
    bool scaleChunk0Ready_ = false;
    bool biasCarry_ = false;
};

class QuantBatchMatmulV4GeneralKernel : public QuantBatchMatmulV4Arch31TileKernel<0U, 0U> {
public:
    __aicore__ inline QuantBatchMatmulV4GeneralKernel() {}
    __aicore__ inline void Init(GM_ADDR x1GmAddr, GM_ADDR x2GmAddr, GM_ADDR biasGmAddr, GM_ADDR x1ScaleGmAddr,
                                GM_ADDR x2ScaleGmAddr, GM_ADDR yGmAddr,
                                const QuantBatchMatmulV4Arch31TilingData& tiling)
    {
        InitCommon(x1GmAddr, x2GmAddr, biasGmAddr, x1ScaleGmAddr, x2ScaleGmAddr, yGmAddr, tiling);
        InitTilePipeline(false);
    }
    __aicore__ inline void Process() { ProcessTiles(); }
};

class QuantBatchMatmulV4M64Kernel : public QuantBatchMatmulV4Arch31TileKernel<64U, 128U> {
public:
    __aicore__ inline QuantBatchMatmulV4M64Kernel() {}
    __aicore__ inline void Init(GM_ADDR x1GmAddr, GM_ADDR x2GmAddr, GM_ADDR biasGmAddr, GM_ADDR x1ScaleGmAddr,
                                GM_ADDR x2ScaleGmAddr, GM_ADDR yGmAddr,
                                const QuantBatchMatmulV4Arch31TilingData& tiling)
    {
        InitCommon(x1GmAddr, x2GmAddr, biasGmAddr, x1ScaleGmAddr, x2ScaleGmAddr, yGmAddr, tiling);
        InitTilePipeline(true);
    }
    __aicore__ inline void Process()
    {
        if (aCached_) {
            LoadX1FullToL1();
        }
        ProcessTiles();
    }
};

class QuantBatchMatmulV4M1Kernel : public QuantBatchMatmulV4Arch31Base {
public:
    __aicore__ inline QuantBatchMatmulV4M1Kernel() {}

    __aicore__ inline void Init(GM_ADDR x1GmAddr, GM_ADDR x2GmAddr, GM_ADDR biasGmAddr, GM_ADDR x1ScaleGmAddr,
                                GM_ADDR x2ScaleGmAddr, GM_ADDR yGmAddr,
                                const QuantBatchMatmulV4Arch31TilingData& tiling)
    {
        InitCommon(x1GmAddr, x2GmAddr, biasGmAddr, x1ScaleGmAddr, x2ScaleGmAddr, yGmAddr, tiling);
        nt_ = ceil_div(n_, M1_TILE_N);
        kOverL0a_ = (k_ > M1_K_L0A_LIMIT);
        l1kEff_ = (tiling.kChunk > 0) ? static_cast<uint32_t>(tiling.kChunk) : L1_K_M1;
        if (l1kEff_ < gs_ || (k_ % l1kEff_) != 0U || (l1kEff_ % gs_) != 0U) {
            l1kEff_ = L1_K_M1;
        }
        k1t_ = k_ / l1kEff_;
        l0Loops_ = l1kEff_ / gs_;
        InitBuffers();
        InitTokens();
    }

    __aicore__ inline void Process()
    {
        LoadX1AllToL1ThenL0A();
        {
            LocalTensor<float> x1ScaleUb = x1ScaleUb_.Get<float>();
            DataCopyExtParams x1sParams;
            x1sParams.blockCount = 1;
            x1sParams.blockLen = static_cast<uint16_t>(sizeof(float));
            x1sParams.srcStride = 0;
            x1sParams.dstStride = 0;
            DataCopyPad(x1ScaleUb, x1ScaleGm_[0], x1sParams, DataCopyPadExtParams<float>());
            SetFlag<HardEvent::MTE2_V>(EVT_NV_X1S);
            WaitFlag<HardEvent::MTE2_V>(EVT_NV_X1S);
        }

        if (hasBias_) {
            PrefetchBiasToUb(biasUb_[0].Get<half>(), 0U, M1_TILE_N, EVT_NV_BIAS);
        }

        {
            const uint32_t firstNAct = min(M1_TILE_N, n_);
            WaitFlag<HardEvent::M_MTE2>(EVT_NV_L1AB);
            LoadX2GMToL0B(bBufL0_.Get<int8_t>(), 0U, 0U, 0U, ceil_div(firstNAct, B_FRAC_N), l1kEff_ / B_FRAC_K);
            SetFlag<HardEvent::MTE2_M>(EVT_NV_L1AB);
            LoadDeqScaleForNTile(0U, 0U, firstNAct);
        }

        for (uint32_t nt = 0; nt < nt_; ++nt) {
            const uint32_t slot = nt % 2U;
            const uint32_t n0 = nt * M1_TILE_N;
            const uint32_t nAct = min(M1_TILE_N, n_ - n0);
            WaitFlag<HardEvent::MTE2_FIX>((slot == 0U) ? EVT_NV_L1 : EVT_NV_L1_PONG);
            const bool hasNextTile = (nt + 1U < nt_);
            uint32_t nextT0 = 0;
            uint32_t nextTAct = 0;
            if (hasNextTile) {
                const uint32_t nextSlot = (nt + 1U) % 2U;
                const uint32_t nNext = (nt + 1U) * M1_TILE_N;
                const uint32_t nNextAct = min(M1_TILE_N, n_ - nNext);
                if (nt != 0U) {
                    WaitFlag<HardEvent::FIX_MTE2>((nextSlot == 0U) ? EVT_NV_DEQ_REL : EVT_NV_DEQ_REL_PONG);
                }
                LoadDeqScaleForNTile(nextSlot, nNext, nNextAct);
                if (hasBias_) {
                    PrefetchBiasToUb(biasUb_[nextSlot].Get<half>(), nNext, M1_TILE_N,
                                     SlotEvt(EVT_NV_BIAS, EVT_NV_BIAS_PONG, nextSlot));
                }
                nextT0 = nNext / B_FRAC_N;
                nextTAct = ceil_div(nNextAct, B_FRAC_N);
            }
            ProcessNTile(nt, n0, nAct, hasNextTile, nextT0, nextTAct, slot, nt == 0U);
        }

        if (nt_ >= 2U) {
            WaitFlag<HardEvent::FIX_MTE2>(EVT_NV_DEQ_REL);
            WaitFlag<HardEvent::FIX_MTE2>(EVT_NV_DEQ_REL_PONG);
        } else {
            WaitFlag<HardEvent::FIX_MTE2>(EVT_NV_DEQ_REL);
        }
        DrainTokens();
    }

protected:
    __aicore__ inline void InitBuffers()
    {
        const uint32_t sL1SlotBytes = gt_ * M1_TILE_N * static_cast<uint32_t>(sizeof(uint64_t));
        const uint32_t outL1SlotBytes = A_FRAC_M * M1_TILE_N * static_cast<uint32_t>(sizeof(half));
        InitL1Buffers(sL1SlotBytes, outL1SlotBytes, k_ * A_FRAC_M);
        pipe_.InitBuffer(bBufL0_, l1kEff_ * M1_TILE_N);
        if (kOverL0a_) {
            pipe_.InitBuffer(aBufL0_, 2U * l1kEff_ * A_FRAC_M);
        } else {
            pipe_.InitBuffer(aBufL0_, k_ * A_FRAC_M);
        }
        pipe_.InitBuffer(cBufL0_, 2U * A_FRAC_M * M1_TILE_N * sizeof(int32_t));
        // fixpipe 反量化 deq tensor 在 FB 的暂存区（L1 -> FB）。
        pipe_.InitBuffer(fbBuf_, M1_TILE_N * static_cast<uint32_t>(sizeof(uint64_t)));
        pipe_.InitBuffer(accUb_, A_FRAC_M * M1_TILE_N * sizeof(float));
        pipe_.InitBuffer(partialUb_, 2U * A_FRAC_M * M1_TILE_N * sizeof(half));
        pipe_.InitBuffer(yOutUb_, 2U * A_FRAC_M * M1_TILE_N * sizeof(half));
        pipe_.InitBuffer(x1ScaleUb_, A_FRAC_M * sizeof(float));
        pipe_.InitBuffer(biasUb_[0], 512U);
        pipe_.InitBuffer(biasUb_[1], 512U);
    }

    __aicore__ inline void InitL1Buffers(uint32_t sL1SlotBytes, uint32_t outL1SlotBytes, uint32_t aL1Bytes)
    {
        const uint32_t bankBytes = l1Size_ / 2U;
        const uint32_t pingPongBytes = sL1SlotBytes + outL1SlotBytes;
        bBankedL1_ = (bankBytes != 0U) && (pingPongBytes + aL1Bytes <= bankBytes);
        if (!bBankedL1_) {
            pipe_.InitBuffer(aBufL1_, aL1Bytes);
            pipe_.InitBuffer(sBufL1_[0], sL1SlotBytes);
            pipe_.InitBuffer(sBufL1_[1], sL1SlotBytes);
            pipe_.InitBuffer(outBufL1_[0], outL1SlotBytes);
            pipe_.InitBuffer(outBufL1_[1], outL1SlotBytes);
            return;
        }
        pipe_.InitBufPool(l1PingPool_, bankBytes);
        l1PingPool_.InitBuffer(sBufL1_[0], sL1SlotBytes);
        l1PingPool_.InitBuffer(outBufL1_[0], outL1SlotBytes);
        l1PingPool_.InitBuffer(aBufL1_, aL1Bytes);
        pipe_.InitBufPool(l1PongPool_, pingPongBytes);
        l1PongPool_.InitBuffer(sBufL1_[1], sL1SlotBytes);
        l1PongPool_.InitBuffer(outBufL1_[1], outL1SlotBytes);
    }

    __aicore__ inline void InitTokens()
    {
        SetFlag<HardEvent::V_MTE2>(EVT_NV_BIAS);
        SetFlag<HardEvent::V_MTE2>(EVT_NV_BIAS_PONG);
        SetFlag<HardEvent::MTE3_V>(EVT_NV_YOUT);
        SetFlag<HardEvent::MTE3_V>(EVT_NV_YOUT_PONG);
        SetFlag<HardEvent::M_MTE2>(EVT_NV_L1AB);
        SetFlag<HardEvent::M_MTE2>(EVT_NV_L1AB_PONG);
        if (kOverL0a_) {
            SetFlag<HardEvent::M_MTE1>(EVT_NV_L0A);
            SetFlag<HardEvent::M_MTE1>(EVT_NV_L0A_PONG);
        }
    }

    __aicore__ inline void DrainTokens()
    {
        WaitFlag<HardEvent::V_MTE2>(EVT_NV_BIAS);
        WaitFlag<HardEvent::V_MTE2>(EVT_NV_BIAS_PONG);
        WaitFlag<HardEvent::MTE3_V>(EVT_NV_YOUT);
        WaitFlag<HardEvent::MTE3_V>(EVT_NV_YOUT_PONG);
        WaitFlag<HardEvent::M_MTE2>(EVT_NV_L1AB);
        WaitFlag<HardEvent::M_MTE2>(EVT_NV_L1AB_PONG);
        if (kOverL0a_) {
            WaitFlag<HardEvent::M_MTE1>(EVT_NV_L0A);
            WaitFlag<HardEvent::M_MTE1>(EVT_NV_L0A_PONG);
        }
    }

    __aicore__ inline void LoadX1AllToL1ThenL0A()
    {
        LocalTensor<int8_t> aL1 = aBufL1_.Get<int8_t>();
        LocalTensor<int8_t> aL0 = aBufL0_.Get<int8_t>();
        LoadX1ToL1(aL1, 0U, 0U, 1U, k_);
        SetFlag<HardEvent::MTE2_MTE1>(EVT_NV_L1AB);
        WaitFlag<HardEvent::MTE2_MTE1>(EVT_NV_L1AB);

        if (kOverL0a_) {
            return;
        }
        const uint32_t kFracsTotal = k_ / A_FRAC_K;
        LoadL1ToL0A(aL0, aL1, 0U, 1U, kFracsTotal);
        SetFlag<HardEvent::MTE1_M>(EVT_NV_L1AB);
    }

    __aicore__ inline void LoadX1SegL1ToL0A(LocalTensor<int8_t> aL0, LocalTensor<int8_t> aL1, uint32_t srcOff,
                                            uint32_t dstOff, uint32_t kFracsSeg)
    {
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3113)
        LoadData2DParamsV2 params;
        params.mStartPosition = 0;
        params.kStartPosition = 0;
        params.mStep = 1;
        params.kStep = static_cast<uint16_t>(kFracsSeg);
        params.srcStride = 1;
        params.dstStride = 1;
        params.ifTranspose = false;
        LoadData(aL0[dstOff], aL1[srcOff], params);
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
        LoadData2DParams params;
        params.startIndex = 0;
        params.repeatTimes = static_cast<uint8_t>(kFracsSeg);
        params.srcStride = 1;
        params.dstGap = 0;
        params.ifTranspose = false;
        LoadData(aL0[dstOff], aL1[srcOff], params);
#endif
    }

    __aicore__ inline void LoadDeqScaleForNTile(uint32_t slot, uint32_t n0, uint32_t nAct)
    {
        LocalTensor<int64_t> sL1I64 = sBufL1_[slot].Get<int64_t>();
        DataCopyParams gm2l1;
        gm2l1.blockCount = static_cast<uint16_t>(gt_);
        gm2l1.blockLen = static_cast<uint16_t>(nAct * sizeof(uint64_t) / UB_BLOCK_BYTES);
        gm2l1.srcStride = static_cast<uint16_t>((n_ - nAct) * sizeof(uint64_t) / UB_BLOCK_BYTES);
        gm2l1.dstStride = static_cast<uint16_t>((M1_TILE_N - nAct) * sizeof(uint64_t) / UB_BLOCK_BYTES);
        DataCopy(sL1I64, x2ScaleGm_[static_cast<uint64_t>(n0)], gm2l1);
        SetFlag<HardEvent::MTE2_FIX>((slot == 0U) ? EVT_NV_L1 : EVT_NV_L1_PONG);
    }

    __aicore__ inline void ProcessNTile(uint32_t nt, uint32_t n0, uint32_t nAct, bool hasNextTile, uint32_t nextT0,
                                        uint32_t nextTAct, uint32_t slot, bool firstTile)
    {
        const uint32_t t0 = n0 / B_FRAC_N;
        const uint32_t tAct = ceil_div(nAct, B_FRAC_N);
        const uint32_t nFracAligned = tAct * B_FRAC_N;
        const uint32_t jTotalL1 = l1kEff_ / B_FRAC_K;
        const uint32_t sliceElems = A_FRAC_M * M1_TILE_N;
        const uint32_t l0bStep = (gs_ / B_FRAC_K) * tAct * B_FRAC_BYTES;
        const uint32_t l0aStep = gs_ * A_FRAC_M;
        const uint32_t scaleStep = (l1kEff_ / gs_) * M1_TILE_N;
        const uint32_t bSlotStep = l1kEff_ * M1_TILE_N / 2U;

        LocalTensor<uint64_t> sU64 = sBufL1_[slot].Get<uint64_t>();
        LocalTensor<int8_t> aL0 = aBufL0_.Get<int8_t>();
        LocalTensor<int8_t> aL1Local = aBufL1_.Get<int8_t>();
        LocalTensor<int8_t> bL0 = bBufL0_.Get<int8_t>();
        LocalTensor<int32_t> cL0 = cBufL0_.Get<int32_t>();
        LocalTensor<half> partial = partialUb_.Get<half>();
        LocalTensor<float> acc = accUb_.Get<float>();
        LocalTensor<half> outL1[2] = {outBufL1_[0].Get<half>(), outBufL1_[1].Get<half>()};
        FixpipeParamsArch31<CO2Layout::ROW_MAJOR> fixParams = MakeFixpipe(1U, nAct, A_FRAC_M, M1_TILE_N);
        DataCopyParams l12ub;
        l12ub.blockCount = 1;
        l12ub.blockLen = static_cast<uint16_t>(nAct * sizeof(half) / UB_BLOCK_BYTES);
        l12ub.srcStride = 0;
        l12ub.dstStride = 0;

        SetFlag<HardEvent::FIX_M>(EVT_NV_L0C);
        SetFlag<HardEvent::FIX_M>(EVT_NV_L0C_PONG);
        SetFlag<HardEvent::MTE1_FIX>(EVT_NV_MFX);
        SetFlag<HardEvent::MTE1_FIX>(EVT_NV_MFX_PONG);
        SetFlag<HardEvent::V_MTE1>(EVT_NV_PVU);
        SetFlag<HardEvent::V_MTE1>(EVT_NV_PVU_PONG);

        uint32_t midPP = (nt * k1t_) & 1U;
        uint32_t k1Base = 0;
        uint32_t s1SegBase = 0;
        uint32_t slotOff = 0;
        uint32_t pp = 0;
        for (uint32_t j1 = 0; j1 < k1t_; ++j1) {
            const uint8_t bEvt = SlotEvt(EVT_NV_L1AB, EVT_NV_L1AB_PONG, midPP);
            const uint8_t bEvtL0a = SlotEvt(EVT_NV_L0A, EVT_NV_L0A_PONG, midPP);
            const uint32_t bSlot = midPP * bSlotStep;
            WaitFlag<HardEvent::MTE2_M>(bEvt);
            if (kOverL0a_) {
                WaitFlag<HardEvent::M_MTE1>(bEvtL0a);
                LoadX1SegL1ToL0A(aL0, aL1Local, k1Base * A_FRAC_M, midPP * l1kEff_ * A_FRAC_M, l1kEff_ / A_FRAC_K);
                SetFlag<HardEvent::MTE1_M>(bEvt);
            }
            if (j1 + 1U < k1t_ || hasNextTile) {
                const uint32_t nextPP = midPP ^ 1U;
                const uint8_t nEvt = SlotEvt(EVT_NV_L1AB, EVT_NV_L1AB_PONG, nextPP);
                WaitFlag<HardEvent::M_MTE2>(nEvt);
                const uint32_t nextJ0 = (j1 + 1U < k1t_) ? (k1Base + l1kEff_) / B_FRAC_K : 0U;
                const uint32_t nextTx = (j1 + 1U < k1t_) ? t0 : nextT0;
                const uint32_t nextTa = (j1 + 1U < k1t_) ? tAct : nextTAct;
                LoadX2GMToL0B(bL0, nextPP * bSlotStep, nextJ0, nextTx, nextTa, jTotalL1);
                SetFlag<HardEvent::MTE2_M>(nEvt);
            }
            if (kOverL0a_) {
                WaitFlag<HardEvent::MTE1_M>(bEvt);
            } else if (firstTile && j1 == 0U) {
                WaitFlag<HardEvent::MTE1_M>(EVT_NV_L1AB);
            }
            uint32_t l0aOffset = kOverL0a_ ? (midPP * l1kEff_ * A_FRAC_M) : (k1Base * A_FRAC_M);
            uint32_t s1Offset = s1SegBase;
            uint32_t l0bOffset = 0;
            for (uint32_t i0 = 0; i0 < l0Loops_; ++i0) {
                const uint8_t l0cEvt = static_cast<uint8_t>(EVT_NV_L0C + pp);
                const uint8_t mfxEvt = static_cast<uint8_t>(EVT_NV_MFX + pp);
                const uint8_t fxmEvt = static_cast<uint8_t>(EVT_NV_FXM + pp);
                const uint8_t pvuEvt = static_cast<uint8_t>(EVT_NV_PVU - pp);
                const uint8_t pgdEvt = static_cast<uint8_t>(EVT_NV_PGD - pp);
                WaitFlag<HardEvent::FIX_M>(l0cEvt);
                Mmad(cL0[slotOff], aL0[l0aOffset], bL0[bSlot + l0bOffset].ReinterpretCast<int4b_t>(),
                     MmadParams(A_FRAC_M, nFracAligned, gs_, 0U, false, true));
                SetFlag<HardEvent::M_FIX>(l0cEvt);
                WaitFlag<HardEvent::M_FIX>(l0cEvt);
                WaitFlag<HardEvent::MTE1_FIX>(mfxEvt);
                {
                    // x2_scale（deq tensor）L1 -> FB，设 FPC 指向 FB 基址，再走新 fixpipe API。
                    LocalTensor<uint64_t> fb = fbBuf_.Get<uint64_t>();
                    DataCopyParams deqCopy;
                    deqCopy.blockCount = 1;
                    deqCopy.blockLen = static_cast<uint16_t>(
                        DivCeil(nAct * static_cast<uint32_t>(sizeof(uint64_t)), UB_BLOCK_BYTES));
                    deqCopy.srcStride = 0;
                    deqCopy.dstStride = 0;
                    DataCopy(fb, sU64[s1Offset], deqCopy);
                    SetFixpipeConfig(0);
                    SetFixpipeNz2ndFlag(1U, 0U, 0U);
                    PipeBarrier<PIPE_FIX>();
                    FixpipeParamsArch31<CO2Layout::ROW_MAJOR> params = MakeFixpipeArch<CO2Layout::ROW_MAJOR>(fixParams,
                                                                                                             0U);
                    Fixpipe<half, int32_t, CFG_ROW_MAJOR>(outL1[pp], cL0[slotOff], params);
                }
                SetFlag<HardEvent::FIX_M>(l0cEvt);
                SetFlag<HardEvent::FIX_MTE1>(fxmEvt);
                WaitFlag<HardEvent::FIX_MTE1>(fxmEvt);
                WaitFlag<HardEvent::V_MTE1>(pvuEvt);
                DataCopy(partial[slotOff], outL1[pp], l12ub);
                SetFlag<HardEvent::MTE1_FIX>(mfxEvt);
                SetFlag<HardEvent::MTE1_V>(pgdEvt);
                WaitFlag<HardEvent::MTE1_V>(pgdEvt);
                AccumulateTile(acc, partial[slotOff], (j1 == 0U && i0 == 0U), M1_TILE_N);
                SetFlag<HardEvent::V_MTE1>(pvuEvt);
                l0aOffset += l0aStep;
                s1Offset += M1_TILE_N;
                l0bOffset += l0bStep;
                slotOff ^= sliceElems;
                pp ^= 1U;
            }
            SetFlag<HardEvent::M_MTE2>(bEvt);
            if (kOverL0a_) {
                SetFlag<HardEvent::M_MTE1>(bEvtL0a);
            }
            k1Base += l1kEff_;
            s1SegBase += scaleStep;
            midPP ^= 1U;
        }
        WaitFlag<HardEvent::FIX_M>(EVT_NV_L0C);
        WaitFlag<HardEvent::FIX_M>(EVT_NV_L0C_PONG);
        WaitFlag<HardEvent::MTE1_FIX>(EVT_NV_MFX);
        WaitFlag<HardEvent::MTE1_FIX>(EVT_NV_MFX_PONG);
        WaitFlag<HardEvent::V_MTE1>(EVT_NV_PVU);
        WaitFlag<HardEvent::V_MTE1>(EVT_NV_PVU_PONG);
        SetFlag<HardEvent::FIX_MTE2>((slot == 0U) ? EVT_NV_DEQ_REL : EVT_NV_DEQ_REL_PONG);
        FinalizeTile(acc, n0, nAct, slot);
    }

    __aicore__ inline void FinalizeTile(LocalTensor<float> acc, uint32_t n0, uint32_t nAct, uint32_t slot)
    {
        const uint8_t yEvt = SlotEvt(EVT_NV_YOUT, EVT_NV_YOUT_PONG, slot);
        const uint8_t biasEvt = SlotEvt(EVT_NV_BIAS, EVT_NV_BIAS_PONG, slot);
        LocalTensor<half> yOut = yOutUb_.Get<half>()[slot * A_FRAC_M * M1_TILE_N];
        WaitFlag<HardEvent::MTE3_V>(yEvt);
        uint32_t biasOffset = 0;
        if (hasBias_) {
            WaitFlag<HardEvent::MTE2_V>(biasEvt);
            uint32_t winStart = (n_ >= M1_TILE_N) ? (n_ - M1_TILE_N) : 0U;
            winStart = min(n0, winStart);
            biasOffset = n0 - winStart;
        }
        Epilogue(acc, x1ScaleUb_.Get<float>(), biasUb_[slot].Get<half>(), yOut, 1U, nAct, M1_TILE_N, hasBias_,
                 biasOffset);
        if (hasBias_) {
            SetFlag<HardEvent::V_MTE2>(biasEvt);
        }
        SetFlag<HardEvent::V_MTE3>(yEvt);
        WaitFlag<HardEvent::V_MTE3>(yEvt);
        StoreTile(yOut, 0U, n0, 1U, nAct, M1_TILE_N);
        SetFlag<HardEvent::MTE3_V>(yEvt);
    }

    TPipe pipe_;
    TBufPool<TPosition::A1, 4> l1PingPool_;
    TBufPool<TPosition::A1, 4> l1PongPool_;
    TBuf<TPosition::A1> aBufL1_;
    TBuf<TPosition::A1> sBufL1_[2];
    TBuf<TPosition::C1> outBufL1_[2];
    TBuf<TPosition::A2> aBufL0_;
    TBuf<TPosition::B2> bBufL0_;
    TBuf<TPosition::CO1> cBufL0_;
    TBuf<TPosition::C2PIPE2GM> fbBuf_;
    TBuf<TPosition::VECCALC> accUb_;
    TBuf<TPosition::VECCALC> partialUb_;
    TBuf<TPosition::VECCALC> yOutUb_;
    TBuf<TPosition::VECCALC> x1ScaleUb_;
    TBuf<TPosition::VECCALC> biasUb_[2];

    uint32_t k1t_ = 0;
    uint32_t l0Loops_ = 0;
    uint32_t l1kEff_ = L1_K_M1;
    bool kOverL0a_ = false;
    bool bBankedL1_ = false;

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3113)
    static constexpr uint32_t M1_K_L0A_LIMIT = 2048U;
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3003)
    static constexpr uint32_t M1_K_L0A_LIMIT = 4096U;
#endif
};

extern "C" __global__ __aicore__ void quant_batch_matmul_v4(GM_ADDR x1, GM_ADDR x2, GM_ADDR bias, GM_ADDR x1Scale,
                                                            GM_ADDR x2Scale, GM_ADDR yScale, GM_ADDR x1Offset,
                                                            GM_ADDR x2Offset, GM_ADDR yOffset, GM_ADDR x2Table,
                                                            GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(QuantBatchMatmulV4Arch31TilingData);
    GET_TILING_DATA_WITH_STRUCT(QuantBatchMatmulV4Arch31TilingData, tilingData, tiling);
    if (tilingData.m <= 0 || tilingData.n <= 0 || tilingData.k <= 0 || tilingData.groupSize <= 0 ||
        tilingData.tilingM <= 0 || tilingData.tilingN <= 0) {
        return;
    }
    if (TILING_KEY_IS(1U)) {
        QuantBatchMatmulV4M1Kernel op;
        op.Init(x1, x2, bias, x1Scale, x2Scale, y, tilingData);
        op.Process();
    } else if (TILING_KEY_IS(2U)) {
        QuantBatchMatmulV4M64Kernel op;
        op.Init(x1, x2, bias, x1Scale, x2Scale, y, tilingData);
        op.Process();
    } else {
        QuantBatchMatmulV4GeneralKernel op;
        op.Init(x1, x2, bias, x1Scale, x2Scale, y, tilingData);
        op.Process();
    }
}
