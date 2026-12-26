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
 * \file fake_quant_affine_cachemask_pc.h
 * \brief PC / PC_NDDMA kernel —— 二层循环（外层 baseLen 段，内层 baseN 行串行）
 *
 * scale: T (= x dtype), zp: ZpT；加载到 UB 后立刻 Cast 到 fp32 域做 VF 计算。
 */
#ifndef FAKE_QUANT_AFFINE_CACHEMASK_PC_H
#define FAKE_QUANT_AFFINE_CACHEMASK_PC_H

#include "fake_quant_affine_cachemask_common.h"

namespace NsFakeQuantAffineCachemask {

template <typename T, typename ZpT, int HAS_ZP>
class FakeQuantAffineCachemaskPC {
public:
    __aicore__ inline FakeQuantAffineCachemaskPC() {}

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR scale, GM_ADDR zp, GM_ADDR y, GM_ADDR mask,
                                const FakeQuantAffineCachemaskTilingDataArch35* td);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyInXTile(int64_t gmXOffset, int64_t nRow, int64_t segLen);
    __aicore__ inline void CopyOutYTile(int64_t gmYOffset, int64_t nRow, int64_t segLen);
    __aicore__ inline void CopyOutMaskTile(int64_t gmMOffset, int64_t nRow, int64_t segLen);
    __aicore__ inline void FillScaleZpSeg(int64_t gmSOffset, int64_t segLen);
    __aicore__ inline void BuildPhasePatterns(int64_t segLen);
    __aicore__ inline void Compute(int64_t nRow, int64_t segLen);
    __aicore__ inline void ComputePacked(int64_t nRow, int64_t segLen);

private:
    TPipe pipe_;
    TQue<QuePosition::VECIN, BUFFER_NUM> inQueueX_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueY_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outQueueMask_;

    TBuf<TPosition::VECCALC> scaleSegBuf_;  // T，长度 baseLen
    TBuf<TPosition::VECCALC> zpSegBuf_;     // ZpT，长度 baseLen
    TBuf<TPosition::VECCALC> scaleFp32Buf_; // fp32
    TBuf<TPosition::VECCALC> zpFp32Buf_;    // fp32
    TBuf<TPosition::VECCALC> patSBuf_;      // fp32 packed 相位模式
    TBuf<TPosition::VECCALC> patZBuf_;
    TBuf<TPosition::VECCALC> patDivBuf_;
    TBuf<TPosition::VECCALC> patBoostBuf_;

    CommonBuffers<T, ZpT> buf_;

    int64_t mode_ = 0;
    int64_t numCore_ = 0;
    int64_t blockAxis_ = 0;
    int64_t blockFactor_ = 0;
    int64_t blockTailFactor_ = 0;
    int64_t baseN_ = 1;
    int64_t baseLen_ = 0;
    int64_t dim0_ = 1;
    int64_t dim1_ = 0;
    int64_t quantMin_ = -128;
    int64_t quantMax_ = 127;

    int64_t blockIdx_ = 0;
    int64_t blockS_ = 0;
    int64_t blockLen_ = 0;
    int64_t gmXBaseOff_ = 0;
    int64_t gmSBaseOff_ = 0;
    // 输入队列 tile 的实际分配元素数（VF 粒度对齐），CopyIn 清零用
    int64_t tileAllocElems_ = 0;
    // fp32/half 中间 buffer 的分配字节数（清零用）
    int64_t fp32Bytes_ = 0;
    int64_t halfBytes_ = 0;
    // packed 路径（dim1<=MAX）：tile 元素数（VL 对齐）、mask 队列字节数、相位模式字节数
    int64_t packedMode_ = 0;
    int64_t tileElems_ = 0;
    int64_t tileBytesMask_ = 0;
    int64_t patBytes_ = 0;
    bool packed_ = false;
};

template <typename T, typename ZpT, int HAS_ZP>
__aicore__ inline void FakeQuantAffineCachemaskPC<T, ZpT, HAS_ZP>::Init(
    GM_ADDR x, GM_ADDR scale, GM_ADDR zp, GM_ADDR y, GM_ADDR mask, const FakeQuantAffineCachemaskTilingDataArch35* td)
{
    mode_ = td->mode;
    numCore_ = td->numCore;
    blockAxis_ = td->blockAxis;
    blockFactor_ = td->blockFactor;
    blockTailFactor_ = td->blockTailFactor;
    baseN_ = td->baseN;
    baseLen_ = td->baseLen;
    dim0_ = td->dim0;
    dim1_ = td->dim1;
    quantMin_ = td->quantMin;
    quantMax_ = td->quantMax;
    packedMode_ = td->packedMode;

    blockIdx_ = AscendC::GetBlockIdx();
    bool isTail = (blockIdx_ == numCore_ - 1);
    int64_t bf = blockFactor_;
    int64_t btf = isTail ? blockTailFactor_ : blockFactor_;
    if (blockAxis_ == 0) {
        blockS_ = btf;
        blockLen_ = dim1_;
        gmXBaseOff_ = blockIdx_ * bf * dim1_;
        gmSBaseOff_ = 0;
    } else {
        blockS_ = 1;
        blockLen_ = btf;
        gmXBaseOff_ = blockIdx_ * bf;
        gmSBaseOff_ = blockIdx_ * bf;
    }

    int64_t totalNum = dim0_ * dim1_;
    int64_t scaleNum = (dim1_ > 0) ? dim1_ : 1;

    buf_.inputGMX_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(x), totalNum);
    buf_.inputGMScale_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(scale), scaleNum);
    if constexpr (HAS_ZP == 1) {
        buf_.inputGMZp_.SetGlobalBuffer(reinterpret_cast<__gm__ ZpT*>(zp), scaleNum);
    }
    buf_.outputGMY_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(y), totalNum);
    buf_.outputGMMask_.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(mask), totalNum);

    int64_t bl = (baseLen_ < 1) ? 1 : baseLen_;
    int64_t bn = (baseN_ < 1) ? 1 : baseN_;
    packed_ = (packedMode_ == 2) && (blockAxis_ == 0) && (dim1_ > 0) && (dim1_ <= FQAC_PC_PACKED_MAX_D1);
    int64_t blAligned = ((bl + VL_FP32 - 1) / VL_FP32) * VL_FP32;
    int64_t fp32Bytes = AlignBytesToVL(blAligned * static_cast<int64_t>(sizeof(float)));
    int64_t scaleRawBytes = AlignBytesToVL(blAligned * static_cast<int64_t>(sizeof(T)));
    int64_t zpRawBytes = AlignBytesToVL(blAligned * static_cast<int64_t>(sizeof(ZpT)));
    if (scaleRawBytes < 32)
        scaleRawBytes = 32;
    if (zpRawBytes < 32)
        zpRawBytes = 32;

    if (packed_) {
        int64_t rawElems = bn * dim1_;
        if (rawElems <= 0)
            rawElems = 1;
        tileElems_ = ((rawElems + VL_FP32 - 1) / VL_FP32) * VL_FP32;
        int64_t tileBytesT = AlignBytesToVL(tileElems_ * static_cast<int64_t>(sizeof(T)));
        tileAllocElems_ = tileBytesT / static_cast<int64_t>(sizeof(T));
        tileBytesMask_ = AlignBytesToVL(tileElems_);
        int64_t tileFp32Bytes = AlignBytesToVL(tileElems_ * static_cast<int64_t>(sizeof(float)));
        fp32Bytes_ = tileFp32Bytes;
        int64_t tileHalfBytes = AlignBytesToVL(tileElems_ * static_cast<int64_t>(sizeof(half)));
        halfBytes_ = tileHalfBytes;
        pipe_.InitBuffer(inQueueX_, BUFFER_NUM, tileBytesT);
        pipe_.InitBuffer(outQueueY_, BUFFER_NUM, tileBytesT);
        pipe_.InitBuffer(outQueueMask_, BUFFER_NUM, tileBytesMask_);
        pipe_.InitBuffer(scaleSegBuf_, scaleRawBytes);
        pipe_.InitBuffer(scaleFp32Buf_, fp32Bytes);
        pipe_.InitBuffer(zpFp32Buf_, fp32Bytes);
        if constexpr (HAS_ZP == 1) {
            pipe_.InitBuffer(zpSegBuf_, zpRawBytes);
        }
        pipe_.InitBuffer(buf_.tmpFp32Buf_, fp32Bytes);
        pipe_.InitBuffer(buf_.qFp32Buf_, fp32Bytes);
        pipe_.InitBuffer(buf_.m1Fp32Buf_, tileFp32Bytes);
        pipe_.InitBuffer(buf_.m2Fp32Buf_, tileFp32Bytes);
        pipe_.InitBuffer(buf_.halfMaskBuf_, tileHalfBytes);
        patBytes_ = AlignBytesToVL(dim1_ * VL_FP32 * static_cast<int64_t>(sizeof(float)));
        pipe_.InitBuffer(patSBuf_, patBytes_);
        pipe_.InitBuffer(patZBuf_, patBytes_);
        pipe_.InitBuffer(patDivBuf_, patBytes_);
        pipe_.InitBuffer(patBoostBuf_, patBytes_);
    } else {
        int64_t tileElem = bn * blAligned;
        // 队列同样按 VF 整寄存器粒度（256B）对齐：无 mask 整寄存器加载固定 256B，
        // 逻辑元素数分配会让末次加载越界（16 位 dtype 尤甚）
        int64_t tileBytesT = AlignBytesToVL(tileElem * static_cast<int64_t>(sizeof(T)));
        tileAllocElems_ = tileBytesT / static_cast<int64_t>(sizeof(T));
        tileElems_ = tileElem;
        tileBytesMask_ = tileElem;
        pipe_.InitBuffer(inQueueX_, BUFFER_NUM, tileBytesT);
        pipe_.InitBuffer(outQueueY_, BUFFER_NUM, tileBytesT);
        pipe_.InitBuffer(outQueueMask_, BUFFER_NUM, tileBytesMask_);

        int64_t tileFp32Bytes = AlignBytesToVL(tileElem * static_cast<int64_t>(sizeof(float)));
        fp32Bytes_ = tileFp32Bytes;
        int64_t tileHalfBytes = AlignBytesToVL(tileElem * static_cast<int64_t>(sizeof(half)));
        halfBytes_ = tileHalfBytes;
        pipe_.InitBuffer(scaleSegBuf_, scaleRawBytes);
        pipe_.InitBuffer(scaleFp32Buf_, fp32Bytes);
        pipe_.InitBuffer(zpFp32Buf_, fp32Bytes);
        if constexpr (HAS_ZP == 1) {
            pipe_.InitBuffer(zpSegBuf_, zpRawBytes);
        }
        // tmpFp32/qFp32 存放段级 scDiv/boost（单行长度）；m1/m2/halfMask 按多行 tile 分配
        pipe_.InitBuffer(buf_.tmpFp32Buf_, fp32Bytes);
        pipe_.InitBuffer(buf_.qFp32Buf_, fp32Bytes);
        pipe_.InitBuffer(buf_.m1Fp32Buf_, tileFp32Bytes);
        pipe_.InitBuffer(buf_.m2Fp32Buf_, tileFp32Bytes);
        pipe_.InitBuffer(buf_.halfMaskBuf_, tileHalfBytes);
    }
}

template <typename T, typename ZpT, int HAS_ZP>
__aicore__ inline void FakeQuantAffineCachemaskPC<T, ZpT, HAS_ZP>::CopyInXTile(int64_t gmXOffset, int64_t nRow,
                                                                               int64_t segLen)
{
    AscendC::LocalTensor<T> xLocal = inQueueX_.template AllocTensor<T>();
    // 先清零整个 tile 分配区：DMA 只写 nRow*segLen 元素，VF 无 mask 整寄存器读会
    // 越过写入区到分配内尾部（initcheck 未初始化读取），清零保证被读字节确定
    AscendC::Duplicate<T>(xLocal, static_cast<T>(0), static_cast<int32_t>(tileAllocElems_));
    AscendC::TEventID evZero = pipe_.template FetchEventID<AscendC::HardEvent::V_MTE2>();
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(evZero);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(evZero);
    AscendC::DataCopyPadExtParams<T> pad{false, 0, 0, 0};
    if (packed_) {
        AscendC::DataCopyExtParams p{1, static_cast<uint32_t>(nRow * segLen * sizeof(T)), 0, 0, 0};
        AscendC::DataCopyPad(xLocal, buf_.inputGMX_[gmXOffset], p, pad);
    } else {
        uint32_t blockLenBytes = static_cast<uint32_t>(segLen * sizeof(T));
        int64_t srcStrideBytes = (dim1_ - segLen) * static_cast<int64_t>(sizeof(T));
        AscendC::DataCopyExtParams p{static_cast<uint16_t>(nRow), blockLenBytes, srcStrideBytes, 0, 0};
        AscendC::DataCopyPad(xLocal, buf_.inputGMX_[gmXOffset], p, pad);
    }
    inQueueX_.EnQue(xLocal);
}

template <typename T, typename ZpT, int HAS_ZP>
__aicore__ inline void FakeQuantAffineCachemaskPC<T, ZpT, HAS_ZP>::CopyOutYTile(int64_t gmYOffset, int64_t nRow,
                                                                                int64_t segLen)
{
    AscendC::LocalTensor<T> yLocal = outQueueY_.template DeQue<T>();
    if (packed_) {
        AscendC::DataCopyExtParams p{1, static_cast<uint32_t>(nRow * segLen * sizeof(T)), 0, 0, 0};
        AscendC::DataCopyPad(buf_.outputGMY_[gmYOffset], yLocal, p);
    } else {
        uint32_t blockLenBytes = static_cast<uint32_t>(segLen * sizeof(T));
        int64_t dstStrideBytes = (dim1_ - segLen) * static_cast<int64_t>(sizeof(T));
        AscendC::DataCopyExtParams p{static_cast<uint16_t>(nRow), blockLenBytes, 0, dstStrideBytes, 0};
        AscendC::DataCopyPad(buf_.outputGMY_[gmYOffset], yLocal, p);
    }
    outQueueY_.FreeTensor(yLocal);
}

template <typename T, typename ZpT, int HAS_ZP>
__aicore__ inline void FakeQuantAffineCachemaskPC<T, ZpT, HAS_ZP>::CopyOutMaskTile(int64_t gmMOffset, int64_t nRow,
                                                                                   int64_t segLen)
{
    AscendC::LocalTensor<uint8_t> mLocal = outQueueMask_.template DeQue<uint8_t>();
    if (packed_) {
        AscendC::DataCopyExtParams p{1, static_cast<uint32_t>(nRow * segLen * sizeof(uint8_t)), 0, 0, 0};
        AscendC::DataCopyPad(buf_.outputGMMask_[gmMOffset], mLocal, p);
    } else {
        uint32_t blockLenBytes = static_cast<uint32_t>(segLen * sizeof(uint8_t));
        int64_t dstStrideBytes = (dim1_ - segLen) * static_cast<int64_t>(sizeof(uint8_t));
        AscendC::DataCopyExtParams p{static_cast<uint16_t>(nRow), blockLenBytes, 0, dstStrideBytes, 0};
        AscendC::DataCopyPad(buf_.outputGMMask_[gmMOffset], mLocal, p);
    }
    outQueueMask_.FreeTensor(mLocal);
}

template <typename T, typename ZpT, int HAS_ZP>
__aicore__ inline void FakeQuantAffineCachemaskPC<T, ZpT, HAS_ZP>::FillScaleZpSeg(int64_t gmSOffset, int64_t segLen)
{
    AscendC::LocalTensor<T> sSeg = scaleSegBuf_.template Get<T>();
    AscendC::LocalTensor<float> sFp32 = scaleFp32Buf_.template Get<float>();
    // 关键：先把整个 VL 对齐 buf 清零，避免尾段 VL lane 中残留 NaN/inf 污染 vreg
    int64_t segLenAligned = ((segLen + VL_FP32 - 1) / VL_FP32) * VL_FP32;
    AscendC::Duplicate<float>(sFp32, 0.0f, static_cast<int32_t>(segLenAligned));
    AscendC::DataCopyExtParams sp{1, static_cast<uint32_t>(segLen * sizeof(T)), 0, 0, 0};
    AscendC::DataCopyPadExtParams<T> sPad{false, 0, 0, 0};
    AscendC::DataCopyPad(sSeg, buf_.inputGMScale_[gmSOffset], sp, sPad);
    // MTE2 → V：sSeg 是 TBuf，需要显式同步等 MTE2 写回再让 V 读
    AscendC::TEventID eventS = pipe_.template FetchEventID<AscendC::HardEvent::MTE2_V>();
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventS);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventS);
    if constexpr (std::is_same<T, float>::value) {
        AscendC::Adds<float>(sFp32, sSeg, 0.0f, static_cast<int32_t>(segLen));
        // 段级预计算除法除数与分子放大因子（同一段所有行复用），存 tmpFp32Buf_/qFp32Buf_
        AscendC::LocalTensor<float> scDiv = buf_.tmpFp32Buf_.template Get<float>();
        AscendC::LocalTensor<float> boost = buf_.qFp32Buf_.template Get<float>();
        AscendC::Duplicate<float>(scDiv, 0.0f, static_cast<int32_t>(segLenAligned));
        AscendC::Duplicate<float>(boost, 0.0f, static_cast<int32_t>(segLenAligned));
        __VEC_SCOPE__
        {
            Reg::MaskReg mask;
            Reg::RegTensor<float> vregSc;
            Reg::RegTensor<float> vregScDiv;
            Reg::RegTensor<float> vregBoost;
            uint32_t sreg = static_cast<uint32_t>(segLen);
            uint16_t vfLoopNum = static_cast<uint16_t>((segLen + VL_FP32 - 1) / VL_FP32);
            __ubuf__ float* sPtr = (__ubuf__ float*)sFp32.GetPhyAddr();
            __ubuf__ float* dPtr = (__ubuf__ float*)scDiv.GetPhyAddr();
            __ubuf__ float* bPtr = (__ubuf__ float*)boost.GetPhyAddr();
            for (uint16_t i = 0; i < vfLoopNum; ++i) {
                mask = Reg::UpdateMask<uint32_t>(sreg);
                Reg::DataCopy<float, Reg::LoadDist::DIST_NORM>(vregSc, sPtr + i * VL_FP32);
                PrepareDivScale(vregScDiv, vregBoost, vregSc, mask);
                Reg::DataCopy<float, Reg::StoreDist::DIST_NORM_B32>(dPtr + i * VL_FP32, vregScDiv, mask);
                Reg::DataCopy<float, Reg::StoreDist::DIST_NORM_B32>(bPtr + i * VL_FP32, vregBoost, mask);
            }
        }
    } else {
        AscendC::Cast<float, T>(sFp32, sSeg, AscendC::RoundMode::CAST_NONE, static_cast<int32_t>(segLen));
    }
    // 计算 invScale 的工作迁移到 VF 内（vreg），节省 UB 占用。
    // V → MTE2：本次 V 读完 sSeg 后才允许下一轮 lenLoop 的 MTE2 覆盖写 sSeg
    AscendC::TEventID eventSBack = pipe_.template FetchEventID<AscendC::HardEvent::V_MTE2>();
    AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventSBack);
    AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventSBack);

    AscendC::LocalTensor<float> zFp32 = zpFp32Buf_.template Get<float>();
    AscendC::Duplicate<float>(zFp32, 0.0f, static_cast<int32_t>(segLenAligned));
    if constexpr (HAS_ZP == 1) {
        AscendC::LocalTensor<ZpT> zSeg = zpSegBuf_.template Get<ZpT>();
        AscendC::DataCopyExtParams zp{1, static_cast<uint32_t>(segLen * sizeof(ZpT)), 0, 0, 0};
        AscendC::DataCopyPadExtParams<ZpT> zPad{false, 0, 0, 0};
        AscendC::DataCopyPad(zSeg, buf_.inputGMZp_[gmSOffset], zp, zPad);
        AscendC::TEventID eventZ = pipe_.template FetchEventID<AscendC::HardEvent::MTE2_V>();
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(eventZ);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(eventZ);
        if constexpr (std::is_same<ZpT, float>::value) {
            AscendC::Adds<float>(zFp32, zSeg, 0.0f, static_cast<int32_t>(segLen));
        } else {
            AscendC::Cast<float, ZpT>(zFp32, zSeg, AscendC::RoundMode::CAST_NONE, static_cast<int32_t>(segLen));
        }
        AscendC::TEventID eventZBack = pipe_.template FetchEventID<AscendC::HardEvent::V_MTE2>();
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(eventZBack);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(eventZBack);
    } else {
        AscendC::Duplicate<float>(zFp32, 0.0f, static_cast<int32_t>(segLen));
    }
}

template <typename T, typename ZpT, int HAS_ZP>
__aicore__ inline void FakeQuantAffineCachemaskPC<T, ZpT, HAS_ZP>::BuildPhasePatterns(int64_t segLen)
{
    AscendC::LocalTensor<float> patS = patSBuf_.template Get<float>();
    AscendC::LocalTensor<float> patZ = patZBuf_.template Get<float>();
    AscendC::LocalTensor<float> patD = patDivBuf_.template Get<float>();
    AscendC::LocalTensor<float> patB = patBoostBuf_.template Get<float>();
    int64_t patElems = patBytes_ / static_cast<int64_t>(sizeof(float));
    AscendC::Duplicate<float>(patS, 0.0f, static_cast<int32_t>(patElems));
    AscendC::Duplicate<float>(patZ, 0.0f, static_cast<int32_t>(patElems));
    AscendC::Duplicate<float>(patD, 0.0f, static_cast<int32_t>(patElems));
    AscendC::Duplicate<float>(patB, 0.0f, static_cast<int32_t>(patElems));
    AscendC::TEventID evVS = pipe_.template FetchEventID<AscendC::HardEvent::V_S>();
    AscendC::SetFlag<AscendC::HardEvent::V_S>(evVS);
    AscendC::WaitFlag<AscendC::HardEvent::V_S>(evVS);

    AscendC::LocalTensor<float> sFp32 = scaleFp32Buf_.template Get<float>();
    AscendC::LocalTensor<float> zFp32 = zpFp32Buf_.template Get<float>();
    AscendC::LocalTensor<float> dFp32 = buf_.tmpFp32Buf_.template Get<float>();
    AscendC::LocalTensor<float> bFp32 = buf_.qFp32Buf_.template Get<float>();
    constexpr bool ONE_STEP_ZP = (HAS_ZP == 1 && !std::is_same<ZpT, int32_t>::value);
    int64_t phases = dim1_;
    for (int64_t p = 0; p < phases; ++p) {
        int64_t patBase = p * VL_FP32;
        for (int64_t l = 0; l < VL_FP32; ++l) {
            int64_t srcIdx = (p + l) % segLen;
            uint32_t dst = static_cast<uint32_t>(patBase + l);
            uint32_t src = static_cast<uint32_t>(srcIdx);
            patS.SetValue(dst, sFp32.GetValue(src));
            if constexpr (HAS_ZP == 1) {
                patZ.SetValue(dst, zFp32.GetValue(src));
            }
            if constexpr (std::is_same<T, float>::value && !ONE_STEP_ZP) {
                patD.SetValue(dst, dFp32.GetValue(src));
                patB.SetValue(dst, bFp32.GetValue(src));
            }
        }
    }
    AscendC::TEventID evSV = pipe_.template FetchEventID<AscendC::HardEvent::S_V>();
    AscendC::SetFlag<AscendC::HardEvent::S_V>(evSV);
    AscendC::WaitFlag<AscendC::HardEvent::S_V>(evSV);
}

template <typename T, typename ZpT, int HAS_ZP>
__aicore__ inline void FakeQuantAffineCachemaskPC<T, ZpT, HAS_ZP>::ComputePacked(int64_t nRow, int64_t segLen)
{
    AscendC::LocalTensor<T> xLocal = inQueueX_.template DeQue<T>();
    AscendC::LocalTensor<T> yLocal = outQueueY_.template AllocTensor<T>();
    AscendC::LocalTensor<uint8_t> mLocal = outQueueMask_.template AllocTensor<uint8_t>();

    AscendC::LocalTensor<float> patS = patSBuf_.template Get<float>();
    AscendC::LocalTensor<float> patZ = patZBuf_.template Get<float>();
    AscendC::LocalTensor<float> patD = patDivBuf_.template Get<float>();
    AscendC::LocalTensor<float> patB = patBoostBuf_.template Get<float>();
    AscendC::LocalTensor<float> m1Buf = buf_.m1Fp32Buf_.template Get<float>();
    AscendC::LocalTensor<float> m2Buf = buf_.m2Fp32Buf_.template Get<float>();
    AscendC::LocalTensor<half> hBuf = buf_.halfMaskBuf_.template Get<half>();

    {
        int64_t m1Elems = fp32Bytes_ / static_cast<int64_t>(sizeof(float));
        int64_t hElems = halfBytes_ / static_cast<int64_t>(sizeof(half));
        AscendC::Duplicate<float>(m1Buf, 0.0f, static_cast<int32_t>(m1Elems));
        AscendC::Duplicate<float>(m2Buf, 0.0f, static_cast<int32_t>(m1Elems));
        AscendC::Duplicate<half>(hBuf, static_cast<half>(0), static_cast<int32_t>(hElems));
    }

    const float qMinF = static_cast<float>(quantMin_);
    const float qMaxF = static_cast<float>(quantMax_);
    const float qMinMinus1F = static_cast<float>(quantMin_ - 1);
    const float qMaxPlus1F = static_cast<float>(quantMax_ + 1);
    constexpr bool ONE_STEP_ZP = (HAS_ZP == 1 && !std::is_same<ZpT, int32_t>::value);
    int64_t total = nRow * segLen;
    uint32_t phaseStep = static_cast<uint32_t>(VL_FP32) % static_cast<uint32_t>(segLen);

    __VEC_SCOPE__
    {
        Reg::MaskReg mask;
        Reg::RegTensor<T> vregX;
        Reg::RegTensor<float> vregTmp;
        Reg::RegTensor<float> vregSc;
        Reg::RegTensor<float> vregScDiv;
        Reg::RegTensor<float> vregBoost;
        Reg::RegTensor<float> vregZp;
        Reg::RegTensor<float> vregQ;
        Reg::RegTensor<float> vregM1;
        Reg::RegTensor<float> vregM2;
        Reg::RegTensor<int32_t> vregInt32;

        uint32_t sreg = static_cast<uint32_t>(total);
        uint16_t vfLoopNum = static_cast<uint16_t>((total + VL_FP32 - 1) / VL_FP32);

        __ubuf__ T* xPtr = (__ubuf__ T*)xLocal.GetPhyAddr();
        __ubuf__ float* sPtr = (__ubuf__ float*)patS.GetPhyAddr();
        __ubuf__ float* zPtr = (__ubuf__ float*)patZ.GetPhyAddr();
        __ubuf__ float* dPtr = (__ubuf__ float*)patD.GetPhyAddr();
        __ubuf__ float* bPtr = (__ubuf__ float*)patB.GetPhyAddr();
        __ubuf__ float* m1Ptr = (__ubuf__ float*)m1Buf.GetPhyAddr();
        __ubuf__ T* yPtr = (__ubuf__ T*)yLocal.GetPhyAddr();

        uint32_t phase = 0;
        for (uint16_t i = 0; i < vfLoopNum; ++i) {
            mask = Reg::UpdateMask<uint32_t>(sreg);
            if constexpr (std::is_same<T, float>::value) {
                Reg::DataCopy<float, Reg::LoadDist::DIST_NORM>(vregTmp, xPtr + i * VL_FP32);
            } else {
                Reg::DataCopy<T, Reg::LoadDist::DIST_UNPACK_B16>(vregX, xPtr + i * VL_FP32);
                Reg::Cast<float, T, layoutZMrgZ>(vregTmp, vregX, mask);
            }
            Reg::DataCopy<float, Reg::LoadDist::DIST_NORM>(vregSc, sPtr + phase * VL_FP32);
            if constexpr (HAS_ZP == 1) {
                Reg::DataCopy<float, Reg::LoadDist::DIST_NORM>(vregZp, zPtr + phase * VL_FP32);
            }
            if constexpr (std::is_same<T, float>::value) {
                if constexpr (ONE_STEP_ZP) {
                    PrepareDivOperands(vregTmp, vregScDiv, vregSc, mask);
                } else {
                    Reg::DataCopy<float, Reg::LoadDist::DIST_NORM>(vregScDiv, dPtr + phase * VL_FP32);
                    Reg::DataCopy<float, Reg::LoadDist::DIST_NORM>(vregBoost, bPtr + phase * VL_FP32);
                    Reg::Mul<float>(vregTmp, vregTmp, vregBoost, mask);
                }
                Reg::Div<float, &DIV_0ULP_MODE>(vregTmp, vregTmp, vregScDiv, mask);
            } else {
                Reg::Div<float, &DIV_0ULP_MODE>(vregTmp, vregTmp, vregSc, mask);
            }
            if constexpr (HAS_ZP == 1 && !std::is_same<ZpT, int32_t>::value) {
                Reg::Add<float>(vregTmp, vregTmp, vregZp, mask);
            }
            ComputeQuantMaskBody<T, ZpT, HAS_ZP>(vregTmp, vregSc, vregZp, vregQ, vregM1, vregM2, vregInt32, mask, i,
                                                 m1Ptr, yPtr, qMinF, qMaxF, qMinMinus1F, qMaxPlus1F);
            phase += phaseStep;
            if (phase >= static_cast<uint32_t>(segLen)) {
                phase -= static_cast<uint32_t>(segLen);
            }
        }
    }

    FinalizeCompute<T>(m1Buf, hBuf, mLocal, yLocal, xLocal, outQueueMask_, outQueueY_, inQueueX_, total);
}

template <typename T, typename ZpT, int HAS_ZP>
__aicore__ inline void FakeQuantAffineCachemaskPC<T, ZpT, HAS_ZP>::Compute(int64_t nRow, int64_t segLen)
{
    AscendC::LocalTensor<T> xLocal = inQueueX_.template DeQue<T>();
    AscendC::LocalTensor<T> yLocal = outQueueY_.template AllocTensor<T>();
    AscendC::LocalTensor<uint8_t> mLocal = outQueueMask_.template AllocTensor<uint8_t>();

    const float qMinF = static_cast<float>(quantMin_);
    const float qMaxF = static_cast<float>(quantMax_);
    const float qMinMinus1F = static_cast<float>(quantMin_ - 1);
    const float qMaxPlus1F = static_cast<float>(quantMax_ + 1);

    AscendC::LocalTensor<float> scDivBuf = buf_.tmpFp32Buf_.template Get<float>();
    AscendC::LocalTensor<float> boostBuf = buf_.qFp32Buf_.template Get<float>();
    AscendC::LocalTensor<float> sFp32 = scaleFp32Buf_.template Get<float>();
    AscendC::LocalTensor<float> zFp32 = zpFp32Buf_.template Get<float>();
    AscendC::LocalTensor<float> m1Buf = buf_.m1Fp32Buf_.template Get<float>();
    AscendC::LocalTensor<float> m2Buf = buf_.m2Fp32Buf_.template Get<float>();
    AscendC::LocalTensor<half> hBuf = buf_.halfMaskBuf_.template Get<half>();

    // 中间 buffer 尾段清零：掩码 VF store 只写活跃 lane，FinalizeCompute 的
    // tensor 级 Cast 按 256B 块粒度读，尾部残留会被 initcheck 判未初始化读
    {
        int64_t m1Elems = fp32Bytes_ / static_cast<int64_t>(sizeof(float));
        int64_t hElems = halfBytes_ / static_cast<int64_t>(sizeof(half));
        AscendC::Duplicate<float>(m1Buf, 0.0f, static_cast<int32_t>(m1Elems));
        AscendC::Duplicate<float>(m2Buf, 0.0f, static_cast<int32_t>(m1Elems));
        AscendC::Duplicate<half>(hBuf, static_cast<half>(0), static_cast<int32_t>(hElems));
    }

    // 2D DataCopyPad（Normal 模式）在 UB 侧按 32B 对齐行距落位：x/y 与 m1/mask 行距
    const int64_t rowStrideT = UbRowStrideElems<T>(segLen);
    const int64_t rowStrideM = UbRowStrideElems<uint8_t>(segLen);

    __VEC_SCOPE__
    {
        Reg::MaskReg mask;
        Reg::RegTensor<T> vregX;
        Reg::RegTensor<float> vregTmp;
        Reg::RegTensor<float> vregSc;
        Reg::RegTensor<float> vregScDiv;
        Reg::RegTensor<float> vregBoost;
        Reg::RegTensor<float> vregZp;
        Reg::RegTensor<float> vregQ;
        Reg::RegTensor<float> vregM1;
        Reg::RegTensor<float> vregM2;
        Reg::RegTensor<int32_t> vregInt32;

        uint32_t sreg = static_cast<uint32_t>(segLen);
        uint16_t vfLoopNum = static_cast<uint16_t>((segLen + VL_FP32 - 1) / VL_FP32);

        __ubuf__ T* xPtr = (__ubuf__ T*)xLocal.GetPhyAddr();
        __ubuf__ float* sPtr = (__ubuf__ float*)sFp32.GetPhyAddr();
        __ubuf__ float* dPtr = (__ubuf__ float*)scDivBuf.GetPhyAddr();
        __ubuf__ float* bPtr = (__ubuf__ float*)boostBuf.GetPhyAddr();
        __ubuf__ float* zPtr = (__ubuf__ float*)zFp32.GetPhyAddr();
        __ubuf__ float* m1Ptr = (__ubuf__ float*)m1Buf.GetPhyAddr();
        __ubuf__ T* yPtr = (__ubuf__ T*)yLocal.GetPhyAddr();

        constexpr bool ONE_STEP_ZP = (HAS_ZP == 1 && !std::is_same<ZpT, int32_t>::value);
        for (uint16_t i = 0; i < vfLoopNum; ++i) {
            mask = Reg::UpdateMask<uint32_t>(sreg);
            // scale/zp 与行无关（per-channel 列参数）：按列块 i 加载一次，跨行复用
            Reg::DataCopy<float, Reg::LoadDist::DIST_NORM>(vregSc, sPtr + i * VL_FP32);
            if constexpr (HAS_ZP == 1) {
                Reg::DataCopy<float, Reg::LoadDist::DIST_NORM>(vregZp, zPtr + i * VL_FP32);
            }
            if constexpr (std::is_same<T, float>::value && !ONE_STEP_ZP) {
                Reg::DataCopy<float, Reg::LoadDist::DIST_NORM>(vregScDiv, dPtr + i * VL_FP32);
                Reg::DataCopy<float, Reg::LoadDist::DIST_NORM>(vregBoost, bPtr + i * VL_FP32);
            }
            for (uint16_t j = 0; j < static_cast<uint16_t>(nRow); ++j) {
                int64_t rowOffT = static_cast<int64_t>(j) * rowStrideT;
                int64_t rowOffM = static_cast<int64_t>(j) * rowStrideM;

                if constexpr (std::is_same<T, float>::value) {
                    Reg::DataCopy<float, Reg::LoadDist::DIST_NORM>(vregTmp, xPtr + rowOffT + i * VL_FP32);
                } else {
                    Reg::DataCopy<T, Reg::LoadDist::DIST_UNPACK_B16>(vregX, xPtr + rowOffT + i * VL_FP32);
                    Reg::Cast<float, T, layoutZMrgZ>(vregTmp, vregX, mask);
                }
                // 真除法口径（与 PT/README/参考一致；原倒数乘法在 0.5 边界会与除法差 1 个量化级）
                // 取整次序按 zp dtype 分支（对齐 ATen）：int32 zp 由 body 两步式处理（此处不加）；
                // 浮点 zp 一步式（rint(x/s+zp)），此处先加进 vregTmp
                if constexpr (std::is_same<T, float>::value) {
                    if constexpr (ONE_STEP_ZP) {
                        PrepareDivOperands(vregTmp, vregScDiv, vregSc, mask);
                    } else {
                        Reg::Mul<float>(vregTmp, vregTmp, vregBoost, mask);
                    }
                    Reg::Div<float, &DIV_0ULP_MODE>(vregTmp, vregTmp, vregScDiv, mask);
                } else {
                    Reg::Div<float, &DIV_0ULP_MODE>(vregTmp, vregTmp, vregSc, mask);
                }
                if constexpr (HAS_ZP == 1 && !std::is_same<ZpT, int32_t>::value) {
                    Reg::Add<float>(vregTmp, vregTmp, vregZp, mask);
                }
                ComputeQuantMaskBody<T, ZpT, HAS_ZP>(vregTmp, vregSc, vregZp, vregQ, vregM1, vregM2, vregInt32, mask, i,
                                                     m1Ptr + rowOffM, yPtr + rowOffT, qMinF, qMaxF, qMinMinus1F,
                                                     qMaxPlus1F);
            }
        }
    }

    FinalizeCompute<T>(m1Buf, hBuf, mLocal, yLocal, xLocal, outQueueMask_, outQueueY_, inQueueX_, nRow * rowStrideM);
}

template <typename T, typename ZpT, int HAS_ZP>
__aicore__ inline void FakeQuantAffineCachemaskPC<T, ZpT, HAS_ZP>::Process()
{
    if (blockIdx_ >= numCore_)
        return;
    if (baseLen_ <= 0 || blockLen_ <= 0 || blockS_ <= 0)
        return;

    // blockAxis==0: 当前核处理 blockS_ 行（每行覆盖整条 dim1）
    // blockAxis==1: 当前核处理 dim1 上的一段（blockLen_ 列），但需要遍历**全部 dim0 行**
    int64_t rows = (blockAxis_ == 0) ? blockS_ : dim0_;
    int64_t cols = blockLen_;
    int64_t base = baseLen_;
    int64_t lenLoop = (cols + base - 1) / base;
    int64_t bn = (baseN_ < 1) ? 1 : baseN_;

    for (int64_t li = 0; li < lenLoop; ++li) {
        int64_t segLen = (li == lenLoop - 1) ? (cols - li * base) : base;
        int64_t segOff = li * base;
        int64_t gmSOff = (blockAxis_ == 0) ? segOff : (gmSBaseOff_ + segOff);

        FillScaleZpSeg(gmSOff, segLen);
        if (packed_) {
            BuildPhasePatterns(segLen);
        }

        // 多行批处理：一次搬运/计算/写回 nRow 行（tiling 已按 UB 预算给出 baseN）
        for (int64_t r0 = 0; r0 < rows; r0 += bn) {
            int64_t nRow = rows - r0;
            if (nRow > bn)
                nRow = bn;
            int64_t gmXOff = (blockAxis_ == 0) ? (gmXBaseOff_ + r0 * dim1_ + segOff) :
                                                 (r0 * dim1_ + gmXBaseOff_ + segOff);
            CopyInXTile(gmXOff, nRow, segLen);
            if (packed_) {
                ComputePacked(nRow, segLen);
            } else {
                Compute(nRow, segLen);
            }
            CopyOutYTile(gmXOff, nRow, segLen);
            CopyOutMaskTile(gmXOff, nRow, segLen);
        }
    }
}

} // namespace NsFakeQuantAffineCachemask

#endif // FAKE_QUANT_AFFINE_CACHEMASK_PC_H
