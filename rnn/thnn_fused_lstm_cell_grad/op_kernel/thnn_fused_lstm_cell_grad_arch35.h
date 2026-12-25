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
 * \file thnn_fused_lstm_cell_grad_arch35.h
 * \brief Ascend950/Ascend960 (arch35 / __NPU_ARCH__ == 3510/9201/9202) fast path for ThnnFusedLstmCellGrad.
 *
 * Design: an arch35 fast path built on the baseline 27-op FP32 elementwise chain, the
 * high-precision Tanh configuration and the TilingData contract:
 *   1. contiguous per-tile GM IO (one DataCopyPad per tensor per tile);
 *   2. on-chip gate-layout conversion with Reg::Gather / Reg::Scatter;
 *   3. db reduction fused over all AIV cores (row split + FP32 partials + one SyncAll);
 *   4. FP16 dgates written directly (no FP32 dgates workspace, no separate cast pass).
 *
 * The baseline kernel/header/tiling key-0 path is kept untouched; this header is compiled only for
 * __NPU_ARCH__ == 3510/9201/9202 and is dispatched only through tiling key 1.
 */

#ifndef THNN_FUSED_LSTM_CELL_GRAD_ARCH35_H
#define THNN_FUSED_LSTM_CELL_GRAD_ARCH35_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "impl/dav_c220/kernel_operator_reg_others_impl.h"

namespace ThnnFusedLstmCellGradArch35 {
using namespace AscendC;

constexpr int64_t LSTM_GATE_SIZE = 4;
constexpr int64_t FLOAT_BYTES = 4;
constexpr int64_t HALF_BYTES = 2;
// Ascend950 AIV vector register width in bytes (256B).
constexpr int64_t VREG_BYTES = 256;
constexpr int64_t UB_RESERVED_SIZE = 1024;
constexpr int64_t FINAL_UB_RESERVED_SIZE = 4096;
// Conservative number of tileM*H FP32 buffers reserved by the fast path. It covers the 18 chain
// buffers + 2 FP16 staging/scratch buffers + 4 output/storage scratch buffers + dbAcc + index
// tables + TPipe alignment. The host fast-path gate uses the same value (see tiling.cpp).
constexpr int64_t ARCH35_UB_UNITS = 30;
constexpr int64_t MAX_COPY_BYTES = 32 * 1024;
constexpr int64_t ALIGN_FP32 = 8; // 32B / sizeof(float)

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
#define THNN_FUSED_LSTM_CELL_GRAD_ARCH35_TANH 1
constexpr TanhConfig ARCH35_TANH_CONFIG = {TanhAlgo::SUBSECTION_COMPENSATION};
#endif

__aicore__ inline int64_t CeilDivI(int64_t a, int64_t b)
{
    if (b == 0) {
        return a;
    }
    return (a + b - 1) / b;
}

__aicore__ inline int64_t AlignUpI(int64_t a, int64_t b) { return CeilDivI(a, b) * b; }

// Builds the 64-lane pattern tables used by the gather/scatter VF bodies. Doing this on the vector
// pipe keeps the per-kernel prologue scalar work small (the tiny fp16 cases are scalar bound).
__simd_vf__ inline void BuildIndexTablesBody(__ubuf__ int32_t* outAddr, __ubuf__ int32_t* padAddr,
                                             __ubuf__ int32_t* seqAddr, uint32_t hiddenU, uint32_t halignU,
                                             uint32_t lanesU)
{
    Reg::RegTensor<int32_t> idx;
    Reg::RegTensor<int32_t> rowIdx;
    Reg::RegTensor<int32_t> colIdx;
    Reg::RegTensor<int32_t> tmp;
    Reg::RegTensor<int32_t> hReg;
    Reg::MaskReg preg = Reg::CreateMask<int32_t, Reg::MaskPattern::ALL>();
    Reg::Arange(idx, 0);
    Reg::StoreAlign(seqAddr, idx, preg);
    if (hiddenU <= lanesU) {
        int32_t hiddenS = static_cast<int32_t>(hiddenU);
        int32_t halignS = static_cast<int32_t>(halignU);
        Reg::Duplicate(hReg, hiddenS, preg);
        Reg::Div(rowIdx, idx, hReg, preg);
        Reg::Div(colIdx, idx, hReg, preg);
        Reg::Muls(colIdx, colIdx, hiddenS, preg);
        Reg::Sub(colIdx, idx, colIdx, preg);
        Reg::Muls(tmp, rowIdx, 4 * hiddenS, preg);
        Reg::Add(tmp, tmp, colIdx, preg);
        Reg::StoreAlign(outAddr, tmp, preg);
        Reg::Muls(tmp, rowIdx, halignS, preg);
        Reg::Add(tmp, tmp, colIdx, preg);
        Reg::StoreAlign(padAddr, tmp, preg);
    } else {
        Reg::StoreAlign(outAddr, idx, preg);
        Reg::StoreAlign(padAddr, idx, preg);
    }
}

// UB gate-layout conversion VF bodies, invoked via asc_vf_call (dav_3510 VF convention).
template <typename DT, typename IT>
__simd_vf__ inline void GatherGroupedBody(__ubuf__ DT* src, __ubuf__ DT* dst, __ubuf__ IT* idx, uint32_t rowsU,
                                          uint32_t groupRowsU, uint32_t hiddenU, uint32_t gateOff)
{
    uint32_t groups = (rowsU + groupRowsU - 1) / groupRowsU;
    Reg::RegTensor<IT> index;
    Reg::RegTensor<IT> indexUpd;
    Reg::RegTensor<DT> vreg;
    Reg::LoadAlign(index, idx);
    for (uint16_t grp = 0; grp < static_cast<uint16_t>(groups); ++grp) {
        uint32_t baseRow = static_cast<uint32_t>(grp) * groupRowsU;
        uint32_t left = rowsU - baseRow;
        uint32_t curRows = left < groupRowsU ? left : groupRowsU;
        uint32_t active = curRows * hiddenU;
        uint32_t maskCnt = active;
        Reg::MaskReg preg = Reg::UpdateMask<DT>(maskCnt);
        Reg::Adds(indexUpd, index, static_cast<IT>(baseRow * 4U * hiddenU + gateOff), preg);
        Reg::Gather(vreg, src, indexUpd, preg);
        __ubuf__ DT* dstAddr = dst + baseRow * hiddenU;
        Reg::UnalignRegForStore ureg;
        Reg::StoreUnAlign<DT, Reg::PostLiteral::POST_MODE_UPDATE>(dstAddr, vreg, ureg, active);
        Reg::StoreUnAlignPost(dstAddr, ureg, 0);
    }
}

template <typename DT, typename IT>
__simd_vf__ inline void GatherSegmentedBody(__ubuf__ DT* src, __ubuf__ DT* dst, __ubuf__ IT* idx, uint32_t rowsU,
                                            uint32_t hiddenU, uint32_t lanes, uint32_t gateOff)
{
    uint32_t segs = (hiddenU + lanes - 1) / lanes;
    Reg::RegTensor<IT> index;
    Reg::RegTensor<IT> indexUpd;
    Reg::RegTensor<DT> vreg;
    Reg::LoadAlign(index, idx);
    for (uint16_t row = 0; row < static_cast<uint16_t>(rowsU); ++row) {
        for (uint16_t seg = 0; seg < static_cast<uint16_t>(segs); ++seg) {
            uint32_t segOff = static_cast<uint32_t>(seg) * lanes;
            uint32_t left = hiddenU - segOff;
            uint32_t cur = left < lanes ? left : lanes;
            uint32_t maskCnt = cur;
            Reg::MaskReg preg = Reg::UpdateMask<DT>(maskCnt);
            Reg::Adds(indexUpd, index, static_cast<IT>(static_cast<uint32_t>(row) * 4U * hiddenU + gateOff + segOff),
                      preg);
            Reg::Gather(vreg, src, indexUpd, preg);
            __ubuf__ DT* dstAddr = dst + static_cast<uint32_t>(row) * hiddenU + segOff;
            Reg::UnalignRegForStore ureg;
            Reg::StoreUnAlign<DT, Reg::PostLiteral::POST_MODE_UPDATE>(dstAddr, vreg, ureg, cur);
            Reg::StoreUnAlignPost(dstAddr, ureg, 0);
        }
    }
}

__simd_vf__ inline void ScatterPadGroupedBody(__ubuf__ float* src, __ubuf__ float* pad, __ubuf__ uint32_t* idx,
                                              __ubuf__ uint32_t* seq, uint32_t rowsU, uint32_t groupRowsU,
                                              uint32_t hiddenU, uint32_t padStrideU)
{
    uint32_t groups = (rowsU + groupRowsU - 1) / groupRowsU;
    Reg::RegTensor<uint32_t> index;
    Reg::RegTensor<uint32_t> indexUpd;
    Reg::RegTensor<uint32_t> seqIndex;
    Reg::RegTensor<uint32_t> seqUpd;
    Reg::RegTensor<float> vreg;
    Reg::LoadAlign(index, idx);
    Reg::LoadAlign(seqIndex, seq);
    for (uint16_t grp = 0; grp < static_cast<uint16_t>(groups); ++grp) {
        uint32_t baseRow = static_cast<uint32_t>(grp) * groupRowsU;
        uint32_t left = rowsU - baseRow;
        uint32_t curRows = left < groupRowsU ? left : groupRowsU;
        uint32_t active = curRows * hiddenU;
        uint32_t maskCnt = active;
        Reg::MaskReg preg = Reg::UpdateMask<float>(maskCnt);
        Reg::Adds(seqUpd, seqIndex, baseRow * hiddenU, preg);
        Reg::Gather(vreg, src, seqUpd, preg);
        Reg::Adds(indexUpd, index, baseRow * padStrideU, preg);
        Reg::Scatter(pad, vreg, indexUpd, preg);
    }
}

__simd_vf__ inline void ScatterPadSegmentedBody(__ubuf__ float* src, __ubuf__ float* pad, __ubuf__ uint32_t* idx,
                                                __ubuf__ uint32_t* seq, uint32_t rowsU, uint32_t hiddenU,
                                                uint32_t padStrideU, uint32_t lanes)
{
    uint32_t segs = (hiddenU + lanes - 1) / lanes;
    Reg::RegTensor<uint32_t> index;
    Reg::RegTensor<uint32_t> indexUpd;
    Reg::RegTensor<uint32_t> seqIndex;
    Reg::RegTensor<uint32_t> seqUpd;
    Reg::RegTensor<float> vreg;
    Reg::LoadAlign(index, idx);
    Reg::LoadAlign(seqIndex, seq);
    for (uint16_t row = 0; row < static_cast<uint16_t>(rowsU); ++row) {
        for (uint16_t seg = 0; seg < static_cast<uint16_t>(segs); ++seg) {
            uint32_t segOff = static_cast<uint32_t>(seg) * lanes;
            uint32_t left = hiddenU - segOff;
            uint32_t cur = left < lanes ? left : lanes;
            uint32_t maskCnt = cur;
            Reg::MaskReg preg = Reg::UpdateMask<float>(maskCnt);
            Reg::Adds(seqUpd, seqIndex, static_cast<uint32_t>(row) * hiddenU + segOff, preg);
            Reg::Gather(vreg, src, seqUpd, preg);
            Reg::Adds(indexUpd, index, static_cast<uint32_t>(row) * padStrideU + segOff, preg);
            Reg::Scatter(pad, vreg, indexUpd, preg);
        }
    }
}

__simd_vf__ inline void ScatterOutGroupedBody(__ubuf__ float* src, __ubuf__ float* out, __ubuf__ uint32_t* idx,
                                              __ubuf__ uint32_t* seq, uint32_t rowsU, uint32_t groupRowsU,
                                              uint32_t hiddenU, uint32_t gateOff)
{
    uint32_t groups = (rowsU + groupRowsU - 1) / groupRowsU;
    Reg::RegTensor<uint32_t> index;
    Reg::RegTensor<uint32_t> indexUpd;
    Reg::RegTensor<uint32_t> seqIndex;
    Reg::RegTensor<uint32_t> seqUpd;
    Reg::RegTensor<float> vreg;
    Reg::LoadAlign(index, idx);
    Reg::LoadAlign(seqIndex, seq);
    for (uint16_t grp = 0; grp < static_cast<uint16_t>(groups); ++grp) {
        uint32_t baseRow = static_cast<uint32_t>(grp) * groupRowsU;
        uint32_t left = rowsU - baseRow;
        uint32_t curRows = left < groupRowsU ? left : groupRowsU;
        uint32_t active = curRows * hiddenU;
        uint32_t maskCnt = active;
        Reg::MaskReg preg = Reg::UpdateMask<float>(maskCnt);
        Reg::Adds(seqUpd, seqIndex, baseRow * hiddenU, preg);
        Reg::Gather(vreg, src, seqUpd, preg);
        Reg::Adds(indexUpd, index, baseRow * 4U * hiddenU + gateOff, preg);
        Reg::Scatter(out, vreg, indexUpd, preg);
    }
}

__simd_vf__ inline void ScatterOutSegmentedBody(__ubuf__ float* src, __ubuf__ float* out, __ubuf__ uint32_t* idx,
                                                __ubuf__ uint32_t* seq, uint32_t rowsU, uint32_t hiddenU,
                                                uint32_t lanes, uint32_t gateOff)
{
    uint32_t segs = (hiddenU + lanes - 1) / lanes;
    Reg::RegTensor<uint32_t> index;
    Reg::RegTensor<uint32_t> indexUpd;
    Reg::RegTensor<uint32_t> seqIndex;
    Reg::RegTensor<uint32_t> seqUpd;
    Reg::RegTensor<float> vreg;
    Reg::LoadAlign(index, idx);
    Reg::LoadAlign(seqIndex, seq);
    for (uint16_t row = 0; row < static_cast<uint16_t>(rowsU); ++row) {
        for (uint16_t seg = 0; seg < static_cast<uint16_t>(segs); ++seg) {
            uint32_t segOff = static_cast<uint32_t>(seg) * lanes;
            uint32_t left = hiddenU - segOff;
            uint32_t cur = left < lanes ? left : lanes;
            uint32_t maskCnt = cur;
            Reg::MaskReg preg = Reg::UpdateMask<float>(maskCnt);
            Reg::Adds(seqUpd, seqIndex, static_cast<uint32_t>(row) * hiddenU + segOff, preg);
            Reg::Gather(vreg, src, seqUpd, preg);
            Reg::Adds(indexUpd, index, static_cast<uint32_t>(row) * 4U * hiddenU + gateOff + segOff, preg);
            Reg::Scatter(out, vreg, indexUpd, preg);
        }
    }
}

template <typename T>
class ThnnFusedLstmCellGradArch35 {
public:
    __aicore__ inline ThnnFusedLstmCellGradArch35(){};

    __aicore__ inline void Init(GM_ADDR dhy, GM_ADDR dc, GM_ADDR cx, GM_ADDR cy, GM_ADDR storage, GM_ADDR dgates,
                                GM_ADDR dcPrev, GM_ADDR db, const ThnnFusedLstmCellGradTilingData* __restrict rnnTiling,
                                GM_ADDR workspace, TPipe* inputPipe)
    {
        pipe_ = inputPipe;
        tiling_ = *rnnTiling;
        batch_ = tiling_.batch;
        hidden_ = tiling_.hiddenSize;
        ubSize_ = tiling_.ubSize;
        isBias_ = (tiling_.isBias == 1);
        blockNum_ = static_cast<int64_t>(GetBlockNum());
        if (blockNum_ <= 0) {
            blockNum_ = 1;
        }
        coreIdx_ = static_cast<int64_t>(GetBlockIdx());
        rowsPerCore_ = CeilDivI(batch_, blockNum_);
        rowBegin_ = coreIdx_ * rowsPerCore_;
        if (rowBegin_ > batch_) {
            rowBegin_ = batch_;
        }
        rowEnd_ = rowBegin_ + rowsPerCore_;
        if (rowEnd_ > batch_) {
            rowEnd_ = batch_;
        }
        rowsThisCore_ = rowEnd_ - rowBegin_;
        halign_ = AlignUpI(hidden_, ALIGN_FP32);

        int64_t slotRows = (ubSize_ - UB_RESERVED_SIZE) / (ARCH35_UB_UNITS * FLOAT_BYTES);
        tileM_ = slotRows / hidden_;
        if (tileM_ < 1) {
            tileM_ = 1;
        }
        if (rowsThisCore_ > 0 && tileM_ > rowsThisCore_) {
            tileM_ = rowsThisCore_;
        }
        tileAlloc_ = (rowsThisCore_ > 0) ? tileM_ : 1;
        if (tileAlloc_ < 1) {
            tileAlloc_ = 1;
        }

        InitGlobalBuffers(dhy, dc, cx, cy, storage, dgates, dcPrev, db, workspace);
        InitBuffers();
    }

    __aicore__ inline void Process()
    {
        if (rowsThisCore_ > 0) {
            for (int64_t pos = 0; pos < rowsThisCore_; pos += tileM_) {
                int64_t rows = rowsThisCore_ - pos;
                if (rows > tileM_) {
                    rows = tileM_;
                }
                ProcessTile(pos, rows);
            }
        }
        if (isBias_) {
            VToMTE3Sync();
            WritePartials();
            MTE3ToMTE2Sync();
            SyncAll();
            pipe_->Reset();
            if (coreIdx_ == 0) {
                FinalReduce();
            }
        }
    }

private:
    __aicore__ inline void InitGlobalBuffers(GM_ADDR dhy, GM_ADDR dc, GM_ADDR cx, GM_ADDR cy, GM_ADDR storage,
                                             GM_ADDR dgates, GM_ADDR dcPrev, GM_ADDR db, GM_ADDR workspace)
    {
        dhyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dhy), batch_ * hidden_);
        dcGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dc), batch_ * hidden_);
        cxGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(cx), batch_ * hidden_);
        cyGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(cy), batch_ * hidden_);
        storageGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(storage), batch_ * LSTM_GATE_SIZE * hidden_);
        dgatesGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dgates), batch_ * LSTM_GATE_SIZE * hidden_);
        dcPrevGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(dcPrev), batch_ * hidden_);
        if (isBias_) {
            dbGm_.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(db), LSTM_GATE_SIZE * hidden_);
            partialGm_.SetGlobalBuffer(reinterpret_cast<__gm__ float*>(workspace),
                                       blockNum_ * LSTM_GATE_SIZE * hidden_);
        }
    }

    __aicore__ inline void InitBuffers()
    {
        int64_t unitBytes = tileAlloc_ * hidden_ * FLOAT_BYTES;
        int64_t gateExtra = std::is_same<T, half>::value ? 32 : 0; // room for the aligned FP16 cast slot
        pipe_->InitBuffer(iBuf_, unitBytes + gateExtra);
        pipe_->InitBuffer(jBuf_, unitBytes + gateExtra);
        pipe_->InitBuffer(fBuf_, unitBytes + gateExtra);
        pipe_->InitBuffer(oBuf_, unitBytes + gateExtra);
        pipe_->InitBuffer(cBuf_, unitBytes + gateExtra);
        pipe_->InitBuffer(cPreBuf_, unitBytes + gateExtra);
        pipe_->InitBuffer(dcnextBuf_, unitBytes + gateExtra);
        pipe_->InitBuffer(dhyBuf_, unitBytes + gateExtra);
        pipe_->InitBuffer(diBuf_, unitBytes + gateExtra);
        pipe_->InitBuffer(djBuf_, unitBytes + gateExtra);
        pipe_->InitBuffer(dfBuf_, unitBytes + gateExtra);
        pipe_->InitBuffer(doBuf_, unitBytes + gateExtra);
        pipe_->InitBuffer(dcBuf_, unitBytes + gateExtra);
        pipe_->InitBuffer(tanhBuf_, unitBytes + gateExtra);
        pipe_->InitBuffer(tmpDiBuf_, unitBytes + gateExtra);
        pipe_->InitBuffer(tmpDfBuf_, unitBytes + gateExtra);
        pipe_->InitBuffer(tmpDcBuf_, unitBytes + gateExtra);
        pipe_->InitBuffer(tmpDoBuf_, unitBytes + gateExtra);

        int64_t scratchCols = LSTM_GATE_SIZE * hidden_ > halign_ ? LSTM_GATE_SIZE * hidden_ : halign_;
        pipe_->InitBuffer(ioScratchF32Buf_, tileAlloc_ * scratchCols * FLOAT_BYTES);
        if constexpr (std::is_same<T, half>::value) {
            pipe_->InitBuffer(ioHalfBuf_, tileAlloc_ * LSTM_GATE_SIZE * hidden_ * HALF_BYTES);
            // dc_prev 的 fp32->fp16 Cast 使用独立 half 槽位，避免原地转换的源/目的重叠。
            pipe_->InitBuffer(dcHalfBuf_, tileAlloc_ * hidden_ * HALF_BYTES + 32);
        }
        if (isBias_) {
            pipe_->InitBuffer(dbAccBuf_, LSTM_GATE_SIZE * halign_ * FLOAT_BYTES);
        }
        int64_t fp32Lanes = static_cast<int64_t>(VREG_BYTES) / FLOAT_BYTES;
        pipe_->InitBuffer(idxOutBuf_, fp32Lanes * FLOAT_BYTES);
        pipe_->InitBuffer(idxPadBuf_, fp32Lanes * FLOAT_BYTES);
        pipe_->InitBuffer(idxSeqBuf_, fp32Lanes * FLOAT_BYTES);

        iTensor_ = iBuf_.Get<float>();
        jTensor_ = jBuf_.Get<float>();
        fTensor_ = fBuf_.Get<float>();
        oTensor_ = oBuf_.Get<float>();
        cTensor_ = cBuf_.Get<float>();
        cPreTensor_ = cPreBuf_.Get<float>();
        dhyTensor_ = dhyBuf_.Get<float>();
        dcnextTensor_ = dcnextBuf_.Get<float>();
        diTensor_ = diBuf_.Get<float>();
        djTensor_ = djBuf_.Get<float>();
        dfTensor_ = dfBuf_.Get<float>();
        doTensor_ = doBuf_.Get<float>();
        dcTensor_ = dcBuf_.Get<float>();
        tanhTensor_ = tanhBuf_.Get<float>();
        tmpDiTensor_ = tmpDiBuf_.Get<float>();
        tmpDfTensor_ = tmpDfBuf_.Get<float>();
        tmpDcTensor_ = tmpDcBuf_.Get<float>();
        tmpDoTensor_ = tmpDoBuf_.Get<float>();
        ioScratchF32_ = ioScratchF32Buf_.Get<float>();
        if constexpr (std::is_same<T, half>::value) {
            ioHalf_ = ioHalfBuf_.Get<T>();
            dcHalf_ = dcHalfBuf_.Get<T>();
        }
        if (isBias_) {
            dbAcc_ = dbAccBuf_.Get<float>();
            Duplicate(dbAcc_, 0.0f, LSTM_GATE_SIZE * halign_);
        }
        idxOut_ = idxOutBuf_.Get<uint32_t>();
        idxPad_ = idxPadBuf_.Get<uint32_t>();
        idxSeq_ = idxSeqBuf_.Get<uint32_t>();
        InitIndexTables();
    }

    __aicore__ inline void InitIndexTables()
    {
        int64_t fp32Lanes = static_cast<int64_t>(VREG_BYTES) / FLOAT_BYTES;
        asc_vf_call<BuildIndexTablesBody>(reinterpret_cast<__ubuf__ int32_t*>(idxOut_.GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ int32_t*>(idxPad_.GetPhyAddr()),
                                          reinterpret_cast<__ubuf__ int32_t*>(idxSeq_.GetPhyAddr()),
                                          static_cast<uint32_t>(hidden_), static_cast<uint32_t>(halign_),
                                          static_cast<uint32_t>(fp32Lanes));
    }

    __aicore__ inline void VToMTE3Sync()
    {
        event_t eventIDVToMTE3 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE3));
        SetFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
        WaitFlag<HardEvent::V_MTE3>(eventIDVToMTE3);
    }

    __aicore__ inline void MTE3ToMTE2Sync()
    {
        event_t eventIDMTE3ToMTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE3_MTE2));
        SetFlag<HardEvent::MTE3_MTE2>(eventIDMTE3ToMTE2);
        WaitFlag<HardEvent::MTE3_MTE2>(eventIDMTE3ToMTE2);
    }

    __aicore__ inline void MTE2ToVSync()
    {
        event_t eventIDMTE2ToV = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::MTE2_V));
        SetFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
        WaitFlag<HardEvent::MTE2_V>(eventIDMTE2ToV);
    }

    __aicore__ inline void VToMTE2Sync()
    {
        event_t eventIDVToMTE2 = static_cast<event_t>(GetTPipePtr()->FetchEventID(HardEvent::V_MTE2));
        SetFlag<HardEvent::V_MTE2>(eventIDVToMTE2);
        WaitFlag<HardEvent::V_MTE2>(eventIDVToMTE2);
    }

    __aicore__ inline void ProcessTile(int64_t tileStart, int64_t rows)
    {
        int64_t cnt = rows * hidden_;
        int64_t rowOffset = rowBegin_ + tileStart;
        LoadInputs(rows, rowOffset);
        GatherStorageToGatesFp32(rows);
        PipeBarrier<PIPE_V>();
        ComputeDgates(cnt);
        PipeBarrier<PIPE_V>();
        if (isBias_) {
            for (int32_t g = 0; g < static_cast<int32_t>(LSTM_GATE_SIZE); ++g) {
                ScatterGateToPad(g, rows);
                PipeBarrier<PIPE_V>();
                TreeReduceToDbAcc(g, rows);
                PipeBarrier<PIPE_V>();
            }
        }
        ScatterOutputs(rows);
        PipeBarrier<PIPE_V>();
        StoreOutputs(rows, rowOffset);
    }

    template <typename CT>
    __aicore__ inline void CopyIn1D(const LocalTensor<CT>& ub, const GlobalTensor<CT>& gm, int64_t offset,
                                    int64_t count)
    {
        int64_t alignElems = 32 / static_cast<int64_t>(sizeof(CT));
        int64_t maxElems = MAX_COPY_BYTES / static_cast<int64_t>(sizeof(CT));
        maxElems = maxElems / alignElems * alignElems;
        if (maxElems < alignElems) {
            maxElems = alignElems;
        }
        int64_t done = 0;
        DataCopyPadExtParams<CT> padParams = {false, 0, 0, 0};
        while (done < count) {
            int64_t cur = count - done;
            if (cur > maxElems) {
                cur = maxElems;
            }
            DataCopyExtParams copyParams = {1, static_cast<uint32_t>(cur * sizeof(CT)), 0, 0, 0};
            DataCopyPad(ub[done], gm[offset + done], copyParams, padParams);
            done += cur;
        }
    }

    template <typename CT>
    __aicore__ inline void CopyOut1D(const GlobalTensor<CT>& gm, const LocalTensor<CT>& ub, int64_t offset,
                                     int64_t count)
    {
        int64_t alignElems = 32 / static_cast<int64_t>(sizeof(CT));
        int64_t maxElems = MAX_COPY_BYTES / static_cast<int64_t>(sizeof(CT));
        maxElems = maxElems / alignElems * alignElems;
        if (maxElems < alignElems) {
            maxElems = alignElems;
        }
        int64_t done = 0;
        while (done < count) {
            int64_t cur = count - done;
            if (cur > maxElems) {
                cur = maxElems;
            }
            DataCopyExtParams copyParams = {1, static_cast<uint32_t>(cur * sizeof(CT)), 0, 0, 0};
            DataCopyPad(gm[offset + done], ub[done], copyParams);
            done += cur;
        }
    }

    __aicore__ inline void LoadInputs(int64_t rows, int64_t rowOffset)
    {
        int64_t cnt = rows * hidden_;
        int64_t inOff = rowOffset * hidden_;
        if constexpr (std::is_same<T, float>::value) {
            CopyIn1D(dhyTensor_, dhyGm_, inOff, cnt);
            CopyIn1D(cTensor_, cyGm_, inOff, cnt);
            CopyIn1D(cPreTensor_, cxGm_, inOff, cnt);
            CopyIn1D(dcnextTensor_, dcGm_, inOff, cnt);
            CopyIn1D(ioScratchF32_, storageGm_, inOff * LSTM_GATE_SIZE, cnt * LSTM_GATE_SIZE);
            MTE2ToVSync();
        } else {
            // FP16 inputs are loaded directly into the 32B-aligned upper halves of the FP32 chain
            // buffers, and the storage tile goes to the half scratch buffer. All GM loads are issued
            // together so the kernel needs a single MTE2->V wait on this path.
            int64_t castOff = AlignUpI(cnt, 16);
            CopyIn1D(dhyTensor_.template ReinterpretCast<T>()[castOff], dhyGm_, inOff, cnt);
            CopyIn1D(cTensor_.template ReinterpretCast<T>()[castOff], cyGm_, inOff, cnt);
            CopyIn1D(cPreTensor_.template ReinterpretCast<T>()[castOff], cxGm_, inOff, cnt);
            CopyIn1D(dcnextTensor_.template ReinterpretCast<T>()[castOff], dcGm_, inOff, cnt);
            CopyIn1D(ioHalf_, storageGm_, inOff * LSTM_GATE_SIZE, cnt * LSTM_GATE_SIZE);
            MTE2ToVSync();
            Cast(dhyTensor_, dhyTensor_.template ReinterpretCast<T>()[castOff], RoundMode::CAST_NONE, cnt);
            Cast(cTensor_, cTensor_.template ReinterpretCast<T>()[castOff], RoundMode::CAST_NONE, cnt);
            Cast(cPreTensor_, cPreTensor_.template ReinterpretCast<T>()[castOff], RoundMode::CAST_NONE, cnt);
            Cast(dcnextTensor_, dcnextTensor_.template ReinterpretCast<T>()[castOff], RoundMode::CAST_NONE, cnt);
            // Widen the whole storage tile once; the gate conversion then runs on the FP32 path.
            Cast(ioScratchF32_, ioHalf_, RoundMode::CAST_NONE, cnt * LSTM_GATE_SIZE);
        }
    }

    __aicore__ inline void GatherStorageToGatesFp32(int64_t rows)
    {
        __ubuf__ float* src = reinterpret_cast<__ubuf__ float*>(ioScratchF32_.GetPhyAddr());
        __ubuf__ uint32_t* idx = reinterpret_cast<__ubuf__ uint32_t*>(idxOut_.GetPhyAddr());
        __ubuf__ float* gates[4] = {reinterpret_cast<__ubuf__ float*>(iTensor_.GetPhyAddr()),
                                    reinterpret_cast<__ubuf__ float*>(fTensor_.GetPhyAddr()),
                                    reinterpret_cast<__ubuf__ float*>(jTensor_.GetPhyAddr()),
                                    reinterpret_cast<__ubuf__ float*>(oTensor_.GetPhyAddr())};
        int64_t lanes = static_cast<int64_t>(VREG_BYTES) / FLOAT_BYTES;
        for (int32_t g = 0; g < static_cast<int32_t>(LSTM_GATE_SIZE); ++g) {
            if (hidden_ <= lanes) {
                int64_t groupRows = lanes / hidden_;
                asc_vf_call<GatherGroupedBody<float, uint32_t>>(
                    src, gates[g], idx, static_cast<uint32_t>(rows), static_cast<uint32_t>(groupRows),
                    static_cast<uint32_t>(hidden_), static_cast<uint32_t>(g * hidden_));
            } else {
                asc_vf_call<GatherSegmentedBody<float, uint32_t>>(
                    src, gates[g], idx, static_cast<uint32_t>(rows), static_cast<uint32_t>(hidden_),
                    static_cast<uint32_t>(lanes), static_cast<uint32_t>(g * hidden_));
            }
        }
    }

    __aicore__ inline __ubuf__ float* GradGateAddr(int32_t gate)
    {
        if (gate == 0) {
            return reinterpret_cast<__ubuf__ float*>(diTensor_.GetPhyAddr());
        }
        if (gate == 1) {
            return reinterpret_cast<__ubuf__ float*>(dfTensor_.GetPhyAddr());
        }
        if (gate == 2) {
            return reinterpret_cast<__ubuf__ float*>(djTensor_.GetPhyAddr());
        }
        return reinterpret_cast<__ubuf__ float*>(doTensor_.GetPhyAddr());
    }

    __aicore__ inline void ScatterGateToPad(int32_t gate, int64_t rows)
    {
        __ubuf__ float* src = GradGateAddr(gate);
        __ubuf__ float* pad = reinterpret_cast<__ubuf__ float*>(ioScratchF32_.GetPhyAddr());
        __ubuf__ uint32_t* idx = reinterpret_cast<__ubuf__ uint32_t*>(idxPad_.GetPhyAddr());
        __ubuf__ uint32_t* seq = reinterpret_cast<__ubuf__ uint32_t*>(idxSeq_.GetPhyAddr());
        int64_t lanes = static_cast<int64_t>(VREG_BYTES) / FLOAT_BYTES;
        if (hidden_ <= lanes) {
            int64_t groupRows = lanes / hidden_;
            asc_vf_call<ScatterPadGroupedBody>(src, pad, idx, seq, static_cast<uint32_t>(rows),
                                               static_cast<uint32_t>(groupRows), static_cast<uint32_t>(hidden_),
                                               static_cast<uint32_t>(halign_));
        } else {
            asc_vf_call<ScatterPadSegmentedBody>(src, pad, idx, seq, static_cast<uint32_t>(rows),
                                                 static_cast<uint32_t>(hidden_), static_cast<uint32_t>(halign_),
                                                 static_cast<uint32_t>(lanes));
        }
    }

    __aicore__ inline void ScatterOutputs(int64_t rows)
    {
        __ubuf__ float* out = reinterpret_cast<__ubuf__ float*>(ioScratchF32_.GetPhyAddr());
        __ubuf__ uint32_t* idx = reinterpret_cast<__ubuf__ uint32_t*>(idxOut_.GetPhyAddr());
        __ubuf__ uint32_t* seq = reinterpret_cast<__ubuf__ uint32_t*>(idxSeq_.GetPhyAddr());
        int64_t lanes = static_cast<int64_t>(VREG_BYTES) / FLOAT_BYTES;
        for (int32_t g = 0; g < static_cast<int32_t>(LSTM_GATE_SIZE); ++g) {
            __ubuf__ float* src = GradGateAddr(g);
            uint32_t gateOff = static_cast<uint32_t>(g * hidden_);
            if (hidden_ <= lanes) {
                int64_t groupRows = lanes / hidden_;
                asc_vf_call<ScatterOutGroupedBody>(src, out, idx, seq, static_cast<uint32_t>(rows),
                                                   static_cast<uint32_t>(groupRows), static_cast<uint32_t>(hidden_),
                                                   gateOff);
            } else {
                asc_vf_call<ScatterOutSegmentedBody>(src, out, idx, seq, static_cast<uint32_t>(rows),
                                                     static_cast<uint32_t>(hidden_), static_cast<uint32_t>(lanes),
                                                     gateOff);
            }
        }
    }

    __aicore__ inline void TreeReduceToDbAcc(int32_t gate, int64_t rows)
    {
        int64_t n = rows;
        int64_t stride = halign_;
        int64_t padOff = gate * halign_;
        while (n > 1) {
            int64_t half = n / 2;
            Add(ioScratchF32_[0], ioScratchF32_[0], ioScratchF32_[half * stride], half * stride);
            PipeBarrier<PIPE_V>();
            if ((n & 1) != 0) {
                Add(dbAcc_[padOff], dbAcc_[padOff], ioScratchF32_[(2 * half) * stride], hidden_);
                PipeBarrier<PIPE_V>();
            }
            n = half;
        }
        Add(dbAcc_[padOff], dbAcc_[padOff], ioScratchF32_[0], hidden_);
    }

    __aicore__ inline void WritePartials()
    {
        for (int32_t g = 0; g < static_cast<int32_t>(LSTM_GATE_SIZE); ++g) {
            DataCopyExtParams copyParams = {1, static_cast<uint32_t>(hidden_ * FLOAT_BYTES), 0, 0, 0};
            DataCopyPad(partialGm_[(coreIdx_ * LSTM_GATE_SIZE + g) * hidden_], dbAcc_[g * halign_], copyParams);
        }
    }

    __aicore__ inline void FinalReduce()
    {
        int64_t totalCols = LSTM_GATE_SIZE * hidden_;
        int64_t maxRowElems = (ubSize_ - FINAL_UB_RESERVED_SIZE) / (blockNum_ * FLOAT_BYTES);
        if (maxRowElems < ALIGN_FP32) {
            maxRowElems = ALIGN_FP32;
        }
        int64_t chunk = totalCols < maxRowElems ? totalCols : maxRowElems;
        if (chunk < totalCols) {
            chunk = chunk / ALIGN_FP32 * ALIGN_FP32;
        }
        if (chunk < ALIGN_FP32) {
            chunk = ALIGN_FP32;
        }
        int64_t maxPad = AlignUpI(chunk, ALIGN_FP32);
        pipe_->InitBuffer(finalBuf_, maxPad * blockNum_ * FLOAT_BYTES);
        if constexpr (std::is_same<T, half>::value) {
            pipe_->InitBuffer(finalHalfBuf_, maxPad * HALF_BYTES);
        }
        LocalTensor<float> finalBuf = finalBuf_.Get<float>();
        DataCopyPadExtParams<float> padFloat = {false, 0, 0, 0};
        for (int64_t base = 0; base < totalCols; base += chunk) {
            int64_t cur = totalCols - base;
            if (cur > chunk) {
                cur = chunk;
            }
            int64_t pad = AlignUpI(cur, ALIGN_FP32);
            DataCopyExtParams copyParams = {static_cast<uint16_t>(blockNum_), static_cast<uint32_t>(cur * FLOAT_BYTES),
                                            static_cast<uint32_t>((totalCols - cur) * FLOAT_BYTES), 0, 0};
            DataCopyPad(finalBuf, partialGm_[base], copyParams, padFloat);
            MTE2ToVSync();
            int64_t n = blockNum_;
            while (n > 1) {
                int64_t half = n / 2;
                Add(finalBuf[0], finalBuf[0], finalBuf[half * pad], half * pad);
                PipeBarrier<PIPE_V>();
                if ((n & 1) != 0) {
                    Add(finalBuf[0], finalBuf[0], finalBuf[(2 * half) * pad], cur);
                    PipeBarrier<PIPE_V>();
                }
                n = half;
            }
            if constexpr (std::is_same<T, float>::value) {
                VToMTE3Sync();
                DataCopyExtParams outParams = {1, static_cast<uint32_t>(cur * FLOAT_BYTES), 0, 0, 0};
                DataCopyPad(dbGm_[base], finalBuf, outParams);
            } else {
                PipeBarrier<PIPE_V>();
                LocalTensor<T> finalHalf = finalHalfBuf_.Get<T>();
                Cast(finalHalf, finalBuf, RoundMode::CAST_NONE, cur);
                VToMTE3Sync();
                DataCopyExtParams outParams = {1, static_cast<uint32_t>(cur * HALF_BYTES), 0, 0, 0};
                DataCopyPad(dbGm_[base], finalHalf, outParams);
            }
            MTE3ToMTE2Sync();
        }
    }

    // 27-op FP32 elementwise chain with the same order as the baseline kernel header.
    // 本链与 op_kernel/thnn_fused_lstm_cell_grad.h 的 key0 实现重复，两者必须保持一致的运算顺序与精度处理。
    __aicore__ inline void ComputeDgatesDC(int64_t calcSizeAlign)
    {
#ifdef THNN_FUSED_LSTM_CELL_GRAD_ARCH35_TANH
        Tanh<float, false, ARCH35_TANH_CONFIG>(tanhTensor_, cTensor_, static_cast<uint32_t>(calcSizeAlign));
#else
        Tanh(tanhTensor_, cTensor_, calcSizeAlign);
#endif
        PipeBarrier<PIPE_V>();

        // dcTemp（tanh 仅用于 do 门；dcy 的 1-tanh² 项走下方 sech² 稳定路径）
        Mul(tmpDoTensor_, dhyTensor_, tanhTensor_, calcSizeAlign);
        Mul(tmpDcTensor_, oTensor_, dhyTensor_, calcSizeAlign);
        PipeBarrier<PIPE_V>();
        // 1-tanh²(cy) 的稳定重排：sech²(x) = 4u/(1+u)²，u = e^{-2|x|}。
        // 朴素 1-t² 在 |cy| 饱和带条件数 2t²/(1-t²) 高达 1e5+，tanh 的 1ULP 误差
        // 被放大为 ~1% 相对误差；该误差进入 dcy=dc+(1-t²)·o·dhy 后，与 dc 近抵消
        // 的饱和带用例残差放大百倍以上。u/(1+u)² 全域良态
        // （|x|→∞ 时 u→0 下溢为 0，sech² 正确归零；|x|→0 时 u=1）。
        Abs(tanhTensor_, cTensor_, calcSizeAlign);
        PipeBarrier<PIPE_V>();
        Muls(tanhTensor_, tanhTensor_, -2.0f, calcSizeAlign);
        PipeBarrier<PIPE_V>();
        Exp(tanhTensor_, tanhTensor_, calcSizeAlign);
        PipeBarrier<PIPE_V>();
        Adds(dcTensor_, tanhTensor_, 1.0f, calcSizeAlign);
        PipeBarrier<PIPE_V>();
        Mul(dcTensor_, dcTensor_, dcTensor_, calcSizeAlign);
        PipeBarrier<PIPE_V>();
        Muls(tanhTensor_, tanhTensor_, 4.0f, calcSizeAlign);
        PipeBarrier<PIPE_V>();
        Div(dcTensor_, tanhTensor_, dcTensor_, calcSizeAlign);
        PipeBarrier<PIPE_V>();
        Mul(dcTensor_, dcTensor_, tmpDcTensor_, calcSizeAlign);
        PipeBarrier<PIPE_V>();
        Add(dcTensor_, dcTensor_, dcnextTensor_, calcSizeAlign);
        PipeBarrier<PIPE_V>();

        // temp
        Mul(tmpDiTensor_, dcTensor_, jTensor_, calcSizeAlign);
        Mul(tmpDfTensor_, dcTensor_, cPreTensor_, calcSizeAlign);
        Mul(tmpDcTensor_, dcTensor_, iTensor_, calcSizeAlign);

        // dcPrev
        Mul(dcTensor_, dcTensor_, fTensor_, calcSizeAlign);
    }

    __aicore__ inline void ComputeDgatesGates(int64_t calcSizeAlign)
    {
        // di
        Muls(diTensor_, iTensor_, -1.0f, calcSizeAlign);
        PipeBarrier<PIPE_V>();
        Adds(diTensor_, diTensor_, 1.0f, calcSizeAlign);
        PipeBarrier<PIPE_V>();
        Mul(diTensor_, tmpDiTensor_, diTensor_, calcSizeAlign);
        PipeBarrier<PIPE_V>();
        Mul(diTensor_, diTensor_, iTensor_, calcSizeAlign);
        PipeBarrier<PIPE_V>();

        // df
        Muls(dfTensor_, fTensor_, -1.0f, calcSizeAlign);
        PipeBarrier<PIPE_V>();
        Adds(dfTensor_, dfTensor_, 1.0f, calcSizeAlign);
        PipeBarrier<PIPE_V>();
        Mul(dfTensor_, tmpDfTensor_, dfTensor_, calcSizeAlign);
        PipeBarrier<PIPE_V>();
        Mul(dfTensor_, dfTensor_, fTensor_, calcSizeAlign);
        PipeBarrier<PIPE_V>();

        // dg：1 - g² = (1-g)(1+g) 稳定形式。g≈±1 时朴素 1-g² 是接近 1 的两数相减、
        // fp32 下灾难性相消（相对误差随 1/|1-|g|| 放大），与 fp64 golden 比会超差；
        // (1-g) 在 g∈[0.5,2] 上按 Sterbenz 精确，(1+g) 良态，乘积全域无相消。
        Muls(djTensor_, jTensor_, -1.0f, calcSizeAlign);
        PipeBarrier<PIPE_V>();
        Adds(djTensor_, djTensor_, 1.0f, calcSizeAlign); // 1 - g
        PipeBarrier<PIPE_V>();
        Adds(tmpDiTensor_, jTensor_, 1.0f, calcSizeAlign); // 1 + g（复用 tmpDi）
        PipeBarrier<PIPE_V>();
        Mul(djTensor_, djTensor_, tmpDiTensor_, calcSizeAlign); // (1-g)(1+g)
        PipeBarrier<PIPE_V>();
        Mul(djTensor_, tmpDcTensor_, djTensor_, calcSizeAlign); // grad_c*i*(1-g²)
        PipeBarrier<PIPE_V>();

        // do
        Muls(tmpDiTensor_, oTensor_, -1.0f, calcSizeAlign);
        PipeBarrier<PIPE_V>();
        Adds(tmpDiTensor_, tmpDiTensor_, 1.0f, calcSizeAlign);
        PipeBarrier<PIPE_V>();
        Mul(doTensor_, tmpDoTensor_, tmpDiTensor_, calcSizeAlign);
        PipeBarrier<PIPE_V>();
        Mul(doTensor_, doTensor_, oTensor_, calcSizeAlign);
    }

    __aicore__ inline void ComputeDgates(int64_t calcSizeAlign)
    {
        ComputeDgatesDC(calcSizeAlign);
        ComputeDgatesGates(calcSizeAlign);
    }

    __aicore__ inline void StoreOutputs(int64_t rows, int64_t rowOffset)
    {
        int64_t cnt = rows * hidden_;
        int64_t outCount = cnt * LSTM_GATE_SIZE;
        if constexpr (std::is_same<T, float>::value) {
            VToMTE3Sync();
            CopyOut1D(dgatesGm_, ioScratchF32_, rowOffset * LSTM_GATE_SIZE * hidden_, outCount);
            CopyOut1D(dcPrevGm_, dcTensor_, rowOffset * hidden_, cnt);
        } else {
            Cast(ioHalf_, ioScratchF32_, RoundMode::CAST_NONE, outCount);
            Cast(dcHalf_, dcTensor_, RoundMode::CAST_NONE, cnt);
            VToMTE3Sync();
            CopyOut1D(dgatesGm_, ioHalf_, rowOffset * LSTM_GATE_SIZE * hidden_, outCount);
            CopyOut1D(dcPrevGm_, dcHalf_, rowOffset * hidden_, cnt);
        }
        MTE3ToMTE2Sync();
    }

private:
    TPipe* pipe_ = nullptr;
    GlobalTensor<T> dhyGm_;
    GlobalTensor<T> dcGm_;
    GlobalTensor<T> cxGm_;
    GlobalTensor<T> cyGm_;
    GlobalTensor<T> storageGm_;
    GlobalTensor<T> dgatesGm_;
    GlobalTensor<T> dcPrevGm_;
    GlobalTensor<T> dbGm_;
    GlobalTensor<float> partialGm_;

    TBuf<AscendC::TPosition::VECCALC> iBuf_;
    TBuf<AscendC::TPosition::VECCALC> jBuf_;
    TBuf<AscendC::TPosition::VECCALC> fBuf_;
    TBuf<AscendC::TPosition::VECCALC> oBuf_;
    TBuf<AscendC::TPosition::VECCALC> cBuf_;
    TBuf<AscendC::TPosition::VECCALC> cPreBuf_;
    TBuf<AscendC::TPosition::VECCALC> dcnextBuf_;
    TBuf<AscendC::TPosition::VECCALC> dhyBuf_;
    TBuf<AscendC::TPosition::VECCALC> diBuf_;
    TBuf<AscendC::TPosition::VECCALC> djBuf_;
    TBuf<AscendC::TPosition::VECCALC> dfBuf_;
    TBuf<AscendC::TPosition::VECCALC> doBuf_;
    TBuf<AscendC::TPosition::VECCALC> dcBuf_;
    TBuf<AscendC::TPosition::VECCALC> tanhBuf_;
    TBuf<AscendC::TPosition::VECCALC> tmpDiBuf_;
    TBuf<AscendC::TPosition::VECCALC> tmpDfBuf_;
    TBuf<AscendC::TPosition::VECCALC> tmpDcBuf_;
    TBuf<AscendC::TPosition::VECCALC> tmpDoBuf_;
    TBuf<AscendC::TPosition::VECCALC> ioScratchF32Buf_;
    TBuf<AscendC::TPosition::VECCALC> ioHalfBuf_;
    TBuf<AscendC::TPosition::VECCALC> dcHalfBuf_;
    TBuf<AscendC::TPosition::VECCALC> dbAccBuf_;
    TBuf<AscendC::TPosition::VECCALC> idxOutBuf_;
    TBuf<AscendC::TPosition::VECCALC> idxPadBuf_;
    TBuf<AscendC::TPosition::VECCALC> idxSeqBuf_;
    TBuf<AscendC::TPosition::VECCALC> finalBuf_;
    TBuf<AscendC::TPosition::VECCALC> finalHalfBuf_;

    LocalTensor<float> iTensor_;
    LocalTensor<float> jTensor_;
    LocalTensor<float> fTensor_;
    LocalTensor<float> oTensor_;
    LocalTensor<float> cTensor_;
    LocalTensor<float> cPreTensor_;
    LocalTensor<float> dcnextTensor_;
    LocalTensor<float> dhyTensor_;
    LocalTensor<float> diTensor_;
    LocalTensor<float> djTensor_;
    LocalTensor<float> dfTensor_;
    LocalTensor<float> doTensor_;
    LocalTensor<float> dcTensor_;
    LocalTensor<float> tanhTensor_;
    LocalTensor<float> tmpDiTensor_;
    LocalTensor<float> tmpDfTensor_;
    LocalTensor<float> tmpDcTensor_;
    LocalTensor<float> tmpDoTensor_;
    LocalTensor<float> ioScratchF32_;
    LocalTensor<T> ioHalf_;
    LocalTensor<T> dcHalf_;
    LocalTensor<float> dbAcc_;
    LocalTensor<uint32_t> idxOut_;
    LocalTensor<uint32_t> idxPad_;
    LocalTensor<uint32_t> idxSeq_;

    ThnnFusedLstmCellGradTilingData tiling_;
    int64_t batch_ = 0;
    int64_t hidden_ = 0;
    int64_t ubSize_ = 0;
    int64_t blockNum_ = 0;
    int64_t coreIdx_ = 0;
    int64_t rowsPerCore_ = 0;
    int64_t rowBegin_ = 0;
    int64_t rowEnd_ = 0;
    int64_t rowsThisCore_ = 0;
    int64_t halign_ = 0;
    int64_t tileM_ = 0;
    int64_t tileAlloc_ = 0;
    bool isBias_ = false;
};

} // namespace ThnnFusedLstmCellGradArch35

#endif
