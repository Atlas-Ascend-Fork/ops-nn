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
 * \file instance_norm_grad_recompute.h
 * \brief recompute kernel: [M, cTile] overflows UB; M is tiled, pass1 streams+accumulates,
 *        pass2 reloads x/dy to write pd_x. Column accumulators live in UB across M tiles.
 */
#ifndef INSTANCE_NORM_GRAD_RECOMPUTE_H
#define INSTANCE_NORM_GRAD_RECOMPUTE_H
#pragma once

#include "instance_norm_grad_base.h"

namespace InstanceNormGrad {

// Each producer owns a disjoint, 32B-aligned GM slot. Only valid channels are transferred.
__aicore__ inline void MergeSpatialPartials(__local_mem__ float* in, uint16_t parts, uint32_t cLen, uint32_t cAlign,
                                            __local_mem__ float* rstd, __local_mem__ float* rstdLo,
                                            __local_mem__ float* sxHi, __local_mem__ float* sxLo,
                                            __local_mem__ float* syHi, __local_mem__ float* syLo,
                                            __local_mem__ float* dgHi, __local_mem__ float* dgLo,
                                            __local_mem__ float* dbHi, __local_mem__ float* dbLo)
{
    __VEC_SCOPE__
    {
        uint32_t count = cLen;
        MaskReg p = UpdateMask<float>(count);
        RegTensor<float> zero;
        Duplicate(zero, 0.0f, p);
        FloatPair sx, sy, x, y, rs, dg;
        PairSet(sx, zero, p);
        PairSet(sy, zero, p);
        for (uint16_t k = 0; k < parts; ++k) {
            DataCopy(x.hi, in + (static_cast<uint32_t>(k) * 4) * cAlign);
            DataCopy(x.lo, in + (static_cast<uint32_t>(k) * 4 + 1) * cAlign);
            DataCopy(y.hi, in + (static_cast<uint32_t>(k) * 4 + 2) * cAlign);
            DataCopy(y.lo, in + (static_cast<uint32_t>(k) * 4 + 3) * cAlign);
            PairAdd(sx, sx, x, p);
            PairAdd(sy, sy, y, p);
        }
        DataCopy(rs.hi, rstd);
        DataCopy(rs.lo, rstdLo);
        PairMul(dg, sx, rs, p);
        DataCopy(sxHi, sx.hi, p);
        DataCopy(sxLo, sx.lo, p);
        DataCopy(syHi, sy.hi, p);
        DataCopy(syLo, sy.lo, p);
        DataCopy(dgHi, dg.hi, p);
        DataCopy(dgLo, dg.lo, p);
        DataCopy(dbHi, sy.hi, p);
        DataCopy(dbLo, sy.lo, p);
    }
}
template <typename T>
class InstanceNormGradReCompute : public InstanceNormGradBase<T> {
public:
    __aicore__ inline InstanceNormGradReCompute() : InstanceNormGradBase<T>() {}

    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR x, GM_ADDR variance, GM_ADDR mean, GM_ADDR gamma, GM_ADDR pd_x,
                                GM_ADDR pd_gamma, GM_ADDR pd_beta, GM_ADDR workspace,
                                const InstanceNormGradTilingData* __restrict tiling, TPipe* pipeIn)
    {
        this->InitCommon(dy, x, variance, mean, gamma, pd_x, pd_gamma, pd_beta, workspace, tiling, pipeIn);
        this->InitStage1Buffers();
        if (this->mSplit_ > 1) {
            uint32_t cAlign = CeilAlign(static_cast<uint32_t>(this->cTile_), VL_FP32);
            int64_t prefix = CeilAlign(3 * this->workSpaceSize_, static_cast<int64_t>(BLK_B32));
            mPartials_.SetGlobalBuffer((__gm__ float*)workspace + prefix, this->taskNum_ * 4 * cAlign);
        }
    }

    __aicore__ inline void Process()
    {
        if (this->mSplit_ > 1) {
            ProcessMTask(this->startTask_);
            this->Stage2Process();
            return;
        }
        if (this->blockIdx_ < this->stage1CoreUsed_) {
            for (uint32_t t = 0; t < this->curCoreTaskNum_; ++t) {
                ProcessTask(this->startTask_ + t);
            }
        }
        this->Stage2Process();
    }

private:
    __aicore__ inline uint32_t RowsOfIter(uint32_t iter) const
    {
        return (iter == this->mUbIterNum_ - 1) ? this->mUbTailNum_ : this->mUbTile_;
    }

    __aicore__ inline void ProcessTask(int64_t taskId)
    {
        int64_t n = 0;
        int64_t cStart = 0;
        uint32_t cLen = 0;
        this->GetTaskCoords(taskId, n, cStart, cLen);
        uint32_t rowStride = this->RowStrideT(cLen);

        this->LoadTaskParams(n, cStart, cLen);

        __local_mem__ float* meanUb = (__local_mem__ float*)this->meanBuf_.template Get<float>().GetPhyAddr();
        __local_mem__ float* rstdUb = (__local_mem__ float*)this->rstdBuf_.template Get<float>().GetPhyAddr();
        __local_mem__ float* rstdLoUb = (__local_mem__ float*)this->rstdLoBuf_.template Get<float>().GetPhyAddr();
        __local_mem__ float* gammaUb = (__local_mem__ float*)this->gammaBuf_.template Get<float>().GetPhyAddr();
        __local_mem__ float* pdVarUb = (__local_mem__ float*)this->pdVarBuf_.template Get<float>().GetPhyAddr();
        __local_mem__ float* pdMeanUb = (__local_mem__ float*)this->pdMeanBuf_.template Get<float>().GetPhyAddr();
        __local_mem__ float* accDgUb = (__local_mem__ float*)this->accDgammaBuf_.template Get<float>().GetPhyAddr();
        __local_mem__ float* accDbUb = (__local_mem__ float*)this->accDbetaBuf_.template Get<float>().GetPhyAddr();
        __local_mem__ float* cDgUb = (__local_mem__ float*)this->cDgammaBuf_.template Get<float>().GetPhyAddr();
        __local_mem__ float* cDbUb = (__local_mem__ float*)this->cDbetaBuf_.template Get<float>().GetPhyAddr();
        __local_mem__ float* cPvUb = (__local_mem__ float*)this->cPdVarBuf_.template Get<float>().GetPhyAddr();
        __local_mem__ float* cPmUb = (__local_mem__ float*)this->cPdMeanBuf_.template Get<float>().GetPhyAddr();

        // ---- pass1: stream M tiles, fold into UB column accumulators ----
        for (uint32_t it = 0; it < this->mUbIterNum_; ++it) {
            uint32_t rows = RowsOfIter(it);
            uint32_t mStart = it * this->mUbTile_;
            LocalTensor<T> xLocal = this->inQueX_.template AllocTensor<T>();
            LocalTensor<T> dyLocal = this->inQueDy_.template AllocTensor<T>();
            this->CopyInTile(this->xGm_, xLocal, n, mStart, rows, cStart, cLen);
            this->CopyInTile(this->dyGm_, dyLocal, n, mStart, rows, cStart, cLen);
            this->inQueX_.EnQue(xLocal);
            this->inQueDy_.EnQue(dyLocal);
            xLocal = this->inQueX_.template DeQue<T>();
            dyLocal = this->inQueDy_.template DeQue<T>();
            Pass1Accumulate<T>((__local_mem__ T*)xLocal.GetPhyAddr(), (__local_mem__ T*)dyLocal.GetPhyAddr(), meanUb,
                               rstdUb, rstdLoUb, gammaUb, pdVarUb, pdMeanUb, accDgUb, accDbUb, cDgUb, cDbUb, cPvUb,
                               cPmUb, rows, cLen, rowStride);
            this->inQueX_.FreeTensor(xLocal);
            this->inQueDy_.FreeTensor(dyLocal);
        }
        this->WritePartialOrOutput(n, cStart, cLen);

        // ---- pass2: reload M tiles, write pd_x ----
        float oneOverM = 1.0f / static_cast<float>(this->M_);
        float twoOverM = 2.0f * oneOverM;
        for (uint32_t it = 0; it < this->mUbIterNum_; ++it) {
            uint32_t rows = RowsOfIter(it);
            uint32_t mStart = it * this->mUbTile_;
            LocalTensor<T> xLocal = this->inQueX_.template AllocTensor<T>();
            LocalTensor<T> dyLocal = this->inQueDy_.template AllocTensor<T>();
            this->CopyInTile(this->xGm_, xLocal, n, mStart, rows, cStart, cLen);
            this->CopyInTile(this->dyGm_, dyLocal, n, mStart, rows, cStart, cLen);
            this->inQueX_.EnQue(xLocal);
            this->inQueDy_.EnQue(dyLocal);
            xLocal = this->inQueX_.template DeQue<T>();
            dyLocal = this->inQueDy_.template DeQue<T>();
            LocalTensor<T> pdxLocal = this->outQuePdx_.template AllocTensor<T>();
            ComputePdx<T>((__local_mem__ T*)xLocal.GetPhyAddr(), (__local_mem__ T*)dyLocal.GetPhyAddr(),
                          (__local_mem__ T*)pdxLocal.GetPhyAddr(), meanUb, rstdUb, rstdLoUb, gammaUb, pdVarUb, pdMeanUb,
                          cPvUb, cPmUb, rows, cLen, rowStride, twoOverM, oneOverM, static_cast<float>(this->M_));
            this->outQuePdx_.EnQue(pdxLocal);
            pdxLocal = this->outQuePdx_.template DeQue<T>();
            this->CopyOutPdx(pdxLocal, n, mStart, rows, cStart, cLen);
            this->outQuePdx_.FreeTensor(pdxLocal);
            this->inQueX_.FreeTensor(xLocal);
            this->inQueDy_.FreeTensor(dyLocal);
        }
    }
    __aicore__ inline void ProcessMTask(int64_t taskId)
    {
        int64_t n = 0;
        int64_t cStart = 0;
        uint32_t cLen = 0;
        int64_t ncTask = taskId / this->mSplit_;
        uint32_t part = static_cast<uint32_t>(taskId % this->mSplit_);
        this->GetTaskCoords(ncTask, n, cStart, cLen);
        uint32_t partRows = CeilAlign(static_cast<uint32_t>((this->M_ + this->mSplit_ - 1) / this->mSplit_),
                                      GetUbBlockSize() / static_cast<uint32_t>(sizeof(T)));
        uint32_t partStart = part * partRows;
        uint32_t length = static_cast<uint32_t>(this->M_ - partStart);
        length = length < partRows ? length : partRows;
        uint32_t iterations = (length + this->mUbTile_ - 1) / this->mUbTile_;
        uint32_t tail = length - (iterations - 1) * this->mUbTile_;
        uint32_t rowStride = this->RowStrideT(cLen);

        this->LoadTaskParams(n, cStart, cLen);

        __local_mem__ float* meanUb = (__local_mem__ float*)this->meanBuf_.template Get<float>().GetPhyAddr();
        __local_mem__ float* rstdUb = (__local_mem__ float*)this->rstdBuf_.template Get<float>().GetPhyAddr();
        __local_mem__ float* rstdLoUb = (__local_mem__ float*)this->rstdLoBuf_.template Get<float>().GetPhyAddr();
        __local_mem__ float* gammaUb = (__local_mem__ float*)this->gammaBuf_.template Get<float>().GetPhyAddr();
        __local_mem__ float* pdVarUb = (__local_mem__ float*)this->pdVarBuf_.template Get<float>().GetPhyAddr();
        __local_mem__ float* pdMeanUb = (__local_mem__ float*)this->pdMeanBuf_.template Get<float>().GetPhyAddr();
        __local_mem__ float* accDgUb = (__local_mem__ float*)this->accDgammaBuf_.template Get<float>().GetPhyAddr();
        __local_mem__ float* accDbUb = (__local_mem__ float*)this->accDbetaBuf_.template Get<float>().GetPhyAddr();
        __local_mem__ float* cDgUb = (__local_mem__ float*)this->cDgammaBuf_.template Get<float>().GetPhyAddr();
        __local_mem__ float* cDbUb = (__local_mem__ float*)this->cDbetaBuf_.template Get<float>().GetPhyAddr();
        __local_mem__ float* cPvUb = (__local_mem__ float*)this->cPdVarBuf_.template Get<float>().GetPhyAddr();
        __local_mem__ float* cPmUb = (__local_mem__ float*)this->cPdMeanBuf_.template Get<float>().GetPhyAddr();

        // ---- pass1: stream M tiles, fold into UB column accumulators ----
        for (uint32_t it = 0; it < iterations; ++it) {
            uint32_t rows = (it == iterations - 1) ? tail : this->mUbTile_;
            uint32_t mStart = partStart + it * this->mUbTile_;
            LocalTensor<T> xLocal = this->inQueX_.template AllocTensor<T>();
            LocalTensor<T> dyLocal = this->inQueDy_.template AllocTensor<T>();
            this->CopyInTile(this->xGm_, xLocal, n, mStart, rows, cStart, cLen);
            this->CopyInTile(this->dyGm_, dyLocal, n, mStart, rows, cStart, cLen);
            this->inQueX_.EnQue(xLocal);
            this->inQueDy_.EnQue(dyLocal);
            xLocal = this->inQueX_.template DeQue<T>();
            dyLocal = this->inQueDy_.template DeQue<T>();
            Pass1Accumulate<T>((__local_mem__ T*)xLocal.GetPhyAddr(), (__local_mem__ T*)dyLocal.GetPhyAddr(), meanUb,
                               rstdUb, rstdLoUb, gammaUb, pdVarUb, pdMeanUb, accDgUb, accDbUb, cDgUb, cDbUb, cPvUb,
                               cPmUb, rows, cLen, rowStride);
            this->inQueX_.FreeTensor(xLocal);
            this->inQueDy_.FreeTensor(dyLocal);
        }
        uint32_t cAlign = CeilAlign(static_cast<uint32_t>(this->cTile_), VL_FP32);
        uint32_t stride = 4 * cAlign;
        this->SyncVToMte3();
        DataCopyExtParams write{1, static_cast<uint32_t>(cLen * sizeof(float)), 0, 0, 0};
        DataCopyPad(mPartials_[taskId * stride], this->pdVarBuf_.template Get<float>(), write);
        DataCopyPad(mPartials_[taskId * stride + cAlign], this->cPdVarBuf_.template Get<float>(), write);
        DataCopyPad(mPartials_[taskId * stride + 2 * cAlign], this->pdMeanBuf_.template Get<float>(), write);
        DataCopyPad(mPartials_[taskId * stride + 3 * cAlign], this->cPdMeanBuf_.template Get<float>(), write);
        this->SyncMte3ToV();
        // All launched cores have one spatial task and reach this barrier once.
        SyncAll();
        LocalTensor<T> tmp = this->inQueX_.template AllocTensor<T>();
        LocalTensor<float> partial = tmp.template ReinterpretCast<float>();
        ZeroF32((__local_mem__ float*)partial.GetPhyAddr(), this->mSplit_ * stride);
        this->SyncVToMte2();
        DataCopyExtParams read{static_cast<uint16_t>(4 * this->mSplit_), static_cast<uint32_t>(cLen * sizeof(float)),
                               static_cast<uint32_t>((cAlign - cLen) * sizeof(float)),
                               static_cast<uint32_t>((cAlign - CeilAlign(cLen, BLK_B32)) / BLK_B32), 0};
        DataCopyPadExtParams<float> pad{false, 0, 0, 0.0f};
        DataCopyPad(partial, mPartials_[ncTask * this->mSplit_ * stride], read, pad);
        this->inQueX_.EnQue(tmp);
        tmp = this->inQueX_.template DeQue<T>();
        partial = tmp.template ReinterpretCast<float>();
        MergeSpatialPartials((__local_mem__ float*)partial.GetPhyAddr(), static_cast<uint16_t>(this->mSplit_), cLen,
                             cAlign, rstdUb, rstdLoUb, pdVarUb, cPvUb, pdMeanUb, cPmUb, accDgUb, cDgUb, accDbUb, cDbUb);
        PipeBarrier<PIPE_V>();
        this->SyncVToMte2();
        this->inQueX_.FreeTensor(tmp);
        if (part == 0) {
            this->WritePartialOrOutput(n, cStart, cLen);
        }

        // ---- pass2: reload M tiles, write pd_x ----
        float oneOverM = 1.0f / static_cast<float>(this->M_);
        float twoOverM = 2.0f * oneOverM;
        for (uint32_t it = 0; it < iterations; ++it) {
            uint32_t rows = (it == iterations - 1) ? tail : this->mUbTile_;
            uint32_t mStart = partStart + it * this->mUbTile_;
            LocalTensor<T> xLocal = this->inQueX_.template AllocTensor<T>();
            LocalTensor<T> dyLocal = this->inQueDy_.template AllocTensor<T>();
            this->CopyInTile(this->xGm_, xLocal, n, mStart, rows, cStart, cLen);
            this->CopyInTile(this->dyGm_, dyLocal, n, mStart, rows, cStart, cLen);
            this->inQueX_.EnQue(xLocal);
            this->inQueDy_.EnQue(dyLocal);
            xLocal = this->inQueX_.template DeQue<T>();
            dyLocal = this->inQueDy_.template DeQue<T>();
            LocalTensor<T> pdxLocal = this->outQuePdx_.template AllocTensor<T>();
            ComputePdx<T>((__local_mem__ T*)xLocal.GetPhyAddr(), (__local_mem__ T*)dyLocal.GetPhyAddr(),
                          (__local_mem__ T*)pdxLocal.GetPhyAddr(), meanUb, rstdUb, rstdLoUb, gammaUb, pdVarUb, pdMeanUb,
                          cPvUb, cPmUb, rows, cLen, rowStride, twoOverM, oneOverM, static_cast<float>(this->M_));
            this->outQuePdx_.EnQue(pdxLocal);
            pdxLocal = this->outQuePdx_.template DeQue<T>();
            this->CopyOutPdx(pdxLocal, n, mStart, rows, cStart, cLen);
            this->outQuePdx_.FreeTensor(pdxLocal);
            this->inQueX_.FreeTensor(xLocal);
            this->inQueDy_.FreeTensor(dyLocal);
        }
    }

    GlobalTensor<float> mPartials_;
};
} // namespace InstanceNormGrad
#endif // INSTANCE_NORM_GRAD_RECOMPUTE_H
