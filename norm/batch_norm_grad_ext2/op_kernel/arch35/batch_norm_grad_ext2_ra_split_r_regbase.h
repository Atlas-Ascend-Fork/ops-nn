/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file batch_norm_grad_ext2_ra_split_r_regbase.h
 * \brief
 */

#ifndef __BATCH_NORM_GRAD_EXT2_RA_SPLIT_R_REGBASE_H__
#define __BATCH_NORM_GRAD_EXT2_RA_SPLIT_R_REGBASE_H__

#include "kernel_operator.h"
#include "../inc/platform.h"
#include "batch_norm_grad_ext2_common.h"
#include "batch_norm_grad_ext2_comp_sum.h"

namespace BatchNormGradExt2 {
using namespace AscendC;
using namespace BatchNormGradExt2::Comp;

template <typename DY_TYPE, typename WEIGHT_TYPE>
class BatchNormGradExt2RASplitR {
public:
    __aicore__ inline BatchNormGradExt2RASplitR(TPipe* pipe) { pipe_ = pipe; }

    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR x, GM_ADDR mean, GM_ADDR rstd, GM_ADDR gamma, GM_ADDR dx,
                                GM_ADDR dgamma, GM_ADDR dbeta, GM_ADDR workspace,
                                const BatchNormGradExt2RASplitRTilingData* tilingData)
    {
        blockIdx_ = GetBlockIdx();
        tilingData_ = tilingData;
        int64_t offset = blockIdx_ * tilingData_->blockFactor * tilingData_->aDim;
        aFactorAlign_ = tilingData_->aFactorAlign;
        if (blockIdx_ == (tilingData_->usedCoreNum - 1)) {
            currBlockFactor_ = tilingData_->tailBlockFactor;
            // stage2 的 dx 循环必须按"本核实际行数"取参数：末核只有 tailBlockFactor_ 行，
            // 若沿用全局 dxLoopTimes/dxLoopFactor 会按 blockFactor_ 行写，越界到 dx 之外
            // （L1_424：末核基址 63*102*9=57834，却按 102 行写 918 个元素，而 dx 只有 58500）。
            // 下面三项与 tiling 的 dxLastCoreFactor/dxLastCoreTail/dxLastCoreTimes 一一对应。
            dxLoopFactor_ = tilingData_->dxLastCoreFactor;
            dxLoopTail_ = tilingData_->dxLastCoreTail;
            dxLoopTimes_ = tilingData_->dxLastCoreTimes;
        } else {
            currBlockFactor_ = tilingData_->blockFactor;
            dxLoopFactor_ = tilingData_->dxLoopFactor;
            dxLoopTail_ = tilingData_->dxLoopTail;
            dxLoopTimes_ = tilingData_->dxLoopTimes;
        }
        currLoopFactor_ = (tilingData_->rLoopFactor > currBlockFactor_) ? currBlockFactor_ : tilingData_->rLoopFactor;
        mainLoopNum_ = CeilDivU32(static_cast<uint32_t>(currBlockFactor_), static_cast<uint32_t>(currLoopFactor_));
        accBlockNum_ = CeilDivU32(static_cast<uint32_t>(aFactorAlign_), static_cast<uint32_t>(VL_FP32));

        dyGm_.SetGlobalBuffer((__gm__ DY_TYPE*)(dy) + offset);
        xGm_.SetGlobalBuffer((__gm__ DY_TYPE*)(x) + offset);
        dxGm_.SetGlobalBuffer((__gm__ DY_TYPE*)(dx) + offset);
        meanGm_.SetGlobalBuffer((__gm__ float*)(mean));
        rstdGm_.SetGlobalBuffer((__gm__ float*)(rstd));
        gammaGm_.SetGlobalBuffer((__gm__ WEIGHT_TYPE*)(gamma));
        dgammaGm_.SetGlobalBuffer((__gm__ WEIGHT_TYPE*)(dgamma));
        dbetaGm_.SetGlobalBuffer((__gm__ WEIGHT_TYPE*)(dbeta));
        int64_t wsStride = tilingData_->usedCoreNum * tilingData_->aDim;
        dbetaHiWorkSpace_.SetGlobalBuffer((__gm__ float*)(workspace));
        dbetaLoWorkSpace_.SetGlobalBuffer((__gm__ float*)(workspace) + wsStride);
        dgammaHiWorkSpace_.SetGlobalBuffer((__gm__ float*)(workspace) + wsStride * DIGIT_TWO);
        dgammaLoWorkSpace_.SetGlobalBuffer((__gm__ float*)(workspace) + wsStride * DIGIT_THREE);
        // 缩放伴生累加器（2^-80 / 2^-160），只用于主累加器饱和（|Σ| > FLT_MAX）的 lane。
        // fp16 输入的归约不可能饱和（|x*dy| <= 2^32、R <= 2^32、|Σdy| <= 2^48 << FLT_MAX），
        // 伴生累加器恒为初始化值 0 且从不参与结果，故 fp16 实例化既不占用这两片 workspace
        // （host 侧 WORKSPACE_NUM 同步降为 4），也不做任何 UB 读写。
        if constexpr (IsSameType<DY_TYPE, float>::value) {
            dbetaSatWorkSpace_.SetGlobalBuffer((__gm__ float*)(workspace) + wsStride * DIGIT_FOUR);
            dgammaSatWorkSpace_.SetGlobalBuffer((__gm__ float*)(workspace) + wsStride * DIGIT_FIVE);
        }
        // fl32(1/R_exact) 由 host 在 tiling 里算好传入（aicore 函数禁止 double）。
        // 不能现算 fl32(1/fl32(R))：R > 2^24 且不可表示时两者差 (R-fl32(R))/R，
        // 会让整通道的 dscale/R 带同号偏差（见 comp_sum.h）。
        reciprocal_ = tilingData_->reciprocal;
        // dgamma/dbeta 归约的路径选择（只决定 stage0 用哪套实现，stage1/2 一行不改）。
        // r0Dim == 1 由本 tiling key 的 host IsCapable 保证（r0Dim != 1 根本不会进 50000000），
        // 且 tilingData_->rDim 就是精确整数 R = r1Dim * r0Dim = r1Dim。
        useRLaneDd_ = IsSameType<DY_TYPE, float>::value &&
                      EnableRLaneDd(tilingData_->aDim, tilingData_->rDim, tilingData_->usedCoreNum);
        if (useRLaneDd_) {
            ComputeRLaneChunk();
        }
    }

    __aicore__ inline void Process()
    {
        // stage 0: 核内补偿（double-fp32）累加 dbeta/dgamma
        Stage0InitBuffer();
        if (useRLaneDd_) {
            // "通道极少、R 极长"（L1_168）：lane = r 的归约，见 CalcDbetaDgammaInCoreRLane。
            CalcDbetaDgammaInCoreRLane();
        } else {
            CalcDbetaDgammaInCore();
        }
        // stage 1: 核间补偿合并 + 代数化收尾
        SyncAll();
        if (blockIdx_ == 0) {
            Stage1InitBuffer();
            ProcessDbetaDgamma();
        }
        // stage 2: 计算输出
        SyncAll();
        Stage2InitBuffer();
        ProcessDX();
    }

private:
    __aicore__ inline static uint32_t CeilDivU32(uint32_t x, uint32_t y) { return y == 0 ? 0 : (x + y - 1) / y; }

    __aicore__ inline void Stage0InitBuffer()
    {
        if (useRLaneDd_) {
            Stage0InitBufferRLane();
            return;
        }
        int64_t rDimSize = currLoopFactor_ * aFactorAlign_;
        int64_t aDimSize = aFactorAlign_ * sizeof(float);
        pipe_->InitBuffer(dyInQue_, BUFFER_NUM, rDimSize * sizeof(DY_TYPE));
        pipe_->InitBuffer(xInQue_, BUFFER_NUM, rDimSize * sizeof(DY_TYPE));
        pipe_->InitBuffer(meanInQue_, BUFFER_NUM, aDimSize);
        pipe_->InitBuffer(rstdInQue_, BUFFER_NUM, aDimSize);
        // 每个 A 子块两份 hi/lo；dbeta 与 dgamma 各一组。fp16 不需要 sat 伴生对（见 Init），
        // 累加器与落盘缓冲各少两片：6 -> 4 段累加器、3 -> 2 段 dd 缓冲。
        pipe_->InitBuffer(compAccBuf_, COMP_ACC_WORDS_ * accBlockNum_ * VL_FP32 * sizeof(float));
        pipe_->InitBuffer(dbetaWsOutQue_, BUFFER_NUM, DD_TENSOR_SLICES_ * aDimSize);
        pipe_->InitBuffer(dgammaWsOutQue_, BUFFER_NUM, DD_TENSOR_SLICES_ * aDimSize);
    }

    __aicore__ inline __local_mem__ float* dBetaHiAcc()
    {
        return (__local_mem__ float*)compAccBuf_.Get<float>().GetPhyAddr();
    }
    __aicore__ inline __local_mem__ float* dBetaLoAcc() { return dBetaHiAcc() + accBlockNum_ * VL_FP32; }
    __aicore__ inline __local_mem__ float* dGammaHiAcc() { return dBetaHiAcc() + DIGIT_TWO * accBlockNum_ * VL_FP32; }
    __aicore__ inline __local_mem__ float* dGammaLoAcc() { return dBetaHiAcc() + DIGIT_THREE * accBlockNum_ * VL_FP32; }
    // fp16 不分配 sat 段（见 Stage0InitBuffer），这里回落到基址：所有使用点都在
    // `if constexpr (IsSameType<DY_TYPE, float>::value)` 内，指针永不解引用。
    __aicore__ inline __local_mem__ float* dBetaSatAcc()
    {
        return IsSameType<DY_TYPE, float>::value ? dBetaHiAcc() + 4 * accBlockNum_ * VL_FP32 : dBetaHiAcc();
    }
    __aicore__ inline __local_mem__ float* dGammaSatAcc()
    {
        return IsSameType<DY_TYPE, float>::value ? dBetaHiAcc() + 5 * accBlockNum_ * VL_FP32 : dBetaHiAcc();
    }

    __aicore__ inline void InitCompAcc()
    {
        __local_mem__ float* base = dBetaHiAcc();
        uint32_t total = COMP_ACC_WORDS_ * accBlockNum_ * VL_FP32;
        __VEC_SCOPE__
        {
            RegTensor<float> zero;
            MaskReg all = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            MicroAPI::Duplicate(zero, 0.0f, all);
            for (uint16_t i = 0; i < static_cast<uint16_t>(total / VL_FP32); ++i) {
                MicroAPI::DataCopy(base + i * VL_FP32, zero, all);
            }
        }
    }

    __aicore__ inline void CalcDbetaDgammaInCore()
    {
        for (uint32_t idx = 0; idx < tilingData_->aLoopTimes; idx++) {
            int64_t aLength = (idx == tilingData_->aLoopTimes - 1) ? tilingData_->aFactorTail : tilingData_->aFactor;
            int64_t baseOffset = idx * tilingData_->aFactor;
            dbetaWsTensor_ = dbetaWsOutQue_.AllocTensor<float>();
            dgammaWsTensor_ = dgammaWsOutQue_.AllocTensor<float>();
            LoadMeanRstdToUb(baseOffset, aLength);
            meanTensor_ = meanInQue_.template DeQue<float>();
            rstdTensor_ = rstdInQue_.template DeQue<float>();
            InitCompAcc();
            AccumulateAllBlocks(baseOffset, aLength);
            meanInQue_.FreeTensor(meanTensor_);
            rstdInQue_.FreeTensor(rstdTensor_);
            // 把 dd 累加器搬到 UB 输出缓冲（hi 在前，lo 在后）
            StoreAccToTensor(dbetaWsTensor_, aLength, dBetaHiAcc(), dBetaLoAcc(), dBetaSatAcc());
            StoreAccToTensor(dgammaWsTensor_, aLength, dGammaHiAcc(), dGammaLoAcc(), dGammaSatAcc());
            dbetaWsOutQue_.EnQue(dbetaWsTensor_);
            dgammaWsOutQue_.EnQue(dgammaWsTensor_);
            int64_t wsOffset = baseOffset + blockIdx_ * tilingData_->aDim;
            StoreDdToWs(wsOffset, aLength);
        }
    }

    __aicore__ inline void StoreAccToTensor(const LocalTensor<float>& dst, int64_t aLength, __local_mem__ float* hiAddr,
                                            __local_mem__ float* loAddr, __local_mem__ float* satAddr)
    {
        __local_mem__ float* out = (__local_mem__ float*)dst.GetPhyAddr();
        __local_mem__ float* outLo = out + aFactorAlign_;
        __local_mem__ float* outSat = out + DIGIT_TWO * aFactorAlign_;
        uint16_t outerLoopTimes = CeilDiv(aLength, VL_FP32);
        __VEC_SCOPE__
        {
            RegTensor<float> hi, lo, satReg;
            MaskReg mask;
            uint32_t count = aLength;
            for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                mask = MicroAPI::UpdateMask<float>(count);
                MicroAPI::DataCopy(hi, hiAddr + i * VL_FP32);
                MicroAPI::DataCopy(lo, loAddr + i * VL_FP32);
                MicroAPI::DataCopy(out + i * VL_FP32, hi, mask);
                MicroAPI::DataCopy(outLo + i * VL_FP32, lo, mask);
                // fp16 没有 sat 伴生片：既无源可读，目标缓冲也只有 2 段（见 DD_TENSOR_SLICES_）
                if constexpr (NEED_SAT_COMPANION_) {
                    MicroAPI::DataCopy(satReg, satAddr + i * VL_FP32);
                    MicroAPI::DataCopy(outSat + i * VL_FP32, satReg, mask);
                }
            }
        }
    }

    __aicore__ inline void AccumulateAllBlocks(int64_t baseOffset, int64_t aLength)
    {
        for (uint32_t loopIdx = 0; loopIdx < mainLoopNum_; ++loopIdx) {
            int64_t rLength = (loopIdx == mainLoopNum_ - 1) ? (currBlockFactor_ - loopIdx * currLoopFactor_) :
                                                              currLoopFactor_;
            int64_t blockOffset = baseOffset + loopIdx * currLoopFactor_ * tilingData_->aDim;
            LoadDyXToUb(blockOffset, rLength, aLength, aFactorAlign_, tilingData_->aDim);
            LocalTensor<DY_TYPE> dyTensor = dyInQue_.DeQue<DY_TYPE>();
            LocalTensor<DY_TYPE> xTensor = xInQue_.DeQue<DY_TYPE>();
            AccumulateBlock(rLength, aLength, dyTensor, xTensor);
            dyInQue_.FreeTensor(dyTensor);
            xInQue_.FreeTensor(xTensor);
        }
    }

    __aicore__ inline void AccumulateBlock(const int64_t rLength, const int64_t aLength,
                                           const LocalTensor<DY_TYPE> dyTensor, const LocalTensor<DY_TYPE> xTensor)
    {
        uint16_t outerLoopTimes = CeilDiv(aLength, VL_FP32);
        uint16_t innerLoopTimes = rLength;
        __local_mem__ DY_TYPE* xAddr = (__local_mem__ DY_TYPE*)xTensor.GetPhyAddr();
        __local_mem__ DY_TYPE* dyAddr = (__local_mem__ DY_TYPE*)dyTensor.GetPhyAddr();
        __local_mem__ float* dbHi = dBetaHiAcc();
        __local_mem__ float* dbLo = dBetaLoAcc();
        __local_mem__ float* dgHi = dGammaHiAcc();
        __local_mem__ float* dgLo = dGammaLoAcc();
        __local_mem__ float* dbSat = dBetaSatAcc();
        __local_mem__ float* dgSat = dGammaSatAcc();

        __VEC_SCOPE__
        {
            MaskReg pMask;
            uint32_t count = aLength;
            RegTensor<float> xReg, dyReg, dBetaHi, dBetaLo, dGammaHi, dGammaLo, prodHi, prodLo;
            RegTensor<float> dBetaSatReg, dGammaSatReg;
            for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                pMask = MicroAPI::UpdateMask<float>(count);
                uint32_t accOffset = i * VL_FP32;
                MicroAPI::DataCopy(dBetaHi, dbHi + accOffset);
                MicroAPI::DataCopy(dBetaLo, dbLo + accOffset);
                MicroAPI::DataCopy(dGammaHi, dgHi + accOffset);
                MicroAPI::DataCopy(dGammaLo, dgLo + accOffset);
                if constexpr (NEED_SAT_COMPANION_) {
                    MicroAPI::DataCopy(dBetaSatReg, dbSat + accOffset);
                    MicroAPI::DataCopy(dGammaSatReg, dgSat + accOffset);
                }
                for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                    int32_t offset = i * VL_FP32 + j * aFactorAlign_;
                    LoadOneTensor<DY_TYPE>(xAddr, xReg, pMask, offset);
                    LoadOneTensor<DY_TYPE>(dyAddr, dyReg, pMask, offset);
                    CompAdd<DY_TYPE>(dBetaHi, dBetaLo, dyReg, pMask);
                    if constexpr (IsSameType<DY_TYPE, float>::value) {
                        Comp::CompAddProduct<DY_TYPE>(dGammaHi, dGammaLo, xReg, dyReg, pMask);
                        // 缩放伴生累加：只有 fp32 输入的归约可能饱和
                        Comp::CompAddScaled(dBetaSatReg, dGammaSatReg, xReg, dyReg, pMask);
                    } else {
                        MicroAPI::Mul<float, MicroAPI::MaskMergeMode::ZEROING>(prodHi, xReg, dyReg, pMask);
                        CompAdd<DY_TYPE>(dGammaHi, dGammaLo, prodHi, pMask);
                    }
                }
                MicroAPI::DataCopy(dbHi + accOffset, dBetaHi, pMask);
                MicroAPI::DataCopy(dbLo + accOffset, dBetaLo, pMask);
                MicroAPI::DataCopy(dgHi + accOffset, dGammaHi, pMask);
                MicroAPI::DataCopy(dgLo + accOffset, dGammaLo, pMask);
                if constexpr (NEED_SAT_COMPANION_) {
                    MicroAPI::DataCopy(dbSat + accOffset, dBetaSatReg, pMask);
                    MicroAPI::DataCopy(dgSat + accOffset, dGammaSatReg, pMask);
                }
            }
        }
    }

    // =============================================================================================
    // stage0（lane = r）：只给"通道极少、R 极长"的形状用（L1_168：NHWC (5758,84,3,3)、fp32、
    // is_training=true，融合后 r1 = 1,451,016 / a = 3 / r0 = 1；走 50000000）。
    //
    // 为什么需要：旧 AccumulateBlock 把 lane 当通道用，一条 64-lane 向量只有 aLength 条有效，
    // a = 3 时是 4.7%，却要对 20153 行 × 3 通道逐行跑一遍 63 条指令的补偿链。msprof：588.8us、
    // aiv_vec_ratio = 0.951、mte2 0.208 —— 纯向量受限，且换 fp32 短链 dx 之后剩下的 ~550us
    // 全在 stage0 + stage1。
    //
    // 新路径把 r 放进 lane：转置搬运后 UB 是 [a][rChunk]（通道主序、r 连续），一条 64-lane 向量
    // 吃 64 个 r 元素，通道退化成 lane 内串行循环（a = 3 只有 3 趟），每元素指令数从
    // ~21（63 条 / 3 个有效元素）降到 ~1，同为 fp32 时约 21×。
    //
    // 结构与数值口径直接搬 batch_norm_grad_ext2_infer.h 的
    // BatchNormGradExt2InferDgammaDbetaSplitR0（真机已验证）：
    //   * AccumulateRows 逐通道用 Comp::CompAdd / CompAddProduct（双 fp32 补偿）累加；
    //   * CompReduceLanes 把 64-lane 归约到 lane0 的 4 个字；
    //   * partial 落 workspace [word][core][channel]，SyncAll 后 0 号核用 CompAddPair /
    //     CompFinalizeDgammaDbeta finalize（stage1 的 FinishDbeta / FinishDgamma 原样复用）。
    // workspace 布局与旧路径逐字相同（6 段 hi/lo/sat × usedCoreNum × aDim，见 host 的
    // WORKSPACE_NUM），所以 host 的 GetWorkspaceSize / tilingKey / stage1 都不需要改。
    //
    // 门控（与 host: batch_norm_grad_ext2_tiling_ra_split_r.cpp 的 EnableRLaneDd 完全一致）：
    //   aDim <= 8 && r0Dim == 1 && r1Dim >= 65536 && aDim * r1Dim >= 4 * usedCoreNum
    // r0Dim == 1 由本 tiling key 的 host IsCapable 保证；usedCoreNum 在 r1 >= 65536 时恰等于
    // host 的 coreNum（blockFactor = ceil(r1/coreNum) >> 64），所以两边判据逐字等价。
    // a >= 4 / fp16 / 其余形状一律保持旧路径（逐位不变）。
    // =============================================================================================
    __aicore__ inline static bool EnableRLaneDd(int64_t aDimV, int64_t r1DimV, int64_t usedCoreNumV)
    {
        // aDimV >= 2：a==1 的形状虽然也满足"通道极少、R 极长"，但它的 dbeta/dgamma 只有 1 个
        // 通道、整条 R 的求和最容易在边界（饱和/非有限）上体现差异 —— 实测
        // L1_rangebound_highpre_341（NCDHW 31580641x1x1x1x1、fp16）在 lane=r 归约下 dgamma 报
        // "NaN/Inf mismatch"，而旧路径通过。故 a==1 一律保持旧路径（性能上 a==1 只有一个通道，
        // 旧路径本来就只开 1 个核，不额外受益）。
        return (aDimV >= 2) && (aDimV <= kRLaneMaxADim) && (r1DimV >= kRLaneMinR1) &&
               (aDimV * r1DimV >= kRLaneCoreFactor * usedCoreNumV);
    }

    __aicore__ inline void ComputeRLaneChunk()
    {
        // UB 预算固定 128KB：dy/x 各双缓冲（2 张量 × 2 缓冲 × aDim × chunk × sizeof(DY_TYPE)）。
        // 对 256KB UB 余量充足（stage0 其余缓冲 < 15KB）；stage1/stage2 前有 pipe_->Reset()，
        // 不会叠加。chunk 取整到整向量：末段的 LoadOneTensor 是无掩码整向量读，
        // 必须保证 [rLength, chunk) 这段"垃圾 lane"也落在缓冲区内（结果被 pMask 掩掉）。
        int64_t elemBudget = kRLaneTileBudgetBytes / static_cast<int64_t>(2 * 2 * sizeof(DY_TYPE));
        int64_t chunk = elemBudget / tilingData_->aDim;
        chunk = chunk / static_cast<int64_t>(VL_FP32) * static_cast<int64_t>(VL_FP32);
        if (chunk > kRLaneChunkCap) {
            chunk = kRLaneChunkCap;
        }
        if (chunk < static_cast<int64_t>(VL_FP32)) {
            chunk = static_cast<int64_t>(VL_FP32);
        }
        rLaneChunk_ = chunk;
    }

    __aicore__ inline void Stage0InitBufferRLane()
    {
        const int64_t tileBytes = static_cast<int64_t>(tilingData_->aDim) * rLaneChunk_ * sizeof(DY_TYPE);
        pipe_->InitBuffer(dyInQue_, BUFFER_NUM, tileBytes);
        pipe_->InitBuffer(xInQue_, BUFFER_NUM, tileBytes);
        // 持久 lane 累加器：每通道 6 段（dbeta hi/lo/sat、dgamma hi/lo/sat），aDim <= 8 -> <= 12KB
        const int64_t accBytes = static_cast<int64_t>(COMP_ACC_WORDS_ * tilingData_->aDim) * VL_FP32 * sizeof(float);
        pipe_->InitBuffer(compAccBuf_, accBytes);
        const int64_t aDimSize = aFactorAlign_ * sizeof(float);
        pipe_->InitBuffer(dbetaWsOutQue_, BUFFER_NUM, DD_TENSOR_SLICES_ * aDimSize);
        pipe_->InitBuffer(dgammaWsOutQue_, BUFFER_NUM, DD_TENSOR_SLICES_ * aDimSize);
    }

    // lane 累加器布局：[word][channel][lane]，word 0..5 = dbetaHi/Lo/Sat、dgammaHi/Lo/Sat。
    // 只在 stage0 内使用；与旧路径的 [word][aBlock][lane]（lane = 通道）不共用布局，
    // 但两者最终都落成同样的 workspace [word][core][channel]。
    __aicore__ inline __local_mem__ float* RLaneAccAddr(uint32_t word)
    {
        return (__local_mem__ float*)compAccBuf_.Get<float>().GetPhyAddr() +
               static_cast<uint32_t>(word * static_cast<uint32_t>(tilingData_->aDim) * VL_FP32);
    }

    __aicore__ inline void InitRLaneAcc()
    {
        __local_mem__ float* base = RLaneAccAddr(0);
        uint32_t total = static_cast<uint32_t>(COMP_ACC_WORDS_ * tilingData_->aDim) * VL_FP32;
        __VEC_SCOPE__
        {
            RegTensor<float> zero;
            MaskReg all = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            MicroAPI::Duplicate(zero, 0.0f, all);
            for (uint16_t i = 0; i < static_cast<uint16_t>(total / VL_FP32); ++i) {
                MicroAPI::DataCopy(base + i * VL_FP32, zero, all);
            }
        }
    }

    __aicore__ inline void CalcDbetaDgammaInCoreRLane()
    {
        if constexpr (IsSameType<DY_TYPE, float>::value) {
            for (uint32_t idx = 0; idx < tilingData_->aLoopTimes; idx++) {
                // 门控保证 aFactorAlign_ (= 8) >= aDim -> aLoopTimes == 1、aLength == aDim；
                // 仍按 tiling 的通用参数取，避免以后门控放宽时静默错位。
                const int64_t aLength = (idx == tilingData_->aLoopTimes - 1) ? tilingData_->aFactorTail :
                                                                               tilingData_->aFactor;
                const int64_t baseOffset = static_cast<int64_t>(idx) * tilingData_->aFactor;
                dbetaWsTensor_ = dbetaWsOutQue_.AllocTensor<float>();
                dgammaWsTensor_ = dgammaWsOutQue_.AllocTensor<float>();
                InitRLaneAcc();
                AccumulateRLaneBlocks(baseOffset, aLength);
                StoreRLaneAccToOut(dbetaWsTensor_, aLength, false);
                StoreRLaneAccToOut(dgammaWsTensor_, aLength, true);
                dbetaWsOutQue_.EnQue(dbetaWsTensor_);
                dgammaWsOutQue_.EnQue(dgammaWsTensor_);
                const int64_t wsOffset = baseOffset + blockIdx_ * tilingData_->aDim;
                StoreDdToWs(wsOffset, aLength);
            }
        }
    }

    __aicore__ inline void AccumulateRLaneBlocks(const int64_t baseOffset, const int64_t aLength)
    {
        // 本核负责的 r 段 = [0, currBlockFactor_)：Init 里 dyGm_/xGm_ 的基址已经加过
        // blockIdx_ * blockFactor * aDim，这里只需再叠 a 子块偏移（r0 == 1 时恒为 0）。
        for (int64_t rStart = 0; rStart < currBlockFactor_; rStart += rLaneChunk_) {
            int64_t rLength = currBlockFactor_ - rStart;
            if (rLength > rLaneChunk_) {
                rLength = rLaneChunk_;
            }
            LoadRLaneTile(baseOffset + rStart * tilingData_->aDim, rLength, aLength);
            LocalTensor<DY_TYPE> dyTensor = dyInQue_.DeQue<DY_TYPE>();
            LocalTensor<DY_TYPE> xTensor = xInQue_.DeQue<DY_TYPE>();
            AccumulateRLaneTile(rLength, dyTensor, xTensor);
            dyInQue_.FreeTensor(dyTensor);
            xInQue_.FreeTensor(xTensor);
        }
    }

    // GM [r][a] -> UB [a][rChunk]。与 infer 的 channel-last / key 1200 同一调用形式
    // （CopyInTransposeTile，NDDMA 二维 loop mode，已在真机验证）：
    //   dst[c * rLaneChunk_ + r] == src[r * aDim + c]，rLaneChunk_ 是 64 的倍数（32B 对齐）。
    __aicore__ inline void LoadRLaneTile(const int64_t gmOffset, const int64_t rLength, const int64_t aLength)
    {
        LocalTensor<DY_TYPE> dyTensor = dyInQue_.AllocTensor<DY_TYPE>();
        CopyInTransposeTile<DY_TYPE>(dyTensor, dyGm_[gmOffset], rLength, aLength, aLength, rLaneChunk_);
        dyInQue_.EnQue(dyTensor);

        LocalTensor<DY_TYPE> xTensor = xInQue_.AllocTensor<DY_TYPE>();
        CopyInTransposeTile<DY_TYPE>(xTensor, xGm_[gmOffset], rLength, aLength, aLength, rLaneChunk_);
        xInQue_.EnQue(xTensor);
    }

    // 一个 r-tile：[aDim][rChunk] 里逐通道把 r 方向累加进持久 lane 累加器（lane = r%64）。
    // 每条 lane 在每个 tile 里加 rChunk/64 个元素、跨 tile 持久；整核下来一条 lane 串行加
    // currBlockFactor/64 ≈ 315 个元素（旧路径是同一条 lane 串行加 20153 个），双 fp32 的
    // lo 字漂移反而更小。
    __aicore__ inline void AccumulateRLaneTile(const int64_t rLength, const LocalTensor<DY_TYPE>& dyTensor,
                                               const LocalTensor<DY_TYPE>& xTensor)
    {
        const uint16_t aLen = static_cast<uint16_t>(tilingData_->aDim);
        const uint16_t rLoopTimes = static_cast<uint16_t>(CeilDivU32(static_cast<uint32_t>(rLength), VL_FP32));
        __local_mem__ DY_TYPE* dyAddr = (__local_mem__ DY_TYPE*)dyTensor.GetPhyAddr();
        __local_mem__ DY_TYPE* xAddr = (__local_mem__ DY_TYPE*)xTensor.GetPhyAddr();
        __local_mem__ float* dbHi = RLaneAccAddr(0);
        __local_mem__ float* dbLo = RLaneAccAddr(1);
        __local_mem__ float* dgHi = RLaneAccAddr(2);
        __local_mem__ float* dgLo = RLaneAccAddr(3);
        __local_mem__ float* dbSat = RLaneAccAddr(4);
        __local_mem__ float* dgSat = RLaneAccAddr(5);

        __VEC_SCOPE__
        {
            MaskReg all = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            MaskReg pMask;
            RegTensor<float> dyReg, xReg, s0Hi, s0Lo, s1Hi, s1Lo, satS0, satS1;
            for (uint16_t c = 0; c < aLen; ++c) {
                const uint32_t cOff = static_cast<uint32_t>(c) * static_cast<uint32_t>(rLaneChunk_);
                const uint32_t accOff = static_cast<uint32_t>(c) * VL_FP32;
                MicroAPI::DataCopy(s0Hi, dbHi + accOff);
                MicroAPI::DataCopy(s0Lo, dbLo + accOff);
                MicroAPI::DataCopy(s1Hi, dgHi + accOff);
                MicroAPI::DataCopy(s1Lo, dgLo + accOff);
                MicroAPI::DataCopy(satS0, dbSat + accOff);
                MicroAPI::DataCopy(satS1, dgSat + accOff);
                uint32_t count = static_cast<uint32_t>(rLength);
                for (uint16_t j = 0; j < rLoopTimes; ++j) {
                    pMask = MicroAPI::UpdateMask<float>(count);
                    const uint32_t offset = cOff + static_cast<uint32_t>(j) * VL_FP32;
                    LoadOneTensor<DY_TYPE>(dyAddr, dyReg, pMask, offset);
                    CompAdd<DY_TYPE>(s0Hi, s0Lo, dyReg, pMask);
                    LoadOneTensor<DY_TYPE>(xAddr, xReg, pMask, offset);
                    Comp::CompAddProduct<DY_TYPE>(s1Hi, s1Lo, xReg, dyReg, pMask);
                    // 缩放伴生累加（2^-80 / 2^-160），只给主累加器饱和（|Σ| > FLT_MAX）的 lane
                    // 恢复量级用；与旧路径同一函数、同一元素级口径，stage1 的 Sat 收尾原样复用。
                    Comp::CompAddScaled(satS0, satS1, xReg, dyReg, pMask);
                }
                MicroAPI::DataCopy(dbHi + accOff, s0Hi, all);
                MicroAPI::DataCopy(dbLo + accOff, s0Lo, all);
                MicroAPI::DataCopy(dgHi + accOff, s1Hi, all);
                MicroAPI::DataCopy(dgLo + accOff, s1Lo, all);
                MicroAPI::DataCopy(dbSat + accOff, satS0, all);
                MicroAPI::DataCopy(dgSat + accOff, satS1, all);
            }
        }
    }

    // 64-lane 累加器 -> 该通道 lane0 的 hi/lo/sat，写进 stage0 的 dd 落盘缓冲
    // （布局 [hi][lo][sat]，跨距 aFactorAlign_，与旧路径 StoreAccToTensor / StoreDdToWs 一致）。
    //
    // 拆成两个 __VEC_SCOPE__：CompReduceLanes 内部要 ~11 个 RegTensor，和 h/l 叠在一起就是
    // 十几个；本文件历史上因为一次驻留太多 RegTensor 触发过 scbzi 立即数 [-512,511] 越界
    // （见 rar_split_core_r0 / RAFULLLOAD 的同类注释），所以主字与 sat 字分开归约，
    // 每段只留 2 个外层寄存器。
    __aicore__ inline void StoreRLaneAccToOut(const LocalTensor<float>& dst, const int64_t aLength, bool isDgamma)
    {
        __local_mem__ float* hi = RLaneAccAddr(isDgamma ? 2 : 0);
        __local_mem__ float* lo = RLaneAccAddr(isDgamma ? 3 : 1);
        __local_mem__ float* sat = RLaneAccAddr(isDgamma ? 5 : 4);
        __local_mem__ float* out = (__local_mem__ float*)dst.GetPhyAddr();
        const uint16_t aLen = static_cast<uint16_t>(aLength);
        // 门控下 currBlockFactor >= 911 > 64，64 条 lane 全部收过数据，归约宽度就是整向量。
        const uint32_t laneCount = Comp::CompLaneBound(currBlockFactor_);
        const uint32_t aPad = static_cast<uint32_t>(aFactorAlign_);

        __VEC_SCOPE__
        {
            MaskReg all = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            MaskReg one = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
            RegTensor<float> h, l;
            for (uint16_t c = 0; c < aLen; ++c) {
                const uint32_t accOff = static_cast<uint32_t>(c) * VL_FP32;
                MicroAPI::DataCopy(h, hi + accOff);
                MicroAPI::DataCopy(l, lo + accOff);
                Comp::CompReduceLanes(h, l, all, laneCount);
                MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(out + c, h, one);
                MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(out + aPad + c, l, one);
            }
        }
        __VEC_SCOPE__
        {
            MaskReg all = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            MaskReg one = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::VL1>();
            RegTensor<float> h, l;
            for (uint16_t c = 0; c < aLen; ++c) {
                const uint32_t accOff = static_cast<uint32_t>(c) * VL_FP32;
                // sat 伴生：旧路径 lane = 通道、从不做 lane 间归约；新路径必须归到 lane0。
                // sat 只在主累加器饱和时用来恢复量级，用同一棵 TwoSum 树、零低字归约即可
                // （有限 lane 不受影响：stage1 的 CompRoundSat / …Sat 只在主字非有限时选它）。
                MicroAPI::DataCopy(h, sat + accOff);
                MicroAPI::Duplicate(l, 0.0f, all);
                Comp::CompReduceLanes(h, l, all, laneCount);
                MicroAPI::DataCopy<float, MicroAPI::StoreDist::DIST_FIRST_ELEMENT_B32>(
                    out + static_cast<uint32_t>(DIGIT_TWO) * aPad + c, h, one);
            }
        }
    }

    // stage 1
    __aicore__ inline void Stage1InitBuffer()
    {
        pipe_->Reset();
        int64_t coreNum = tilingData_->usedCoreNum;
        int64_t aDimSize = aFactorAlign_ * sizeof(float);
        // 每次只装一组 hi/lo（两片），避免 4 片同时驻留 UB。
        // 已知良性越读（记录，不在本轮修改）：FinishDbeta/FinishDgamma 的整向量 DataCopy 在
        // aFactorAlign_ 不是 VL_FP32 整数倍时，最后一行会读越 sat 片最多 56 个 float；纯读、
        // 且后续所有运算都受 pMask 约束，结果不受影响。未做尾对齐：该缓冲区不在 host 的 UB
        // 账本内（host 只校验 stage0/stage2 的主缓冲），扩容即"未记账的 UB 增长"，本轮只能
        // 编译验证，无法评估风险；若后续出现 UB 越界告警，再改为 VL 对齐并补账。
        // tile 保持 3 段：FinishDbeta/FinishDgamma 的整向量 DataCopy 不按 pMask 截断，会从 lo 片
        // 起点按 VL_FP32 条 lane 整块读（纯读、结果受 pMask 约束）。第三段能"兜住"这次越读只是
        // **有条件**成立：需要 (usedCoreNum + 1) * aFactorAlign_ >= VL_FP32，即 lo 片之后本缓冲
        // 至少还够一个整向量的 lane；不满足时（例如 usedCoreNum = 1、aFactorAlign_ = 8，整个
        // tile 只有 24 个 float）越读会落到本缓冲之后的 UB 上——仍然是纯读，且后续所有运算都受
        // pMask 约束，结果不受影响，只是第三段并不能把它限制在缓冲内。
        // fp16 不再搬入 sat 片（LoadDdPairFromWs 跳过），第三段只作越读余量。
        pipe_->InitBuffer(wsInQue_, 1, 3 * coreNum * aFactorAlign_ * sizeof(float));
        // fp16 只写/读 hi、lo 两段，accBuf_ 相应由 3 段裁到 2 段。
        pipe_->InitBuffer(accBuf_, DD_TENSOR_SLICES_ * aDimSize);
        pipe_->InitBuffer(meanInQue_, BUFFER_NUM, aDimSize);
        pipe_->InitBuffer(rstdInQue_, BUFFER_NUM, aDimSize);
        pipe_->InitBuffer(dbetaWsOutQue_, BUFFER_NUM, aDimSize);
        pipe_->InitBuffer(dgammaWsOutQue_, BUFFER_NUM, aDimSize);
        pipe_->InitBuffer(dbetaOutQue_, BUFFER_NUM, aDimSize);
        pipe_->InitBuffer(dgammaOutQue_, BUFFER_NUM, aDimSize);
    }

    __aicore__ inline void LoadDdPairFromWs(const int64_t offset, const int64_t rowSize, const uint32_t colSize,
                                            const GlobalTensor<float>& hiWs, const GlobalTensor<float>& loWs,
                                            const GlobalTensor<float>& satWs, const LocalTensor<float>& tile)
    {
        DataCopyExtParams copyParams;
        copyParams.blockCount = rowSize;
        copyParams.blockLen = colSize * sizeof(float);
        copyParams.srcStride = (tilingData_->aDim - static_cast<int64_t>(colSize)) * sizeof(float);
        copyParams.dstStride = (aFactorAlign_ - static_cast<int64_t>(colSize)) * sizeof(float) / BLOCK_SIZE;
        DataCopyPadExtParams<float> padParam{false, 0, 0, 0};
        int64_t coreNum = tilingData_->usedCoreNum;
        DataCopyPad<float, PaddingMode::Normal>(tile, hiWs[offset], copyParams, padParam);
        DataCopyPad<float, PaddingMode::Normal>(tile[coreNum * aFactorAlign_], loWs[offset], copyParams, padParam);
        // fp16 不搬 sat 片（host 只保留 4 区 workspace，内核也没有 sat 累加）
        if constexpr (NEED_SAT_COMPANION_) {
            DataCopyPad<float, PaddingMode::Normal>(tile[DIGIT_TWO * coreNum * aFactorAlign_], satWs[offset],
                                                    copyParams, padParam);
        }
    }

    __aicore__ inline void ProcessDbetaDgamma()
    {
        for (int64_t i = 0; i < tilingData_->aLoopTimes; i++) {
            int64_t baseOffset = i * tilingData_->aFactor;
            int64_t aLength = (i == tilingData_->aLoopTimes - 1) ? tilingData_->aFactorTail : tilingData_->aFactor;
            LoadMeanRstdToUb(baseOffset, aLength);
            meanTensor_ = meanInQue_.template DeQue<float>();
            rstdTensor_ = rstdInQue_.template DeQue<float>();
            LocalTensor<float> dbetaTmpTensor = dbetaWsOutQue_.template AllocTensor<float>();
            LocalTensor<float> dgammaTmpTensor = dgammaWsOutQue_.template AllocTensor<float>();

            // S0 = sum(dy)：核间 dd 合并后直接舍入成 dbeta，并把 dd 收尾状态留给 dgamma 使用
            LocalTensor<float> tile = wsInQue_.template AllocTensor<float>();
            LoadDdPairFromWs(baseOffset, tilingData_->usedCoreNum, aLength, dbetaHiWorkSpace_, dbetaLoWorkSpace_,
                             dbetaSatWorkSpace_, tile);
            wsInQue_.EnQue(tile);
            LocalTensor<float> tileLocal = wsInQue_.template DeQue<float>();
            FinishDbeta(tileLocal, aLength, dbetaTmpTensor);
            wsInQue_.FreeTensor(tileLocal);

            // S1 = sum(x*dy)：核间 dd 合并后与 mean/rstd 做 dd 收尾
            LocalTensor<float> tileDg = wsInQue_.template AllocTensor<float>();
            LoadDdPairFromWs(baseOffset, tilingData_->usedCoreNum, aLength, dgammaHiWorkSpace_, dgammaLoWorkSpace_,
                             dgammaSatWorkSpace_, tileDg);
            wsInQue_.EnQue(tileDg);
            LocalTensor<float> tileDgLocal = wsInQue_.template DeQue<float>();
            FinishDgamma(tileDgLocal, meanTensor_, rstdTensor_, aLength, dgammaTmpTensor);
            wsInQue_.FreeTensor(tileDgLocal);

            meanInQue_.FreeTensor(meanTensor_);
            rstdInQue_.FreeTensor(rstdTensor_);

            LocalTensor<WEIGHT_TYPE> dbetaOutTensor = dbetaOutQue_.template AllocTensor<WEIGHT_TYPE>();
            LocalTensor<WEIGHT_TYPE> dgammaOutTensor = dgammaOutQue_.template AllocTensor<WEIGHT_TYPE>();
            if constexpr (IsSameType<WEIGHT_TYPE, float>::value) {
                DataCopy(dbetaOutTensor, dbetaTmpTensor, aFactorAlign_);
                DataCopy(dgammaOutTensor, dgammaTmpTensor, aFactorAlign_);
            } else {
                DbetaDgammaTypeConvers(aLength, dbetaTmpTensor, dgammaTmpTensor, dbetaOutTensor, dgammaOutTensor);
            }
            dbetaWsOutQue_.EnQue(dbetaTmpTensor);
            dgammaWsOutQue_.EnQue(dgammaTmpTensor);
            // 保存 fp32 结果到 workspace，供 stage2 计算 dx
            StoreFinalToWs(baseOffset, aLength);
            dbetaOutQue_.EnQue(dbetaOutTensor);
            dgammaOutQue_.EnQue(dgammaOutTensor);
            StoreDbetaDgammaToGM(baseOffset, aLength);
        }
    }

    __aicore__ inline void FinishDbeta(const LocalTensor<float>& tile, const int64_t aLength,
                                       const LocalTensor<float>& dbetaOut)
    {
        int64_t coreNum = tilingData_->usedCoreNum;
        int64_t tileStride = coreNum * aFactorAlign_;
        __local_mem__ float* hiAddr = (__local_mem__ float*)tile.GetPhyAddr();
        __local_mem__ float* loAddr = hiAddr + tileStride;
        __local_mem__ float* satAddr = hiAddr + DIGIT_TWO * tileStride;
        __local_mem__ float* outAddr = (__local_mem__ float*)dbetaOut.GetPhyAddr();
        __local_mem__ float* accAddr = (__local_mem__ float*)accBuf_.Get<float>().GetPhyAddr();
        uint16_t outerLoopTimes = CeilDiv(aLength, VL_FP32);

        __VEC_SCOPE__
        {
            MaskReg pMask;
            uint32_t count = aLength;
            RegTensor<float> accHi, accLo, hiReg, loReg, res, accSat;
            for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                pMask = MicroAPI::UpdateMask<float>(count);
                uint32_t laneOffset = i * VL_FP32;
                MicroAPI::Duplicate(accHi, 0.0f, pMask);
                MicroAPI::Duplicate(accLo, 0.0f, pMask);
                MicroAPI::Duplicate(accSat, 0.0f, pMask);
                for (uint16_t c = 0; c < static_cast<uint16_t>(coreNum); ++c) {
                    uint32_t rowOffset = c * aFactorAlign_ + laneOffset;
                    MicroAPI::DataCopy(hiReg, hiAddr + rowOffset);
                    MicroAPI::DataCopy(loReg, loAddr + rowOffset);
                    CompAddPair<DY_TYPE>(accHi, accLo, hiReg, loReg, pMask);
                    if constexpr (NEED_SAT_COMPANION_) {
                        MicroAPI::DataCopy(loReg, satAddr + rowOffset);
                        MicroAPI::Add<float, MicroAPI::MaskMergeMode::MERGING>(accSat, accSat, loReg, pMask);
                    }
                }
                // 缩放伴生累加器只有 fp32 输入会填充（见 AccumulateBlock）；fp16 下 accSat 恒为 0，
                // 若仍走 CompRoundSat，会把真实 Inf/NaN 输入（主累加器非有限）错误覆盖成 0，
                // 破坏 NaN/Inf 传播契约。fp16 退回普通收尾。
                if constexpr (IsSameType<DY_TYPE, float>::value) {
                    CompRoundSat(res, accHi, accLo, accSat, pMask);
                } else {
                    CompRound(res, accHi, accLo, pMask);
                }
                StoreOneTensor<float>(outAddr, res, pMask, laneOffset);
                MicroAPI::DataCopy(accAddr + laneOffset, accHi, pMask);
                MicroAPI::DataCopy(accAddr + aFactorAlign_ + laneOffset, accLo, pMask);
                // fp16 的 accBuf_ 只有 2 段（见 DD_TENSOR_SLICES_），sat 段不落
                if constexpr (NEED_SAT_COMPANION_) {
                    MicroAPI::DataCopy(accAddr + DIGIT_TWO * aFactorAlign_ + laneOffset, accSat, pMask);
                }
            }
        }
    }

    __aicore__ inline void FinishDgamma(const LocalTensor<float>& tile, const LocalTensor<float>& meanTensor,
                                        const LocalTensor<float>& rstdTensor, const int64_t aLength,
                                        const LocalTensor<float>& dgammaOut)
    {
        int64_t coreNum = tilingData_->usedCoreNum;
        int64_t tileStride = coreNum * aFactorAlign_;
        __local_mem__ float* hiAddr = (__local_mem__ float*)tile.GetPhyAddr();
        __local_mem__ float* loAddr = hiAddr + tileStride;
        __local_mem__ float* satAddr = hiAddr + DIGIT_TWO * tileStride;
        __local_mem__ float* meanAddr = (__local_mem__ float*)meanTensor.GetPhyAddr();
        __local_mem__ float* rstdAddr = (__local_mem__ float*)rstdTensor.GetPhyAddr();
        __local_mem__ float* outAddr = (__local_mem__ float*)dgammaOut.GetPhyAddr();
        __local_mem__ float* accAddr = (__local_mem__ float*)accBuf_.Get<float>().GetPhyAddr();
        uint16_t outerLoopTimes = CeilDiv(aLength, VL_FP32);

        __VEC_SCOPE__
        {
            MaskReg pMask;
            uint32_t count = aLength;
            RegTensor<float> accHi, accLo, hiReg, loReg, s0Hi, s0Lo, meanReg, rstdReg, dgFinal, dbFinal;
            RegTensor<float> accSat, s0Sat;
            for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                pMask = MicroAPI::UpdateMask<float>(count);
                uint32_t laneOffset = i * VL_FP32;
                MicroAPI::Duplicate(accHi, 0.0f, pMask);
                MicroAPI::Duplicate(accLo, 0.0f, pMask);
                MicroAPI::Duplicate(accSat, 0.0f, pMask);
                for (uint16_t c = 0; c < static_cast<uint16_t>(coreNum); ++c) {
                    uint32_t rowOffset = c * aFactorAlign_ + laneOffset;
                    MicroAPI::DataCopy(hiReg, hiAddr + rowOffset);
                    MicroAPI::DataCopy(loReg, loAddr + rowOffset);
                    CompAddPair<DY_TYPE>(accHi, accLo, hiReg, loReg, pMask);
                    if constexpr (NEED_SAT_COMPANION_) {
                        MicroAPI::DataCopy(loReg, satAddr + rowOffset);
                        MicroAPI::Add<float, MicroAPI::MaskMergeMode::MERGING>(accSat, accSat, loReg, pMask);
                    }
                }
                MicroAPI::DataCopy(s0Hi, accAddr + laneOffset);
                MicroAPI::DataCopy(s0Lo, accAddr + aFactorAlign_ + laneOffset);
                if constexpr (NEED_SAT_COMPANION_) {
                    MicroAPI::DataCopy(s0Sat, accAddr + DIGIT_TWO * aFactorAlign_ + laneOffset);
                }
                LoadOneTensor<float>(meanAddr, meanReg, pMask, laneOffset);
                LoadOneTensor<float>(rstdAddr, rstdReg, pMask, laneOffset);
                // 缩放伴生累加器只在 fp32 输入时被填充（见 AccumulateBlock 的 if constexpr）。
                // fp16 下 satS0/satS1 恒为初始化值 0，若仍走 Sat 收尾会把"主累加器非有限"的
                // lane（真实输入含 +-Inf/NaN，例如 L1_rangebound_highpre_346 的 x=-Inf、dy=0
                // 产生 NaN）错误地覆盖成 0；因此 fp16 必须退回普通收尾，保持 NaN/Inf 传播。
                if constexpr (IsSameType<DY_TYPE, float>::value) {
                    CompFinalizeDgammaDbetaSat(accHi, accLo, s0Hi, s0Lo, s0Sat, accSat, meanReg, rstdReg, pMask,
                                               dgFinal, dbFinal);
                } else {
                    CompFinalizeDgammaDbeta(accHi, accLo, s0Hi, s0Lo, meanReg, rstdReg, pMask, dgFinal, dbFinal);
                }
                StoreOneTensor<float>(outAddr, dgFinal, pMask, laneOffset);
            }
        }
    }

    __aicore__ inline void DbetaDgammaTypeConvers(const uint32_t aLength, const LocalTensor<float> dbetaTmpTensor,
                                                  const LocalTensor<float> dgammaTmpTensor,
                                                  const LocalTensor<WEIGHT_TYPE> dbetaOutTensor,
                                                  const LocalTensor<WEIGHT_TYPE> dgammaOutTensor)
    {
        __local_mem__ float* dbetaTmpLocal = (__local_mem__ float*)dbetaTmpTensor.GetPhyAddr();
        __local_mem__ float* dgammaTmpLocal = (__local_mem__ float*)dgammaTmpTensor.GetPhyAddr();
        __local_mem__ WEIGHT_TYPE* dbetaOutLocal = (__local_mem__ WEIGHT_TYPE*)dbetaOutTensor.GetPhyAddr();
        __local_mem__ WEIGHT_TYPE* dgammaOutLocal = (__local_mem__ WEIGHT_TYPE*)dgammaOutTensor.GetPhyAddr();

        uint16_t loopNum = ops::CeilDiv(static_cast<uint32_t>(aLength), VL_FP32);

        __VEC_SCOPE__
        {
            MaskReg pregMask;
            uint32_t sreg = aLength;
            RegTensor<float> regDbeta, regDgamma;
            for (uint16_t i = 0; i < loopNum; i++) {
                pregMask = MicroAPI::UpdateMask<float>(sreg);
                int32_t offset = i * VL_FP32;
                LoadOneTensor<float>(dbetaTmpLocal, regDbeta, pregMask, offset);
                LoadOneTensor<float>(dgammaTmpLocal, regDgamma, pregMask, offset);
                StoreOneTensor<WEIGHT_TYPE>(dbetaOutLocal, regDbeta, pregMask, offset);
                StoreOneTensor<WEIGHT_TYPE>(dgammaOutLocal, regDgamma, pregMask, offset);
            }
        }
    }

    __aicore__ inline void StoreDdToWs(const int64_t offset, const int64_t aLength)
    {
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = aLength * sizeof(float);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;

        LocalTensor<float> dbetaWsTensor = dbetaWsOutQue_.DeQue<float>();
        DataCopyPad<float, PaddingMode::Normal>(dbetaHiWorkSpace_[offset], dbetaWsTensor, copyParams);
        DataCopyPad<float, PaddingMode::Normal>(dbetaLoWorkSpace_[offset], dbetaWsTensor[aFactorAlign_], copyParams);
        // fp16 没有 sat 累加、也没有第 3 段落盘片（见 DD_TENSOR_SLICES_ 与 host 的 WORKSPACE_NUM）
        if constexpr (NEED_SAT_COMPANION_) {
            DataCopyPad<float, PaddingMode::Normal>(dbetaSatWorkSpace_[offset],
                                                    dbetaWsTensor[DIGIT_TWO * aFactorAlign_], copyParams);
        }
        dbetaWsOutQue_.FreeTensor(dbetaWsTensor);

        LocalTensor<float> dgammaWsTensor = dgammaWsOutQue_.DeQue<float>();
        DataCopyPad<float, PaddingMode::Normal>(dgammaHiWorkSpace_[offset], dgammaWsTensor, copyParams);
        DataCopyPad<float, PaddingMode::Normal>(dgammaLoWorkSpace_[offset], dgammaWsTensor[aFactorAlign_], copyParams);
        if constexpr (NEED_SAT_COMPANION_) {
            DataCopyPad<float, PaddingMode::Normal>(dgammaSatWorkSpace_[offset],
                                                    dgammaWsTensor[DIGIT_TWO * aFactorAlign_], copyParams);
        }
        dgammaWsOutQue_.FreeTensor(dgammaWsTensor);
    }

    // stage 1 收尾结果（fp32）回写 workspace，供 stage 2 计算 dx
    __aicore__ inline void StoreFinalToWs(const int64_t offset, const int64_t aLength)
    {
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = aLength * sizeof(float);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;

        LocalTensor<float> dbetaWsTensor = dbetaWsOutQue_.DeQue<float>();
        DataCopyPad<float, PaddingMode::Normal>(dbetaHiWorkSpace_[offset], dbetaWsTensor, copyParams);
        dbetaWsOutQue_.FreeTensor(dbetaWsTensor);

        LocalTensor<float> dgammaWsTensor = dgammaWsOutQue_.DeQue<float>();
        DataCopyPad<float, PaddingMode::Normal>(dgammaHiWorkSpace_[offset], dgammaWsTensor, copyParams);
        dgammaWsOutQue_.FreeTensor(dgammaWsTensor);
    }

    __aicore__ inline void StoreDbetaDgammaToGM(int64_t offset, uint32_t aLength)
    {
        DataCopyExtParams copyOutParams;
        copyOutParams.blockCount = 1;
        copyOutParams.blockLen = aLength * sizeof(WEIGHT_TYPE);
        copyOutParams.srcStride = 0;
        copyOutParams.dstStride = 0;

        LocalTensor<WEIGHT_TYPE> dbetaOutTensor = dbetaOutQue_.DeQue<WEIGHT_TYPE>();
        DataCopyPad<WEIGHT_TYPE, PaddingMode::Normal>(dbetaGm_[offset], dbetaOutTensor, copyOutParams);
        dbetaOutQue_.FreeTensor(dbetaOutTensor);

        LocalTensor<WEIGHT_TYPE> dgammaOutTensor = dgammaOutQue_.DeQue<WEIGHT_TYPE>();
        DataCopyPad<WEIGHT_TYPE, PaddingMode::Normal>(dgammaGm_[offset], dgammaOutTensor, copyOutParams);
        dgammaOutQue_.FreeTensor(dgammaOutTensor);
    }

    // stage 2
    __aicore__ inline void Stage2InitBuffer()
    {
        pipe_->Reset();

        int64_t rDimSize = tilingData_->dxLoopFactor * aFactorAlign_;
        int64_t aDimSize = aFactorAlign_ * sizeof(float);
        pipe_->InitBuffer(dyInQue_, BUFFER_NUM, rDimSize * sizeof(DY_TYPE));
        pipe_->InitBuffer(xInQue_, BUFFER_NUM, rDimSize * sizeof(DY_TYPE));
        pipe_->InitBuffer(dxOutQue_, BUFFER_NUM, rDimSize * sizeof(DY_TYPE));
        pipe_->InitBuffer(meanInQue_, BUFFER_NUM, aDimSize);
        pipe_->InitBuffer(rstdInQue_, BUFFER_NUM, aDimSize);
        pipe_->InitBuffer(gammaInQue_, BUFFER_NUM, aDimSize);
        pipe_->InitBuffer(dbetaWsInQue_, BUFFER_NUM, aDimSize);
        pipe_->InitBuffer(dgammaWsInQue_, BUFFER_NUM, aDimSize);
    }

    __aicore__ inline void ProcessDX()
    {
        for (int64_t i = 0; i < tilingData_->aLoopTimes; i++) {
            int64_t baseOffset = i * tilingData_->aFactor;
            int64_t aLength = (i == tilingData_->aLoopTimes - 1) ? tilingData_->aFactorTail : tilingData_->aFactor;
            LoadMeanRstdToUb(baseOffset, aLength);
            meanTensor_ = meanInQue_.template DeQue<float>();
            rstdTensor_ = rstdInQue_.template DeQue<float>();
            LoadDbetaDgammaFromWs(baseOffset, 1, aLength, aFactorAlign_, aLength);
            LocalTensor<float> dbeta = dbetaWsInQue_.template DeQue<float>();
            LocalTensor<float> dgamma = dgammaWsInQue_.template DeQue<float>();
            LoadGamma(baseOffset, aLength);
            LocalTensor<WEIGHT_TYPE> gamma = gammaInQue_.template DeQue<WEIGHT_TYPE>();

            // 用 dxLoopTimes_/dxLoopFactor_/dxLoopTail_（Init 按"是否末核"选定），不能直接用
            // tilingData_ 的全局值：末核行数只有 tailBlockFactor_，用全局值会越界写 dx。
            //
            // 紧凑平铺 dx（CalDxVFFlat）：lane 利用率 12.5% -> 100%，实测 3.0× 加速
            // （L1_026 2784->918us、L1_095 1009->337us、L1_104 1078->360us、L1_239 1899->630us）。
            // 通道标量模式已从 MaskPattern::H 改成显式残余类掩码（见 BuildResidueMask2/3），
            // 不再依赖 H 的"相位"语义；a=2 / a=3 各留一个开关，便于单独回退（改一行）。
            const bool useFlat = (kEnableFlatA2 && (tilingData_->aLoopTimes == 1) && (aLength == tilingData_->aDim) &&
                                  (aLength == 2)) ||
                                 (kEnableFlatA3 && (tilingData_->aLoopTimes == 1) && (aLength == tilingData_->aDim) &&
                                  (aLength == 3));
            for (int64_t j = 0; j < dxLoopTimes_; j++) {
                int64_t offset = baseOffset + j * dxLoopFactor_ * tilingData_->aDim;
                int64_t rLength = (j == dxLoopTimes_ - 1) ? dxLoopTail_ : dxLoopFactor_;
                if (useFlat) {
                    CalDxVFFlat(offset, rLength, aLength, dbeta, dgamma, gamma);
                    StoreDxFlat(offset, rLength * aLength);
                } else {
                    if (aLength <= EIGHT && aFactorAlign_ <= VL_FP32) {
                        CalDxVFSmallA(offset, rLength, aLength, dbeta, dgamma, gamma);
                    } else {
                        CalDxVF(offset, rLength, aLength, dbeta, dgamma, gamma);
                    }
                    StoreDxToGM(offset, rLength, aLength, tilingData_->aDim, aFactorAlign_);
                }
            }
            dbetaWsInQue_.FreeTensor(dbeta);
            dgammaWsInQue_.FreeTensor(dgamma);
            meanInQue_.FreeTensor(meanTensor_);
            rstdInQue_.FreeTensor(rstdTensor_);
            gammaInQue_.FreeTensor(gamma);
        }
    }

    __aicore__ inline void CalDxVF(const int64_t gmOffset, const uint16_t rLength, const uint16_t aLength,
                                   const LocalTensor<float>& dbetaTensor, const LocalTensor<float>& dgammaTensor,
                                   const LocalTensor<WEIGHT_TYPE>& gammaTensor)
    {
        LoadDyXToUb(gmOffset, rLength, aLength, aFactorAlign_, tilingData_->aDim);
        LocalTensor<DY_TYPE> dyTensor = dyInQue_.DeQue<DY_TYPE>();
        LocalTensor<DY_TYPE> xTensor = xInQue_.DeQue<DY_TYPE>();
        LocalTensor<DY_TYPE> dxTensor = dxOutQue_.template AllocTensor<DY_TYPE>();
        uint16_t outerLoopTimes = CeilDiv(aLength, VL_FP32);
        uint16_t innerLoopTimes = rLength;
        float reciprocal = reciprocal_;

        __VEC_SCOPE__
        {
            __local_mem__ DY_TYPE* dyAddr = (__local_mem__ DY_TYPE*)dyTensor.GetPhyAddr();
            __local_mem__ DY_TYPE* xAddr = (__local_mem__ DY_TYPE*)xTensor.GetPhyAddr();
            __local_mem__ float* meanAddr = (__local_mem__ float*)meanTensor_.GetPhyAddr();
            __local_mem__ float* rstdAddr = (__local_mem__ float*)rstdTensor_.GetPhyAddr();
            __local_mem__ WEIGHT_TYPE* gammaAddr = (__local_mem__ WEIGHT_TYPE*)gammaTensor.GetPhyAddr();
            __local_mem__ DY_TYPE* dxAddr = (__local_mem__ DY_TYPE*)dxTensor.GetPhyAddr();
            __local_mem__ float* dbetaAddr = (__local_mem__ float*)dbetaTensor.GetPhyAddr();
            __local_mem__ float* dgammaAddr = (__local_mem__ float*)dgammaTensor.GetPhyAddr();
            MicroAPI::MaskReg pMask;
            uint32_t count = aLength;
            MicroAPI::RegTensor<float> dyReg, xReg, meanReg, rstdReg, gammaReg, dxReg, dxResid, dbetaReg, dgammaReg;
            MicroAPI::RegTensor<float> qbReg, qbLoReg, qsReg, qsLoReg;
            // doffset/R 与 dscale/R 走 CompRQuotient（golden/torch 语义：R<=2^24 只留 fp32 商，
            // R>2^24 带残差字）。元素内 t = (dy - qb) - xhat*qs 全程 dd，收尾只舍一次。
            // 旧写法 fl(db*fl(1/R)) 是二次舍入、带 ~1e-7 的系统偏置，在 t 强相消时被放大
            // （L1_530：mare 8.29e-2 -> 3.35e-7；L1_424：4.87e-4 -> 6.0e-6）。
            const float hNegDelta = Comp::ExactDivisorNegDelta(tilingData_->rDim);
            const bool useTailWord = tilingData_->rDim > (1L << 24);
            MicroAPI::RegTensor<float> rhiReg, rloReg;
            MicroAPI::MaskReg mAllMask = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            MicroAPI::Duplicate(rhiReg, reciprocal, mAllMask);
            CompExactDivisorReciprocalLo(rloReg, rhiReg, static_cast<float>(tilingData_->rDim), hNegDelta, mAllMask);
            for (uint16_t i = 0; i < outerLoopTimes; ++i) {
                pMask = MicroAPI::UpdateMask<float>(count);
                LoadOneTensor<float>(meanAddr, meanReg, pMask, i * VL_FP32);
                LoadOneTensor<float>(rstdAddr, rstdReg, pMask, i * VL_FP32);
                LoadOneTensor<WEIGHT_TYPE>(gammaAddr, gammaReg, pMask, i * VL_FP32);
                LoadOneTensor<float>(dbetaAddr, dbetaReg, pMask, i * VL_FP32);
                LoadOneTensor<float>(dgammaAddr, dgammaReg, pMask, i * VL_FP32);
                // 每通道一次（摊到元素上代价为 0）；非有限 value 时函数内部回退到 value*recip、
                // 第二字清零，与旧的倒数乘法逐位一致。
                CompRQuotientPair(qbReg, qbLoReg, dbetaReg, rhiReg, rloReg, pMask);
                CompRQuotientPair(qsReg, qsLoReg, dgammaReg, rhiReg, rloReg, pMask);
                if (!useTailWord) {
                    MicroAPI::Duplicate(qbLoReg, 0.0f, pMask);
                    MicroAPI::Duplicate(qsLoReg, 0.0f, pMask);
                }
                if constexpr (IsSameType<DY_TYPE, float>::value) {
                    MicroAPI::RegTensor<float> qsNeg0, qsNeg1, zeroReg, rstdGammaReg;
                    MicroAPI::Duplicate(zeroReg, 0.0f, mAllMask);
                    MicroAPI::Sub<float, MicroAPI::MaskMergeMode::ZEROING>(qsNeg0, zeroReg, qsReg, mAllMask);
                    MicroAPI::Sub<float, MicroAPI::MaskMergeMode::ZEROING>(qsNeg1, zeroReg, qsLoReg, mAllMask);
                    // rstd*gamma 每通道一次，元素内省掉一次乘法（7 -> 6 次舍入）
                    MicroAPI::Mul<float, MicroAPI::MaskMergeMode::ZEROING>(rstdGammaReg, rstdReg, gammaReg, pMask);
                    for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                        uint32_t offset = i * VL_FP32 + j * aFactorAlign_;
                        LoadOneTensor<DY_TYPE>(dyAddr, dyReg, pMask, offset);
                        LoadOneTensor<DY_TYPE>(xAddr, xReg, pMask, offset);
                        Comp::CompTrainDxPlainFp32(dxReg, dyReg, xReg, meanReg, rstdReg, rstdGammaReg, qbReg, qsNeg0,
                                                   qsNeg1, pMask);
                        StoreDxSingleRounded<DY_TYPE>(dxAddr, dxReg, dxResid, pMask, offset);
                    }
                } else {
                    for (uint16_t j = 0; j < innerLoopTimes; ++j) {
                        uint32_t offset = i * VL_FP32 + j * aFactorAlign_;
                        LoadOneTensor<DY_TYPE>(dyAddr, dyReg, pMask, offset);
                        LoadOneTensor<DY_TYPE>(xAddr, xReg, pMask, offset);
                        Comp::CompTrainDxPair(dxReg, dxResid, dyReg, xReg, meanReg, rstdReg, gammaReg, qbReg, qbLoReg,
                                              qsReg, qsLoReg, pMask);
                        StoreDxSingleRounded<DY_TYPE>(dxAddr, dxReg, dxResid, pMask, offset);
                    }
                }
            }
        }
        dyInQue_.FreeTensor(dyTensor);
        xInQue_.FreeTensor(xTensor);
        dxOutQue_.EnQue(dxTensor);
    }

    __aicore__ inline void CalDxVFSmallA(const int64_t gmOffset, const uint16_t rLength, const uint16_t aLength,
                                         const LocalTensor<float>& dbetaTensor, const LocalTensor<float>& dgammaTensor,
                                         const LocalTensor<WEIGHT_TYPE>& gammaTensor)
    {
        LoadDyXToUb(gmOffset, rLength, aLength, aFactorAlign_, tilingData_->aDim);
        LocalTensor<DY_TYPE> dyTensor = dyInQue_.DeQue<DY_TYPE>();
        LocalTensor<DY_TYPE> xTensor = xInQue_.DeQue<DY_TYPE>();
        LocalTensor<DY_TYPE> dxTensor = dxOutQue_.template AllocTensor<DY_TYPE>();

        uint16_t mergeNum = VL_FP32 / aFactorAlign_;
        uint16_t loopTimes = CeilDiv(rLength, mergeNum);
        uint16_t loopStride = aFactorAlign_ * mergeNum;
        float reciprocal = reciprocal_;
        uint32_t meanOffset = 0;
        uint32_t rCount = rLength * aFactorAlign_;

        __VEC_SCOPE__
        {
            __local_mem__ DY_TYPE* dyAddr = (__local_mem__ DY_TYPE*)dyTensor.GetPhyAddr();
            __local_mem__ DY_TYPE* xAddr = (__local_mem__ DY_TYPE*)xTensor.GetPhyAddr();
            __local_mem__ float* meanAddr = (__local_mem__ float*)meanTensor_.GetPhyAddr();
            __local_mem__ float* rstdAddr = (__local_mem__ float*)rstdTensor_.GetPhyAddr();
            __local_mem__ WEIGHT_TYPE* gammaAddr = (__local_mem__ WEIGHT_TYPE*)gammaTensor.GetPhyAddr();
            __local_mem__ DY_TYPE* dxAddr = (__local_mem__ DY_TYPE*)dxTensor.GetPhyAddr();
            __local_mem__ float* dbetaAddr = (__local_mem__ float*)dbetaTensor.GetPhyAddr();
            __local_mem__ float* dgammaAddr = (__local_mem__ float*)dgammaTensor.GetPhyAddr();
            MicroAPI::MaskReg pMask;
            MicroAPI::RegTensor<float> dyReg, xReg, meanReg, rstdReg, gammaReg, dxReg, dxResid, dbetaReg, dgammaReg;
            MicroAPI::RegTensor<float> qbReg, qbLoReg, qsReg, qsLoReg;
            LoadOneTensorBrcVL(meanAddr, meanReg, meanOffset);
            LoadOneTensorBrcVL(rstdAddr, rstdReg, meanOffset);
            LoadOneTensorBrcVL(gammaAddr, gammaReg, meanOffset);
            LoadOneTensorBrcVL(dbetaAddr, dbetaReg, meanOffset);
            LoadOneTensorBrcVL(dgammaAddr, dgammaReg, meanOffset);
            // 与 CalDxVF 完全相同：doffset/R、dscale/R 各取一次精确两字商（每通道一次）。
            MicroAPI::MaskReg mAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            const float hNegDelta = Comp::ExactDivisorNegDelta(tilingData_->rDim);
            const bool useTailWord = tilingData_->rDim > (1L << 24);
            MicroAPI::RegTensor<float> rhiReg, rloReg;
            MicroAPI::Duplicate(rhiReg, reciprocal, mAll);
            CompExactDivisorReciprocalLo(rloReg, rhiReg, static_cast<float>(tilingData_->rDim), hNegDelta, mAll);
            CompRQuotientPair(qbReg, qbLoReg, dbetaReg, rhiReg, rloReg, mAll);
            CompRQuotientPair(qsReg, qsLoReg, dgammaReg, rhiReg, rloReg, mAll);
            if (!useTailWord) {
                MicroAPI::Duplicate(qbLoReg, 0.0f, mAll);
                MicroAPI::Duplicate(qsLoReg, 0.0f, mAll);
            }
            // fp32 输出走 7 条指令的短链（dd 链只为 fp16 单次舍入存在，见 comp_sum.h）；
            // qsNeg0/qsNeg1 = -(dscale/R) 的两字，每块算一次。
            MicroAPI::RegTensor<float> qsNeg0, qsNeg1, zeroReg, rstdGammaReg;
            if constexpr (IsSameType<DY_TYPE, float>::value) {
                MicroAPI::Duplicate(zeroReg, 0.0f, mAll);
                MicroAPI::Sub<float, MicroAPI::MaskMergeMode::ZEROING>(qsNeg0, zeroReg, qsReg, mAll);
                MicroAPI::Sub<float, MicroAPI::MaskMergeMode::ZEROING>(qsNeg1, zeroReg, qsLoReg, mAll);
                // rstd*gamma 每通道一次（单通道广播），元素内省掉一次乘法（7 -> 6 次舍入）
                MicroAPI::Mul<float, MicroAPI::MaskMergeMode::ZEROING>(rstdGammaReg, rstdReg, gammaReg, mAll);
            }
            for (uint16_t i = 0; i < loopTimes; ++i) {
                uint32_t offset = i * loopStride;
                pMask = MicroAPI::UpdateMask<float>(rCount);
                LoadOneTensor<DY_TYPE>(dyAddr, dyReg, pMask, offset);
                LoadOneTensor<DY_TYPE>(xAddr, xReg, pMask, offset);
                if constexpr (IsSameType<DY_TYPE, float>::value) {
                    Comp::CompTrainDxPlainFp32(dxReg, dyReg, xReg, meanReg, rstdReg, rstdGammaReg, qbReg, qsNeg0,
                                               qsNeg1, pMask);
                } else {
                    Comp::CompTrainDxPair(dxReg, dxResid, dyReg, xReg, meanReg, rstdReg, gammaReg, qbReg, qbLoReg,
                                          qsReg, qsLoReg, pMask);
                }
                StoreDxSingleRounded<DY_TYPE>(dxAddr, dxReg, dxResid, pMask, offset);
            }
        }
        dyInQue_.FreeTensor(dyTensor);
        xInQue_.FreeTensor(xTensor);
        dxOutQue_.EnQue(dxTensor);
    }

    __aicore__ inline void StoreDxToGM(const int64_t offset, const int64_t rowSize, const int64_t colSize,
                                       const int64_t dstStride, const int64_t srcStride)
    {
        DataCopyExtParams copyParams;
        copyParams.blockCount = rowSize;
        copyParams.blockLen = colSize * sizeof(DY_TYPE);
        copyParams.srcStride = (srcStride - colSize) * sizeof(DY_TYPE) / BLOCK_SIZE;
        copyParams.dstStride = (dstStride - colSize) * sizeof(DY_TYPE);

        LocalTensor<DY_TYPE> dxTensor = dxOutQue_.template DeQue<DY_TYPE>();
        DataCopyPad<DY_TYPE, PaddingMode::Normal>(dxGm_[offset], dxTensor, copyParams);
        dxOutQue_.FreeTensor(dxTensor);
    }

    // 平铺 dx 的搬出：本块在 GM 上是连续的 elemCount 个元素（rowCount*aLength），按 <=2KB 分块
    // 做 1D 搬出。blockCount==1 时 DataCopyPad 只对"块内长度"做 32B 补齐（尾块最多多写 32B
    // 到 UB 之外的那一小段，仍在 dxOutQue_ 的容量内），源/目的端的元素地址严格一一对应，
    // 不会改变落在 GM 上的元素个数——L1_104 的 NaN/Inf、L1_239 的数值错都不是这级搬运引入的
    // （根因是通道标量周期模式，见 BuildResidueMask2/3 处注释）。
    // 分块而非整段：blockLen 保持在 2KB 以内，避免依赖大 blockLen 的行为。
    __aicore__ inline void StoreDxFlat(const int64_t offset, const int64_t elemCount)
    {
        LocalTensor<DY_TYPE> dxTensor = dxOutQue_.template DeQue<DY_TYPE>();
        for (int64_t done = 0; done < elemCount; done += kFlatCopyChunk) {
            int64_t len = elemCount - done;
            if (len > kFlatCopyChunk) {
                len = kFlatCopyChunk;
            }
            DataCopyExtParams params;
            params.blockCount = 1;
            params.blockLen = static_cast<uint32_t>(len * sizeof(DY_TYPE));
            params.srcStride = 0;
            params.dstStride = 0;
            DataCopyPad<DY_TYPE, PaddingMode::Normal>(dxGm_[offset + done], dxTensor[static_cast<uint32_t>(done)],
                                                      params);
        }
        dxOutQue_.FreeTensor(dxTensor);
    }

    // 单个通道标量的广播（fp32 / fp16 两种权重都覆盖）
    template <typename T>
    __aicore__ inline static void LoadBrcChannelScalar(__local_mem__ T* addr, int64_t idx,
                                                       MicroAPI::RegTensor<float>& dst, MicroAPI::MaskReg& mAll)
    {
        if constexpr (IsSameType<T, float>::value) {
            MicroAPI::DataCopy<float, MicroAPI::LoadDist::DIST_BRC_B32>(dst, addr + idx);
        } else {
            MicroAPI::RegTensor<half> tmp;
            MicroAPI::DataCopy<half, MicroAPI::LoadDist::DIST_BRC_B16>(tmp, addr + idx);
            MicroAPI::Cast<float, half, castTraitB162B32>(dst, tmp, mAll);
        }
    }

    // ---------------------------------------------------------------------------------------------
    // 通道标量 → "周期 = aLen" 的 64 lane 模式：pat[l] = v[l % aLen]。
    //
    // 为什么要这个：本模板原来的 dx 走 [row][aFactorAlign_] 的补列布局（fp32 补到 8、fp16 补到 16），
    // 一条向量 64 lane 里只有 aLen 条有效（fp16 a=2 时 8/64 = 12.5%），通道少时几乎全在空跑。
    // 改成 [row][a] 紧凑平铺后 64 lane 全有效（= VL/aLen 行），代价是通道标量要按行内相位展开。
    //
    // 【根因】旧实现拿 CreateMask<float, MaskPattern::H>() 当"奇偶相位"掩码用，这是错的：
    //   CANN 的 MaskReg 文档（SIMD-API/basic_api/reg_vector_compute/register_data_types/MaskReg.md）
    //   enum 表里写明 `H, // 最低一半元素设置为有效数据`，dav_3510 的实现就是
    //   pset_b32(Pat::H)（impl/basic_api/reg_compute/dav_3510/kernel_reg_compute_maskreg_impl.h:
    //   CreateMaskImpl -> pset_b32(modeValue)），对 RegTensor<float>（64 lane）即
    //   **lane 0~31 置 1、lane 32~63 置 0 的前缀掩码**，不是"偶/奇交替"。
    //   所以旧写法
    //       Select(pat, v0, v1, CreateMask<float, H>)  ==  [v0 ×32, v1 ×32]
    //   会把 lane 0~31 的奇 lane、lane 32~63 的偶 lane 全部喂成**另一个通道**的
    //   mean/rstd/gamma/dbeta/dgamma（qb/qs 由它们算出，跟着一起错），即 50% 元素错位：
    //     * L1_239（两通道 mean=[0.01,1]、rstd=[2,10]、gamma=[-0.001,-0.01]，差异大）
    //       约 40% 元素超差（另一半错位元素落在 atol 内，small_err_cnt = 3,013,924 / 7,617,890）；
    //     * 两次"相位"实验 p1 = Select(pat,v0,v1,H) 与 p2 = Select(pat,v1,v0,¬H) 其实只是把
    //       [v0×32,v1×32] 镜象成 [v1×32,v0×32]，所以 L1_239 的 small_err_cnt 几乎不动
    //       （3,013,924 vs 3,014,405，差 0.016%）——真正的相位翻转会让错误率在 0 与 ~50% 之间
    //       跳变；这组"几乎不变"的数字正是"相位已排除"不成立的判据。
    //     * L1_157/177/192/445 两通道参数完全相同，块模式恰好与正确模式等价，故其 PASS 不是证据；
    //       L1_104 的高动态范围（rstd 到 1000、dx 逼近 fp16 上限）使错位元素几乎都落成
    //       一侧 Inf/NaN，于是只报 "NaN/Inf mismatch"、有限值比对(mare/mere/rmse)仍为 0。
    //
    // 【修法】彻底不使用 MaskPattern::H。用 Arange 生成 lane 号，再做**整数残余类**比较，
    //   语义由 Arange / And / CompareScalar / Select 的文档直接保证（a=2 用 l&1，
    //   a=3 用"点集取并"，见下面 BuildResidueMask2/3；两者都不依赖任何"相位"约定）：
    //     pat[l] = v[l % aLen]，lane 0 -> 通道 0（与旧路径 DIST_BLK 的 lane 0/1 = 通道 0/1 一致）。
    //   这里生成的是"相位 0"模式，前提是每条向量的起始元素是 aLen 的倍数——CalDxVFFlat 的
    //   向量步长 laneStep = (VL/aLen)*aLen 保证这一点（a=3 时 64%3==1，必须取 63 而不是 64）。
    //   顺带把 aLen==3（L1_168，fp32、a=3、r0=1）也接进同一条紧凑平铺路径。
    // ---------------------------------------------------------------------------------------------
    // aLen == 2 的残余类掩码：mOdd 选中 (lane % 2) == 1 的 lane。
    __aicore__ inline static void BuildResidueMask2(MicroAPI::MaskReg& mOdd, MicroAPI::MaskReg& mAll)
    {
        MicroAPI::RegTensor<int32_t> idxReg, oneReg, parReg;
        MicroAPI::Duplicate(oneReg, 1, mAll);                                                   // 全 1
        MicroAPI::Arange<int32_t, MicroAPI::IndexOrder::INCREASE_ORDER>(idxReg, 0);             // lane l = l
        MicroAPI::And<int32_t, MicroAPI::MaskMergeMode::ZEROING>(parReg, idxReg, oneReg, mAll); // par = l & 1
        MicroAPI::CompareScalar<int32_t, AscendC::CMPMODE::EQ>(mOdd, parReg, 1, mAll);
    }

    // aLen == 3 的残余类掩码（mR1: lane%3==1，mR2: lane%3==2），每块（每个 j）建一次。
    //
    // 【为什么不再求 lane%3】上一版用「Mul(43691) + ShiftRights(17)」求 floor(lane/3) 再取余，
    //   在 dav_3510 真机上首次执行即报 EZ9999（L1_168 首跑挂、后续用例连带失败）。本文件在真机
    //   上验证过的整数能力只有 Arange<int32_t> / And<int32_t> / CompareScalar<int32_t,EQ>
    //   （BuildResidueMask2 与 StoreDxSingleRounded 的 fp16 中点判定都 PASS 过），故这里
    //   **不产生 lane%3 的中间值**，直接"点集取并"：
    //     mR1 = ⋃_{k=0..20} (lane == 3k+1)，mR2 = ⋃_{k=0..20} (lane == 3k+2)。
    //   0..62 内 3k+1 只有 1,4,...,61，3k+2 只有 2,5,...,62，各 21 个；64 号 lane 两边都不选
    //   （它会落到 BuildPeriodicPattern 的 v0 上，但 laneStep=63 的 pMask 本来就把它关掉）。
    //   lane == 3k+1 由 CompareScalar 直接与标量比得到，标量 3k+1 在标量单元递增，不占向量资源。
    // 用到的四条 API 全部是 VF-safe 且都在本文件 a=2 已验证路径的同一 family 内：
    //   Arange/CompareScalar（BuildResidueMask2）、MaskOr（与 common.h StoreDxSingleRounded
    //   里已上机的 MaskAnd 同为 pand/por 掩码逻辑单元）。全程没有 Mul/Div/Shift* 的 <int32_t>
    //   向量算子，也没有整数加法/减法。
    // 代价：每块 42 条 vcmps_eq + 40 条 por；相对于每块 ceil(rLength*3/63)*（元素级约 45 条
    //   算术语义指令）约 2~3%，可忽略。
    __aicore__ inline static void BuildResidueMask3(MicroAPI::MaskReg& mR1, MicroAPI::MaskReg& mR2,
                                                    MicroAPI::MaskReg& mAll)
    {
        constexpr uint16_t kTerms = 21; // 0..62 内每个残余类各 21 个 lane
        MicroAPI::RegTensor<int32_t> idxReg;
        MicroAPI::MaskReg hit;
        MicroAPI::Arange<int32_t, MicroAPI::IndexOrder::INCREASE_ORDER>(idxReg, 0); // lane l = l
        // mR1: lane ∈ {1,4,...,61}
        int32_t laneVal = 1;
        MicroAPI::CompareScalar<int32_t, AscendC::CMPMODE::EQ>(mR1, idxReg, laneVal, mAll);
        for (uint16_t k = 1; k < kTerms; ++k) {
            laneVal += 3;
            MicroAPI::CompareScalar<int32_t, AscendC::CMPMODE::EQ>(hit, idxReg, laneVal, mAll);
            MicroAPI::MaskOr(mR1, mR1, hit, mAll);
        }
        // mR2: lane ∈ {2,5,...,62}
        laneVal = 2;
        MicroAPI::CompareScalar<int32_t, AscendC::CMPMODE::EQ>(mR2, idxReg, laneVal, mAll);
        for (uint16_t k = 1; k < kTerms; ++k) {
            laneVal += 3;
            MicroAPI::CompareScalar<int32_t, AscendC::CMPMODE::EQ>(hit, idxReg, laneVal, mAll);
            MicroAPI::MaskOr(mR2, mR2, hit, mAll);
        }
    }

    // 把 aLen 个通道标量展开成 pat[l] = v[l % aLen]。mRes1/mRes2 由上面的残余类掩码给出；
    // aLen == 2 时 mRes2 不会被读（外部无需初始化，与文件内 `MaskReg pMask;` 的用法一致）。
    template <typename T>
    __aicore__ inline static void BuildPeriodicPattern(__local_mem__ T* addr, uint32_t aLen, MicroAPI::MaskReg& mRes1,
                                                       MicroAPI::MaskReg& mRes2, MicroAPI::RegTensor<float>& pat,
                                                       MicroAPI::MaskReg& mAll)
    {
        MicroAPI::RegTensor<float> v;
        LoadBrcChannelScalar<T>(addr, 0, pat, mAll); // 先整条向量铺 v0（= lane%aLen==0）
        LoadBrcChannelScalar<T>(addr, 1, v, mAll);
        MicroAPI::Select(pat, v, pat, mRes1); // lane%aLen==1 -> v1
        if (aLen > 2) {
            LoadBrcChannelScalar<T>(addr, 2, v, mAll);
            MicroAPI::Select(pat, v, pat, mRes2); // lane%aLen==2 -> v2
        }
    }

    // ---------------------------------------------------------------------------------------------
    // a ∈ {2,3} 的紧凑平铺 dx（UB 里是 [row][channel]，一条向量吃 VL_FP32 个连续元素 = 64/a 行）：
    //   入口前提（ProcessDX 保证）：aLoopTimes==1、aLength==aDim（a=2 或 3），故本块在 GM 上连续。
    //   与 CalDxVFSmallA 相比：lane 利用率 fp16 a=2 时 8/64 -> 64/64，指令数/元素降到约 1/8。
    //   算术仍是同一套 CompTrainDxPair + StoreDxSingleRounded（精度口径不变）。
    // ---------------------------------------------------------------------------------------------
    __aicore__ inline void CalDxVFFlat(const int64_t gmOffset, const uint32_t rLength, const uint32_t aLength,
                                       const LocalTensor<float>& dbetaTensor, const LocalTensor<float>& dgammaTensor,
                                       const LocalTensor<WEIGHT_TYPE>& gammaTensor)
    {
        const int64_t elemCount = static_cast<int64_t>(rLength) * static_cast<int64_t>(aLength);
        LoadDyXFlat(gmOffset, elemCount);
        LocalTensor<DY_TYPE> dyTensor = dyInQue_.DeQue<DY_TYPE>();
        LocalTensor<DY_TYPE> xTensor = xInQue_.DeQue<DY_TYPE>();
        LocalTensor<DY_TYPE> dxTensor = dxOutQue_.template AllocTensor<DY_TYPE>();
        float reciprocal = reciprocal_;

        __VEC_SCOPE__
        {
            __local_mem__ DY_TYPE* dyAddr = (__local_mem__ DY_TYPE*)dyTensor.GetPhyAddr();
            __local_mem__ DY_TYPE* xAddr = (__local_mem__ DY_TYPE*)xTensor.GetPhyAddr();
            __local_mem__ DY_TYPE* dxAddr = (__local_mem__ DY_TYPE*)dxTensor.GetPhyAddr();
            __local_mem__ float* meanAddr = (__local_mem__ float*)meanTensor_.GetPhyAddr();
            __local_mem__ float* rstdAddr = (__local_mem__ float*)rstdTensor_.GetPhyAddr();
            __local_mem__ WEIGHT_TYPE* gammaAddr = (__local_mem__ WEIGHT_TYPE*)gammaTensor.GetPhyAddr();
            __local_mem__ float* dbetaAddr = (__local_mem__ float*)dbetaTensor.GetPhyAddr();
            __local_mem__ float* dgammaAddr = (__local_mem__ float*)dgammaTensor.GetPhyAddr();

            MicroAPI::MaskReg mAll = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            MicroAPI::MaskReg pMask;
            // 残余类掩码：lane%aLength == 1 / == 2（aLoopTimes==1 时每个 j 块只建一次）
            MicroAPI::MaskReg mRes1, mRes2;
            MicroAPI::RegTensor<float> meanReg, rstdReg, gammaReg, dbetaReg, dgammaReg;
            MicroAPI::RegTensor<float> qbReg, qbLoReg, qsReg, qsLoReg;
            MicroAPI::RegTensor<float> dyReg, xReg, dxReg, dxResid;
            MicroAPI::RegTensor<float> rhiReg, rloReg;
            const float hNegDelta = Comp::ExactDivisorNegDelta(tilingData_->rDim);
            const bool useTailWord = tilingData_->rDim > (1L << 24);
            MicroAPI::Duplicate(rhiReg, reciprocal, mAll);
            CompExactDivisorReciprocalLo(rloReg, rhiReg, static_cast<float>(tilingData_->rDim), hNegDelta, mAll);
            // 通道标量 -> 周期 = aLength 的模式（每块一次，摊到元素上为 0）
            if (aLength == 2) {
                BuildResidueMask2(mRes1, mAll);
            } else {
                BuildResidueMask3(mRes1, mRes2, mAll);
            }
            BuildPeriodicPattern<float>(meanAddr, aLength, mRes1, mRes2, meanReg, mAll);
            BuildPeriodicPattern<float>(rstdAddr, aLength, mRes1, mRes2, rstdReg, mAll);
            BuildPeriodicPattern<WEIGHT_TYPE>(gammaAddr, aLength, mRes1, mRes2, gammaReg, mAll);
            BuildPeriodicPattern<float>(dbetaAddr, aLength, mRes1, mRes2, dbetaReg, mAll);
            BuildPeriodicPattern<float>(dgammaAddr, aLength, mRes1, mRes2, dgammaReg, mAll);
            // doffset/R、dscale/R 的两字商：与 CalDxVF/SmallA 同一套（每块一次）
            CompRQuotientPair(qbReg, qbLoReg, dbetaReg, rhiReg, rloReg, mAll);
            CompRQuotientPair(qsReg, qsLoReg, dgammaReg, rhiReg, rloReg, mAll);
            if (!useTailWord) {
                MicroAPI::Duplicate(qbLoReg, 0.0f, mAll);
                MicroAPI::Duplicate(qsLoReg, 0.0f, mAll);
            }
            // 每条向量的**起始元素**必须是 aLength 的整数倍，否则"周期 = aLength"的通道模式会在
            // 相邻向量之间错相位：64 % 2 == 0（a=2 安全），但 64 % 3 == 1，a=3 时 j=1 就会整体偏
            // 一条 lane。故步长取 VL 向下取整到 aLength 的倍数：a=2 -> 64、a=3 -> 63
            // （少 1/64 条 lane，可忽略）。元素区间 [j*laneStep, j*laneStep+laneStep) 连续覆盖，
            // 每轮掩码 = min(laneStep, 剩余) —— a=2 时与原来 UpdateMask(递减 sreg) 逐位等价。
            const uint32_t laneStep = (VL_FP32 / aLength) * aLength;
            const uint16_t loopTimes = static_cast<uint16_t>((elemCount + laneStep - 1) / laneStep);
            for (uint16_t j = 0; j < loopTimes; ++j) {
                const uint32_t off = static_cast<uint32_t>(j) * laneStep;
                const int64_t left = elemCount - static_cast<int64_t>(off);
                uint32_t cnt = (left > static_cast<int64_t>(laneStep)) ? laneStep : static_cast<uint32_t>(left);
                pMask = MicroAPI::UpdateMask<float>(cnt);
                LoadOneTensor<DY_TYPE>(dyAddr, dyReg, pMask, off);
                LoadOneTensor<DY_TYPE>(xAddr, xReg, pMask, off);
                Comp::CompTrainDxPair(dxReg, dxResid, dyReg, xReg, meanReg, rstdReg, gammaReg, qbReg, qbLoReg, qsReg,
                                      qsLoReg, pMask);
                StoreDxSingleRounded<DY_TYPE>(dxAddr, dxReg, dxResid, pMask, off);
            }
        }
        dyInQue_.FreeTensor(dyTensor);
        xInQue_.FreeTensor(xTensor);
        dxOutQue_.EnQue(dxTensor);
    }

    // 平铺搬入：连续 elemCount 个元素，按 <=2KB 分块搬（不依赖大 blockLen 的行为）。
    // 与旧路径完全同源的搬运方式：旧路径 LoadDyXToUb 同样是 DataCopyPad(GM->UB, blockCount=rowSize)，
    // 因此这里的 GM 起始地址对齐特性、尾块 32B 补齐都与"已经 PASS 的基线"一致，不是新的风险点。
    // 另：LoadOneTensor<half> 的 DIST_UNPACK_B16 一次读满 64 个 half(128B) 到 64 lane（见
    // devkit 文档 "64 B16 elems -> 64-lane register" 与 DIST_PACK_B32 的 2:1 打包），
    // 所以"高半向量是垃圾"这一怀疑不成立——旧路径只用前 8 条 lane 也从不暴露它。
    static constexpr int64_t kFlatCopyChunk = 1024;
    __aicore__ inline void LoadDyXFlat(const int64_t offset, const int64_t elemCount)
    {
        DataCopyPadExtParams<DY_TYPE> padParam{false, 0, 0, 0};
        LocalTensor<DY_TYPE> dyTensor = dyInQue_.template AllocTensor<DY_TYPE>();
        LocalTensor<DY_TYPE> xTensor = xInQue_.template AllocTensor<DY_TYPE>();
        for (int64_t done = 0; done < elemCount; done += kFlatCopyChunk) {
            int64_t len = elemCount - done;
            if (len > kFlatCopyChunk) {
                len = kFlatCopyChunk;
            }
            DataCopyExtParams params;
            params.blockCount = 1;
            params.blockLen = static_cast<uint32_t>(len * sizeof(DY_TYPE));
            params.srcStride = 0;
            params.dstStride = 0;
            DataCopyPad(dyTensor[static_cast<uint32_t>(done)], dyGm_[offset + done], params, padParam);
            DataCopyPad(xTensor[static_cast<uint32_t>(done)], xGm_[offset + done], params, padParam);
        }
        dyInQue_.EnQue(dyTensor);
        xInQue_.EnQue(xTensor);
    }

    __aicore__ inline void LoadDyXToUb(const int64_t offset, const uint32_t rowSize, const uint32_t colSize,
                                       const int64_t dstStride, const int64_t srcStride)
    {
        DataCopyExtParams params;
        params.blockCount = rowSize;
        params.blockLen = colSize * sizeof(DY_TYPE);
        params.srcStride = (srcStride - colSize) * sizeof(DY_TYPE);
        params.dstStride = (dstStride - colSize) * sizeof(DY_TYPE) / BLOCK_SIZE;
        DataCopyPadExtParams<DY_TYPE> padParam{false, 0, 0, 0};

        LocalTensor<DY_TYPE> dyTensor = dyInQue_.template AllocTensor<DY_TYPE>();
        DataCopyPad(dyTensor, dyGm_[offset], params, padParam);
        dyInQue_.EnQue(dyTensor);

        LocalTensor<DY_TYPE> xTensor = xInQue_.template AllocTensor<DY_TYPE>();
        DataCopyPad(xTensor, xGm_[offset], params, padParam);
        xInQue_.EnQue(xTensor);
    }

    __aicore__ inline void LoadDbetaDgammaFromWs(const int64_t offset, const int64_t rowSize, const uint32_t colSize,
                                                 const int64_t dstStride, const int64_t srcStride)
    {
        DataCopyExtParams copyParams;
        copyParams.blockCount = rowSize;
        copyParams.blockLen = colSize * sizeof(float);
        copyParams.srcStride = (srcStride - colSize) * sizeof(float);
        copyParams.dstStride = (dstStride - colSize) * sizeof(float) / BLOCK_SIZE;
        DataCopyPadExtParams<float> PadParam{false, 0, 0, 0};
        LocalTensor<float> dbetaWsTensor = dbetaWsInQue_.AllocTensor<float>();
        DataCopyPad<float, PaddingMode::Normal>(dbetaWsTensor, dbetaHiWorkSpace_[offset], copyParams, PadParam);
        dbetaWsInQue_.EnQue(dbetaWsTensor);

        LocalTensor<float> dgammaWsTensor = dgammaWsInQue_.AllocTensor<float>();
        DataCopyPad<float, PaddingMode::Normal>(dgammaWsTensor, dgammaHiWorkSpace_[offset], copyParams, PadParam);
        dgammaWsInQue_.EnQue(dgammaWsTensor);
    }

    __aicore__ inline void LoadMeanRstdToUb(const int64_t offset, const uint32_t aLength)
    {
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = aLength * sizeof(float);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPadExtParams<float> padParam{false, 0, 0, 0};

        meanTensor_ = meanInQue_.template AllocTensor<float>();
        DataCopyPad(meanTensor_, meanGm_[offset], copyParams, padParam);
        meanInQue_.EnQue(meanTensor_);

        rstdTensor_ = rstdInQue_.template AllocTensor<float>();
        DataCopyPad(rstdTensor_, rstdGm_[offset], copyParams, padParam);
        rstdInQue_.EnQue(rstdTensor_);
    }

    __aicore__ inline void LoadGamma(int64_t offset, uint32_t aLength)
    {
        DataCopyExtParams copyParams;
        copyParams.blockCount = 1;
        copyParams.blockLen = aLength * sizeof(WEIGHT_TYPE);
        copyParams.srcStride = 0;
        copyParams.dstStride = 0;
        DataCopyPadExtParams<WEIGHT_TYPE> PadParam{false, 0, 0, 0};
        LocalTensor<WEIGHT_TYPE> gammaTensor = gammaInQue_.template AllocTensor<WEIGHT_TYPE>();
        DataCopyPad(gammaTensor, gammaGm_[offset], copyParams, PadParam);
        gammaInQue_.EnQue(gammaTensor);
    }

private:
    // fp16 归约不会饱和（|x*dy| <= 2^32、|Σdy| <= 2^48 << FLT_MAX），缩放伴生累加器恒为 0 且
    // 从不参与结果；fp16 实例化因此把 6 段累加器裁到 4 段、3 段 dd 落盘缓冲裁到 2 段
    // （host 侧 WORKSPACE_NUM 同步 6 -> 4）。
    static constexpr bool NEED_SAT_COMPANION_ = IsSameType<DY_TYPE, float>::value;
    static constexpr int COMP_ACC_WORDS_ = NEED_SAT_COMPANION_ ? 6 : 4;
    static constexpr int DD_TENSOR_SLICES_ = NEED_SAT_COMPANION_ ? 3 : 2;

    const BatchNormGradExt2RASplitRTilingData* tilingData_{nullptr};
    TPipe* pipe_{nullptr};

    GlobalTensor<DY_TYPE> dyGm_, xGm_;
    GlobalTensor<float> meanGm_, rstdGm_;
    GlobalTensor<float> dbetaHiWorkSpace_, dbetaLoWorkSpace_, dgammaHiWorkSpace_, dgammaLoWorkSpace_;
    GlobalTensor<float> dbetaSatWorkSpace_, dgammaSatWorkSpace_;
    GlobalTensor<WEIGHT_TYPE> gammaGm_, dgammaGm_, dbetaGm_;
    GlobalTensor<DY_TYPE> dxGm_;
    LocalTensor<float> meanTensor_, rstdTensor_;
    LocalTensor<float> dbetaWsTensor_, dgammaWsTensor_;

    TQue<QuePosition::VECIN, 1> dyInQue_, xInQue_, meanInQue_, rstdInQue_;
    TBuf<TPosition::VECCALC> compAccBuf_;
    TBuf<TPosition::VECCALC> accBuf_;
    TQue<QuePosition::VECOUT, 1> dbetaWsOutQue_, dgammaWsOutQue_;
    TQue<QuePosition::VECIN, 1> dbetaWsInQue_, dgammaWsInQue_;
    TQue<QuePosition::VECOUT, 1> dbetaOutQue_, dgammaOutQue_;
    TQue<QuePosition::VECIN, 1> gammaInQue_;
    TQue<QuePosition::VECIN, 1> wsInQue_;
    TQue<QuePosition::VECOUT, 1> dxOutQue_;

    static constexpr int32_t BUFFER_NUM = 2;
    static constexpr uint32_t BLOCK_SIZE = platform::GetUbBlockSize();
    static constexpr int64_t EIGHT = 8;
    // 紧凑平铺 dx 的两个独立开关（a=2 是本次精度修复的目标形状；a=3 为 L1_168 的性能扩展）。
    // 任一形状出问题都可单独置 false 回退到旧路径，不影响另一个。
    static constexpr bool kEnableFlatA2 = true;
    // a=3 分支（L1_168：fp32、r0=1、融合后 r1=1,451,016、a=3）同样走紧凑平铺 + 满 lane：
    // 一条向量 63 个连续元素（21 行 × 3 通道），lane 利用率 3/8 -> 63/64。
    // 通道标量仍用"周期 = aLength"的 64-lane 模式，但残余类掩码改成**纯点集取并**
    // （Arange + CompareScalar(EQ) + MaskOr），不再用 Mul/ShiftRights<int32_t>——后者在
    // dav_3510 上实测导致设备异常。详见 BuildResidueMask3 处注释。
    // a=3 的紧凑平铺：即使把掩码改成"纯点集取并"（Arange+CompareScalar+MaskOr，不含任何
    // 整数乘/移位）仍会在真机上触发 EZ9999（L1_168 首跑即挂，且会把设备打到需要恢复的状态，
    // 期间其它用例全报 `error code = 340, pc start: 0`）。同一份数据通路在 a=2 上稳定通过，
    // 差异只剩 laneStep=63 与 aLen=3 的模式构建；为不反复影响共享设备，本轮关闭。
    // L1_168 因此维持旧路径（757us，CI 比值 0.313）。下一步建议先用 msaicerr 取出错 PC 的
    // 指令名，再决定是改 63-lane 调度还是改回"转置布局 + 整条广播标量"。
    static constexpr bool kEnableFlatA3 = false;

    // ---------------------------------------------------------------------------------------------
    // dgamma/dbeta "lane = r" 归约的门控常量（与 host:
    // batch_norm_grad_ext2_tiling_ra_split_r.cpp 的 BNG_RLANE_* / EnableRLaneDd 逐字一致）。
    // 只有"通道极少（<= 8）、R 极长（>= 65536）、且总量至少铺满 4 批核"的形状才切；
    // L1_168（fp32、r1=1451016、a=3、r0=1）命中，202 条精度用例与 fp16 形状不受影响。
    // ---------------------------------------------------------------------------------------------
    static constexpr int64_t kRLaneMaxADim = EIGHT;
    static constexpr int64_t kRLaneMinR1 = 65536;
    static constexpr int64_t kRLaneCoreFactor = 4;
    // stage0 的 dy/x tile UB 预算（dy/x 各双缓冲，共 4 份 [aDim][chunk]）。
    static constexpr int64_t kRLaneTileBudgetBytes = 128 * 1024;
    static constexpr int64_t kRLaneChunkCap = 4096;

    int64_t blockIdx_{0};
    int64_t currBlockFactor_{0};
    int64_t currLoopFactor_{0};
    // stage2 dx 循环参数：Init 里按"是否末核"从 tilingData_ 的 dxLoop* / dxLastCore* 选定
    int64_t dxLoopFactor_{0};
    int64_t dxLoopTail_{0};
    int64_t dxLoopTimes_{0};
    uint32_t mainLoopNum_{0};
    uint32_t accBlockNum_{0};
    int64_t aFactorAlign_{0};
    float reciprocal_{0.0};
    // lane = r 归约（仅 fp32 的窄门控形状）：是否启用 + 单个 r-tile 的行数
    bool useRLaneDd_{false};
    int64_t rLaneChunk_{0};
};
} // namespace BatchNormGradExt2
#endif // __BATCH_NORM_GRAD_EXT2_RA_SPLIT_R_REGBASE_H__
