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
 * \file in_infer_v2.h
 * \brief INInferV2 arch35(regbase/Reg) kernel
 *        y              = (x - mean) * (gamma / sqrt(variance + epsilon)) + beta   （gamma/beta 可选）
 *                         无 gamma/beta 时 y = (x - mean) / sqrt(variance + epsilon)
 *        batch_mean     = mean / batch_variance = variance                    （透传拷贝）
 *        与 910b TBE（in_infer_v2.py，默认 high_performance impl_mode）语义一致；
 *        fp16 输入 UB 内紧凑存放、reg 内解包升 fp32 计算，单次舍入（CAST_RINT）写回。
 *
 *        性能要点：
 *        - 统计量（mean/var/gamma/beta 每 plane 一个 fp32 标量）按 CHUNK_PLANES 粒度
 *          一次性 MTE2 搬入 UB，主循环内 DIST_BRC_B32 广播进寄存器，零重复 GM 访存；
 *        - 本核 plane 区间在 GM 中连续（innerCores==1）且 R ≤ CHUNK_MAX_INNER(512) 时按
 *          「chunk 内 cnt 个 plane 一次大块 DMA」处理：小 R 下逐 plane 微 DMA 的队列/事件
 *          开销（~百 ns/plane）被摊薄到每个 chunk 一次；R==1 时统计量与 x 逐元素对齐，
 *          进一步走完全扁平的 ComputeFlat（64 lane 全利用），退化纯 elementwise；
 *          大 R 时块内几乎不跨 plane，逐 plane 流式路径的双缓冲流水更快，仍走旧路径；
 *        - scale = gamma/sqrt(var+eps)（nogb 时为 sqrt(var+eps)）按统计量 chunk 粒度
 *          一次向量化预计算进 TBuf（VL 分轮，全 lane 利用），tile 前导仅 2 次广播 load，
 *          主循环每 VL 仅 Sub→MulDstAdd 2 条 VF 指令（无 gamma/beta 时 Sub→Div 2 条），
 *          寄存器直通、无中间 tensor 物化，纯带宽 bound；
 *        - x/y 双缓冲队列深度 2，MTE2↔V↔MTE3 满流水；
 *        - batch_mean/batch_variance 由 plane 归属核（rIdx==0）对本核连续 stats 段
 *          一次性 VL 批量透传（BulkCopyStats，避免逐 plane 4B 小 DMA），零核间通信。
 *          无 workspace。
 */

#ifndef IN_INFER_V2_H
#define IN_INFER_V2_H

#include <type_traits>
#include "kernel_operator.h"
#include "../inc/platform.h"
#include "in_infer_v2_tiling_data.h"

namespace INInferV2Ops {
using namespace AscendC;
using AscendC::Reg::CreateMask;
using AscendC::Reg::LoadDist;
using AscendC::Reg::MaskPattern;
using AscendC::Reg::MaskReg;
using AscendC::Reg::RegTensor;
using AscendC::Reg::StoreDist;
using AscendC::Reg::UpdateMask;

constexpr uint32_t VL_FP32 = platform::GetVRegSize() / sizeof(float);

constexpr AscendC::Reg::CastTrait castTraitB16ToFp32 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::UNKNOWN,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::UNKNOWN,
};

constexpr AscendC::Reg::CastTrait castTraitFp32ToB16 = {
    AscendC::Reg::RegLayout::ZERO,
    AscendC::Reg::SatMode::NO_SAT,
    AscendC::Reg::MaskMergeMode::ZEROING,
    AscendC::RoundMode::CAST_RINT,
};

// x tile 从 UB 全宽 load 进 fp32 寄存器（fp16 解包升精度）；offset 以元素计
template <typename T_IN>
__aicore__ inline void LoadXToFp32(__ubuf__ T_IN* src, RegTensor<float>& dst, MaskReg& preg, uint32_t offset)
{
    if constexpr (std::is_same<T_IN, float>::value) {
        DataCopy<float, LoadDist::DIST_NORM>(dst, src + offset);
    } else {
        RegTensor<T_IN> xIn;
        DataCopy<T_IN, LoadDist::DIST_UNPACK_B16>(xIn, src + offset);
        Cast<float, T_IN, castTraitB16ToFp32>(dst, xIn, preg);
    }
}

// y 从 fp32 寄存器写回 UB（fp16 打包降精度，CAST_RINT 单次舍入）；offset 以元素计
template <typename T_OUT>
__aicore__ inline void StoreYFromFp32(__ubuf__ T_OUT* dst, RegTensor<float>& src, MaskReg& preg, uint32_t offset)
{
    if constexpr (std::is_same<T_OUT, float>::value) {
        DataCopy<T_OUT, StoreDist::DIST_NORM>(dst + offset, src, preg);
    } else {
        RegTensor<T_OUT> yOut;
        Cast<T_OUT, float, castTraitFp32ToB16>(yOut, src, preg);
        DataCopy<T_OUT, StoreDist::DIST_PACK_B32>(dst + offset, yOut, preg);
    }
}

template <typename T, bool hasGammaBeta>
class INInferV2Kernel {
public:
    __aicore__ inline INInferV2Kernel() = default;

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR gamma, GM_ADDR beta, GM_ADDR mean, GM_ADDR variance, GM_ADDR y,
                                GM_ADDR batchMean, GM_ADDR batchVar, const INInferV2TilingData* tilingData, TPipe* pipe)
    {
        pipe_ = pipe;
        tl_ = tilingData;
        int64_t blockIdx = static_cast<int64_t>(GetBlockIdx());
        // blockIdx 按（plane 块, R 分片）二维排布：blockIdx = ncIdx * rCores + rIdx
        int64_t ncIdx = blockIdx / tl_->innerCores;
        rIdx_ = blockIdx % tl_->innerCores;
        if (ncIdx < tl_->formerCoreNum) {
            planeNum_ = tl_->formerUnits;
            planeStart_ = ncIdx * tl_->formerUnits;
        } else {
            planeNum_ = tl_->latterUnits;
            planeStart_ = tl_->formerCoreNum * tl_->formerUnits + (ncIdx - tl_->formerCoreNum) * tl_->latterUnits;
        }
        rStart_ = rIdx_ * tl_->innerPerCore;
        // 用剩余量截断，避免 innerSize 接近 INT64_MAX 时 rStart+innerPerCore
        // 在最后一个 R 分片发生有符号加法溢出。
        int64_t remainingR = (rStart_ < tl_->innerSize) ? (tl_->innerSize - rStart_) : 0;
        myR_ = (remainingR < tl_->innerPerCore) ? remainingR : tl_->innerPerCore;
        // OPTIONAL statistics can keep IR descriptors while their unused GM is null.
        // Instance flags alone do not establish allocation; copy only on the owning core.
        // y is REQUIRED, including in graphs that expose only statistics.
        copyBatchMean_ = (rIdx_ == 0 && tl_->hasBatchMean != 0 && batchMean != nullptr);
        copyBatchVar_ = (rIdx_ == 0 && tl_->hasBatchVar != 0 && batchVar != nullptr);
        epsilon_ = tl_->epsilon;

        // chunk 粒度：仅当本核 plane 区间在 GM 中连续（innerCores==1）时才能按 chunk 合并 DMA，
        // 取一个 UB tile 能一次覆盖的最大 plane 数（≤ CHUNK_PLANES，且为统计量 staging 容量上限）；
        // 尾 plane 的全宽寄存器 load 会读到 roundup(R,64) 对齐边界，故预留一个 VL 余量，
        // 保证 (cnt-1)*R + roundup(R,64) ≤ ubTileSize 不越出 x/y 队列 buffer；
        // 单 plane 超过一个 tile（R > ubTileSize）或 inner 维被切分时退化为逐 plane 路径。
        // 另以 CHUNK_MAX_INNER 封顶：R 大时块内几乎不跨 plane，逐 plane 流式路径（x/y 双缓冲
        // 满流水）比 chunk 路径（整块 DMA → 计算 → 整块 DMA 出，三段串行）更快；实测 R≥约 700
        // 起 chunk 路径开始退化（R=7755 慢 5.6x），故只对小 R 启用 chunk 扁平化
        chunkPlanes_ = 1;
        if (tl_->innerCores == 1 && planeNum_ > 1 && tl_->innerSize > 0 && tl_->innerSize < tl_->ubTileSize &&
            tl_->innerSize <= CHUNK_MAX_INNER) {
            int64_t byTile = (tl_->ubTileSize - static_cast<int64_t>(VL_FP32)) / tl_->innerSize;
            chunkPlanes_ = byTile < CHUNK_PLANES ? byTile : CHUNK_PLANES;
            if (chunkPlanes_ < 1) {
                chunkPlanes_ = 1;
            }
        }

        int64_t totalElements = tl_->units * tl_->innerSize;
        xGm_.SetGlobalBuffer((__gm__ T*)x, totalElements);
        yGm_.SetGlobalBuffer((__gm__ T*)y, totalElements);
        meanGm_.SetGlobalBuffer((__gm__ float*)mean, tl_->units);
        varGm_.SetGlobalBuffer((__gm__ float*)variance, tl_->units);
        batchMeanGm_.SetGlobalBuffer((__gm__ float*)batchMean, tl_->units);
        batchVarGm_.SetGlobalBuffer((__gm__ float*)batchVar, tl_->units);
        if constexpr (hasGammaBeta) {
            gammaGm_.SetGlobalBuffer((__gm__ float*)gamma, tl_->units);
            betaGm_.SetGlobalBuffer((__gm__ float*)beta, tl_->units);
        }

        pipe_->InitBuffer(xQue_, DOUBLE_BUFFER, tl_->ubTileSize * sizeof(T));
        pipe_->InitBuffer(yQue_, DOUBLE_BUFFER, tl_->ubTileSize * sizeof(T));
        pipe_->InitBuffer(meanQue_, 1, CHUNK_PLANES * sizeof(float));
        pipe_->InitBuffer(varQue_, 1, CHUNK_PLANES * sizeof(float));
        pipe_->InitBuffer(scaleBuf_, CHUNK_PLANES * sizeof(float));
        if constexpr (hasGammaBeta) {
            pipe_->InitBuffer(gammaQue_, 1, CHUNK_PLANES * sizeof(float));
            pipe_->InitBuffer(betaQue_, 1, CHUNK_PLANES * sizeof(float));
        }
    }

    __aicore__ inline void Process()
    {
        // batch_mean/batch_variance 透传：归属核（rIdx==0）对本核 plane 区间对应的连续 stats
        // 段 [planeStart_, planeStart_+planeNum_) 一次性 VL 批量拷贝（比逐 plane 4B 拷贝
        // 在小 R 多 plane 时省上千次小 DMA 与事件）
        if (copyBatchMean_ && planeNum_ > 0) {
            BulkCopyStats(meanGm_, batchMeanGm_, planeStart_, planeStart_ + planeNum_);
        }
        if (copyBatchVar_ && planeNum_ > 0) {
            BulkCopyStats(varGm_, batchVarGm_, planeStart_, planeStart_ + planeNum_);
        }

        // staging/预计算粒度与 chunk DMA 粒度解耦：逐 plane 路径用 CHUNK_PLANES(512) 一次
        // staging+scale 预计算（与修改前一致，避免每 plane 一次微 DMA/单 lane 预计算）；
        // chunk 路径才降到 chunkPlanes_（其值 ≤ CHUNK_PLANES，保证 cnt*R 不越出 UB tile）
        const int64_t stageStep = (chunkPlanes_ > 1) ? chunkPlanes_ : CHUNK_PLANES;
        // chunk 路径流水预热：先发起首个 chunk 的 MTE2（队列 depth 2，下一 chunk 预取不等待）
        if (chunkPlanes_ > 1 && planeNum_ > 0) {
            int64_t cnt0 = (planeNum_ < stageStep) ? planeNum_ : stageStep;
            PrefetchChunk(0, cnt0);
        }
        for (int64_t p0 = 0; p0 < planeNum_;) {
            int64_t cnt = (planeNum_ - p0) < stageStep ? (planeNum_ - p0) : stageStep;
            // 统计量 staging：本 chunk 全部 plane 的 mean/var(/gamma/beta) 一次 MTE2 搬入
            LocalTensor<float> meanUb = StageStat(meanQue_, meanGm_, p0, cnt);
            LocalTensor<float> varUb = StageStat(varQue_, varGm_, p0, cnt);
            LocalTensor<float> gammaUb;
            LocalTensor<float> betaUb;
            if constexpr (hasGammaBeta) {
                gammaUb = StageStat(gammaQue_, gammaGm_, p0, cnt);
                betaUb = StageStat(betaQue_, betaGm_, p0, cnt);
            }
            __ubuf__ float* meanAddr = (__ubuf__ float*)meanUb.GetPhyAddr();
            __ubuf__ float* varAddr = (__ubuf__ float*)varUb.GetPhyAddr();
            __ubuf__ float* gammaAddr = nullptr;
            __ubuf__ float* betaAddr = nullptr;
            if constexpr (hasGammaBeta) {
                gammaAddr = (__ubuf__ float*)gammaUb.GetPhyAddr();
                betaAddr = (__ubuf__ float*)betaUb.GetPhyAddr();
            }
            // 关键优化：scale/sqrt 按 chunk 一次向量化预计算（64 lane 全利用），
            // 替代原每 tile 前导重复的单 lane 广播计算；结果位级一致（同样的 IEEE 除法）
            PrecomputeScale(varAddr, gammaAddr, cnt);

            if (chunkPlanes_ > 1) {
                // 跨 plane 扁平化 + 流水：先预取下一 chunk 的 x（MTE2 与 V 重叠），
                // 再计算当前 chunk 并异步写出（MTE3 与下一轮 V 重叠）
                int64_t nextP0 = p0 + cnt;
                if (nextP0 < planeNum_) {
                    int64_t cntNext = (planeNum_ - nextP0) < stageStep ? (planeNum_ - nextP0) : stageStep;
                    PrefetchChunk(nextP0, cntNext);
                }
                ComputeChunk(p0, cnt, meanAddr, betaAddr);
            } else {
                for (int64_t j = 0; j < cnt; j++) {
                    int64_t p = planeStart_ + p0 + j;
                    ProcessPlane(p, static_cast<uint32_t>(j), meanAddr, gammaAddr, betaAddr);
                }
            }

            meanQue_.FreeTensor(meanUb);
            varQue_.FreeTensor(varUb);
            if constexpr (hasGammaBeta) {
                gammaQue_.FreeTensor(gammaUb);
                betaQue_.FreeTensor(betaUb);
            }
            p0 += cnt; // 恰好推进到 planeNum_，不让尾轮固定步长越过 INT64_MAX
        }
    }

private:
    // 统计量 staging：GM [planeStart_+p0, +cnt) → UB，EnQue/DeQue 完成 MTE2→V 同步
    __aicore__ inline LocalTensor<float> StageStat(TQue<QuePosition::VECIN, 1>& que, GlobalTensor<float>& gm,
                                                   int64_t p0, int64_t cnt)
    {
        LocalTensor<float> ub = que.AllocTensor<float>();
        DataCopyExtParams cpIn{1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0};
        DataCopyPadExtParams<float> padIn{false, 0, 0, 0};
        DataCopyPad(ub, gm[planeStart_ + p0], cpIn, padIn);
        que.EnQue(ub);
        return que.DeQue<float>();
    }

    // 每 chunk 一次：gb 时 scale=gamma/sqrt(var+eps)、nogb 时 sqrt=sqrt(var+eps)
    // 向量化预计算到 scaleBuf_（TBuf，同 V pipe 程序序，无需事件）；tile 前导仅 2 次广播 load
    // cnt 可达 CHUNK_PLANES(512)，按 VL 分轮（mask 只覆盖一个 VL）
    __aicore__ inline void PrecomputeScale(__ubuf__ float* varAddr, __ubuf__ float* gammaAddr, int64_t cnt)
    {
        // Scale error is amplified when the affine result nearly cancels beta.
        static constexpr AscendC::Reg::DivSpecificMode scaleDivMode = {AscendC::Reg::MaskMergeMode::ZEROING, true};
        static constexpr AscendC::Reg::SqrtSpecificMode scaleSqrtMode = {AscendC::Reg::MaskMergeMode::ZEROING, true};
        __ubuf__ float* scaleAddr = (__ubuf__ float*)scaleBuf_.Get<float>().GetPhyAddr();
        uint16_t totalLoops = static_cast<uint16_t>((cnt + static_cast<int64_t>(VL_FP32) - 1) /
                                                    static_cast<int64_t>(VL_FP32));
        __VEC_SCOPE__
        {
            RegTensor<float> vReg;
            RegTensor<float> sReg;
            for (uint16_t i = 0; i < totalLoops; i++) {
                uint32_t off = i * VL_FP32;
                int64_t remain = cnt - static_cast<int64_t>(off);
                uint32_t validCnt = static_cast<uint32_t>(remain < static_cast<int64_t>(VL_FP32) ? remain : VL_FP32);
                MaskReg validMask = UpdateMask<float>(validCnt);
                // 尾轮 [cnt,roundup(cnt,VL)) 无有效数据：DIST_NORM 无掩码 load 会带进无效 lane，
                // 全程 UpdateMask 屏蔽（计算与写回均不参与），与主循环尾块同一契约（规则 3/4）；
                // CHUNK_PLANES 为 VL 整数倍，roundup(cnt,VL) 不越出 staging buffer
                if constexpr (hasGammaBeta) {
                    RegTensor<float> gReg;
                    DataCopy<float, LoadDist::DIST_NORM>(gReg, gammaAddr + off);
                    DataCopy<float, LoadDist::DIST_NORM>(vReg, varAddr + off);
                    Adds(vReg, vReg, epsilon_, validMask);
                    Sqrt<float, &scaleSqrtMode>(vReg, vReg, validMask);
                    Div<float, &scaleDivMode>(sReg, gReg, vReg, validMask);
                } else {
                    DataCopy<float, LoadDist::DIST_NORM>(vReg, varAddr + off);
                    Adds(vReg, vReg, epsilon_, validMask);
                    Sqrt(sReg, vReg, validMask);
                }
                DataCopy<float, StoreDist::DIST_NORM>(scaleAddr + off, sReg, validMask);
            }
        }
    }

    // batch_mean/batch_variance 批量透传：GM stats [elemStart, elemEnd) 经 UB 寄存器直通拷出
    __aicore__ inline void BulkCopyStats(GlobalTensor<float>& srcGm, GlobalTensor<float>& dstGm, int64_t elemStart,
                                         int64_t elemEnd)
    {
        // 每轮拷贝元素数按 x/y 队列字节容量换算成 float 数并 64 对齐（fp16 队列只有 ubTileSize*2B，
        // 且全宽 load 尾块会读到 64 对齐边界，不得超出）；
        // fp16 下 bulkChunk = ubTileSize/2，tiling 保证 ubTileSize ≥ 2*VL，故 bulkChunk ≥ VL 不为 0
        int64_t bulkChunk = tl_->ubTileSize * static_cast<int64_t>(sizeof(T)) / static_cast<int64_t>(sizeof(float));
        bulkChunk = bulkChunk / static_cast<int64_t>(VL_FP32) * static_cast<int64_t>(VL_FP32);
        for (int64_t off = elemStart; off < elemEnd;) {
            int64_t cnt = (elemEnd - off) < bulkChunk ? (elemEnd - off) : bulkChunk;
            LocalTensor<float> inUb = xQue_.AllocTensor<float>();
            DataCopyExtParams cpIn{1, static_cast<uint32_t>(cnt * sizeof(float)), 0, 0, 0};
            DataCopyPadExtParams<float> padIn{false, 0, 0, 0};
            DataCopyPad(inUb, srcGm[off], cpIn, padIn);
            xQue_.EnQue(inUb);
            inUb = xQue_.DeQue<float>();

            LocalTensor<float> outUb = yQue_.AllocTensor<float>();
            RegPassThrough((__ubuf__ float*)inUb.GetPhyAddr(), (__ubuf__ float*)outUb.GetPhyAddr(), cnt);
            yQue_.EnQue(outUb);
            outUb = yQue_.DeQue<float>();
            DataCopyPad(dstGm[off], outUb, cpIn);
            yQue_.FreeTensor(outUb);
            xQue_.FreeTensor(inUb);
            off += cnt; // 尾轮恰好到 elemEnd，避免固定步长越界
        }
    }

    // 寄存器直通拷贝（V 拥有数据，经 VECOUT 队列事件同步 V→MTE3）
    __aicore__ inline void RegPassThrough(__ubuf__ float* src, __ubuf__ float* dst, int64_t cnt)
    {
        uint16_t fullLoops = static_cast<uint16_t>(cnt / static_cast<int64_t>(VL_FP32));
        uint16_t totalLoops = static_cast<uint16_t>((cnt + static_cast<int64_t>(VL_FP32) - 1) /
                                                    static_cast<int64_t>(VL_FP32));
        uint32_t tailCount = static_cast<uint32_t>(cnt) - fullLoops * VL_FP32;
        __VEC_SCOPE__
        {
            RegTensor<float> sReg;
            MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
            for (uint16_t i = 0; i < fullLoops; i++) {
                uint32_t offset = i * VL_FP32;
                DataCopy<float, LoadDist::DIST_NORM>(sReg, src + offset);
                DataCopy<float, StoreDist::DIST_NORM>(dst + offset, sReg, fullMask);
            }
            for (uint16_t i = fullLoops; i < totalLoops; i++) { // 尾块 0 或 1 次，无 if
                uint32_t tail = tailCount;
                MaskReg tailMask = UpdateMask<float>(tail);
                uint32_t offset = i * VL_FP32;
                DataCopy<float, LoadDist::DIST_NORM>(sReg, src + offset);
                DataCopy<float, StoreDist::DIST_NORM>(dst + offset, sReg, tailMask);
            }
        }
    }

    // chunk 级处理（流水形态）：x/y 队列各 double-buffer，chunk 只占一块。
    // PrefetchChunk 先把下一 chunk 的 x 发起 MTE2，ComputeChunk 再计算当前 chunk 并异步
    // MTE3 写出——MTE2/MTE3 与 V 重叠，避免「搬入→计算→搬出」三段串行
    __aicore__ inline void PrefetchChunk(int64_t p0, int64_t cnt)
    {
        int64_t total = cnt * tl_->innerSize; // ≤ ubTileSize（chunkPlanes_ 定义保证）
        DataCopyExtParams cpIo{1, static_cast<uint32_t>(total * sizeof(T)), 0, 0, 0};
        DataCopyPadExtParams<T> padIo{false, 0, 0, 0};
        LocalTensor<T> xUb = xQue_.AllocTensor<T>();
        DataCopyPad(xUb, xGm_[(planeStart_ + p0) * tl_->innerSize], cpIo, padIo);
        xQue_.EnQue(xUb);
    }

    __aicore__ inline void ComputeChunk(int64_t p0, int64_t cnt, __ubuf__ float* meanAddr, __ubuf__ float* betaAddr)
    {
        int64_t inner = tl_->innerSize;
        int64_t gmBase = (planeStart_ + p0) * inner;
        int64_t total = cnt * inner;
        DataCopyExtParams cpIo{1, static_cast<uint32_t>(total * sizeof(T)), 0, 0, 0};

        LocalTensor<T> xUb = xQue_.DeQue<T>(); // 取最早 enqueued 的 chunk（等待其 MTE2 完成）
        LocalTensor<T> yUb = yQue_.AllocTensor<T>();
        __ubuf__ T* xAddr = (__ubuf__ T*)xUb.GetPhyAddr();
        __ubuf__ T* yAddr = (__ubuf__ T*)yUb.GetPhyAddr();
        if (inner == 1) {
            ComputeFlat(xAddr, yAddr, total, meanAddr, betaAddr);
        } else {
            ComputeBlocks(xAddr, yAddr, total, meanAddr, betaAddr);
        }

        yQue_.EnQue(yUb);
        yUb = yQue_.DeQue<T>();
        DataCopyPad(yGm_[gmBase], yUb, cpIo);
        yQue_.FreeTensor(yUb);
        xQue_.FreeTensor(xUb);
    }

    // R==1 的完全扁平计算：chunk 内第 i 个元素的统计量就是 stats[i]，按整宽 DIST_NORM
    // 直接 load（64 lane 全利用），逐元素 y=(x-mean)*scale+beta / (x-mean)/sqrt
    __aicore__ inline void ComputeFlat(__ubuf__ T* xAddr, __ubuf__ T* yAddr, int64_t extent, __ubuf__ float* meanAddr,
                                       __ubuf__ float* betaAddr)
    {
        uint16_t fullLoops = static_cast<uint16_t>(extent / static_cast<int64_t>(VL_FP32));
        uint16_t totalLoops = static_cast<uint16_t>((extent + static_cast<int64_t>(VL_FP32) - 1) /
                                                    static_cast<int64_t>(VL_FP32));
        uint32_t tailCount = static_cast<uint32_t>(extent) - fullLoops * VL_FP32;
        __VEC_SCOPE__
        {
            RegTensor<float> meanReg;
            RegTensor<float> scaleReg;
            RegTensor<float> betaReg;
            RegTensor<float> xReg;
            RegTensor<float> yReg;
            MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
            __ubuf__ float* scaleAddr = (__ubuf__ float*)scaleBuf_.Get<float>().GetPhyAddr();
            for (uint16_t i = 0; i < fullLoops; i++) {
                uint32_t offset = i * VL_FP32;
                DataCopy<float, LoadDist::DIST_NORM>(meanReg, meanAddr + offset);
                DataCopy<float, LoadDist::DIST_NORM>(scaleReg, scaleAddr + offset);
                if constexpr (hasGammaBeta) {
                    DataCopy<float, LoadDist::DIST_NORM>(betaReg, betaAddr + offset);
                }
                LoadXToFp32(xAddr, xReg, fullMask, offset);
                Sub(yReg, xReg, meanReg, fullMask);
                if constexpr (hasGammaBeta) {
                    Reg::MulDstAdd(yReg, scaleReg, betaReg, fullMask);
                } else {
                    Div(yReg, yReg, scaleReg, fullMask);
                }
                StoreYFromFp32(yAddr, yReg, fullMask, offset);
            }
            for (uint16_t i = fullLoops; i < totalLoops; i++) { // 尾块 0 或 1 次，无 if
                uint32_t tail = tailCount;
                MaskReg tailMask = UpdateMask<float>(tail);
                uint32_t offset = i * VL_FP32;
                DataCopy<float, LoadDist::DIST_NORM>(meanReg, meanAddr + offset);
                DataCopy<float, LoadDist::DIST_NORM>(scaleReg, scaleAddr + offset);
                if constexpr (hasGammaBeta) {
                    DataCopy<float, LoadDist::DIST_NORM>(betaReg, betaAddr + offset);
                }
                LoadXToFp32(xAddr, xReg, tailMask, offset);
                Sub(yReg, xReg, meanReg, tailMask);
                if constexpr (hasGammaBeta) {
                    Reg::MulDstAdd(yReg, scaleReg, betaReg, tailMask);
                } else {
                    Div(yReg, yReg, scaleReg, tailMask);
                }
                StoreYFromFp32(yAddr, yReg, tailMask, offset);
            }
        }
    }

    // chunk 内按 64 元素对齐块计算（R>=2）：块内可能跨越多个 plane，各统计量先用 DIST_BRC_B32
    // 广播出块首 plane 的值，再对每个 plane 边界用 UpdateMask(边界 lane) + Select 把 [边界,64)
    // lane 换成新 plane 的值（k 递增叠加，块内至多 ceil(64/R) 个边界）；
    // x/y 始终按 64 元素（fp16 为 128B）对齐访问，故 R 取任意值都不会出现非对齐向量访存。
    // 每块前导的 BRC/Select 是长延迟依赖链，故两个块放进同一个 VEC_SCOPE 交错执行，
    // 让两条链互相掩盖（实测 R≈200 多 plane 场景收益显著）
    __aicore__ inline void ComputeBlocks(__ubuf__ T* xAddr, __ubuf__ T* yAddr, int64_t extent, __ubuf__ float* meanAddr,
                                         __ubuf__ float* betaAddr)
    {
        // chunk 模式下 cnt*R ≤ ubTileSize，全部下标可安全收窄到 32 位（signed：
        // bisheng 后端对 unsigned 32bit 整除会降级成 64bit 整除而报错，signed 32bit 才支持）；
        // 块级控制流放在 VEC_SCOPE 外（与 ProcessPlane/ComputeTile 同构：标量循环里每次进
        // VEC_SCOPE），VEC_SCOPE 内只保留单层 plane 边界循环
        int32_t limit = static_cast<int32_t>(extent);
        uint16_t totalBlocks = static_cast<uint16_t>((limit + static_cast<int32_t>(VL_FP32) - 1) /
                                                     static_cast<int32_t>(VL_FP32));
        uint16_t b = 0;
        for (; static_cast<uint16_t>(b + 2) <= totalBlocks; b = static_cast<uint16_t>(b + 2)) {
            __VEC_SCOPE__
            {
                ComputeBlockBody(xAddr, yAddr, b, limit, meanAddr, betaAddr);
                ComputeBlockBody(xAddr, yAddr, static_cast<uint16_t>(b + 1), limit, meanAddr, betaAddr);
            }
        }
        if (b < totalBlocks) {
            __VEC_SCOPE__ { ComputeBlockBody(xAddr, yAddr, b, limit, meanAddr, betaAddr); }
        }
    }

    // 单个 64 元素对齐块的寄存器计算体（不自带 VEC_SCOPE，供 ComputeBlocks 在一个 scope 内
    // 连续排布 1~4 块；块内跨 plane 的统计量用 BRC 广播 + Select 链按 lane 拼装）
    __aicore__ inline void ComputeBlockBody(__ubuf__ T* xAddr, __ubuf__ T* yAddr, uint16_t b, int32_t limit,
                                            __ubuf__ float* meanAddr, __ubuf__ float* betaAddr)
    {
        int32_t inner = static_cast<int32_t>(tl_->innerSize);
        int32_t elemOff = static_cast<int32_t>(b) * static_cast<int32_t>(VL_FP32);
        int32_t remain = limit - elemOff;
        uint32_t valid = static_cast<uint32_t>(remain < static_cast<int32_t>(VL_FP32) ? remain :
                                                                                        static_cast<int32_t>(VL_FP32));
        int32_t p0 = elemOff / inner;
        int32_t pEnd = (elemOff + static_cast<int32_t>(valid) - 1) / inner;
        uint16_t boundNum = static_cast<uint16_t>(pEnd - p0);
        __ubuf__ float* scaleAddr = (__ubuf__ float*)scaleBuf_.Get<float>().GetPhyAddr();
        RegTensor<float> meanReg;
        RegTensor<float> scaleReg;
        RegTensor<float> betaReg;
        RegTensor<float> bcastReg;
        RegTensor<float> xReg;
        RegTensor<float> yReg;
        MaskReg blockMask = UpdateMask<float>(valid);
        DataCopy<float, LoadDist::DIST_BRC_B32>(meanReg, meanAddr + p0);
        DataCopy<float, LoadDist::DIST_BRC_B32>(scaleReg, scaleAddr + p0);
        if constexpr (hasGammaBeta) {
            DataCopy<float, LoadDist::DIST_BRC_B32>(betaReg, betaAddr + p0);
        }
        for (uint16_t k = 1; k <= boundNum; k++) {
            // 第 k 个边界 lane：plane (p0+k) 在本块中的起始 lane
            uint32_t lane = static_cast<uint32_t>((p0 + static_cast<int32_t>(k)) * inner - elemOff);
            MaskReg lowMask = UpdateMask<float>(lane);
            DataCopy<float, LoadDist::DIST_BRC_B32>(bcastReg, meanAddr + p0 + k);
            Select(meanReg, meanReg, bcastReg, lowMask);
            DataCopy<float, LoadDist::DIST_BRC_B32>(bcastReg, scaleAddr + p0 + k);
            Select(scaleReg, scaleReg, bcastReg, lowMask);
            if constexpr (hasGammaBeta) {
                DataCopy<float, LoadDist::DIST_BRC_B32>(bcastReg, betaAddr + p0 + k);
                Select(betaReg, betaReg, bcastReg, lowMask);
            }
        }
        LoadXToFp32(xAddr, xReg, blockMask, static_cast<uint32_t>(elemOff));
        Sub(yReg, xReg, meanReg, blockMask);
        if constexpr (hasGammaBeta) {
            Reg::MulDstAdd(yReg, scaleReg, betaReg, blockMask);
        } else {
            Div(yReg, yReg, scaleReg, blockMask);
        }
        StoreYFromFp32(yAddr, yReg, blockMask, static_cast<uint32_t>(elemOff));
    }

    // 单 plane 的 R 维流式计算：x/y 双缓冲流水，tile 内寄存器直通
    __aicore__ inline void ProcessPlane(int64_t p, uint32_t j, __ubuf__ float* meanAddr, __ubuf__ float* gammaAddr,
                                        __ubuf__ float* betaAddr)
    {
        int64_t gmBase = p * tl_->innerSize + rStart_;
        int64_t ubTile = tl_->ubTileSize;
        for (int64_t off = 0; off < myR_;) {
            int64_t remain = myR_ - off;
            int64_t extent = remain < ubTile ? remain : ubTile;
            LocalTensor<T> xUb = xQue_.AllocTensor<T>();
            DataCopyExtParams cpIn{1, static_cast<uint32_t>(extent * sizeof(T)), 0, 0, 0};
            DataCopyPadExtParams<T> padIn{false, 0, 0, 0};
            DataCopyPad(xUb, xGm_[gmBase + off], cpIn, padIn);
            xQue_.EnQue(xUb);
            xUb = xQue_.DeQue<T>();

            LocalTensor<T> yUb = yQue_.AllocTensor<T>();
            ComputeTile((__ubuf__ T*)xUb.GetPhyAddr(), (__ubuf__ T*)yUb.GetPhyAddr(), j, extent, meanAddr, betaAddr);

            yQue_.EnQue(yUb);
            yUb = yQue_.DeQue<T>();
            DataCopyPad(yGm_[gmBase + off], yUb, cpIn);
            yQue_.FreeTensor(yUb);
            xQue_.FreeTensor(xUb);
            off += extent; // 尾轮恰好到 myR_，避免固定步长越界
        }
    }

    // 单 tile 主计算：tile 前导广播 load 预计算的 scale/sqrt（每 chunk 一次，见 PrecomputeScale），
    // 随后满块 for + 尾块 0/1 次 for（VF 内无 if）
    __aicore__ inline void ComputeTile(__ubuf__ T* xAddr, __ubuf__ T* yAddr, uint32_t j, int64_t extent,
                                       __ubuf__ float* meanAddr, __ubuf__ float* betaAddr)
    {
        uint16_t fullLoops = static_cast<uint16_t>(extent / static_cast<int64_t>(VL_FP32));
        uint16_t totalLoops = static_cast<uint16_t>((extent + static_cast<int64_t>(VL_FP32) - 1) /
                                                    static_cast<int64_t>(VL_FP32));
        uint32_t tailCount = static_cast<uint32_t>(extent) - fullLoops * VL_FP32;
        __VEC_SCOPE__
        {
            RegTensor<float> meanReg;
            RegTensor<float> sqrtReg;
            RegTensor<float> betaReg;
            RegTensor<float> xReg;
            RegTensor<float> yReg;
            MaskReg fullMask = CreateMask<float, MaskPattern::ALL>();
            __ubuf__ float* scaleAddr = (__ubuf__ float*)scaleBuf_.Get<float>().GetPhyAddr();
            // tile 前导：mean 与预计算的 scale（gb）/ sqrt（nogb）广播进寄存器
            DataCopy<float, LoadDist::DIST_BRC_B32>(meanReg, meanAddr + j);
            DataCopy<float, LoadDist::DIST_BRC_B32>(sqrtReg, scaleAddr + j);
            if constexpr (hasGammaBeta) {
                DataCopy<float, LoadDist::DIST_BRC_B32>(betaReg, betaAddr + j);
            }
            for (uint16_t i = 0; i < fullLoops; i++) {
                uint32_t offset = i * VL_FP32;
                LoadXToFp32(xAddr, xReg, fullMask, offset);
                Sub(yReg, xReg, meanReg, fullMask);
                if constexpr (hasGammaBeta) {
                    Reg::MulDstAdd(yReg, sqrtReg, betaReg, fullMask);
                } else {
                    Div(yReg, yReg, sqrtReg, fullMask);
                }
                StoreYFromFp32(yAddr, yReg, fullMask, offset);
            }
            for (uint16_t i = fullLoops; i < totalLoops; i++) { // 尾块 0 或 1 次，无 if
                uint32_t tail = tailCount;
                MaskReg tailMask = UpdateMask<float>(tail);
                uint32_t offset = i * VL_FP32;
                LoadXToFp32(xAddr, xReg, tailMask, offset);
                Sub(yReg, xReg, meanReg, tailMask);
                if constexpr (hasGammaBeta) {
                    Reg::MulDstAdd(yReg, sqrtReg, betaReg, tailMask);
                } else {
                    Div(yReg, yReg, sqrtReg, tailMask);
                }
                StoreYFromFp32(yAddr, yReg, tailMask, offset);
            }
        }
    }

private:
    static constexpr int64_t CHUNK_PLANES = 512; // 统计量 staging 容量（4 队列 × 512 × 4B = 8KB），
                                                 // 同时是跨 plane chunk DMA 的 plane 数上限（64 的整数倍）
    static constexpr int64_t CHUNK_MAX_INNER = 512; // chunk 扁平化仅用于 R ≤ 512 的小 R 场景；
                                                    // 更大的 R 逐 plane 流式路径（双缓冲满流水）更快
    static constexpr uint32_t DOUBLE_BUFFER = 2;

    TPipe* pipe_ = nullptr;
    const INInferV2TilingData* tl_ = nullptr;
    int64_t rIdx_ = 0;
    int64_t planeStart_ = 0;
    int64_t planeNum_ = 0;
    int64_t chunkPlanes_ = 1;
    int64_t rStart_ = 0;
    int64_t myR_ = 0;
    bool copyBatchMean_ = false;
    bool copyBatchVar_ = false;
    float epsilon_ = 1e-5f;

    GlobalTensor<T> xGm_;
    GlobalTensor<T> yGm_;
    GlobalTensor<float> meanGm_;
    GlobalTensor<float> varGm_;
    GlobalTensor<float> gammaGm_;
    GlobalTensor<float> betaGm_;
    GlobalTensor<float> batchMeanGm_;
    GlobalTensor<float> batchVarGm_;

    TQue<QuePosition::VECIN, 2> xQue_;
    TQue<QuePosition::VECOUT, 2> yQue_;
    TQue<QuePosition::VECIN, 1> meanQue_;
    TQue<QuePosition::VECIN, 1> varQue_;
    TBuf<> scaleBuf_; // 每 chunk 预计算的 scale(gb)/sqrt(nogb)，64 fp32
    TQue<QuePosition::VECIN, 1> gammaQue_;
    TQue<QuePosition::VECIN, 1> betaQue_;
};

} // namespace INInferV2Ops

#endif // IN_INFER_V2_H
