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
 * \file batch_norm_grad_ext2_train_channel_lane.h
 * \brief training 的 “lane = 通道” 模板（tiling key 1200，见 batch_norm_grad_ext2.cpp）。
 */

#ifndef __BATCH_NORM_GRAD_EXT2_TRAIN_CHANNEL_LANE_H__
#define __BATCH_NORM_GRAD_EXT2_TRAIN_CHANNEL_LANE_H__

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "batch_norm_grad_ext2_common.h"
#include "batch_norm_grad_ext2_comp_sum.h"

namespace BatchNormGradExt2 {
using namespace AscendC;

// ---------------------------------------------------------------------------------------------
// 为什么需要这个模板（证据：L1_272，NCHW 1x264983x4x1，fp32，training）
//
// 走 10000000（BatchNormGradExt2RARFullLoad）时 msprof：Task Duration 1263us，
// aiv_vec_ratio = 0.985、aiv_mte2_ratio = 0.025 —— 不是访存受限，而是逐通道串行：
// 每通道约 5 条向量指令、每条只覆盖 R = 4 条 lane（64 lane 只用 4 条 = 6%），
// 再叠加每通道一次的 4B/32B mean/rstd/gamma/dbeta/dgamma 搬运和队列同步，
// 实测 ≈ 340ns/通道 × 264983/72 ≈ 3680 通道/核 ≈ 1.2ms。
//
// 本模板把 lane 换成通道（通道 tile = VL_FP32 = 64）：
//   * 一条向量指令一次覆盖 64 个通道；
//   * dy/x 用 NDDMA 二维转置（common.h 的 CopyInTransposeTile）从 [curCh][r0] 搬成
//     [r0][64]，与 infer 的 useChannelLane_ 分支（batch_norm_grad_ext2_infer.h）同款；
//   * mean/rstd/gamma/dbeta/dgamma 一次搬 64 个通道（256B，而不是 64 次 4B/32B）；
//   * dgamma/dbeta 与 golden 同代数：dbeta = S0、dgamma = rstd*(S1 - mean*S0)，
//     S0 = Σ dy、S1 = Σ x*dy 用 comp_sum.h 的双 fp32 补偿累加，只 CompRound 一次；
//   * dx 用 rar_split_core_r0.h CalcOutput 的同一套逐元素链（dbeta/R、dgamma/R 用
//     CompExactDivisorQuotient 按精确整数 R 求两字商），fp32 输出直接落盘。
//
// 与 1100 / 1000 模板的差别：这里按 **A 轴**切核，每个 channel 的整条 R 都在同一个核里，
// dgamma/dbeta 的 finalize 是核内本地操作，所以**不需要跨核 partial + SyncAll**，
// 也不需要 workspace（1100 模板的 [word][core][channel] 布局是为“按 R 切核”准备的）。
//
// 输出转置（dx）：UB 里是 [r][lane]，GM 上是 [r1][channel][r0]（channel 步长 = r0*4B）。
// 不能用 DataCopyPad 直接跨步落盘：UB->GM 的源侧间隔单位是 dataBlock(32B)
// （DataCopyPad_UBToGM 文档：srcStride “源操作数的逻辑位置为 VECIN/VECOUT，单位为 dataBlock”），
// 无法按 4B 逐 channel 散播。所以在寄存器里把 [r][通道] 转成 [通道][r0] 连续布局，
// 再按 r1 行一次 DataCopyPad 搬出（blockLen = curCh*r0*4B，dst 无间隔）。
// ---------------------------------------------------------------------------------------------

template <typename DY_TYPE, typename WEIGHT_TYPE>
class BatchNormGradExt2TrainChannelLane {
public:
    // dy/x/dx 双缓冲（搬入与计算重叠）；通道 tile 固定为一条向量宽度
    static constexpr int32_t BUFFER_NUM = 2;
    static constexpr int64_t LANE = static_cast<int64_t>(VL_FP32);

    __aicore__ inline BatchNormGradExt2TrainChannelLane(TPipe* pipeIn,
                                                        const BatchNormGradExt2TrainChannelLaneTilingData* tilingDataIn)
    {
        pipe_ = pipeIn;
        tilingData_ = tilingDataIn;
    }

    __aicore__ inline void Init(GM_ADDR dy, GM_ADDR x, GM_ADDR mean, GM_ADDR rstd, GM_ADDR gamma, GM_ADDR dx,
                                GM_ADDR dgamma, GM_ADDR dbeta)
    {
        blkIdx_ = static_cast<int64_t>(GetBlockIdx());
        r1Dim_ = tilingData_->r1Dim;
        aDim_ = tilingData_->aDim;
        r0Dim_ = tilingData_->r0Dim;
        rLen_ = r1Dim_ * r0Dim_;

        // 通道区间：前 tailBlockNum 个核各多 1 个通道（与 base tiling 的 former/tail 同构）。
        // host 的 IsCapable 保证 usedCoreNums >= 1，blockDim 也按 usedCoreNums 下发。
        if (blkIdx_ < tilingData_->tailBlockNum) {
            chOffset_ = blkIdx_ * tilingData_->tailBlockDim;
            chNum_ = tilingData_->tailBlockDim;
        } else {
            chOffset_ = tilingData_->tailBlockNum * tilingData_->tailBlockDim +
                        (blkIdx_ - tilingData_->tailBlockNum) * tilingData_->formerBlockDim;
            chNum_ = tilingData_->formerBlockDim;
        }

        // 精确整数 R 的除法常量：R > 2^24 且不可被 fp32 精确表示时 fl32(R) != R，
        // 用倒数的普通写法会让整通道的商同号偏 (R - fl32(R))/R（L1_065 的根因）。
        // 与 1100 模板 Init 同款：kernel 侧禁用 double，所以用 ExactDivisorNegDelta 一次算好。
        const float rLenFp32 = static_cast<float>(rLen_);
        hRecipVal_ = 1.0f / rLenFp32;
        hNegDelta_ = Comp::ExactDivisorNegDelta(rLen_);

        dyGm_.SetGlobalBuffer((__gm__ DY_TYPE*)(dy));
        xGm_.SetGlobalBuffer((__gm__ DY_TYPE*)(x));
        meanGm_.SetGlobalBuffer((__gm__ float*)(mean));
        rstdGm_.SetGlobalBuffer((__gm__ float*)(rstd));
        gammaGm_.SetGlobalBuffer((__gm__ WEIGHT_TYPE*)(gamma));
        dxGm_.SetGlobalBuffer((__gm__ DY_TYPE*)(dx));
        dgammaGm_.SetGlobalBuffer((__gm__ WEIGHT_TYPE*)(dgamma));
        dbetaGm_.SetGlobalBuffer((__gm__ WEIGHT_TYPE*)(dbeta));

        InitBuffers();
    }

    __aicore__ inline void Process()
    {
        // 本模板只对 fp32 dy / fp32 weight 实现（host IsCapable 已把这两条写死）。
        // fp16 dx 在 golden 里是“fp64 算完只舍入一次”，本模板的 dx 走单链 fp32 + 直接落盘，
        // 需要 StoreDxSingleRounded 的残差/中点修正（common.h）才能对齐，这里刻意不做；
        // 因此 fp16 实例化只保留空实现 —— 只要 host 判据不出错，永远不会被路由到。
        if constexpr (IsSameType<DY_TYPE, float>::value && IsSameType<WEIGHT_TYPE, float>::value) {
            if (chNum_ <= 0) {
                return;
            }
            for (int64_t chDone = 0; chDone < chNum_; chDone += LANE) {
                int64_t curCh = chNum_ - chDone;
                if (curCh > LANE) {
                    curCh = LANE;
                }
                ProcessTile(chOffset_ + chDone, curCh);
            }
        }
    }

private:
    __aicore__ inline void InitBuffers()
    {
        const int64_t tileElems = rLen_ * LANE; // <= 8 * 64 = 512
        pipe_->InitBuffer(dyInQue_, BUFFER_NUM, tileElems * sizeof(DY_TYPE));
        pipe_->InitBuffer(xInQue_, BUFFER_NUM, tileElems * sizeof(DY_TYPE));
        pipe_->InitBuffer(dxOutQue_, BUFFER_NUM, tileElems * sizeof(DY_TYPE));
        // dx 计算与寄存器内转置之间用 UB 的 [r1][r0][lane] 暂存衔接。拆成两个 __VEC_SCOPE__
        // 是为了把每段的 RegTensor 数量压在 ~12 个以内：本仓库踩过 scbzi 立即数 [-512,511]
        // 越界的坑（一次声明十几个 RegTensor 会编译失败）。
        pipe_->InitBuffer(dxStageBuf_, tileElems * sizeof(float));

        const int64_t laneBytes = LANE * sizeof(float);
        pipe_->InitBuffer(meanLaneQue_, BUFFER_NUM, laneBytes);
        pipe_->InitBuffer(rstdLaneQue_, BUFFER_NUM, laneBytes);
        pipe_->InitBuffer(gammaLaneQue_, BUFFER_NUM, LANE * sizeof(WEIGHT_TYPE));
        pipe_->InitBuffer(dbetaLaneQue_, BUFFER_NUM, laneBytes);
        pipe_->InitBuffer(dgammaLaneQue_, BUFFER_NUM, laneBytes);
    }

    // 搬入一个通道 tile：dy/x 转置成 [r1][r0][lane]（lane = 通道），小 shape 按通道整段搬。
    __aicore__ inline void CopyInTile(int64_t chBase, int64_t curCh)
    {
        LocalTensor<DY_TYPE> dy = dyInQue_.template AllocTensor<DY_TYPE>();
        LocalTensor<DY_TYPE> x = xInQue_.template AllocTensor<DY_TYPE>();
        const int64_t perR1 = r0Dim_ * LANE;
        const int64_t chOff = chBase * r0Dim_;
        for (int64_t r1 = 0; r1 < r1Dim_; ++r1) {
            const int64_t srcOff = r1 * (aDim_ * r0Dim_) + chOff;
            // dst[c' * LANE + r] = src[c' * r0 + r]：与 infer 的 CopyInChannelTile 同一调用形式
            // （900000/910001/910002 已线上验证过的 NDDMA 转置搬运）
            CopyInTransposeTile<DY_TYPE>(dy[r1 * perR1], dyGm_[srcOff], curCh, r0Dim_, r0Dim_, LANE);
            CopyInTransposeTile<DY_TYPE>(x[r1 * perR1], xGm_[srcOff], curCh, r0Dim_, r0Dim_, LANE);
        }
        dyInQue_.EnQue(dy);
        xInQue_.EnQue(x);

        LocalTensor<float> mean = meanLaneQue_.template AllocTensor<float>();
        CopyIn<float>(mean, meanGm_[chBase], curCh);
        meanLaneQue_.EnQue(mean);

        LocalTensor<float> rstd = rstdLaneQue_.template AllocTensor<float>();
        CopyIn<float>(rstd, rstdGm_[chBase], curCh);
        rstdLaneQue_.EnQue(rstd);

        LocalTensor<WEIGHT_TYPE> gamma = gammaLaneQue_.template AllocTensor<WEIGHT_TYPE>();
        CopyIn<WEIGHT_TYPE>(gamma, gammaGm_[chBase], curCh);
        gammaLaneQue_.EnQue(gamma);
    }

    // 一趟：S0 = Σ_r dy、S1 = Σ_r x*dy（lane = 通道，R 在 lane 内串行）+ finalize。
    // finalize 结果（fp32，单次舍入）写到 UB 的两个 lane 缓冲：既落 GM，也给同一 tile 的 dx 复用。
    __aicore__ inline void ReduceAndFinalize(__local_mem__ void* dyAddr, __local_mem__ void* xAddr,
                                             __local_mem__ void* meanAddr, __local_mem__ void* rstdAddr,
                                             __local_mem__ void* dbetaAddr, __local_mem__ void* dgammaAddr,
                                             uint32_t curCh)
    {
        uint32_t lanes = curCh;
        __VEC_SCOPE__
        {
            MaskReg chMask = MicroAPI::UpdateMask<float>(lanes);
            MaskReg all = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
            RegTensor<float> s0Hi, s0Lo, s1Hi, s1Lo, regDy, regX;
            MicroAPI::Duplicate(s0Hi, 0.0f, all);
            MicroAPI::Duplicate(s0Lo, 0.0f, all);
            MicroAPI::Duplicate(s1Hi, 0.0f, all);
            MicroAPI::Duplicate(s1Lo, 0.0f, all);
            for (uint16_t r1 = 0; r1 < static_cast<uint16_t>(r1Dim_); ++r1) {
                for (uint16_t r = 0; r < static_cast<uint16_t>(r0Dim_); ++r) {
                    uint32_t offset = static_cast<uint32_t>((r1 * r0Dim_ + r) * LANE);
                    LoadOneTensor<DY_TYPE>(dyAddr, regDy, chMask, offset);
                    Comp::CompAdd<DY_TYPE>(s0Hi, s0Lo, regDy, chMask);
                    LoadOneTensor<DY_TYPE>(xAddr, regX, chMask, offset);
                    Comp::CompAddProduct<DY_TYPE>(s1Hi, s1Lo, regX, regDy, chMask);
                }
            }
            RegTensor<float> regMean, regRstd, dgFinal, dbFinal;
            LoadOneTensor<float>(meanAddr, regMean, chMask, 0);
            LoadOneTensor<float>(rstdAddr, regRstd, chMask, 0);
            // dgamma = rstd*(S1 - mean*S0)、dbeta = S0：全程双 fp32，只 CompRound 一次
            // （与 golden 的“fp64 算完只舍入一次”对齐；与 infer useChannelLane_ 同一套 helper）
            Comp::CompFinalizeDgammaDbeta(s1Hi, s1Lo, s0Hi, s0Lo, regMean, regRstd, chMask, dgFinal, dbFinal);
            StoreOneTensor<float>(dgammaAddr, dgFinal, chMask, 0);
            StoreOneTensor<float>(dbetaAddr, dbFinal, chMask, 0);
        }
    }

    // 二趟：dx = ((dy - dbeta/R) - ((x-mean)*rstd)*(dgamma/R)) * rstd * gamma，逐 r 一个 lane 向量。
    __aicore__ inline void ComputeDx(__local_mem__ void* dyAddr, __local_mem__ void* xAddr,
                                     __local_mem__ void* meanAddr, __local_mem__ void* rstdAddr,
                                     __local_mem__ void* gammaAddr, __local_mem__ void* dbetaAddr,
                                     __local_mem__ void* dgammaAddr, __local_mem__ float* stageAddr, uint32_t curCh)
    {
        const float rCountVal = static_cast<float>(rLen_);
        uint32_t lanes = curCh;
        __VEC_SCOPE__
        {
            MaskReg chMask = MicroAPI::UpdateMask<float>(lanes);
            RegTensor<float> regMean, regRstd, regGamma, regDb, regDg, regZero;
            RegTensor<float> dbQ0, dbQ1, dgQ0, dgQ1, regDy, regX;
            LoadOneTensor<float>(meanAddr, regMean, chMask, 0);
            LoadOneTensor<float>(rstdAddr, regRstd, chMask, 0);
            LoadOneTensor<WEIGHT_TYPE>(gammaAddr, regGamma, chMask, 0);
            LoadOneTensor<float>(dbetaAddr, regDb, chMask, 0);
            LoadOneTensor<float>(dgammaAddr, regDg, chMask, 0);
            // dbeta/R、dgamma/R 用**精确整数 R** 的两字商（rar_split_core_r0.h CalcOutput 同款）：
            // R > 2^24 时 fl32(R) != R，普通 Div / 倒数乘法会让整通道的商同号偏，
            // 该偏差逐元素带出、不随元素平均掉（RMSE 上是纯偏置）。
            // 本用例 R = 4 时 c1 == 0、修正项为 ±0，与普通写法逐位一致。
            Comp::CompExactDivisorQuotient(dbQ0, dbQ1, regDb, hRecipVal_, rCountVal, hNegDelta_, chMask);
            Comp::CompExactDivisorQuotient(dgQ0, dgQ1, regDg, hRecipVal_, rCountVal, hNegDelta_, chMask);
            // MulAddDst 是 dst += a*b，dscale/R 这一项要**减**，取负存一次
            MicroAPI::Duplicate(regZero, 0.0f, chMask);
            MicroAPI::Sub<float, MicroAPI::MaskMergeMode::ZEROING>(dgQ0, regZero, dgQ0, chMask);
            MicroAPI::Sub<float, MicroAPI::MaskMergeMode::ZEROING>(dgQ1, regZero, dgQ1, chMask);
            for (uint16_t rIdx = 0; rIdx < static_cast<uint16_t>(rLen_); ++rIdx) {
                uint32_t offset = static_cast<uint32_t>(rIdx) * static_cast<uint32_t>(LANE);
                LoadOneTensor<DY_TYPE>(dyAddr, regDy, chMask, offset);
                LoadOneTensor<DY_TYPE>(xAddr, regX, chMask, offset);
                // 逐元素链与 1100 模板 CalcOutput 逐条对齐（含“两字常量化”的 MulAddDst），
                // 保证同一元素在两个训练模板上的舍入序列相同。
                MicroAPI::Sub<float, MicroAPI::MaskMergeMode::ZEROING>(regX, regX, regMean, chMask);
                MicroAPI::Mul<float, MicroAPI::MaskMergeMode::ZEROING>(regX, regX, regRstd, chMask);
                MicroAPI::Sub<float, MicroAPI::MaskMergeMode::ZEROING>(regDy, regDy, dbQ0, chMask);
                MicroAPI::MulAddDst<float, MicroAPI::MaskMergeMode::ZEROING>(regDy, regX, dgQ0, chMask);
                MicroAPI::MulAddDst<float, MicroAPI::MaskMergeMode::ZEROING>(regDy, regX, dgQ1, chMask);
                MicroAPI::Mul<float, MicroAPI::MaskMergeMode::ZEROING>(regX, regDy, regRstd, chMask);
                MicroAPI::Mul<float, MicroAPI::MaskMergeMode::ZEROING>(regX, regX, regGamma, chMask);
                StoreOneTensor<float>(stageAddr, regX, chMask, offset);
            }
        }
    }

    // [r][lane]（lane = 通道）-> [通道][r0]（通道主序、r0 连续），供一次 DataCopyPad 落盘。
    //
    // 实现：用 b64（RegTraitNumTwo）寄存器的两个半区承载“一个通道的一对 r 值”。
    //   一个 b64 TraitTwo 寄存器 = 64 个 b64 元素；按 asc-devkit 的 TraitOneToTraitTwo /
    //   TraitTwoToTraitOne 实现，reg[0] 是每个元素的低 32bit、reg[1] 是高 32bit。因此
    //   (reg[0] = r_a 的 64 个通道, reg[1] = r_b 的 64 个通道) 恰好表示“每通道 (r_a, r_b)”，
    //   而 b64 单寄存器搬出（DataCopy/StoreAlign 的 RegTraitNumTwo 分支）会在内部做一次
    //   32bit Interleave 把 (低半区, 高半区) 还原成 128 个连续 float —— 正是 [通道][r] 布局。
    //   * r0 == 2：一个 b64 寄存器即可（64 通道 × 2 float = 128 float）；
    //   * r0 == 4：先按 b64 交织 pair(r0,r1) 与 pair(r2,r3)（Interleave 语义：src0/src1 的
    //     前半交替写 dst0、后半交替写 dst1，见 data_reorder/Interleave.md），得到
    //     “通道 0..31” 与 “通道 32..63” 两个 b64 寄存器，再各自搬出。
    // host 的 IsCapable 只放行 r0 ∈ {2, 4}，与这里的两条实现一一对应。
    __aicore__ inline void TransposeTileToChannelMajor(__local_mem__ float* src, __local_mem__ DY_TYPE* dst)
    {
        using B64T2 = MicroAPI::RegTensor<uint64_t, MicroAPI::RegTraitNumTwo>;
        __local_mem__ float* outPtr = (__local_mem__ float*)dst;
        const uint32_t laneOff = static_cast<uint32_t>(LANE);
        if (tilingData_->r0Dim == 2) {
            __VEC_SCOPE__
            {
                MaskReg all = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
                B64T2 pair;
                LoadOneTensor<float>(src, (RegTensor<float>&)pair.reg[0], all, 0);
                LoadOneTensor<float>(src, (RegTensor<float>&)pair.reg[1], all, laneOff);
                // 128 个连续 float = 64 个通道的 (r0, r1)
                MicroAPI::DataCopy((__local_mem__ uint64_t*)outPtr, pair, all);
            }
        } else { // r0 == 4
            __VEC_SCOPE__
            {
                MaskReg all = MicroAPI::CreateMask<float, MicroAPI::MaskPattern::ALL>();
                B64T2 pairLo, pairHi, outLo, outHi;
                LoadOneTensor<float>(src, (RegTensor<float>&)pairLo.reg[0], all, 0);
                LoadOneTensor<float>(src, (RegTensor<float>&)pairLo.reg[1], all, laneOff);
                LoadOneTensor<float>(src, (RegTensor<float>&)pairHi.reg[0], all, 2 * laneOff);
                LoadOneTensor<float>(src, (RegTensor<float>&)pairHi.reg[1], all, 3 * laneOff);
                MicroAPI::Interleave(outLo, outHi, pairLo, pairHi);
                // outLo = 通道 0..31（每通道 4 个连续 float），outHi = 通道 32..63
                MicroAPI::DataCopy((__local_mem__ uint64_t*)outPtr, outLo, all);
                MicroAPI::DataCopy((__local_mem__ uint64_t*)(outPtr + 2 * LANE), outHi, all);
            }
        }
    }

    // 每个 r1 行一次连续搬运：GM 上 [r1][channel][r0] 的 (chBase, chBase+curCh) 段是
    // curCh*r0 个连续元素（channel 步长恰为 r0）。
    __aicore__ inline void CopyOutDx(const LocalTensor<DY_TYPE>& dxT, int64_t curCh, int64_t chBase)
    {
        DataCopyExtParams params;
        params.blockCount = 1;
        params.blockLen = static_cast<uint32_t>(curCh * r0Dim_ * sizeof(DY_TYPE));
        params.srcStride = 0;
        params.dstStride = 0;
        for (int64_t r1 = 0; r1 < r1Dim_; ++r1) {
            const int64_t gmOff = r1 * (aDim_ * r0Dim_) + chBase * r0Dim_;
            DataCopyPad<DY_TYPE, PaddingMode::Normal>(dxGm_[gmOff], dxT[r1 * r0Dim_ * LANE], params);
        }
    }

    __aicore__ inline void ProcessTile(int64_t chBase, int64_t curCh)
    {
        CopyInTile(chBase, curCh);

        LocalTensor<DY_TYPE> dyT = dyInQue_.template DeQue<DY_TYPE>();
        LocalTensor<DY_TYPE> xT = xInQue_.template DeQue<DY_TYPE>();
        LocalTensor<float> meanT = meanLaneQue_.template DeQue<float>();
        LocalTensor<float> rstdT = rstdLaneQue_.template DeQue<float>();
        LocalTensor<WEIGHT_TYPE> gammaT = gammaLaneQue_.template DeQue<WEIGHT_TYPE>();

        LocalTensor<float> dgT = dgammaLaneQue_.template AllocTensor<float>();
        LocalTensor<float> dbT = dbetaLaneQue_.template AllocTensor<float>();

        ReduceAndFinalize((__local_mem__ void*)dyT.GetPhyAddr(), (__local_mem__ void*)xT.GetPhyAddr(),
                          (__local_mem__ void*)meanT.GetPhyAddr(), (__local_mem__ void*)rstdT.GetPhyAddr(),
                          (__local_mem__ void*)dbT.GetPhyAddr(), (__local_mem__ void*)dgT.GetPhyAddr(),
                          static_cast<uint32_t>(curCh));
        dgammaLaneQue_.EnQue(dgT);
        dbetaLaneQue_.EnQue(dbT);
        dgT = dgammaLaneQue_.template DeQue<float>();
        dbT = dbetaLaneQue_.template DeQue<float>();

        // dgamma / dbeta 的最终值（fp32、单次舍入）先落 GM；同一份 UB 数据继续给 dx 用，
        // 所以这里不能 FreeTensor，等 dx 用完再释放（缓冲复用由队列在下次 Alloc 时同步）。
        CopyOut<WEIGHT_TYPE>(dgammaGm_[chBase], dgT, curCh);
        CopyOut<WEIGHT_TYPE>(dbetaGm_[chBase], dbT, curCh);

        LocalTensor<float> stageT = dxStageBuf_.template Get<float>();
        ComputeDx((__local_mem__ void*)dyT.GetPhyAddr(), (__local_mem__ void*)xT.GetPhyAddr(),
                  (__local_mem__ void*)meanT.GetPhyAddr(), (__local_mem__ void*)rstdT.GetPhyAddr(),
                  (__local_mem__ void*)gammaT.GetPhyAddr(), (__local_mem__ void*)dbT.GetPhyAddr(),
                  (__local_mem__ void*)dgT.GetPhyAddr(), (__local_mem__ float*)stageT.GetPhyAddr(),
                  static_cast<uint32_t>(curCh));
        // 两段 __VEC_SCOPE__ 通过 UB 交接：V 指令同流水天然有序，这里再显式加一条 PIPE_V
        // 屏障，避免编译器把暂存的写/读重排。
        PipeBarrier<PIPE_V>();

        LocalTensor<DY_TYPE> dxT = dxOutQue_.template AllocTensor<DY_TYPE>();
        __local_mem__ float* stageAddr = (__local_mem__ float*)stageT.GetPhyAddr();
        __local_mem__ DY_TYPE* dxAddr = (__local_mem__ DY_TYPE*)dxT.GetPhyAddr();
        for (int64_t r1 = 0; r1 < r1Dim_; ++r1) {
            TransposeTileToChannelMajor(stageAddr + r1 * r0Dim_ * LANE, dxAddr + r1 * r0Dim_ * LANE);
        }
        dxOutQue_.EnQue(dxT);
        dxT = dxOutQue_.template DeQue<DY_TYPE>();
        CopyOutDx(dxT, curCh, chBase);
        dxOutQue_.FreeTensor(dxT);

        dyInQue_.FreeTensor(dyT);
        xInQue_.FreeTensor(xT);
        meanLaneQue_.FreeTensor(meanT);
        rstdLaneQue_.FreeTensor(rstdT);
        gammaLaneQue_.FreeTensor(gammaT);
        dgammaLaneQue_.FreeTensor(dgT);
        dbetaLaneQue_.FreeTensor(dbT);
    }

    const BatchNormGradExt2TrainChannelLaneTilingData* tilingData_{nullptr};
    TPipe* pipe_{nullptr};

    GlobalTensor<DY_TYPE> dyGm_;
    GlobalTensor<DY_TYPE> xGm_;
    GlobalTensor<DY_TYPE> dxGm_;
    GlobalTensor<float> meanGm_;
    GlobalTensor<float> rstdGm_;
    GlobalTensor<WEIGHT_TYPE> gammaGm_;
    GlobalTensor<WEIGHT_TYPE> dgammaGm_;
    GlobalTensor<WEIGHT_TYPE> dbetaGm_;

    TQue<QuePosition::VECIN, BUFFER_NUM> dyInQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> xInQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> dxOutQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> meanLaneQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> rstdLaneQue_;
    TQue<QuePosition::VECIN, BUFFER_NUM> gammaLaneQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> dbetaLaneQue_;
    TQue<QuePosition::VECOUT, BUFFER_NUM> dgammaLaneQue_;
    TBuf<TPosition::VECCALC> dxStageBuf_;

    int64_t blkIdx_{0};
    int64_t r1Dim_{0};
    int64_t aDim_{0};
    int64_t r0Dim_{0};
    int64_t rLen_{0};
    int64_t chOffset_{0};
    int64_t chNum_{0};
    float hRecipVal_{0.0f};
    float hNegDelta_{0.0f}; // -(R - fl32(R))，把“除以 fl32(R)”还原成“除以精确 R”
};
} // namespace BatchNormGradExt2
#endif // __BATCH_NORM_GRAD_EXT2_TRAIN_CHANNEL_LANE_H__
