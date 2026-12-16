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
 * \file conv3d_bp_func_arch35.h
 * \brief
 */

// 精简 K 循环(fast.h)在本文件之前编译, 其引用的函数须先声明
namespace Convolution3DBackpropFunc {
template <class Intf, bool ksCoutFullLoad>
static __aicore__ inline void CrossBlockPreloadA1(Intf* self, uint64_t kIdx);
template <class Intf>
__aicore__ inline uint32_t CalcA1FmatrixWoExpand(Intf* self);
} // namespace Convolution3DBackpropFunc

// 精简 K 循环(fast.h)在本文件之前编译, 其引用的函数须先声明
// 前置声明: fast.h 的触发点在本文件定义之前编译, 须先声明可见
#include "../conv3d_backprop_input_v2/conv3d_dx_rowc_block_fast.h"
#ifndef CONV3D_BP_FUNC_ADVANCE_H
#define CONV3D_BP_FUNC_ADVANCE_H

#include "conv3d_bp_common_func.h"
#include "conv3d_bp_large_attribute_func.h"
#include "conv3d_bp_kernel_split_func.h"
#include "../../../inc/macro.h"

#include "conv3d_bp_func_arch35_init_params.h"
#include "conv3d_bp_func_arch35_buffer_tque.h"
#include "conv3d_bp_func_arch35_compute.h"

DECLARE_CHECK_IMPL(Init);
DECLARE_CHECK_IMPL(SetOutBackprop);
DECLARE_CHECK_IMPL(SetWeight);
DECLARE_CHECK_IMPL(SetBias);
DECLARE_CHECK_IMPL(SetScale);
DECLARE_CHECK_IMPL(SetSingleShape);
DECLARE_CHECK_IMPL(SetStartIdx);
DECLARE_CHECK_IMPL(SetBatchCoreIdx);
DECLARE_CHECK_IMPL(FreeBiasTensor);
DECLARE_CHECK_SYNC_IMPL(Iterate);
DECLARE_CHECK_SYNC_IMPL(IterateAll);
DECLARE_CHECK_SYNC_IMPL(GetTensorC);
DECLARE_CHECK_SYNC_IMPL(VecPreProcess);
DECLARE_CHECK_SYNC_IMPL(VecPostProcess);
DECLARE_CHECK_IMPL(End);
namespace Convolution3DBackpropFunc {

template <class Intf>
struct Init {
    // 定义call函数的默认重载函数，支持任意类型任意数量的参数
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self, __tiling_data_ptr__ Conv3DBackpropInputArch35TilingData* tiling,
                                       const bool hasBias, const bool hasSecondOutput = false)
    {
        self->ctx.hasBias_ = hasBias;
#ifdef DTYPE_Y1
        self->ctx.hasSecondOutput_ = hasSecondOutput;
#endif
        // kernel侧通过ctx持有tiling指针，供后续全流程访问，避免向kernel内部逐层传递引用
        self->ctx.tiling_ = tiling;
        self->ctx.isLocalW_ = self->ctx.tiling_->enableLocalW == 1;
        self->ctx.curEnableFullLoad_ = self->ctx.tiling_->enableFullLoad;
        if (self->ctx.tiling_->hf32Flag) {
            SetHF32Mode(true);
        }
        CheckTiling<Intf>(self);
        InitParams<Intf>(self);
        InitTque<Intf>(self, hasBias);
        // kernel拆分、切Dk、C04场景，Init()先空下一个CrossCoreSetFlag()来保证End()里下的CrossCoreWaitFlag()可以成对
        CrossCoreSetHeadForMix<Intf>(self);
    }
};

template <class Intf>
struct FreeBiasTensor {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self)
    {
        if ASCEND_IS_AIC_SCALAR {
            self->ctx.biasL1Que_.FreeTensor(self->ctx.biasL1Buf_);
            self->ctx.biasBTQue_.FreeTensor(self->ctx.biasBTBuf_);
        }
    }
};

template <class Intf>
struct SetWeight {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self, const GlobalTensor<typename Intf::SrcBT>& weight)
    {
        self->ctx.weightGlobal_ = weight;
    }
};

template <class Intf>
struct SetOutBackprop {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self, const GlobalTensor<typename Intf::SrcAT>& outBackprop)
    {
        self->ctx.outBackPropGlobal_ = outBackprop;
    }
};

template <class Intf>
struct SetBias {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self, const GlobalTensor<typename Intf::BiasT>& bias)
    {
        self->ctx.biasGlobal_ = bias;
    }
};

template <class Intf>
struct SetScale {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self, const GlobalTensor<typename Intf::ScaleT0>& scale)
    {
        self->ctx.scale0Global_ = scale;
    }
};

template <class Intf>
struct SetSingleShape {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self, uint64_t singleShapeM, uint64_t singleShapeK, uint32_t singleShapeN,
                                       uint32_t singleShapeD)
    {
        if (self->ctx.singleShapeDin_ != singleShapeD) {
            self->ctx.singleShapeDin_ = singleShapeD;
        }

        if (self->ctx.singleShapeM_ != singleShapeM) {
            self->ctx.singleShapeM_ = singleShapeM;
            InitStepMParams<Intf>(self);
        }

        if (self->ctx.singleShapeCin_ != singleShapeN) {
            self->ctx.singleShapeCin_ = singleShapeN;
            InitStepNParams<Intf>(self);
        }

        if constexpr (Intf::conv3dConfig.kernelSplitMode != TPL_NO_SPLIT_KERNEL) {
            self->ctx.singleShapeCout_ = singleShapeK / self->ctx.singleShapeHWk_;
            InitStepKParams<Intf>(self);
        } else {
            if (self->ctx.singleShapeCout_ * self->ctx.singleShapeHWk_ != singleShapeK) {
                self->ctx.singleShapeCout_ = singleShapeK / self->ctx.singleShapeHWk_;
                InitStepKParams<Intf>(self);
            }
        }

        if (unlikely(self->ctx.tiling_->enlarge > 1)) {
            self->ctx.curEnlarge = self->ctx.singleShapeCout_ / (self->ctx.tiling_->cout / self->ctx.tiling_->oriGroup);
            self->ctx.curEnlargeCin1_ = DivCeil16(self->ctx.curEnlarge *
                                                  (self->ctx.tiling_->cin / self->ctx.tiling_->oriGroup));
        }
    }
};

template <class Intf>
struct SetStartIdx {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self, uint32_t curDinStartIdx, int64_t curMStartIdx,
                                       int32_t curCinStartIdx, int32_t curCoutStartIdx)
    {
        // 需要增加入参的startDinIdx判断，否则无法确定padding和补0问题
        // 增加入参，传参判断
        self->ctx.curDinStartIdx_ = curDinStartIdx;
        self->ctx.curMStartIdx_ = curMStartIdx;
        if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_NO_SPLIT_KERNEL) {
            self->ctx.curHoStartIdx_ = static_cast<int32_t>(curMStartIdx / self->ctx.tiling_->wi) -
                                       self->ctx.tiling_->backpropPadUp;
        } else if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
            self->ctx.curBackPropPadUp_ = self->ctx.tiling_->backpropPadUp >> 1;
            self->ctx.curHoStartIdx_ = static_cast<int32_t>(curMStartIdx / (self->ctx.splitWi_)) -
                                       self->ctx.curBackPropPadUp_;
        } else {
            self->ctx.curHoStartIdx_ = static_cast<int32_t>(curMStartIdx / self->ctx.tiling_->wi) -
                                       self->ctx.curBackPropPadUp_;
        }
        self->ctx.curCinStartIdx_ = curCinStartIdx;
        self->ctx.curCoutStartIdx_ = curCoutStartIdx;
    }
};

template <class Intf>
struct SetBatchCoreIdx {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self, uint32_t batchCoreIdx) { self->ctx.curBatchCoreIdx_ = batchCoreIdx; }
};

template <class Intf>
static __aicore__ inline void InitFirstIterState(Intf* self)
{
    if (unlikely(self->ctx.vecGroupEnlarge_)) {
        // 初始化 AIV transdata 迭代器。
        self->ctx.groupIterIdx_ = 0;
    }
    self->ctx.needComputeFlag_ = true;
    self->ctx.curMIdx_ = 0;
    self->ctx.curNIdx_ = 0;
    self->ctx.curDinIdx_ = self->ctx.curDinStartIdx_;
    self->ctx.isLastIter_ = (self->ctx.mIter_ <= 1 && self->ctx.nIter_ <= 1 &&
                             self->ctx.curDinIdx_ + 1 >= self->ctx.curDinStartIdx_ + self->ctx.singleShapeDin_) ?
                                1 :
                                0;
    self->ctx.curDkIdx_ = 0;
    self->ctx.curHoIdx_ = self->ctx.curHoStartIdx_;
    self->ctx.isFirstIter_ = false;
    self->ctx.isLoadA1_ = true;
    self->ctx.isFreeA1_ = false;
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
        self->ctx.rearrangeHIndex_ = 0;
        self->ctx.rearrangeWIndex_ = 0;
        self->ctx.splitHIndex_ = self->ctx.splitHStartIndex_;
        self->ctx.splitWIndex_ = self->ctx.splitWStartIndex_;
        if (self->ctx.tiling_->dk > 1) { // dk等于1时，全载时无需重复加载B矩阵
            self->ctx.isLoadB1_ = true;
            self->ctx.isFreeB1_ = false;
        }
    } else {
        if (!self->ctx.isB1FullLoadFlag_ || self->ctx.tiling_->dk > 1 || Intf::conv3dConfig.enableC04Flag ||
            !self->ctx.curEnableFullLoad_ || self->ctx.tiling_->group != 1) {
            self->ctx.isLoadB1_ = true;
            self->ctx.isFreeB1_ = false;
        }
    }
}

template <class Intf>
static __aicore__ inline bool ProcessKernelSplitIteration(Intf* self, bool hasBias)
{
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
        if (!IterateForKernelSplit<Intf>(self)) {
            return false;
        }
        UpdateFullLoadL1Status<Intf>(self);
        if (unlikely(self->ctx.tiling_->hk == 1)) {
            if (unlikely(hasBias && self->ctx.needComputeFlag_)) {
                self->ctx.needComputeFlag_ = false;
                Compute<Intf, true>(self);
            }
            return true;
        }
        if (unlikely(hasBias)) {
            Compute<Intf, true>(self);
        } else {
            Compute<Intf, false>(self);
        }
        return true;
    }
    return false;
}

template <class Intf>
static __aicore__ inline bool AdvanceIterIndices(Intf* self)
{
    if (++self->ctx.curMIdx_ >= self->ctx.mIter_) {
        self->ctx.curMIdx_ = 0;
        if (++self->ctx.curNIdx_ >= self->ctx.nIter_) {
            self->ctx.curNIdx_ = 0;
            if (++self->ctx.curDinIdx_ >= self->ctx.curDinStartIdx_ + self->ctx.singleShapeDin_) {
                return false;
            }
        }
    }
    // 预判本iterate是否块内最后一个(M/N/Din全到尾): 预取触发点据此限定时机,
    // 避免预取数据被块内后续iterate错使用(见isLastIter_字段注释)
    self->ctx.isLastIter_ = (self->ctx.curMIdx_ + 1 >= self->ctx.mIter_ && self->ctx.curNIdx_ + 1 >= self->ctx.nIter_ &&
                             self->ctx.curDinIdx_ + 1 >= self->ctx.curDinStartIdx_ + self->ctx.singleShapeDin_) ?
                                1 :
                                0;
    return true;
}

template <class Intf>
// 跨块预取是否启用. 模板条件在此判定, 其余(ENLARGE/splitK/fullLoad/双缓冲/
// 负 pad/多块核等)由 host 在 tiling 期判定后经 enableDxPrefetch bit1 下发.
// 仅 NO_SPLIT 模式启用: KS 模式的子 kernel 相位在块循环内推进, 参数预计算与预取触发均未适配.
static __aicore__ inline bool IsCrossBlockPreloadEligible(Intf* self)
{
    constexpr bool preloadXTypeOk = (Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NCDHW ||
                                     Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NDHWC);
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_NO_SPLIT_KERNEL &&
                  Intf::conv3dConfig.loadB1Condition == TPL_GM_TO_L1 && !Intf::conv3dConfig.enableC04Flag &&
                  preloadXTypeOk && !std::is_same<typename Intf::SrcBT, int8_t>::value) {
        return (self->ctx.tiling_->enableDxPrefetch & DX_PREFETCH_BIT_XBLK) != 0;
    }
    return false;
}

// 跨块预取的参数预计算(跨块调用). 把 ctx 切换到下一块首 iterate 的状态, 计算下一块
// 首窗 A1(搬运参数(Dn2Nz/Nd2Nz)/源偏移/目的偏移/清零标志)和 B1(cin/cout 尺寸)的搬运参数, 存入
// xblk* 字段; K 循环内的触发点 CrossBlockPreloadA1 只做 AllocTensor + DataCopy + EnQue.
// 计算过程会改写 ctx.load3d_/realWoSize_ 等字段(写入下一块的值), 结束前恢复当前块的值.
template <class Intf>
static __aicore__ inline void ArmCrossBlockPreload(Intf* self, uint64_t nextMStart, uint64_t nextDin,
                                                   int32_t nextHoStart, uint32_t nextMIter, uint32_t nextTailM,
                                                   uint32_t nextSingleCin, uint8_t nextSameWeightB,
                                                   uint32_t nextBatchCoreIdx)
{
    // 模板启用与 IsCrossBlockPreloadEligible 一致; host 位域由调用方(featuresActive_)
    // 保证. REVERSE_ONLY 布局下 L0C 单缓冲时预取会打破其乒乓节奏, 不启用.
    constexpr bool armXTypeOk = (Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NCDHW ||
                                 Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NDHWC);
    if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_NO_SPLIT_KERNEL &&
                  Intf::conv3dConfig.loadB1Condition == TPL_GM_TO_L1 && !Intf::conv3dConfig.enableC04Flag &&
                  armXTypeOk && !std::is_same<typename Intf::SrcBT, int8_t>::value) {
        if constexpr (Intf::conv3dConfig.loadB2Condition == TPL_REVERSE_ONLY) {
            if (self->ctx.tiling_->cl0Pbuffer <= 1) {
                return;
            }
        }
        if ASCEND_IS_AIC_SCALAR {
            // 保存当前块的寻址与迭代字段. GM 基址不切换: 下面的计算只产生偏移,
            // 触发点直接用保存到 xblkOutBp_/xblkWeightB_ 的下一块基址
            auto savedMStart = self->ctx.curMStartIdx_;
            auto savedHoStart = self->ctx.curHoStartIdx_;
            auto savedMIdx = self->ctx.curMIdx_;
            auto savedNIdx = self->ctx.curNIdx_;
            auto savedDin = self->ctx.curDinIdx_;
            auto savedMIter = self->ctx.mIter_;
            auto savedTailM = self->ctx.tailM_;
            auto savedSingleCin = self->ctx.singleShapeCin_;
            auto savedBatchCoreIdx = self->ctx.curBatchCoreIdx_;
            // 下面的计算会改写 load3d_/realWoSize_ 为下一块的值, 先保存当前块值
            auto savedLoad3d = self->ctx.load3d_;
            auto savedRealWoSize = self->ctx.realWoSize_;
            // 切换到下一块首 iterate 的状态
            self->ctx.curMStartIdx_ = nextMStart;
            self->ctx.curHoStartIdx_ = nextHoStart;
            self->ctx.curMIdx_ = 0;
            self->ctx.curNIdx_ = 0;
            self->ctx.curDinIdx_ = nextDin;
            self->ctx.mIter_ = nextMIter;
            self->ctx.tailM_ = nextTailM;
            self->ctx.singleShapeCin_ = nextSingleCin;
            self->ctx.curBatchCoreIdx_ = nextBatchCoreIdx;
            // 设置下一块首窗的 W 方向起点 curWoLeftIdx_. 该字段跨 m 窗口累加、块开始不重置,
            // 此时还是上一块末窗的值; A1 参数计算读它, 不重置则下一块 A1 搬运的 W 偏移错,
            // 下一块前两个 m 窗口的 A1 数据损坏.
            self->ctx.curWkIdx_ = 0;
            self->ctx.curWoLeftIdx_ = self->ctx.kwDilation_ - 1 - self->ctx.tiling_->backpropPadLeft +
                                      (nextMStart % self->ctx.tiling_->wi);
            UpdateL1ComputeInfo<Intf>(self);
            if (likely(self->ctx.needComputeFlag_)) {
                int64_t nextDoutIdx = 0;
                if (likely(CalcCurDoutIdx<Intf>(self, 0, nextDoutIdx))) {
                    uint64_t srcOff = 0;
                    uint64_t dstOff = 0;
                    bool zeroInit = false;
                    bool a1ParamsOk = false;
                    if constexpr (Intf::Config::cType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
                        Convolution3DBackpropFunc::CalcA1Dn2NzLoadParams<Intf, false>(
                            self, 0, static_cast<uint32_t>(nextDoutIdx), self->ctx.xblkDn2NzA_, srcOff, dstOff,
                            zeroInit);
                        a1ParamsOk = self->ctx.xblkDn2NzA_.dnNum > 0;
                    } else {
                        Convolution3DBackpropFunc::CalcA1Nd2NzLoadParams<Intf>(
                            self, 0, static_cast<uint32_t>(nextDoutIdx), self->ctx.xblkNd2NzA_, srcOff, dstOff,
                            zeroInit);
                        a1ParamsOk = self->ctx.xblkNd2NzA_.ndNum > 0;
                    }
                    if (a1ParamsOk) {
                        self->ctx.xblkASrcOff_ = srcOff;
                        self->ctx.xblkADstOff_ = dstOff;
                        self->ctx.xblkAZeroInit_ = zeroInit ? 1 : 0;
                        self->ctx.xblkB1Ok_ = 0;
                        // B1 首窗的两种处理:
                        //   (a) 下一块直接复用本块留在 L1 的 B1(b1Keep), 不再搬 B1 首窗
                        //   (b) 预取下一块 B1 首窗(xblkB1Ok_)
                        // (a) 的条件:
                        //   - host bit2 已置位 (模板/窗口数/kernel 维度/块内迭代次数等准入条件由 host 判定),
                        //     此处复核与 kernel 状态有关的两项: kIter<=DX_B1_KEEP_MAX_WINDOW*stepKb (B1 窗口数不超过
                        //     b1KeepHead_/b1KeepG2_ 的保存槽个数, 更多窗口时前两个窗口所在槽会被后续窗口覆写)
                        //     且 dk==1 (hk/wk 已折入 K 轴, B1 窗口内容只随 kd 变化)
                        //   - 下一块与本块 B1 源偏移相同
                        if (self->ctx.tiling_->bl1Pbuffer > 1) {
                            if ((self->ctx.tiling_->enableDxPrefetch & DX_PREFETCH_BIT_B1_KEEP) != 0 &&
                                nextSameWeightB != 0 &&
                                self->ctx.kIter_ <= DX_B1_KEEP_MAX_WINDOW * self->ctx.curStepKb_ &&
                                self->ctx.tiling_->dk == 1) {
                                self->ctx.b1KeepNext_ = 1;
                            } else {
                                // B1 首窗(kIdx=0, kd=0, hk=0, wk=0)的 GM 源偏移为 0, 只需算尺寸
                                self->ctx.xblkCinSize_ = CalcCurCinSizeB1(self, 0);
                                uint32_t nextCoutIdx = 0;
                                Convolution3DBackpropFunc::CalcCoutIndexAndSizeB1<Intf, false>(self, 0, nextCoutIdx,
                                                                                               self->ctx.xblkCoutSize_);
                                self->ctx.xblkB1Ok_ = 1;
                            }
                        }
                        self->ctx.xblkPreloadValid_ = 1;
                    }
                }
            }
            // 恢复当前块字段
            self->ctx.curMStartIdx_ = savedMStart;
            self->ctx.curHoStartIdx_ = savedHoStart;
            self->ctx.curMIdx_ = savedMIdx;
            self->ctx.curNIdx_ = savedNIdx;
            self->ctx.curDinIdx_ = savedDin;
            self->ctx.mIter_ = savedMIter;
            self->ctx.tailM_ = savedTailM;
            self->ctx.singleShapeCin_ = savedSingleCin;
            self->ctx.curBatchCoreIdx_ = savedBatchCoreIdx;
            self->ctx.load3d_ = savedLoad3d;
            self->ctx.realWoSize_ = savedRealWoSize;
        }
    }
}

// 跨块预取触发点, 在当前块 K 循环的最后一个窗口起点调用. 搬运参数已由
// ArmCrossBlockPreload 预计算到 xblk* 字段, 这里只做 AllocTensor + DataCopy + EnQue,
// 不改 ctx, 避免在 K 循环内引入标量开销抵消 MTE2 与计算的重叠.
// A1 首窗占用当前块刚释放的 ping-pong 槽; B1 首窗同理.
// B1 首窗的额外约束: 触发点(A 侧窗口预载已到末尾)可能早于 B 侧窗口预载结束
// (stepKb < stepKa 时), 此时 B1 队列需同时容纳当前窗口 + 下一块首窗 + 本迭代还要
// 预载的窗口, 超过队列深度 2, AllocTensor 会一直等待. 因此仅当
// kIdx + stepKb >= kIter(B 侧本迭代不再预载)时才预取 B1 首窗, 否则下一块自行装载.
template <class Intf, bool ksCoutFullLoad>
static __aicore__ inline void CrossBlockPreloadA1(Intf* self, uint64_t kIdx)
{
    if (unlikely(self->ctx.xblkPreloadValid_ == 0)) {
        return;
    }
    if ASCEND_IS_AIC_SCALAR {
        // consume-once
        self->ctx.xblkPreloadValid_ = 0;
        // A1 首窗
        auto useA1Buf = self->ctx.inQueL1A_.template AllocTensor<typename Intf::SrcAT>();
        if (unlikely(self->ctx.xblkAZeroInit_ != 0)) {
            InitZeroValue<Intf, typename Intf::SrcAT>(self, useA1Buf, true);
        }
        if constexpr (Intf::Config::cType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
            DataCopy(useA1Buf[self->ctx.xblkADstOff_], self->ctx.xblkOutBp_[self->ctx.xblkASrcOff_],
                     self->ctx.xblkDn2NzA_);
        } else {
            DataCopy(useA1Buf[self->ctx.xblkADstOff_], self->ctx.xblkOutBp_[self->ctx.xblkASrcOff_],
                     self->ctx.xblkNd2NzA_);
        }
        self->ctx.inQueL1A_.EnQue(useA1Buf);
        self->ctx.a1HeadPreloaded_ = 1;
        // B1 首窗, 条件见函数头说明
        if (likely(self->ctx.xblkB1Ok_ != 0 && kIdx + self->ctx.curStepKb_ >= self->ctx.kIter_)) {
            auto savedWeightB = self->ctx.weightGlobal_;
            self->ctx.weightGlobal_ = self->ctx.xblkWeightB_;
            auto useB1Buf = self->ctx.inQueL1B_.template AllocTensor<typename Intf::SrcBT>();
            Convolution3DBackpropFunc::IssueB1HeadCopy<Intf>(self, self->ctx.xblkCinSize_, self->ctx.xblkCoutSize_,
                                                             useB1Buf);
            self->ctx.inQueL1B_.EnQue(useB1Buf);
            self->ctx.weightGlobal_ = savedWeightB;
            self->ctx.b1HeadPreloaded_ = 1;
        }
    }
}

template <class Intf, bool sync>
struct Iterate {
    // 一次iterate计算(baseM, baseN, baseD)，当前baseD=1
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline bool call(Intf* self, bool enPartialSum, bool hasBias)
    {
        /*
        |   <---------singleShapeM------->        |
        |  <---L1A_ping--->  |  <---L1A_pong--->  |
        |_L0A1_|_L0A2_|_L0A3_|_L0A4_|_L0A5_|_L0A6_|
        ↑  <--curStepM_-->    |                    ↑
        curML0Idx_            ↑                  mIter_
        curML1Idx_        next_curML1Idx

        |   <---------singleShapeN------->        |
        |  <---L1B_ping--->  |  <---L1B_pong--->  |
        |_L0B1_|_L0B2_|_L0B3_|_L0B4_|_L0B5_|_L0B6_|
        ↑  <--curStepN_-->    |                    ↑
        curNL0Idx_            ↑                   nIter_
        curNL1Idx_       next_curNL1Idx

        order_N表示L1上驻留B循环A，顺序为L1A_ping * L1B_ping, L1A_pong * L1B_ping，L1A_ping * L1B_pong，L1A_pong *
        L1B_pong L0上也是驻留B，循环A order_N: L0A1*L0B1, L0A2*L0B1, L0A3*L0B1, L0A1*L0B2 …………
        L0A3*L0B3，L0A4*L0B1，L0A5*L0B1 …… L0A6*L0B6 order_M: L0A1*L0B1, L0A1*L0B2, L0A1*L0B3, L0A2*L0B1 …………
        L0A3*L0B3，L0A1*L0B4，L0A1*L0B5 …… L0A6*L0B6
        */
        // 更新idx，用L1、L1step、L0三个指针控制走位和计算offset，表示计算第几个mL0 * baseN
        if (unlikely(hasBias && !self->ctx.enableSplitK_)) {
            self->ctx.computeBiasOnce_ = false;
        }
        if (unlikely(self->ctx.isFirstIter_)) {
            InitFirstIterState<Intf>(self);
        } else {
            if (ProcessKernelSplitIteration<Intf>(self, hasBias)) {
                return true;
            }
            if (!AdvanceIterIndices<Intf>(self)) {
                return false;
            }
        }

        UpdateL1ComputeInfo<Intf>(self);
        if (unlikely(hasBias)) {
            Compute<Intf, true>(self);
        } else {
            Compute<Intf, false>(self);
        }
        return true;
    }
};

template <class Intf, bool sync>
struct IterateAll {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self, const GlobalTensor<typename Intf::DstT>& output, uint8_t enAtomic,
                                       bool fullLoadBiasFlag_, bool freeBiasFlag_)
    {
        bool hasBias = self->ctx.hasBias_;
        if (unlikely(hasBias && self->ctx.tiling_->isBiasFullLoad)) {
            if (freeBiasFlag_) {
                if ASCEND_IS_AIC_SCALAR {
                    self->ctx.biasL1Que_.FreeTensor(self->ctx.biasL1Buf_);
                    self->ctx.biasBTQue_.FreeTensor(self->ctx.biasBTBuf_);
                }
            }
            if (fullLoadBiasFlag_) {
                Convolution3DBackpropFunc::FullLoadBias<Intf>(self);
            }
        }
        SetDequantScale<Intf>(self);
        if constexpr (Intf::conv3dConfig.kernelSplitMode != TPL_SPLIT_KERNEL_HW) {
            if (self->ctx.enableSplitK_) {
                CalcSplitK_<Intf, sync>(self, enAtomic, output, hasBias);
            } else {
                while (self->template Iterate<sync>(false, hasBias)) {
                    self->template VecPreProcess<sync>(output, enAtomic);
                    self->template GetTensorC<sync>(output, enAtomic);
                    self->template VecPostProcess<sync>(output, enAtomic);
                }
            }
        } else {
            self->template IterateAllForKernelSplit<sync>(output, enAtomic);
        }

        if ASCEND_IS_AIC_SCALAR {
            if constexpr (Intf::Config::fType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
                if (self->ctx.tiling_->quantMode0 ==
                    static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
                    self->ctx.scale0L1Que_.FreeTensor(self->ctx.scale0L1Buf_);
                }
            }
#ifdef DTYPE_Y1
            using Intf1 = Convolution3DBackprop::Output1Intf<Intf>;
            if constexpr (Intf1::Config::fType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
                if (self->ctx.hasSecondOutput_ &&
                    self->ctx.tiling_->quantMode1 ==
                        static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
                    self->ctx.scale1L1Que_.FreeTensor(self->ctx.scale1L1Buf_);
                }
            }
#endif
        }
        self->ctx.isFirstIter_ = true;
    }
};

template <class Intf, bool sync>
struct GetTensorC {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self, const GlobalTensor<typename Intf::DstT>& output,
                                       uint8_t enAtomic = 0, bool enSequentialWrite = false)
    {
        LoadL0c2Gm<Intf>(self, output, enAtomic, enSequentialWrite);
    }
};

template <class Intf, bool sync>
struct VecPreProcess {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self, const GlobalTensor<typename Intf::DstT>& output,
                                       uint8_t enAtomic = 0, bool enSequentialWrite = false)
    {
        if (unlikely(self->ctx.enableSplitDk_)) {
            if ASCEND_IS_AIC_SCALAR {
                // 反向event(实际只需要保证vector核内的时序,不加反向event时cube到vector之间的event有可能会下超过16次,导致报错)
                CvCrossCoreWait<Intf, PIPE_MTE3, PIPE_FIX>(self, FLAG_FIXP_ID);
            }
        }
    }
};

template <class Intf, bool sync>
struct VecPostProcess {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self, const GlobalTensor<typename Intf::DstT>& output,
                                       uint8_t enAtomic = 0, bool enSequentialWrite = false)
    {
        if constexpr (Intf::conv3dConfig.kernelSplitMode == TPL_SPLIT_KERNEL_HW) {
            Rearrange2Gm<Intf>(self, output, enAtomic, enSequentialWrite);
        }
        if (unlikely(self->ctx.enableSplitDk_)) {
            if ASCEND_IS_AIC_SCALAR {
                CvCrossCoreSet<Intf, PIPE_FIX, PIPE_MTE2>(self, FLAG_MTE2_VEC_ID);
            }
            if ASCEND_IS_AIV_SCALAR {
                if (GetSubBlockIdx() != 0) {
                    return;
                }
                CvCrossCoreWait<Intf, PIPE_FIX, PIPE_MTE2>(self, FLAG_MTE2_VEC_ID);
                CastToDstType<Intf>(self, output, enAtomic, enSequentialWrite);
                CvCrossCoreSet<Intf, PIPE_MTE3, PIPE_FIX>(self, FLAG_FIXP_ID);
            }
        }
        // workSpace累加UB cast搬出
        if (self->ctx.useUbAccumForSplitK_) {
            if ASCEND_IS_AIC_SCALAR {
                // splitK场景最后一段KSegment且需要计算搬出
                if (self->ctx.isLastKSegment_ && self->ctx.needComputeFlag_) {
                    CvCrossCoreSet<Intf, PIPE_FIX, PIPE_MTE2>(self, FLAG_MTE2_VEC_ID);
                }
            }
        }
    }
};

template <class Intf>
struct End {
    DECLARE_DEFAULT_OVERLOADING_FUN(Intf, Convolution3DBackpropFunc);
    static __aicore__ inline void call(Intf* self)
    {
        CrossCoreWaitTailForMix<Intf>(self);

        self->ctx.inQueL1A_.FreeAllEvent();
        self->ctx.inQueL1B_.FreeAllEvent();

        self->ctx.l0cPing_.FreeAllEvent();
        if (self->ctx.tiling_->cl0Pbuffer > 1) {
            self->ctx.l0cPong_.FreeAllEvent();
        }

        if (unlikely(self->ctx.hasBias_)) {
            self->ctx.biasL1Que_.FreeAllEvent();
            self->ctx.biasBTQue_.FreeAllEvent();
        }

        if constexpr (Intf::Config::fType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            if (self->ctx.tiling_->quantMode0 == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
                self->ctx.scale0L1Que_.FreeAllEvent();
            }
        }
#ifdef DTYPE_Y1
        using Intf1 = Convolution3DBackprop::Output1Intf<Intf>;
        if constexpr (Intf1::Config::fType::format != Convolution3DBackprop::CubeFormat::UNSUPPORT) {
            if (self->ctx.hasSecondOutput_ &&
                self->ctx.tiling_->quantMode1 == static_cast<uint8_t>(Convolution3DBackprop::QuantMode::VECTOR_QUANT)) {
                self->ctx.scale1L1Que_.FreeAllEvent();
            }
        }
#endif

        if (self->ctx.tiling_->hf32Flag) {
            SetHF32Mode(false);
        }
    }
};
} // namespace Convolution3DBackpropFunc
#endif
