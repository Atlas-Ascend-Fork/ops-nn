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
 * \file conv_bp_filter_sub_func_load_l1_to_l0.h
 * \brief L1 to L0 load functions for conv3d backprop filter
 */

#ifndef CONV3D_BP_FILTER_SUB_FUNC_LOAD_L1_TO_L0_H
#define CONV3D_BP_FILTER_SUB_FUNC_LOAD_L1_TO_L0_H

namespace ConvolutionBackpropFunc {

template <class Intf>
static __aicore__ inline void CalcParamsL12L0a(Intf* self)
{
    // (N, Co1, (Ho*Wo)/C16, C16, Co0) -> (N, Co1, (Ho*Wo)/C16, Co0, C16)
    // (m1, k1, k0, m0) Zn -> (k1, m1, m0, k0) Nz
    // mStartPosition/mStep(continuous axis): k1
    // kStartPosition/kStep(non-continuous axis): m1
    if constexpr (IsSameType<typename Intf::SrcT, float>::value) {
        // (N, (Ho*Wo)/C8, Co1, Co0, C8) -> (N, (Ho*Wo)/C8, Co1, Co0, C8)
        if (likely(!self->ctx.isSplitWo_)) {
            self->ctx.load2dv2_.ifTranspose = 0;
            self->ctx.load2dv2_.mStep = ShiftCeilM0(self->ctx.baseUseM_, self->ctx.tiling_->m0);
            self->ctx.load2dv2_.srcStride = self->ctx.load2dv2_.mStep;
            self->ctx.load2dv2_.dstStride = self->ctx.load2dv2_.mStep;
        } else {
            // baseM需要保持m0对齐，fp32场景下，kstep是按照8为单位的，因此kstep一定要是2的倍数
            self->ctx.load2dv2_.kStep = ShiftCeilM0(self->ctx.baseUseM_, self->ctx.tiling_->m0) *
                                        self->ctx.tiling_->m0 / self->ctx.tiling_->channelSize;
            // kstep由于按照8为单位，转置后放到目的地址，分形单位为m0=16
            self->ctx.load2dv2_.dstStride = self->ctx.load2dv2_.kStep >> 1;
            self->ctx.load2dv2_.ifTranspose = 1;
        }
    } else if (self->ctx.baseUseM_ == 1) { // fp16 且self->ctx.baseUseM_ == 1
        self->ctx.load2dv2_.ifTranspose = 0;
        self->ctx.load2dv2_.mStep = ShiftCeilM0(self->ctx.baseUseM_, self->ctx.tiling_->m0);
        self->ctx.load2dv2_.srcStride = self->ctx.load2dv2_.mStep;
        self->ctx.load2dv2_.dstStride = self->ctx.load2dv2_.mStep;
    } else {
        self->ctx.load2dv2_.kStep = ShiftCeilM0(self->ctx.baseUseM_, self->ctx.tiling_->m0);
        self->ctx.load2dv2_.dstStride = self->ctx.load2dv2_.kStep;
        self->ctx.load2dv2_.ifTranspose = 1;
    }
}

// 设置 L0B 装载（load3d）的 repeat 参数：repeatStride 与 dstStride 之外的字段固定为 0/1/0
static __aicore__ inline void SetL0bLoadDataRepeat(uint16_t dstStride)
{
#if defined(ASC_DEVKIT_VERSION_NUM) && (ASC_DEVKIT_VERSION_NUM >= 90000000)
    LoadDataRepeatParamWithStride repeatParam = {0, 1, 0, dstStride};
    SetLoadDataRepeatWithStride(repeatParam);
#else
    LoadDataRepeatParam repeatParam = {0, 1, 0, dstStride};
    SetLoadDataRepeat(repeatParam);
#endif
}

// singleCoreCin 不超过 8 时，repeat 读取的是同一轮 hkwk 内的数据，不存在需要跳过的部分
constexpr uint32_t L0B_FP32_WRAP_CIN_THRESHOLD = 8;

/*
 * 原始规则（取模判断）：每发出一条 load3d 后
 *     kStartPt += channelSize;
 *     若 singleCoreCin > 8 且 kStartPt % (hwK * channelSize) == 0，再跳过 hwK * channelSize
 * 跳过量等于取模的模数，所以每 wrap 一次，kStartPt 对模数的余数不变；当初值是 channelSize 的整数倍时，
 * wrap 严格每 hwK 条 load3d 发生一次，可以用倒数计数替代取余。
 * 以下两个函数为纯整数逻辑，host 侧 UT 直接包含本头文件进行验证。
 *
 * 返回倒数计数的初值，取值范围 [1, hwK]，0 表示本 n-tile 不发生 wrap。
 * 初值不是 channelSize 的整数倍时 wrap 永不触发（wrap 条件蕴含 channelSize 整除），同样返回 0。
 */
static __aicore__ inline uint32_t GetL0bFp32WrapCntInit(uint32_t kStartPtInit, uint32_t channelSize, uint32_t hwK,
                                                        uint32_t singleCoreCin)
{
    if (channelSize == 0 || hwK == 0 || singleCoreCin <= L0B_FP32_WRAP_CIN_THRESHOLD ||
        kStartPtInit % channelSize != 0) {
        return 0;
    }
    uint32_t phase = (kStartPtInit / channelSize) % hwK;
    return (phase == 0) ? hwK : hwK - phase;
}

/*
 * 发出一条 load3d 后推进游标。wrapCount 为 0 表示不 wrap；否则每条 load3d 后减 1，减到 0 时跳过
 * wrapSpan（已被 repeat 读取过的数据）并把计数重置为 hwK。
 */
static __aicore__ inline void AdvanceL0bFp32Cursor(uint32_t& kStartPt, uint32_t& wrapCount, uint32_t channelSize,
                                                   uint32_t wrapSpan, uint32_t hwK)
{
    kStartPt += channelSize;
    if (wrapCount != 0) {
        --wrapCount;
        if (wrapCount == 0) {
            kStartPt += wrapSpan;
            wrapCount = hwK;
        }
    }
}

template <class Intf>
__aicore__ inline void CalcParamsL12L0b(Intf* self)
{
    // load3dStepK
    if ((self->ctx.dhwK_ != 1) && (IsSameType<typename Intf::SrcT, float>::value)) {
        self->ctx.load3d_.kExtension = self->ctx.tiling_->channelSize;
    } else {
        self->ctx.load3d_.kExtension = self->ctx.baseUseN_;
    }

    // posK
    // 当存在dk循环，且tailN不等于baseN时，如果curNIdx_不对self->ctx.cinHkWkLoop_取余，则会精度不对
    // 当dk循环第二次，cinhkwk第一次循环，kStartPt应为0
    uint32_t hkwk16 = self->ctx.hwK_ * self->ctx.tiling_->n0;
    uint32_t kStartPt = ((self->ctx.curNIdx_ % self->ctx.cinHkWkLoop_) * self->ctx.tiling_->baseN) % hkwk16;
    self->ctx.load3d_.kStartPt = kStartPt;
    // fp32 的 channelSize 按 n0 计（repeat 两次分别取 c0/c1），其余类型按 channelSize 计
    self->ctx.load3d_.channelSize = Ceil(kStartPt + self->ctx.baseUseN_, hkwk16) *
                                    (IsSameType<typename Intf::SrcT, float>::value ? self->ctx.tiling_->n0 :
                                                                                     self->ctx.tiling_->channelSize);
    if constexpr (IsSameType<typename Intf::SrcT, float>::value) {
        // wrap倒数计数每n-tile先清零：只有下面fp32装载路径（dhwK_!=1且非切分）会改写它；其余路径虽不读取该字段，
        // 也保证不沿用上一个n-tile的值（0表示不wrap）
        self->ctx.l0bFp32WrapCntInit_ = 0;
    }
    // L0B 装载的 repeat 参数按 n-tile 只设置一次，LoadL12L0b 不再每个 k-step 重设；
    // 到本 n-tile 的 L0B 装载之间不能再有代码改写 load data repeat 配置，
    // 当前仅 ClearL0CLoad3dParams 会改写，且只在 tile 的开头（本函数之前）或结尾执行。
    // 下面的分支与 LoadL12L0b 的装载分支一一对应
    // 切分 HK/WK 的 kernel 与数据类型无关：切 hk/wk 后每次循环一个 hkwk，因此 dstStride 为 1 个单元
    if constexpr (Intf::conv3ddwConfig.isSplitKernelHW) {
        SetL0bLoadDataRepeat(1);
        return;
    }
    if ((self->ctx.dhwK_ != 1) && (IsSameType<typename Intf::SrcT, float>::value)) {
        // fp32非split路径：kStartPt初值减半、repeat参数、wrap计数初值均在本函数（n-tile级）设置一次，
        // LoadL12L0bFp32按k-step复用，不再每步重算
        self->ctx.load3d_.kStartPt = kStartPt / DOUBLE;
        uint16_t repeatStride = (self->ctx.tiling_->singleCoreCin <= L0B_FP32_WRAP_CIN_THRESHOLD) ?
                                    self->ctx.hwK_ * self->ctx.curSingleCoreDk_ :
                                    self->ctx.hwK_; // 跳hkwk个c0就能读取c1上的数据，src跳过的地址
        uint8_t repeatTime = DOUBLE;                // repeat 2次
        uint8_t repeatMode = 1;                     // K方向repeat
        // 跳c1hkwk16放howo方向的数据，即m_dst_stride
        uint16_t dstStride = static_cast<uint16_t>(ShiftCeilM0(self->ctx.baseUseN_, self->ctx.tiling_->n0));
        // repeat参数上提到这里后，到本n-tile的LoadL12L0bFp32装载之间不能再有代码改写load data repeat配置；
        // 当前仅ClearL0CLoad3dParams会改写，且只在tile的开头（本函数之前）或结尾执行。
        // 两个分支需与LoadL12L0bFp32循环内的接口选择保持一致
#if defined(ASC_DEVKIT_VERSION_NUM) && (ASC_DEVKIT_VERSION_NUM >= 90000000)
        LoadDataRepeatParamWithStride repeatParam = {repeatStride, repeatTime, repeatMode, dstStride};
        SetLoadDataRepeatWithStride(repeatParam);
#else
        LoadDataRepeatParam repeatParam = {repeatStride, repeatTime, repeatMode, dstStride};
        SetLoadDataRepeat(repeatParam);
#endif
        // wrap倒数计数初值：每n-tile判明一次，规则与等价性说明见上方GetL0bFp32WrapCntInit
        self->ctx.l0bFp32WrapCntInit_ = GetL0bFp32WrapCntInit(
            self->ctx.load3d_.kStartPt, static_cast<uint32_t>(self->ctx.tiling_->channelSize),
            static_cast<uint32_t>(self->ctx.hwK_), static_cast<uint32_t>(self->ctx.tiling_->singleCoreCin));
    } else {
        SetL0bLoadDataRepeat(static_cast<uint16_t>(ShiftCeilM0(self->ctx.baseUseN_, self->ctx.tiling_->n0)));
    }
}

template <class Intf>
static __aicore__ inline void LoadL12L0a(Intf* self, const LocalTensor<typename Intf::SrcT>& l1AMatrix, uint32_t kPos,
                                         LocalTensor<typename Intf::SrcT>& l0a, uint64_t alignedL1UseKa,
                                         uint64_t alignedL1UseM)
{
    uint32_t kOffset = ShiftDivChannelSize<Intf>(
        static_cast<uint64_t>(kPos % self->ctx.tiling_->stepKa) * self->ctx.tiling_->baseK, self->ctx.tiling_->k0);
    uint64_t srcL12L0aOffset = 0;

    if constexpr (IsSameType<typename Intf::SrcT, float>::value) {
        if (likely(!self->ctx.isSplitWo_)) {
            self->ctx.load2dv2_.kStep = ShiftCeilChannelSize<Intf>(self->ctx.baseUseK_, self->ctx.tiling_->k0);
            srcL12L0aOffset = (kOffset * alignedL1UseM) * self->ctx.tiling_->k0;
        } else {
            kOffset = ShiftDivM0(static_cast<uint64_t>(kPos % self->ctx.tiling_->stepKa) * self->ctx.tiling_->baseK,
                                 self->ctx.tiling_->m0);
            self->ctx.load2dv2_.srcStride = ShiftDivM0(alignedL1UseKa, self->ctx.tiling_->m0);
            self->ctx.load2dv2_.mStep = ShiftCeilM0(self->ctx.baseUseK_, self->ctx.tiling_->m0);
            srcL12L0aOffset = (static_cast<uint64_t>(kOffset) * self->ctx.tiling_->m0) * self->ctx.tiling_->k0 +
                              (((kPos / self->ctx.tiling_->stepKa) * self->ctx.kal1_) % self->ctx.singleShapeWo_) *
                                  self->ctx.tiling_->k0;
        }
    } else if (self->ctx.baseUseM_ == 1) { // fp16 且 baseUseM_ == 1
        self->ctx.load2dv2_.kStep = ShiftCeilChannelSize<Intf>(self->ctx.baseUseK_, self->ctx.tiling_->k0);
        srcL12L0aOffset = (kOffset * alignedL1UseM) * self->ctx.tiling_->k0;
    } else {
        self->ctx.load2dv2_.srcStride = ShiftDivM0(alignedL1UseKa, self->ctx.tiling_->k0);
        self->ctx.load2dv2_.mStep = ShiftCeilM0(self->ctx.baseUseK_, self->ctx.tiling_->k0);
        if (likely(!self->ctx.isSplitWo_)) {
            srcL12L0aOffset = (static_cast<uint64_t>(kOffset) * self->ctx.tiling_->k0) * self->ctx.tiling_->m0;
        } else {
            srcL12L0aOffset = (static_cast<uint64_t>(kOffset) * self->ctx.tiling_->k0) * self->ctx.tiling_->m0 +
                              (((kPos / self->ctx.tiling_->stepKa) * self->ctx.kal1_) % self->ctx.singleShapeWo_) *
                                  self->ctx.tiling_->m0;
        }
    }
    LoadData(l0a, l1AMatrix[srcL12L0aOffset], self->ctx.load2dv2_);
}

template <class Intf>
__aicore__ inline void LoadL12L0bFp32(Intf* self, const LocalTensor<typename Intf::SrcT>& l1BMatrix,
                                      LocalTensor<typename Intf::SrcT>& l0b)
{
    // 由于fp32是通过k_repeat重复载入，先加载c0上数据，再加载c1数据（两者并不连续，中间隔着hkwkc0），两者合并为整体数据
    // 当前计算的kStart是c0连续的情况，c0不连续时，跳过已计算的数据为kStart需除以k_repeat，kStart为src跳过的地址
    // kStartPt初值/repeat参数/wrap计数初值均由CalcParamsL12L0b按n-tile设置，本函数按k-step复用并保持不变量
    uint32_t kStartPtInit = self->ctx.load3d_.kStartPt;
    uint32_t kStartPt = kStartPtInit;
    uint32_t channelSize = self->ctx.tiling_->channelSize;
    uint32_t wrapSpan = static_cast<uint32_t>(self->ctx.hwK_) * channelSize;
    uint32_t wrapCount = self->ctx.l0bFp32WrapCntInit_; // 倒数计数，0表示本n-tile不wrap

    // 跳c1hkwk16放howo方向的数据，即m_dst_stride，同时作为load3d循环次数
    uint16_t dstStride = static_cast<uint16_t>(ShiftCeilM0(self->ctx.baseUseN_, self->ctx.tiling_->n0));

    // 由于load3d不支持配置k_dst_stride, 因此循环下hkwk条load3d命令去实现k_dst_stride
    for (uint16_t i = 0; i < dstStride; i++) {
        // 每次k方向的dst地址跳512B
        constexpr uint32_t baseBlock = 128; // self->ctx.tiling_->n0 * self->ctx.tiling_->k0
        self->ctx.load3d_.kStartPt = kStartPt;
#if defined(ASC_DEVKIT_VERSION_NUM) && (ASC_DEVKIT_VERSION_NUM >= 90000000)
        LoadDataWithStride(l0b[i * baseBlock], l1BMatrix, self->ctx.load3d_);
#else
        LoadData(l0b[i * baseBlock], l1BMatrix, self->ctx.load3d_);
#endif
        // 每次k方向上src跳一个cin0，取的是连续cin0，即hkwk上的cin0；读满一轮hkwk后跳过已被repeat读取的数据
        AdvanceL0bFp32Cursor(kStartPt, wrapCount, channelSize, wrapSpan, static_cast<uint32_t>(self->ctx.hwK_));
    }
    self->ctx.load3d_.kStartPt = kStartPtInit;
}

template <class Intf>
__aicore__ inline void LoadL12L0b(Intf* self, const LocalTensor<typename Intf::SrcT>& l1BMatrix,
                                  LocalTensor<typename Intf::SrcT>& l0b)
{
    // load3dStepM
    // fp32时，K轴为8，N轴为16，M轴为16，因此kstep为baseUseK_/8
    self->ctx.load3d_.mExtension = self->ctx.baseUseK_; // 尾块时，可以不用对齐，而非尾块时，刚好对齐的
    // repeat 参数已由 CalcParamsL12L0b 按 n-tile 设置，本函数只发起装载
    if ((self->ctx.dhwK_ != 1) && (IsSameType<typename Intf::SrcT, float>::value)) {
        if constexpr (!Intf::conv3ddwConfig.isSplitKernelHW) {
            LoadL12L0bFp32(self, l1BMatrix, l0b);
            return;
        }
    }
#if defined(ASC_DEVKIT_VERSION_NUM) && (ASC_DEVKIT_VERSION_NUM >= 90000000)
    LoadDataWithStride(l0b, l1BMatrix, self->ctx.load3d_);
#else
    LoadData(l0b, l1BMatrix, self->ctx.load3d_);
#endif
}

} // namespace ConvolutionBackpropFunc

#endif
