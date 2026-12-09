/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software: you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv3d_dx_rowc_block_fast.h
 * \brief 精简 K 循环: 参数寄存器化, 窗口预载, 紧凑循环体
 *
 * 结构对标 MatMul 类算子的 cube 主循环(参考 batch_mat_mul_v3 用户级
 * SetSingleShape/SetTensor 按块设置、内层循环状态在寄存器推进的形态):
 *   1. M/N 块入口: 复用 CalcA1Dn2NzLoadParams/CalcA1Nd2NzLoadParams(kIdx=0) 一次设置
 *      窗口间不变的搬运参数(NCDHW 为 Dn2Nz, NDHWC 为 Nd2Nz, 分别走对应的 DataCopy 重载),
 *      窗口级参数紧邻阶段 1 的参数计算(代码相邻, 共享取指行)
 *   2. K 循环: 每迭代仅一条比较选择 K 尺寸(kVal), 无表查找、无额外 load;
 *      load3d_/mmad_ 描述符与 L0 乒乓地址在循环入口一次性读入局部变量,
 *      迭代内只更新变化的域(调用点以 self 指针为参, 编译器无法跨迭代缓存 ctx 字段);
 *      GM→L1 的 A1/B1 装载只在窗口起点发起, 目标窗口参数当场计算;
 *      A/B 窗口起点重合时, 步长小者(下一次使用更早)先入 MTE2 队列
 *   3. B1 装载按通用路径 LoadGmDataToB1 在 NO_SPLIT 下的分派结构分派(vecTrans/xType)
 *
 * 覆盖模板: GM_TO_L1 + 非C04 + 非bias + 非ENLARGE + xType(NCDHW/NDHWC) + 非int8 + NO_SPLIT;
 * 仅 NO_SPLIT 模式启用: 窗口预载用增量公式计算 A1 源偏移, 与 KS 模式的逐窗空间修正不等价;
 * 其他模板走通用 K 循环 ComputeForKIter
 */

#ifndef CONV3D_DX_ROWC_BLOCK_FAST_H
#define CONV3D_DX_ROWC_BLOCK_FAST_H

#include "../convolution_3d_backprop/conv3d_bp_common_func.h"

namespace Convolution3DBackpropFunc {

// ============================================================
// A1 快速装载 — 使用预计算参数直接 issue DataCopy
// 搬运参数类型随 xType 格式选择: NCDHW 为 Dn2NzParams, NDHWC 为 Nd2NzParams.
// 两者对源矩阵行列的定义不同, 不能按字段名相互转换, DataCopy 重载由参数类型决定.
// 窗口间不变的部分由阶段 1 的 CalcA1Dn2NzLoadParams/CalcA1Nd2NzLoadParams(kIdx=0) 计算
// ============================================================
template <class Intf, typename A1ParamsT>
static __aicore__ inline void IssueA1LoadFast(Intf* self, uint64_t srcOff, uint32_t coutSize, A1ParamsT& a1Params,
                                              uint64_t dstAOff, bool needZeroInit)
{
    auto buf = self->ctx.inQueL1A_.template AllocTensor<typename Intf::SrcAT>();
    if (needZeroInit) {
        InitZeroValue<Intf, typename Intf::SrcAT>(self, buf, true);
    }
    // 两种参数的 dValue 均为当前窗口装载的 cout 数(尾窗小于中间窗)
    a1Params.dValue = coutSize;
    // 与通用路径 LoadToA1ForDn2Nz/LoadToA1ForNd2Nz 一致: 参数无效时跳过搬运
    if constexpr (Intf::Config::cType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
        if (a1Params.dnNum > 0) {
            DataCopy(buf[dstAOff], self->ctx.outBackPropGlobal_[srcOff], a1Params);
        }
    } else {
        if (a1Params.ndNum > 0) {
            DataCopy(buf[dstAOff], self->ctx.outBackPropGlobal_[srcOff], a1Params);
        }
    }
    self->ctx.inQueL1A_.EnQue(buf);
}

// ============================================================
// B1 拷贝分派 — 镜像通用路径 LoadGmDataToB1 在 NO_SPLIT 模式下的分派(叶子函数一致):
// 按 (enableVecTrans, xType格式, loadB2Condition, dkHkWk) 分派;
// 前置转置布局走 Nd2NzTranspose, dkHkWk==1 走 TransposeForDkHkWkIsOne
// (队列装载形态共用此分派)
// ============================================================
template <class Intf>
static __aicore__ inline void B1CopyDispatch(Intf* self, uint32_t cinSize, uint32_t coutSize, uint64_t srcOff,
                                             const LocalTensor<typename Intf::SrcBT>& buf)
{
    if (unlikely(self->ctx.tiling_->enableVecTrans != 0)) {
        // 前置转置布局
        LoadToB1Nd2NzTranspose<Intf>(self, cinSize, coutSize, srcOff, buf);
    } else if constexpr (Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
        if constexpr (Intf::conv3dConfig.loadB2Condition == TPL_REVERSE_ONLY) {
            if (unlikely(self->ctx.dkHkWk_ == 1)) {
                LoadToB1TransposeForDkHkWkIsOne<Intf>(self, cinSize, coutSize, srcOff, buf);
            } else {
                LoadToB1Dn2NzTranspose<Intf>(self, cinSize, coutSize, srcOff, buf);
            }
        } else {
            // TRANSPOSE_AND_REVERSE + NO_TRANSPOSE_NO_REVERSE
            LoadToB1Dn2Nz<Intf>(self, cinSize, coutSize, srcOff, buf);
        }
    } else {
        // NDHWC 权重布局
        if constexpr (Intf::conv3dConfig.loadB2Condition == TPL_REVERSE_ONLY) {
            if (unlikely(self->ctx.dkHkWk_ == 1)) {
                LoadToB1TransposeForDkHkWkIsOne<Intf>(self, cinSize, coutSize, srcOff, buf);
            } else {
                LoadToB1Nd2NzTranspose<Intf>(self, cinSize, coutSize, srcOff, buf);
            }
        } else {
            LoadToB1Dn2Nz<Intf>(self, cinSize, coutSize, srcOff, buf);
        }
    }
}

// ============================================================
// B1 快速装载(队列形态) — Alloc/EnQue 经 TPipe
// ============================================================
template <class Intf>
static __aicore__ inline void IssueB1LoadFast(Intf* self, uint64_t srcOff, uint32_t coutSize)
{
    auto buf = self->ctx.inQueL1B_.template AllocTensor<typename Intf::SrcBT>();
    uint32_t cinSize = CalcCurCinSizeB1(self, self->ctx.curNIdx_ * self->ctx.tiling_->baseN);
    B1CopyDispatch<Intf>(self, cinSize, coutSize, srcOff, buf);
    self->ctx.inQueL1B_.EnQue(buf);
}

// ============================================================
// L0A 快速装载 — 镜像 ComputeL0A 的窗口 DeQue/Free 语义,
// 装载描述符从循环保留在 L1的局部副本读取(仅 kStartPt/kExtension 变化),
// 消除经由 ctx.load3d_ 的逐字段重读
// ============================================================
template <class Intf>
static __aicore__ inline void IssueL0ALoadFast(Intf* self, uint32_t l0aKIdx, uint32_t curStepKa,
                                               LocalTensor<typename Intf::SrcAT>& l0a,
                                               AscendC::LoadData3DParamsV2<typename Intf::SrcAT>& load3dLocal)
{
    if (unlikely(l0aKIdx == 0)) {
        self->ctx.cacheA1Buf_ = self->ctx.inQueL1A_.template DeQue<typename Intf::SrcAT>();
    }
#if defined(ASC_DEVKIT_VERSION_NUM) && (ASC_DEVKIT_VERSION_NUM >= 90000000)
    LoadDataWithStride(l0a, self->ctx.cacheA1Buf_, load3dLocal);
#else
    LoadData(l0a, self->ctx.cacheA1Buf_, load3dLocal);
#endif
    if (l0aKIdx == curStepKa - 1) {
        self->ctx.inQueL1A_.FreeTensor(self->ctx.cacheA1Buf_);
    }
}

// ============================================================
// A1 窗口装载 — 从 K 循环的预载段抽出, 供 A/B 窗口起点重合时按使用先后排序复用
// (参数均来自 ComputeForKIterV2 的块级局部).
// A1 双缓冲: 窗口起点预载下一窗 (下一窗与本窗分别占两个槽).
// A1 单缓冲: 队列深度为 1, 本窗释放前不能装载下一窗; 因此在窗口起点装载当前窗
// (上一窗已在其末迭代释放), 第 0 窗已在阶段 3 装载. 与通用循环 ComputeL1A 的
// loadFlag 语义一致. 跨块 A1 预取仅在双缓冲下进行.
// ============================================================
template <class Intf, typename A1ParamsT>
static __aicore__ inline void PreloadA1Window(Intf* self, uint64_t kIdx, uint32_t curStepKa, uint64_t kIter,
                                              bool isLastKd, bool al1PP, uint64_t srcAOff0, uint64_t tailBoundaryA,
                                              uint32_t midCoutSizeA, uint32_t tailCoutSizeA, uint32_t singleShapeCout,
                                              uint32_t baseK, A1ParamsT& a1Params, uint64_t dstAOff, bool needZeroInit)
{
    uint64_t targetA1KIdx;
    if (likely(al1PP)) {
        targetA1KIdx = kIdx + curStepKa;
    } else {
        if (kIdx == 0) {
            return;
        }
        targetA1KIdx = kIdx;
    }
    if (targetA1KIdx < kIter) {
        // 与原调用点一致的 u32 截断语义: DivHkWk 形参为 uint32_t
        const uint32_t coutIdxT = DivHkWk<Intf>(self, static_cast<uint32_t>(targetA1KIdx) * baseK);
        uint64_t srcAOffT = srcAOff0;
        if constexpr (Intf::Config::cType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
            srcAOffT += static_cast<uint64_t>(coutIdxT) * self->ctx.doHoWo_;
        } else {
            // Nd2Nz: coOffset = coutIdx(不乘 doHoWo, 参考 CalcA1Nd2NzLoadParams)
            srcAOffT += coutIdxT;
        }
        const uint32_t csA = (targetA1KIdx >= tailBoundaryA) ? tailCoutSizeA : midCoutSizeA;
        const uint32_t szA = csA < (singleShapeCout - coutIdxT) ? csA : (singleShapeCout - coutIdxT);
        IssueA1LoadFast<Intf>(self, srcAOffT, szA, a1Params, dstAOff, needZeroInit);
    } else if (al1PP && isLastKd && self->ctx.isLastIter_ != 0) {
        Convolution3DBackpropFunc::CrossBlockPreloadA1<Intf, false>(self, kIdx);
    }
}

// ============================================================
// 精简 K 循环 — MatMul-lite 参数寄存器化
// 结构: [PreLoad(窗口起点, 按使用先后排序) → L0 装载 → MMAD]
//       + 窗口边界装载提前
// ============================================================
// 本函数及 ArmCrossBlockPreload / CrossBlockPreloadA1 / PrefetchNextRoundA1Head
// 不可加 noinline: 块循环的 cube 侧调用链较深, 独立栈帧会溢出.
template <class Intf, bool hasBias>
static __aicore__ inline void ComputeForKIterV2(Intf* self, LocalTensor<typename Intf::SrcAT>& l0a,
                                                LocalTensor<typename Intf::SrcBT>& l0b,
                                                LocalTensor<typename Intf::L0cT>& l0c, uint64_t curInnerKdIdx,
                                                int64_t curDoutIdx, bool isFirstDk, uint8_t& l0PingPongFlag,
                                                bool isLastKd)
{
    const uint64_t kIter = self->ctx.kIter_;
    uint32_t curStepKa = self->ctx.curStepKa_;
    uint32_t curStepKb = self->ctx.curStepKb_;
    const uint32_t l0aPPAddr = self->ctx.l0aPingPongAddr_;
    const uint32_t l0bPPAddr = self->ctx.l0bPingPongAddr_;
    const uint8_t enableL0PP = self->ctx.enableL0PingPong_;

    // ---- 阶段 1: 窗口间不变的搬运参数一次性设置(kIdx=0 时点) ----
    // 复用通用 K 循环的参数计算函数(含 fmatrix 设置与负 pad 处理):
    // - NCDHW: CalcA1Dn2NzLoadParams(NO_SPLIT 分支, strideH/W>1 时放大补零)
    // - NDHWC: CalcA1Nd2NzLoadParams
    constexpr bool isNcdhwA1 = Intf::Config::cType::format == Convolution3DBackprop::CubeFormat::NCDHW;
    using A1ParamsT = typename std::conditional<isNcdhwA1, AscendC::Dn2NzParams, AscendC::Nd2NzParams>::type;
    A1ParamsT a1ParamsA;
    uint64_t srcAOff0 = 0;
    uint64_t dstAOff = 0;
    bool needZeroInit = false;
    {
        const uint32_t curDoutIdxU32 = static_cast<uint32_t>(curDoutIdx);
        if constexpr (isNcdhwA1) {
            Convolution3DBackpropFunc::CalcA1Dn2NzLoadParams<Intf, false>(self, 0, curDoutIdxU32, a1ParamsA, srcAOff0,
                                                                          dstAOff, needZeroInit);
        } else {
            Convolution3DBackpropFunc::CalcA1Nd2NzLoadParams<Intf>(self, 0, curDoutIdxU32, a1ParamsA, srcAOff0, dstAOff,
                                                                   needZeroInit);
        }
    }

    const uint32_t baseK = self->ctx.tiling_->baseK;
    const uint32_t tailK = self->ctx.tailK_;
    const uint32_t singleShapeCout = self->ctx.singleShapeCout_;

    // ---- 阶段 2: 窗口级参数(块内不变)一次计算 ----
    // 与阶段 1 紧凑排布, 不拆成独立函数(避免额外的指令缓存 miss).
    // mid/tail 窗口 coutSize 与 CalcCurCoutSizeA1/B1 公式一致(A1 侧按 stepKa 边界,
    // B1 侧按 stepKb 边界); B1 固定偏移与 LoadGmDataToB1 的 offset 公式一致
    // (curHkIdx_/curWkIdx_ 在 GM_TO_L1 全 hkwk 装载下恒为 0)
    const uint32_t midCoutSizeA = DivHkWk<Intf>(self, self->ctx.curStepKa_ * baseK);
    const uint32_t tailCoutSizeA = DivHkWk<Intf>(self, (self->ctx.stepKaTail - 1) * baseK + tailK);
    const uint64_t tailBoundaryA = self->ctx.kIterStepKaTail;
    const uint32_t midCoutSizeB = DivHkWk<Intf>(self, self->ctx.curStepKb_ * baseK);
    const uint32_t tailCoutSizeB = DivHkWk<Intf>(self, (self->ctx.stepKbTail - 1) * baseK + tailK);
    const uint64_t tailBoundaryB = self->ctx.kIterStepKbTail;
    const uint32_t curCinIdx = self->ctx.curNIdx_ * self->ctx.tiling_->baseN;
    const uint32_t cinG = self->ctx.tiling_->cinG;
    const uint32_t dkHkWk = static_cast<uint32_t>(self->ctx.dkHkWk_);
    const uint64_t kdOff = static_cast<uint64_t>(curInnerKdIdx) * self->ctx.hkWk_;
    const uint64_t cinAlign = static_cast<uint64_t>(AlignUp16(cinG));

    // ---- 阶段 3: initial A1/B1 load (kIdx=0) ----
    // 跨块预取/保留在 L1使用按各自标志独立判定(等价于原 featuresActive 聚合门:
    // 标志全 0 时各分支均走直装路径); kIdx=0 窗口参数: coutIdx=0,
    // A1 偏移退化为 srcAOff0, B1 偏移只剩固定成分
    if ASCEND_IS_AIC_SCALAR {
        const uint32_t szA0raw = (tailBoundaryA == 0) ? tailCoutSizeA : midCoutSizeA;
        const uint32_t initCoutSizeA = szA0raw < singleShapeCout ? szA0raw : singleShapeCout;
        if (unlikely(self->ctx.a1HeadPreloaded_ != 0)) {
            // 跨块预取使用: 仅跳过重复装载。参数预计算缓存(xblk*)在使用前已被下一轮
            // 参数预计算覆写, 不可恢复; 阶段 1 在参数预计算之后为本块自算了权威的
            // load3d_/realWoSize_(参数预计算自身有 save/restore), 直接沿用;
            // fmatrix 重算消除参数预计算链 Calc 的覆写。
            self->ctx.a1HeadPreloaded_ = 0;
            Convolution3DBackpropFunc::CalcSetFmatrixParams<Intf>(
                self, self->ctx.curHoSize_, Convolution3DBackpropFunc::CalcA1FmatrixWoExpand<Intf>(self));
        } else {
            IssueA1LoadFast<Intf>(self, srcAOff0, initCoutSizeA, a1ParamsA, dstAOff, needZeroInit);
        }
        uint64_t initBOff;
        if (unlikely(self->ctx.tiling_->enableVecTrans != 0)) {
            initBOff = curCinIdx + kdOff * cinAlign;
        } else if constexpr (Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
            initBOff = curCinIdx * dkHkWk + kdOff;
        } else {
            initBOff = curCinIdx + kdOff * cinG;
        }
        const uint32_t szB0raw = (tailBoundaryB == 0) ? tailCoutSizeB : midCoutSizeB;
        const uint32_t initCoutSizeB = szB0raw < singleShapeCout ? szB0raw : singleShapeCout;
        if (likely(self->ctx.b1KeepActive_ == 0)) {
            if (unlikely(self->ctx.b1HeadPreloaded_ != 0)) {
                self->ctx.b1HeadPreloaded_ = 0;
            } else if (likely(!(self->ctx.isB1FullLoadFlag_ != 0 && self->ctx.isLoadB1_ == 0))) {
                // B1 全载且本迭代无需重新装载时 (上一迭代或上一块保留的张量仍有效) 不装载,
                // 与通用循环 LoadToB1 的门控一致; L0B 装载按 isLoadB1_ 决定是否 DeQue
                IssueB1LoadFast<Intf>(self, initBOff, initCoutSizeB);
            }
        }
    }

    // ---- 阶段 3c: 循环保留在 L1状态(寄存器/局部) ----
    // load3d_/mmad_ 描述符取局部副本: 循环内调用点以 self 指针为参,
    // 别名分析使编译器无法跨迭代缓存 ctx 字段, 每迭代经 ctx 逐字段重读;
    // 局部副本仅更新变化域(kStartPt/kExtension、k/cmatrixInitVal)。
    // 副本在 阶段 3 使用处之后取值, 捕获跨块预取还原的 fmatrix 语义。
    // 跨块参数预计算(ArmCrossBlockPreload)在跨块执行, 其缓存对 kExtension 有
    // 显式修正, kStartPt 由本块 kIdx=0 迭代重写 — ctx 副本保留在 L1不影响其语义。
    AscendC::LoadData3DParamsV2<typename Intf::SrcAT> load3dLocal = self->ctx.load3d_;
    AscendC::MmadParams mmadLocal = self->ctx.mmad_;
    // L0 乒乓地址预取: 缓冲基址块内不变, 迭代内按 flag 选择,
    // 消除每迭代经 TBuf 描述符的 Get 重算(守卫与原循环内 Get 一致)
    LocalTensor<typename Intf::SrcAT> l0aPP0, l0aPP1;
    LocalTensor<typename Intf::SrcBT> l0bPP0, l0bPP1;
    if ASCEND_IS_AIC_SCALAR {
        l0aPP0 = self->ctx.l0aBuf_.template Get<typename Intf::SrcAT>();
        l0bPP0 = self->ctx.l0bBuf_.template Get<typename Intf::SrcBT>();
        l0aPP1 = l0aPP0[l0aPPAddr];
        l0bPP1 = l0bPP0[l0bPPAddr];
    }
    const uint64_t stepKaTailKIdx = self->ctx.kIterStepKaTail;
    const uint64_t stepKbTailKIdx = self->ctx.kIterStepKbTail;

    // ---- 阶段 4: 精简 K 循环 ----
    uint32_t l0aKIdx = 0;
    uint32_t l0bKIdx = 0;
    // stepKa/stepKb 尾部切换(与原 UpdateL1KParams 一致):
    // kIter==1 时直接用尾步长; kIdx==kIterStepKaTail 时切 stepKa;
    // kIdx==kIterStepKbTail 时切 stepKb 并更新 curLoadKbl1_
    if (kIter == 1) {
        curStepKa = self->ctx.stepKaTail;
        curStepKb = self->ctx.stepKbTail;
    }
    // 入队顺序: A/B 窗口起点重合而同时发起预载时, 步长小者(下一次使用更早)
    // 先入 MTE2 队列; 中段步长块内恒定, 仅在尾部切换点(已有的稀有分支)重新比较
    bool pushA1First = (curStepKa <= curStepKb);
    // A1 是否双缓冲 (块内不变): 决定窗口装载时序, 见 PreloadA1Window
    const bool al1PP = self->ctx.tiling_->al1Pbuffer > 1;
    for (uint64_t kIdx = 0; kIdx < kIter; kIdx++) {
        // stepKa/stepKb 尾部切换(与原 UpdateL1KParams 一致, 无 kIdx>0 守卫):
        // kIterStepKaTail==0 时(kIter<=stepKa, 整个K循环是一个尾窗)必须从 kIdx=0
        // 就切换到 stepKaTail, 否则 CalcL0KIdx 窗口循环和 PreLoad 目标都错
        if (kIdx == stepKaTailKIdx) {
            curStepKa = self->ctx.stepKaTail;
            pushA1First = (curStepKa <= curStepKb);
        }
        if (kIdx == stepKbTailKIdx) {
            curStepKb = self->ctx.stepKbTail;
            pushA1First = (curStepKa <= curStepKb);
        }
        // 每迭代 K 尺寸: 末迭代 tailK 其余 baseK, kExtension 与其恒等
        // (kIter==1 时唯一迭代即末迭代), 取值直接来自寄存器, 无表查找
        const uint32_t kVal = (kIdx + 1 == kIter) ? tailK : baseK;

        // PreLoad 下一窗口的 A1/B1 — 窗口边界发射(stepKa/stepKb 各自独立):
        // A1 仅在 l0aKIdx==0(A窗口起点)时发射, 目标 kIdx+stepKa(下一窗口起点)
        // B1 仅在 l0bKIdx==0(B窗口起点)时发射, 目标 kIdx+stepKb(下一窗口起点)
        // 与原 ComputeL1APreLoad/BPreLoad 的 loadFlag=(l0aKIdx/l0bKIdx==0) 语义等价。
        // 统一守卫: 稳态迭代(非窗口起点)以单分支整体跳过预载段, 窗口起点逻辑
        // (入队排序)全部位于罕见路径内, 稳态迭代不增加分支。
        if ASCEND_IS_AIC_SCALAR {
            if (unlikely(l0aKIdx == 0) || unlikely(l0bKIdx == 0)) {
                const bool aHeadNow = (l0aKIdx == 0);
                const bool bHeadNow = (l0bKIdx == 0 && likely(self->ctx.b1KeepActive_ == 0));
                if (aHeadNow && (!bHeadNow || pushA1First)) {
                    PreloadA1Window<Intf>(self, kIdx, curStepKa, kIter, isLastKd, al1PP, srcAOff0, tailBoundaryA,
                                          midCoutSizeA, tailCoutSizeA, singleShapeCout, baseK, a1ParamsA, dstAOff,
                                          needZeroInit);
                }
                if (bHeadNow) {
                    const uint64_t nextB1KIdx = kIdx + curStepKb;
                    if (nextB1KIdx < kIter) {
                        const uint32_t coutIdxT = DivHkWk<Intf>(self, static_cast<uint32_t>(nextB1KIdx) * baseK);
                        uint64_t srcBOffT;
                        if (unlikely(self->ctx.tiling_->enableVecTrans != 0)) {
                            // 前置转置布局(Cout,Dk,Hk,Wk,Cin1,Cin0): cinG 对齐到16
                            srcBOffT = static_cast<uint64_t>(coutIdxT) * cinAlign * dkHkWk + curCinIdx +
                                       kdOff * cinAlign;
                        } else if constexpr (Intf::Config::xType::format == Convolution3DBackprop::CubeFormat::NCDHW) {
                            // gm shape (cout, cin, dk, hk, wk)
                            srcBOffT = static_cast<uint64_t>(coutIdxT) * cinG * dkHkWk + curCinIdx * dkHkWk + kdOff;
                        } else {
                            // NDHWC (cout, dk, hk, wk, cin)
                            srcBOffT = static_cast<uint64_t>(coutIdxT) * cinG * dkHkWk + curCinIdx + kdOff * cinG;
                        }
                        const uint32_t csB = (nextB1KIdx >= tailBoundaryB) ? tailCoutSizeB : midCoutSizeB;
                        const uint32_t szB = csB < (singleShapeCout - coutIdxT) ? csB : (singleShapeCout - coutIdxT);
                        IssueB1LoadFast<Intf>(self, srcBOffT, szB);
                    }
                }
                if (aHeadNow && bHeadNow && !pushA1First) {
                    PreloadA1Window<Intf>(self, kIdx, curStepKa, kIter, isLastKd, al1PP, srcAOff0, tailBoundaryA,
                                          midCoutSizeA, tailCoutSizeA, singleShapeCout, baseK, a1ParamsA, dstAOff,
                                          needZeroInit);
                }
            }
        }

        if ASCEND_IS_AIC_SCALAR {
            // MTE1 预排队(ESL §8.4/8.5): 描述符更新/窗口计数推进等纯标量
            // 工作全部前置于槽位 wait 之前, wait 点压至装载发射前 — 标志
            // 释放后标量流只剩装载发射本身, 使等待期间(前一条 MMAD 仍在
            // CUBE 执行)的标量设置工作与计算并行
            l0a = (l0PingPongFlag != 0) ? l0aPP1 : l0aPP0;
            l0b = (l0PingPongFlag != 0) ? l0bPP1 : l0bPP0;

            // L0A 装载: 只更新 kStartPt 和 kExtension(局部描述符, 取值直接来自寄存器)
            load3dLocal.kStartPt = l0aKIdx * baseK;
            load3dLocal.kExtension = kVal;
            self->ctx.baseUseK_ = kVal;
            // curLoadKbl1_(与原 UpdateL1KParams 的赋值序列一致, 两个独立 if 而非三目):
            // kIdx==0 用未切换的 ctx.curStepKb_; kIdx==kIterStepKbTail 覆盖为
            // (stepKbTail-1)*baseK+tailK — kIterStepKbTail==0 时(kIter<=stepKb 整循环
            // 单尾窗)后者覆盖前者, 取值为 (stepKbTail-1)*baseK+tailK
            if (kIdx == 0) {
                self->ctx.curLoadKbl1_ = static_cast<uint64_t>(self->ctx.curStepKb_) * baseK;
            }
            if (kIdx == stepKbTailKIdx) {
                self->ctx.curLoadKbl1_ = (static_cast<uint64_t>(curStepKb) - 1) * baseK + tailK;
            }
            WaitFlag<HardEvent::M_MTE1>(l0PingPongFlag & 1);
            IssueL0ALoadFast<Intf>(self, l0aKIdx, curStepKa, l0a, load3dLocal);
        }
        ComputeL0B<Intf, hasBias, false>(self, l0bKIdx, curInnerKdIdx, curStepKb, l0b, kIdx);
        if ASCEND_IS_AIC_SCALAR {
            SetFlag<HardEvent::MTE1_M>(l0PingPongFlag);
        }

        // MMAD
        if ASCEND_IS_AIC_SCALAR {
            WaitFlag<HardEvent::MTE1_M>(l0PingPongFlag);
            // MMAD 参数仅 k 与 cmatrixInitVal 变化(局部描述符, 取值直接来自寄存器)
            mmadLocal.k = kVal;
            mmadLocal.cmatrixInitVal = (kIdx == 0 && isFirstDk);
            if constexpr (hasBias) {
                // 精简 K 循环 编译期启用排除 hasBias, 此分支仅为模板完备性保留
                self->ctx.mmad_ = mmadLocal;
                MmadLocal<Intf, hasBias>(self, l0a, l0b, l0c);
            } else {
                Mmad(l0c, l0a, l0b, mmadLocal);
            }
            SetFlag<HardEvent::M_MTE1>(l0PingPongFlag);
            l0PingPongFlag ^= enableL0PP;
        }
        CalcL0KIdx(l0aKIdx, l0bKIdx, curStepKa, curStepKb);
        isFirstDk = false;
    }
}

} // namespace Convolution3DBackpropFunc

#endif // CONV3D_DX_ROWC_BLOCK_FAST_H
