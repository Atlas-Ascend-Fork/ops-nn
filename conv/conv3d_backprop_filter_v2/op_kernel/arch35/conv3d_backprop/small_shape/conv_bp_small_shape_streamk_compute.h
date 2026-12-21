/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv_bp_small_shape_streamk_compute.h
 * \brief MmadComputeStreamK模块（通用切K模板专用，小shape模板compute.h零改动）：L1→L0搬运 + Mmad
 *        （L0C全量累加，无GM部分和），驻留批内子块迭代，含fp32（b32分形）逐tap拼装口径。
 *        fp16/bf16路径与小shape模板MmadCompute同构。
 */

#ifndef CONV_BP_SMALL_SHAPE_STREAMK_COMPUTE_H
#define CONV_BP_SMALL_SHAPE_STREAMK_COMPUTE_H

#include "conv_bp_small_shape_streamk_config.h"

namespace BpSmallShape {

// bStart/bKLen：驻留批K起点与批长；j：批内子块序号；nChunk：批内子块数；
// l0pp：当前L0A/L0B半区索引（0/1，子块级乒乓）；l1Set：当前L1集索引（批末释放）；
// isFirstMmad：全核首子块
// 参数结构体与shape级静态字段由串联类DeriveBlock一次初始化、批级字段（load2d.srcStride/
// load3d.l1H/padList[2]）由串联类按批patch进ctx，此处仅patch子块级变化字段
// （load2d.mStep、load3d.mStartPt/mExtension、mmad.k/cmatrixInitVal）
template <typename SrcT>
__aicore__ inline void MmadComputeStreamK(SmallShapeStreamkCtx<SrcT>& ctx, uint32_t bStart, uint32_t bKLen, uint32_t j,
                                          uint32_t nChunk, uint32_t l0pp, uint32_t l1Set, bool& isFirstMmad)
{
    // 子块绝对K起点=bStart+j*baseK；尾界为当前驻留批终点bStart+bKLen（LCM(wo,16)钳位/行尾
    // 钳位使批长非baseK整倍时，批内尾子块必须按批尾收缩，否则load2d/load3d/mmad越批读入
    // A1/B1批数据之外的garbage；末批批尾即本核K区间终点kOffset+kLenTotal，不切K/切K(HWOUT)
    // 均自然覆盖，批首恒对齐的老口径行为不变）
    const uint32_t kStart = bStart + j * ctx.cfg.baseK;
    const uint32_t kEnd = bStart + bKLen;
    const uint32_t kLen = (kStart + ctx.cfg.baseK <= kEnd) ? ctx.cfg.baseK : (kEnd - kStart);

    // A1→L0A：[cout16组][Kpad批行][C0] --按子块偏移转置--> L0A NZ [k组][m][C0]（b16为16、b32为8）
    ctx.load2d.mStep = CeilDivU64(kLen, SS_C0); // 本次读取K组数=子块长（16元素单位，dtype无关）
    // A1源偏移：批内子块j的行偏移（行×C0；通用(kOffset*k0)*m0口径，与DLoad/PR-19579一致）。
    // 注意不能改为×16：b16下C0Of=16与16巧合相等，fp32下×16会使子块源偏移翻倍，
    // nChunk>1时j>=1读到错误A1窗口，K累加错位（实测PrecisionFail，见PR-19579对照验证）
    const uint32_t aSrcOff = j * ctx.cfg.baseK * C0Of<SrcT>();
    LoadData(ctx.l0a, ctx.l1a[aSrcOff], ctx.load2d);

    // B1→L0B：load3d按(hk,wk)窗提取，N轴=ci*hwK展开为[cin16][hkwk][c0]；
    // strided walk（strideW/strideH为硬件原生步进，与通用路径InitParams同源）、
    // padList四向虚拟零填充（[0]/[1]=padL/padR原始值、[2]=本批顶部钳位量、[3]=255兼容值覆盖
    // 底部padD与尾部越界读）；l1H/padList[2]为批级字段已由串联类patch，此处不再重派生；
    // mExtension按16填充（b16的3510硬约束；b32无倍数约束取裸kLen，尾8块垃圾不被Mmad k消费）
    ctx.load3d.mStartPt = static_cast<uint16_t>(ctx.bStartW + j * ctx.cfg.baseK); // 批首漂移+子块偏移
    if constexpr (IsFp32<SrcT>()) {
        ctx.load3d.mExtension = kLen;
    } else {
        ctx.load3d.mExtension = CeilDivU64(kLen, SS_C0) * SS_C0; // 16填充（3510约束）
    }
    SetLoadDataRepeatWithStride(ctx.load3dRepeat);
    if constexpr (IsFp32<SrcT>()) {
        // b32逐tap装载：load3d通道分形c0=8≠L0B n0=16，须repeat配对(2g,2g+1)拼装n块g；多tap单命令
        // 的k轴序与L0C块序不兼容，按tap分命令（kStartPt=tap*C0、目的=本tap的n行段[C0*ciSlice16*tap,
        // +ciSlice16)，k块跨tap不相交由dstStride=nExt/16保证——与dload模板同源）。L0C n块序=[tap][cin16G]，
        // StoreOutStreamK/StoreOutWs的fpNormal源步长相应换序（见store模块）
        for (uint32_t tap = 0; tap < ctx.hwK; tap++) {
            ctx.load3d.kStartPt = static_cast<uint16_t>(tap * C0Of<SrcT>());
            LoadDataWithStride(ctx.l0b[C0Of<SrcT>() * ctx.ciSlice16 * tap], ctx.l1b, ctx.load3d);
        }
    } else {
        LoadDataWithStride(ctx.l0b, ctx.l1b, ctx.load3d);
    }

    // 批末释放L1集（MTE1队列语义：位于批内全部load之后，整批读毕可供后续MTE2覆写）
    if (j + 1 == nChunk) {
        SetFlag<HardEvent::MTE1_MTE2>(l1Set);
    }

    SetFlag<HardEvent::MTE1_M>(l0pp);
    WaitFlag<HardEvent::MTE1_M>(l0pp);

    ctx.mmad.k = kLen;
    ctx.mmad.cmatrixInitVal = isFirstMmad;
    Mmad(ctx.l0c, ctx.l0a, ctx.l0b, ctx.mmad); // 结构范围全量累加，pad通道列由StoreOut按nSize=ciSlice截断
    isFirstMmad = false;
    if (ctx.smallMmad != 0) {
        PipeBarrier<PIPE_M>();
    }

    SetFlag<HardEvent::M_MTE1>(l0pp);
}

} // namespace BpSmallShape

#endif // CONV_BP_SMALL_SHAPE_STREAMK_COMPUTE_H
