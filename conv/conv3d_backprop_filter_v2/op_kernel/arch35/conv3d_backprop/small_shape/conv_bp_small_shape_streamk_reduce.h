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
 * \file conv_bp_small_shape_streamk_reduce.h
 * \brief ReduceOut模块（N>=3核间切K的AIV确定性归约）：每tile的N个AIC各将本核部分和
 *        紧凑落盘到workspace slot[tile*N+i]（见StoreOutWs），本模块在AIV侧按固定slot顺序
 *        （0..N-1）累加出y——同一y元素每次运行累加顺序恒定，结果逐位确定；且每元素恰由
 *        其行归属AIV单次写出（无atomic）。
 * 同步纪律（与主模板streamk确定性路径同构）：
 *   AIC侧（串联类Process尾部）：M_FIX→fixpipe落盘→SetFlag4+WaitFlag4（全AIC栅栏，PIPE_FIX
 *   保证Set晚于fixpipe完成）→SetFlag8(MODE2定向通知)；
 *   AIV侧（本模块入口）：WaitFlag8(MODE2,PIPE_MTE2)——任意AIV开读时全部slot恒就绪。
 *   全部AIV（含空行段者）都执行WaitFlag8，flag纪律与AIC侧Set次数配对，不悬空。
 * 行分段：tile的mLen个dn行按piece均分认领（行归属唯一）；
 *   3510（AIC:AIV=1:2）：piece=(block_idx%N)*2+GetSubBlockIdx()，共2N片；
 *   其余arch（1:1）：piece=block_idx%N，共N片。
 *   AIV的block_idx与配对AIC一致（子块模型，主模板AIV路径同款事实），tile=block_idx/N。
 * 分块流水（每rowsPerIt行）：MTE2读slot0→acc；slot按组批量MTE2搬tmp（一次blockCount=G
 * 跨slot拷贝，组内[G][slotStride]连续落UB，slotStride按32B对齐）→组内按slot序Add(acc,tmp)
 * （V/MTE2乒乓逐组配对）；MTE3写y（dhwK==1行内ciSlice连续；否则ciSlice块×hwK、块距dhwK）；
 * 事件对Set/Wait逐段配对。
 * ws读/y写均走DataCopyPad<Compact>（尾块ciSlice可非16对齐）。
 */

#ifndef CONV_BP_SMALL_SHAPE_STREAMK_REDUCE_H
#define CONV_BP_SMALL_SHAPE_STREAMK_REDUCE_H

#include "conv_bp_small_shape_streamk_config.h"

namespace BpSmallShape {

// 确定性归约：仅kSplit2Core且ctx.kSplitCoreNum>=3时由wrapper调用（AIV侧）
template <typename SrcT>
__aicore__ inline void ReduceOut(const SmallShapeStreamkCtx<SrcT>& ctx)
{
    // 等全部AIC落盘完成（AIC侧SetFlag8前经flag4全AIC栅栏，见串联类Process）
    CrossCoreWaitFlag<SS_DET_SYNC_MODE2, PIPE_MTE2>(SS_DET_AIC_NOTIFY_FLAG);

    const uint32_t coreSplitNum = ctx.kSplitCoreNum; // N（>=3，wrapper保证）
    const uint32_t mLen = ctx.mLen;
    const uint32_t nLen = ctx.nLen;
    if (mLen == 0 || nLen == 0) {
        return; // 防御：tile段为0无归约工作（flag8已消费，不破坏flag纪律）
    }

    // 行分段认领（行归属唯一→y每元素恰单次写出）
    uint32_t pieceCnt = coreSplitNum;
    uint32_t piece = block_idx % coreSplitNum;
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
    pieceCnt = coreSplitNum * 2;
    piece = (block_idx % coreSplitNum) * 2 + static_cast<uint32_t>(GetSubBlockIdx());
#endif
    const uint32_t rowBegin = CeilDivU64(static_cast<uint64_t>(piece) * mLen, pieceCnt);
    const uint32_t rowEnd = CeilDivU64((static_cast<uint64_t>(piece) + 1) * mLen, pieceCnt);
    if (rowBegin >= rowEnd) {
        return; // 行数少于piece数：空段仅消费flag后退出
    }

    // 本tile的N个slot基址：block[tile*N+i]（block_idx=N*tile+kCoreIdx，与AIC侧落盘一致）
    const uint64_t tileBlockBase = static_cast<uint64_t>(block_idx / coreSplitNum) * coreSplitNum;

    uint32_t rowsPerIt = (SS_REDUCE_CHUNK / nLen > 0) ? SS_REDUCE_CHUNK / nLen : 1;
    // y写回UB源对齐：acc按cnt紧凑布局，逐行写y的源偏移acc[rr*nLen]要求nLen为8元素(32B)倍数，
    // 否则MTE3(UB→GM)的UB侧源地址非32B对齐触发aicore exception（如SDXL DW：ci=4/hwK=9→nLen=36，
    // mLen=160、pieceCnt=32→每片5行，rr>=1即失配；GM侧非对齐无害，仅UB源受限）。nLen非8倍数时
    // 收敛为逐行流水（rowsPerIt=1恒走acc[0]），代价仅为该类小nLen用例归约尾多rows-1轮同步往返；
    // nLen为8倍数时批式流水不变（与tmp侧slotStride 32B对齐同源的守卫，见组拷贝注释）
    if (nLen % SS_F32_ALIGN != 0) {
        rowsPerIt = 1;
    }
    TPipe pipe;
    TBuf<TPosition::VECIN> accBuf;
    TBuf<TPosition::VECIN> tmpBuf;
    pipe.InitBuffer(accBuf, SS_REDUCE_CHUNK * sizeof(float));
    pipe.InitBuffer(tmpBuf, SS_REDUCE_CHUNK * sizeof(float));
    auto acc = accBuf.Get<float>();
    auto tmp = tmpBuf.Get<float>();

    DataCopyExtParams cpPad = {};
    DataCopyPadExtParams<float> cpExt = {}; // isPad=false：Compact语义，无左右填充
    DataCopyExtParams yPad = {};
    cpPad.blockCount = 1;
    cpPad.srcStride = 0;
    cpPad.dstStride = 0;
    yPad.srcStride = 0;
    if (ctx.dhwK == 1) {
        yPad.blockCount = 1;
        yPad.blockLen = ctx.ciSlice * sizeof(float); // 行内ciSlice连续（hwK==1）
        yPad.dstStride = 0;
    } else {
        yPad.blockCount = ctx.ciSlice;
        yPad.blockLen = ctx.hwK * sizeof(float);
        yPad.dstStride = (ctx.dhwK - ctx.hwK) * sizeof(float);
    }

    for (uint32_t r = rowBegin; r < rowEnd; r += rowsPerIt) {
        const uint32_t rows = (r + rowsPerIt <= rowEnd) ? rowsPerIt : (rowEnd - r);
        const uint32_t cnt = rows * nLen;
        cpPad.blockLen = cnt * sizeof(float);
        // slot分组批量搬取：组内一次blockCount=G跨slot拷贝（源块距=slot间距、目的[G][slotStride]
        // 连续），组内仍按slot序逐个Add——每元素累加顺序与逐slot串行实现完全一致（逐位确定不变），
        // 每slot两组MTE2_V/V_MTE2往返摊薄为每组一组，消除小cnt用例（如N=32、cnt=27）的31次
        // 串行GM小拷贝延迟链。slotStride按8元素（32B）对齐：blockLen/srcStride/Vector操作数
        // 基址同对齐；尾部≤7元素为slot内过读，不被Add消费（slot区按SS_CUBE_WORKSPACE隔离，
        // 过读溢出最多7元素仍落在相邻slot/分配余量内）
        const uint32_t slotStride = CeilDivU64(cnt, SS_F32_ALIGN) * SS_F32_ALIGN;
        uint32_t slotPerCopy = SS_REDUCE_CHUNK / slotStride; // 组容量（tmp UB预算），cnt<=SS_REDUCE_CHUNK下>=1
        if (slotPerCopy < 1) {
            slotPerCopy = 1;
        }
        DataCopyExtParams cpGroup = {};
        cpGroup.blockLen = slotStride * sizeof(float);
        cpGroup.srcStride = static_cast<uint32_t>((SS_CUBE_WORKSPACE - slotStride) * sizeof(float));
        // 固定slot顺序累加：acc=slot0，acc+=slot_i（i=1..N-1），顺序恒定→逐位确定
        DataCopyPad<float, PaddingMode::Compact>(acc, ctx.wsGm[tileBlockBase * SS_CUBE_WORKSPACE + r * nLen], cpPad,
                                                 cpExt);
        for (uint32_t i = 1; i < coreSplitNum;) {
            const uint32_t group = (coreSplitNum - i < slotPerCopy) ? (coreSplitNum - i) : slotPerCopy;
            cpGroup.blockCount = static_cast<uint16_t>(group);
            DataCopyPad<float, PaddingMode::Compact>(tmp, ctx.wsGm[(tileBlockBase + i) * SS_CUBE_WORKSPACE + r * nLen],
                                                     cpGroup, cpExt);
            SetFlag<HardEvent::MTE2_V>(0);
            WaitFlag<HardEvent::MTE2_V>(0); // 本组读入完成；首个acc更早入同MTE2队列，按序已就绪
            for (uint32_t g = 0; g < group; g++) {
                Add(acc, acc, tmp[g * slotStride], cnt);
            }
            SetFlag<HardEvent::V_MTE2>(0);
            WaitFlag<HardEvent::V_MTE2>(0); // V读毕tmp，下组MTE2可覆写
            i += group;
        }
        SetFlag<HardEvent::V_MTE3>(0);
        WaitFlag<HardEvent::V_MTE3>(0); // Add结果对MTE3可见

        // 逐行写y（行内布局与StoreOutWs紧凑布局互逆）：
        //   dhwK==1：行=ciSlice连续（y行距cin）；否则行=ciSlice块×hwK、块距dhwK（y行距cin*dhwK）
        const bool isDkOne = ctx.dhwK == 1;
        for (uint32_t rr = 0; rr < rows; rr++) {
            const uint32_t dn = r + rr;
            if (isDkOne) {
                DataCopyPad<float, PaddingMode::Compact>(ctx.yGm[ctx.yBase + dn * ctx.cfg.cin], acc[rr * nLen], yPad);
            } else {
                DataCopyPad<float, PaddingMode::Compact>(ctx.yGm[ctx.yBase + dn * ctx.cfg.cin * ctx.dhwK],
                                                         acc[rr * nLen], yPad);
            }
        }
        SetFlag<HardEvent::MTE3_MTE2>(0);
        WaitFlag<HardEvent::MTE3_MTE2>(0); // MTE3读毕acc，下轮MTE2可覆写acc
    }
}

} // namespace BpSmallShape

#endif // CONV_BP_SMALL_SHAPE_STREAMK_REDUCE_H
