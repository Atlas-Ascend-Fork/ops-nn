/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the License).
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file conv_bp_small_shape_config.h
 * \brief 小shape模板的公共常量、配置、共享上下文与工具函数。
 *        准入（host侧保证）：group=1、H/W向pad∈{0,1}（通用切K模板放宽至{0,1,2,3}）/stride∈{1,2}
 *        （D向pad=0/stride=1）、dilation=1、
 *        batch*dout*ho*wo<=65536、fp16/bf16、x/dedy/y均为NCDHW、每核单基本块、baseN为hk*wk*16整倍。
 */

#ifndef CONV_BP_SMALL_SHAPE_CONFIG_H
#define CONV_BP_SMALL_SHAPE_CONFIG_H

#include "basic_api/kernel_basic_intf.h"

namespace BpSmallShape {

constexpr uint32_t SS_C0 = 16;    // fp16/bf16通道对齐（C0）
constexpr uint32_t SS_MIN_DB = 1; // 单缓冲（tiling pbuffer取值DB_OFF）
constexpr uint32_t SS_MAX_DB = 2; // 双缓冲上限（tiling pbuffer取值DB_ON）
// 核间切K：每个基本块由2个cube核分担（coreStreamK=2）
constexpr uint32_t SS_SPLIT_CORE_NUM = 2;
// 核间切K策略（与host侧DoStreamKTiling产出的streamkType一致，经tilingData下发）
constexpr uint32_t SS_STREAMK_BATCHDOUT = 1; // 切batch*dout轴：核j算bd段[j*singleCoreBatchDout,+len)，K全量
constexpr uint32_t SS_STREAMK_HWOUT = 2;     // 切H轴：核j算K段[j*singleCoreK,+len)（wo对齐），bd全量
// 小块mmad需补PIPE_M同步的阈值（M*N < 2560），与通用路径MMAD_THRESHOLD一致
constexpr uint32_t SS_MMAD_BARRIER_THRESHOLD = 2560;
// 驻留批K长上界（uint16防御：nValue/dstNzC0Stride为uint16，Ceil(x,16)*16须≤65535）
constexpr uint32_t SS_BATCH_K_MAX = 65520;
// load3d pad_bottom兼容值（与通用路径一致；底部越界由虚拟零行补齐）
constexpr uint8_t SS_PAD_BOTTOM_COMPAT = 255;
// load3d repeat次数：单条命令一次提完整批窗口
constexpr uint8_t SS_LOAD3D_REPEAT_TIMES = 1;
// 驻留批批首不在行首时，窗口两端各多出一个不完整输出行
constexpr uint32_t SS_DRIFT_EXTRA_ROWS = 2;

struct SmallShapeConfig {
    // NCDHW shape
    uint32_t batch;
    uint32_t cout;
    uint32_t cin;
    uint32_t dout;
    uint32_t ho;
    uint32_t wo;
    uint32_t di;
    uint32_t hi;
    uint32_t wi;
    uint32_t dk;
    uint32_t hk;
    uint32_t wk;
    // H/W向卷积步长与pad（D向pad=0/stride=1、dilation恒1：dinIdx=oIdx+dkIdx恒有效，无须D向参数）
    uint32_t strideH;
    uint32_t strideW;
    uint32_t padU;
    uint32_t padL;
    uint32_t padR;
    // 基本块（host准入：singleCoreM==baseM、singleCoreN==baseN）
    uint32_t baseM;
    uint32_t baseK;
    uint32_t baseN;
    uint32_t coreNum;
    // 驻留深度：L1一次装载min(stepKa,stepKb)个baseK分块
    uint32_t stepKa;
    uint32_t stepKb;
    // 核间切K分核参数（经tilingData下发）：BATCHDOUT按singleCoreBatchDout切batch*dout，
    // HWOUT按singleCoreK切K（wo对齐）
    uint32_t streamkType;
    uint32_t singleCoreBatchDout;
    uint32_t singleCoreK;
    // 缓冲开关（取值DB_OFF=1/DB_ON=2）：al1/bl1驱动L1缓冲集乒乓，al0/bl0驱动L0A/L0B半区乒乓，
    // cl0驱动L0C视图分半
    uint32_t al1Pbuffer;
    uint32_t bl1Pbuffer;
    uint32_t cl0Pbuffer;
    uint32_t al0Pbuffer;
    uint32_t bl0Pbuffer;
};

// 各模块共享的上下文，由串联类Init一次派生
template <typename SrcT>
struct SmallShapeCtx {
    SmallShapeConfig cfg;
    // 形状量纲
    uint32_t hwK;  // hk*wk
    uint32_t dhwK; // dk*hwK（y相邻ci步长）
    uint32_t howo; // ho*wo（单个batch*dout的K全长）
    uint32_t dhwO; // dout*ho*wo（dedy相邻cout步长）
    uint32_t dhwI; // di*hi*wi（fmap相邻cin步长）
    uint32_t hwI;  // hi*wi（fmap相邻din步长）
    // 本核算力范围：K区间[kOffset, kOffset+kLenTotal)、batch*dout区间[bdStart, bdStart+bdLenTotal)
    uint32_t kOffset;
    uint32_t kLenTotal;
    uint32_t bdStart;
    uint32_t bdLenTotal;
    uint32_t residencyK; // 驻留批K长上界（每批一次GM→L1装载）
    // 本核基本块（M为cout段，N为cin段）
    uint32_t mLen;    // cout段长
    uint32_t mLen16;  // Ceil(mLen,16)*16：A1 NZ行宽、L0C的M0对齐
    uint32_t mmadM;   // Mmad的m（mLen==1时受硬件限制补16）
    uint32_t ciSlice; // cin段长
    uint32_t ci16;    // Ceil(ciSlice,16)*16：cin16组宽
    // Mmad的n / load3d的kExtension = ci16*hwK。load3d输出的N轴布局为[cin16组][hkwk][c0]，
    // 每个核位置占满一个16宽N1列；尾块下不超过baseN（L0B/L0C预算不越界）
    uint32_t nLenPad;
    bool mmadBarrier; // 小块mmad（m*n低于阈值）后需补PIPE_M同步
    // 本核块在GM中的基址（不含batch*dout轮内的偏移）
    uint64_t dyBlockOff;   // dedy：mIdx*baseM*dhwO
    uint64_t fmapBlockOff; // fmap：nIdx*ciBase*dhwI + dkIdx*hwI
    uint64_t yBase;        // y：NCDHW块基址[co][ci][dk]
    // GM与L1/L0视图（l1a/l1b指向当前L1缓冲集，l0a/l0b指向当前L0半区，由串联类按乒乓切换）
    GlobalTensor<SrcT> dyGm;
    GlobalTensor<SrcT> fmapGm;
    GlobalTensor<float> yGm;
    LocalTensor<SrcT> l1a;
    LocalTensor<SrcT> l1b;
    LocalTensor<SrcT> l0a;
    LocalTensor<SrcT> l0b;
    LocalTensor<float> l0c;
};

__aicore__ inline uint32_t CeilDivU64(uint64_t a, uint32_t b) { return static_cast<uint32_t>((a + b - 1) / b); }

// 一个批的窗口最多覆盖的输出行数（与host GetHiCal的hoCal同式，B侧L1预算据此校验）：
// 批长为wo整倍（批首恒为行首）或wo为批长整倍（批恒落在单行内）时为CeilDiv(batchK,wo)；
// 否则批首不在行首的批两端各多一个不完整行
__aicore__ inline uint32_t CalHoRows(uint32_t batchK, uint32_t wo)
{
    if (batchK % wo == 0 || wo % batchK == 0) {
        return CeilDivU64(batchK, wo);
    }
    return (batchK > wo) ? (batchK / wo + SS_DRIFT_EXTRA_ROWS) : SS_DRIFT_EXTRA_ROWS;
}

// B侧H向窗口装载参数（与通用路径CalB1HiCopyParams的钳位逻辑一致）：
// 窗口从输出行srcHo起覆盖hoRows个输出行，占用输入行跨度=(hoRows-1)*strideH+hk；
// 顶部越界部分记为padUpClamp个虚拟零行（load3d padList[2]），底部越界截断到hi
struct BHWindowParams {
    uint32_t loadRows = 1;   // 实际装载的输入行数
    uint32_t padUpClamp = 0; // 顶部虚拟零行数
    uint32_t srcRow = 0;     // GM起始输入行=max(0, srcHo*strideH-padU)
};

__aicore__ inline BHWindowParams CalBHWindow(const SmallShapeConfig& cfg, uint32_t srcHo, uint32_t hoRows)
{
    BHWindowParams w;
    const int64_t rowSpan = static_cast<int64_t>((hoRows - 1) * cfg.strideH) + cfg.hk;
    const int64_t rowNeed = static_cast<int64_t>(srcHo) * cfg.strideH - cfg.padU;
    const int64_t rowEndNeed = rowNeed + rowSpan;
    if (rowNeed < 0) {
        w.padUpClamp = static_cast<uint32_t>(-rowNeed);
    } else {
        w.srcRow = static_cast<uint32_t>(rowNeed);
    }
    int64_t rows = rowSpan - w.padUpClamp;
    if (rowEndNeed > static_cast<int64_t>(cfg.hi)) {
        rows -= (rowEndNeed - static_cast<int64_t>(cfg.hi));
    }
    w.loadRows = static_cast<uint32_t>(rows);
    return w;
}

// 驻留批描述：每批计算一次，GM→L1装载与批内各子块的L1→L0装载共用
struct BatchInfo {
    uint32_t bStart;   // 批首K（本核K区间内）
    uint32_t bKLen;    // 批K长=min(residencyK, 本核K区间终点-bStart)
    uint32_t nChunk;   // 批内baseK子块数=Ceil(bKLen,baseK)
    uint32_t kGrp;     // 批K的16对齐组数=Ceil(bKLen,16)：A1 NZ行距为kGrp*16，load2d srcStride以组为单位
    uint32_t colDrift; // 批首列偏移bStart%wo（load3d mStartPt的漂移项）
    BHWindowParams bhWin; // B侧窗口装载参数
};

template <typename SrcT>
__aicore__ inline BatchInfo CalBatch(const SmallShapeCtx<SrcT>& ctx, uint32_t bStart)
{
    BatchInfo b = {};
    b.bStart = bStart;
    const uint32_t kEnd = ctx.kOffset + ctx.kLenTotal;
    b.bKLen = (bStart + ctx.residencyK <= kEnd) ? ctx.residencyK : (kEnd - bStart);
    b.nChunk = CeilDivU64(b.bKLen, ctx.cfg.baseK);
    b.kGrp = CeilDivU64(b.bKLen, SS_C0);
    b.colDrift = bStart % ctx.cfg.wo;
    // 批首列偏移计入后，批覆盖的输出行数可能多一行
    const uint32_t hoRows = (b.colDrift + b.bKLen - 1) / ctx.cfg.wo + 1;
    b.bhWin = CalBHWindow(ctx.cfg, bStart / ctx.cfg.wo, hoRows);
    return b;
}

} // namespace BpSmallShape

#endif // CONV_BP_SMALL_SHAPE_CONFIG_H
