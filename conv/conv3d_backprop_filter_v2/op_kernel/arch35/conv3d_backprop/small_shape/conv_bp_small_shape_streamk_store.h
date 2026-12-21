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
 * \file conv_bp_small_shape_streamk_store.h
 * \brief 通用切K模板的块尾汇出（小shape模板store.h零改动）：
 *        StoreOutStreamK（N<=2）：L0C→GM atomic直出，含fp32（b32分形）n块序换算；
 *        StoreOutWs（N>=3确定性路径）：L0C→workspace本核slot紧凑落盘（无atomic），
 *        布局见函数注释；AIV归约（ReduceOut）按固定slot顺序累加出y，逐位确定。
 */

#ifndef CONV_BP_SMALL_SHAPE_STREAMK_STORE_H
#define CONV_BP_SMALL_SHAPE_STREAMK_STORE_H

#include "conv_bp_small_shape_streamk_config.h"

namespace BpSmallShape {

// N<=2：L0C→GM直出（fixpipe，NCDHW y布局[co][ci][dk][hk][wk]），atomic add配合入口清零。
// 单子块（curM/curN子块索引恒0）下通用路径两变体的定参数式：
//   1) dhwK==1（kd=1且1x1）：ROW_MAJOR，(ci1,co1,co0,ci0)->(co,ci)，ndNum=1、mSize=mLen、
//      nSize=ciSlice、srcStride=Ceil(mLen,16)*16、dstStride=cin
//   2) 否则（baseN为hk*wk*16整倍，host准入保证）：COLUMN_MAJOR单次调用（curSingleCoreDk==1），
//      dnNum=mLen、mSize=hwK、nSize=ciSlice、srcNzC0Stride=Ceil(mLen,16)*16、
//      srcStride=hwK*Ceil(mLen,16)*16、dstStride=dhwK、dstDnMatrixStride=cin*dhwK
// 尾块截断：nSize/dnNum取真实段长，mLen==1补16产生的L0C多余列由真实dnNum/mSize截断。
// fp32（b32）：L0C n块序=[tap][cin16G]（逐tap load3d拼装），m(tap)步进=cin16G块、n(ci)步进=1块
template <typename SrcT>
__aicore__ inline void StoreOutStreamK(const SmallShapeStreamkCtx<SrcT>& ctx)
{
    SetAtomicAdd<float>();

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fpEqOne = {};
    FixpipeParamsArch3510<CO2Layout::COLUMN_MAJOR> fpNormal = {};
    if (ctx.dhwK == 1) {
        fpEqOne.params.ndNum = 1;
        fpEqOne.mSize = static_cast<uint16_t>(ctx.mLen);
        fpEqOne.nSize = static_cast<uint16_t>(ctx.ciSlice);
        fpEqOne.srcStride = ctx.mLen16;  // N轴源步长（M16对齐）
        fpEqOne.dstStride = ctx.cfg.cin; // D轴目的步长（相邻co）
        fpEqOne.quantPre = QuantMode_t::NoQuant;
        fpEqOne.unitFlag = 0;
        Fixpipe<float, float, CFG_ROW_MAJOR>(ctx.yGm[ctx.yBase], ctx.l0c, fpEqOne);
    } else {
        fpNormal.params.dnNum = static_cast<uint16_t>(ctx.mLen);
        fpNormal.mSize = static_cast<uint16_t>(ctx.hwK);
        fpNormal.nSize = static_cast<uint16_t>(ctx.ciSlice);
        fpNormal.params.srcNzMatrixStride = 1;
        if constexpr (IsFp32<SrcT>()) {
            // b32：L0C n块序=[tap][cin16G]（逐tap load3d拼装），m(tap)步进=cin16G块、n(ci)步进=1块
            fpNormal.params.srcNzC0Stride = ctx.mLen16 * (ctx.ciSlice16 / SS_C0);
            fpNormal.srcStride = ctx.mLen16;
        } else {
            fpNormal.params.srcNzC0Stride = ctx.mLen16;
            fpNormal.srcStride = ctx.hwK * ctx.mLen16;
        }
        fpNormal.dstStride = ctx.dhwK;
        fpNormal.params.dstDnMatrixStride = static_cast<uint64_t>(ctx.cfg.cin) * ctx.dhwK;
        fpNormal.quantPre = QuantMode_t::NoQuant;
        fpNormal.unitFlag = 0;
        Fixpipe<float, float, CFG_COLUMN_MAJOR>(ctx.yGm[ctx.yBase], ctx.l0c, fpNormal);
    }

    SetAtomicNone();
}

// N>=3确定性路径：L0C→workspace本核slot紧凑落盘（无atomic、单次覆盖全mLen*nLen区）。
// 目的布局与y路径同构、仅收紧步长为紧凑（元素(dn,m,n)目的偏移=dn*dstDnMatrixStride+n*dstStride+m，
// 由y路径参数反推：y上dn=co步进cin*dhwK、n=ci步进dhwK、m=hkwk内层步进1）：
//   dhwK==1(1x1)：[mLen行×ciSlice]，行距=ciSlice（y路径为cin）
//   否则COLUMN_MAJOR：元素(dn,m,n)位于 dn*nLen + n*hwK + m（dn步进=nLen、n步进=hwK），
//     每dn行内nLen个元素连续——AIV归约按整行读取；slot步长SS_CUBE_WORKSPACE(>=mLen*nLen)
//     恒不越界（准入mLen*nLen<=L0C/4/dbL0C）
// fp32（b32）：L0C n块序换序同StoreOutStreamK（dst紧凑布局仍为n*hwK+m，
// 与ReduceOut行读/y行写互逆口径一致，dtype无关）
template <typename SrcT>
__aicore__ inline void StoreOutWs(const SmallShapeStreamkCtx<SrcT>& ctx)
{
    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fpEqOne = {};
    FixpipeParamsArch3510<CO2Layout::COLUMN_MAJOR> fpNormal = {};
    const uint64_t slotBase = static_cast<uint64_t>(block_idx) * SS_CUBE_WORKSPACE;
    if (ctx.dhwK == 1) {
        fpEqOne.params.ndNum = 1;
        fpEqOne.mSize = static_cast<uint16_t>(ctx.mLen);
        fpEqOne.nSize = static_cast<uint16_t>(ctx.ciSlice);
        fpEqOne.srcStride = ctx.mLen16;
        fpEqOne.dstStride = ctx.ciSlice; // 紧凑：行距=ciSlice
        fpEqOne.quantPre = QuantMode_t::NoQuant;
        fpEqOne.unitFlag = 0;
        Fixpipe<float, float, CFG_ROW_MAJOR>(ctx.wsGm[slotBase], ctx.l0c, fpEqOne);
    } else {
        fpNormal.params.dnNum = static_cast<uint16_t>(ctx.mLen);
        fpNormal.mSize = static_cast<uint16_t>(ctx.hwK);
        fpNormal.nSize = static_cast<uint16_t>(ctx.ciSlice);
        fpNormal.params.srcNzMatrixStride = 1;
        if constexpr (IsFp32<SrcT>()) {
            // b32：L0C n块序=[tap][cin16G]，紧凑步长换序同StoreOutStreamK（dst紧凑布局仍为n*hwK+m，
            // 与ReduceOut行读/y行写互逆口径一致，dtype无关）
            fpNormal.params.srcNzC0Stride = ctx.mLen16 * (ctx.ciSlice16 / SS_C0);
            fpNormal.srcStride = ctx.mLen16;
        } else {
            fpNormal.params.srcNzC0Stride = ctx.mLen16;
            fpNormal.srcStride = ctx.hwK * ctx.mLen16;
        }
        fpNormal.dstStride = ctx.hwK;                                        // 紧凑：n(=ci)步进=hwK
        fpNormal.params.dstDnMatrixStride = static_cast<uint64_t>(ctx.nLen); // 紧凑：dn(=co)步进=nLen
        fpNormal.quantPre = QuantMode_t::NoQuant;
        fpNormal.unitFlag = 0;
        Fixpipe<float, float, CFG_COLUMN_MAJOR>(ctx.wsGm[slotBase], ctx.l0c, fpNormal);
    }
}

} // namespace BpSmallShape

#endif // CONV_BP_SMALL_SHAPE_STREAMK_STORE_H
