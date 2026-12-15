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
 * \file conv_bp_small_shape_store.h
 * \brief StoreOut模块：L0C→GM直出（fixpipe，NCDHW y布局[co][ci][dk][hk][wk]）。
 * 单子块（curM/curN子块索引恒0）下通用路径两变体的定参数式：
 *   1) dhwK==1（kd=1且1x1）：ROW_MAJOR，(ci1,co1,co0,ci0)->(co,ci)，
 *      ndNum=1、mSize=mLen、nSize=ciSlice、srcStride=Ceil(mLen,16)*16、dstStride=cin
 *   2) 否则（baseN为hk*wk*16整倍，host准入保证）：COLUMN_MAJOR单次调用（curSingleCoreDk==1），
 *      dnNum=mLen、mSize=hwK、nSize=ciSlice、srcNzC0Stride=Ceil(mLen,16)*16、
 *      srcStride=hwK*Ceil(mLen,16)*16、dstStride=dhwK、dstDnMatrixStride=cin*dhwK
 * 尾块截断：nSize/dnNum取真实段长（cinG=cin，group=1），mLen==1补16产生的L0C多余列由真实dnNum/mSize截断。
 * atomic：与入口清零（Conv3dDwInitOutput）配合，覆盖对齐尾块多写相邻核区域的场景。
 */

#ifndef CONV_BP_SMALL_SHAPE_STORE_H
#define CONV_BP_SMALL_SHAPE_STORE_H

#include "conv_bp_small_shape_config.h"

namespace BpSmallShape {

template <typename SrcT>
__aicore__ inline void StoreOut(const SmallShapeCtx<SrcT>& ctx)
{
    SetAtomicAdd<float>();

    FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fpEqOne = {};
    FixpipeParamsArch3510<CO2Layout::COLUMN_MAJOR> fpNormal = {};
    if (ctx.dhwK == 1) {
        fpEqOne.params.ndNum = 1;
        fpEqOne.mSize = static_cast<uint16_t>(ctx.mLen);
        fpEqOne.nSize = static_cast<uint16_t>(ctx.ciSlice);
        fpEqOne.srcStride = CeilDivU64(ctx.mLen, SS_C0) * SS_C0; // N轴源步长（M16对齐）
        fpEqOne.dstStride = ctx.cfg.cin;                         // D轴目的步长（相邻co）
        fpEqOne.quantPre = QuantMode_t::NoQuant;
        fpEqOne.unitFlag = 0;
        Fixpipe<float, float, CFG_ROW_MAJOR>(ctx.yGm[ctx.yBase], ctx.l0c, fpEqOne);
    } else {
        fpNormal.params.dnNum = static_cast<uint16_t>(ctx.mLen);
        fpNormal.mSize = static_cast<uint16_t>(ctx.hwK);
        fpNormal.nSize = static_cast<uint16_t>(ctx.ciSlice);
        fpNormal.params.srcNzMatrixStride = 1;
        fpNormal.params.srcNzC0Stride = CeilDivU64(ctx.mLen, SS_C0) * SS_C0;
        fpNormal.srcStride = ctx.hwK * CeilDivU64(ctx.mLen, SS_C0) * SS_C0;
        fpNormal.dstStride = ctx.dhwK;
        fpNormal.params.dstDnMatrixStride = static_cast<uint64_t>(ctx.cfg.cin) * ctx.dhwK;
        fpNormal.quantPre = QuantMode_t::NoQuant;
        fpNormal.unitFlag = 0;
        Fixpipe<float, float, CFG_COLUMN_MAJOR>(ctx.yGm[ctx.yBase], ctx.l0c, fpNormal);
    }

    SetAtomicNone();
}

} // namespace BpSmallShape

#endif // CONV_BP_SMALL_SHAPE_STORE_H
