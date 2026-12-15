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
 * \brief StoreOut：L0C→GM一次搬出（fixpipe），y为NCDHW布局[co][ci][dk][hk][wk]，atomic add配合入口清零。
 *        dhwK==1时L0C即[co][ci]，走ROW_MAJOR；否则走COLUMN_MAJOR（NZ2DN）：
 *        y[co][ci][hw] = L0C[co][hw*16+ci]，对应L0C的N轴布局[cin16组][hkwk][c0]。
 */

#ifndef CONV_BP_SMALL_SHAPE_STORE_H
#define CONV_BP_SMALL_SHAPE_STORE_H

#include "conv_bp_small_shape_config.h"

namespace BpSmallShape {

template <typename SrcT>
__aicore__ inline void StoreOut(const SmallShapeCtx<SrcT>& ctx)
{
    SetAtomicAdd<float>();
    // 段长取真实值，mLen==1补16多出的L0C行列不会被搬出
    if (ctx.dhwK == 1) {
        FixpipeParamsArch3510<CO2Layout::ROW_MAJOR> fp = {};
        fp.params.ndNum = 1;
        fp.mSize = static_cast<uint16_t>(ctx.mLen);
        fp.nSize = static_cast<uint16_t>(ctx.ciSlice);
        fp.srcStride = ctx.mLen16;  // N轴源步长：每16个ci（一个分形）源地址跳mLen16*16个元素
        fp.dstStride = ctx.cfg.cin; // 相邻co的目的步长
        Fixpipe<float, float, CFG_ROW_MAJOR>(ctx.yGm[ctx.yBase], ctx.l0c, fp);
    } else {
        // NZ2DN：y[dn*dstDnMatrixStride + n*dstStride + m] = L0C[dn][m*srcNzC0Stride + n]，
        // 其中dn=co、n=ci、m=核位置。相邻co在L0C相距16个元素（srcNzMatrixStride以16个元素为单位），
        // 相邻核位置相距一个16宽分形（srcNzC0Stride），相邻cin16组相距hwK个分形（srcStride）
        FixpipeParamsArch3510<CO2Layout::COLUMN_MAJOR> fp = {};
        fp.params.dnNum = static_cast<uint16_t>(ctx.mLen);
        fp.mSize = static_cast<uint16_t>(ctx.hwK);
        fp.nSize = static_cast<uint16_t>(ctx.ciSlice);
        fp.params.srcNzMatrixStride = 1;
        fp.params.srcNzC0Stride = ctx.mLen16;
        fp.srcStride = ctx.hwK * ctx.mLen16;
        fp.dstStride = ctx.dhwK;
        fp.params.dstDnMatrixStride = static_cast<uint64_t>(ctx.cfg.cin) * ctx.dhwK;
        Fixpipe<float, float, CFG_COLUMN_MAJOR>(ctx.yGm[ctx.yBase], ctx.l0c, fp);
    }
    SetAtomicNone();
}

} // namespace BpSmallShape

#endif // CONV_BP_SMALL_SHAPE_STORE_H
