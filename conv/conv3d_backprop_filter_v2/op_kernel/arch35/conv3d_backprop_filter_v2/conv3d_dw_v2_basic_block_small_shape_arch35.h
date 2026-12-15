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
 * \file conv3d_dw_v2_basic_block_small_shape_arch35.h
 * \brief conv3d dw 小shape模板 kernel 入口：tiling→config装配 + 纯Cube执行
 *        （LoadIn/MmadCompute/StoreOut子函数见 ../conv3d_backprop/small_shape/）。
 *        实现不依赖dw_通用模板链；模板参 SrcT 仅为输入类型（fp16/bf16），y恒fp32、布局恒NCDHW
 *        （host准入保证）。
 */

#ifndef CONV3D_DW_BASIC_BLOCK_SMALL_SHAPE_ARCH35_H
#define CONV3D_DW_BASIC_BLOCK_SMALL_SHAPE_ARCH35_H

#include "conv3d_backprop_filter_v2_tiling_data.h"
#include "../conv3d_backprop/small_shape/conv_bp_small_shape.h"

using namespace AscendC;

template <typename SrcT>
class Conv3dDwBasicBlockSmallShape {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR dedy, GM_ADDR y,
                                const conv_bp_v2_kernel::Conv3DBackpropFilterV2TilingData* tilingData)
    {
        // dwTiling即用即读；形状/块档直传（singleCoreM/N==baseM/baseN、singleCoreK=ho*wo、
        // splitWo=wo、streamkType=0、usedCoreNum=totalCnt均由host小shape tiling保证）
        const conv_bp_v2_kernel::TConv3DDwTiling& dw = tilingData->dwTiling;
        config_.batch = dw.batch;
        config_.cout = dw.cout;
        config_.cin = dw.cin;
        config_.dout = dw.dout;
        config_.ho = dw.ho;
        config_.wo = dw.wo;
        config_.di = dw.di;
        config_.hi = dw.hi;
        config_.wi = dw.wi;
        config_.dk = dw.dk;
        config_.hk = dw.hk;
        config_.wk = dw.wk;
        config_.baseM = dw.baseM;
        config_.baseK = dw.baseK;
        config_.baseN = dw.baseN;
        config_.coreNum = dw.coreNum;
        // 缓冲开关直传：L1集/L0半区乒乓与L0C视图分半按tiling pbuffer联动
        config_.al1Pbuffer = dw.al1Pbuffer;
        config_.bl1Pbuffer = dw.bl1Pbuffer;
        config_.cl0Pbuffer = dw.cl0Pbuffer;
        config_.al0Pbuffer = dw.al0Pbuffer;
        config_.bl0Pbuffer = dw.bl0Pbuffer;
        x_ = x;
        dedy_ = dedy;
        y_ = y;
    }

    __aicore__ inline void Process()
    {
        // 纯Cube模板：AIV核直接跳出（输出清零由入口Conv3dDwInitOutput在AIV完成；
        // 事件预置/消费均在AIC内成对，AIV不触碰）
        if ASCEND_IS_AIV {
            return;
        }
        op_.Init(config_, x_, dedy_, y_);
        op_.Process();
        op_.End();
    }

private:
    BpSmallShape::ConvBackpropFilterSmallShape<SrcT> op_;
    BpSmallShape::SmallShapeConfig config_ = {};
    GM_ADDR x_ = nullptr;
    GM_ADDR dedy_ = nullptr;
    GM_ADDR y_ = nullptr;
};

#endif // CONV3D_DW_BASIC_BLOCK_SMALL_SHAPE_ARCH35_H
