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
 * \file conv3d_dw_v2_basic_block_small_shape_streamk_arch35.h
 * \brief conv3d dw 小shape通用核间切K模板 kernel 入口：tiling→config装配 + 纯Cube执行
 *        （N>=3切K时AIV参与确定性归约，见ReduceOut）。config装配口径与小shape模板入口
 *        conv3d_dw_v2_basic_block_small_shape_arch35.h一致，切K分核参数按N泛化。
 */

#ifndef CONV3D_DW_BASIC_BLOCK_SMALL_SHAPE_STREAMK_ARCH35_H
#define CONV3D_DW_BASIC_BLOCK_SMALL_SHAPE_STREAMK_ARCH35_H

#include "conv3d_backprop_filter_v2_tiling_data.h"
#include "../conv3d_backprop/small_shape/conv_bp_small_shape_streamk.h"

using namespace AscendC;

// 小shape通用核间切K模式（blockDim=N*totalCnt，N个cube核按BATCHDOUT/HWOUT策略各算
// 同一tile的一部分：N<=2块尾fixpipe直接随路atomic累加；N>=3各核落盘workspace、AIV按固定slot
// 顺序归约出y（确定性），见small_shape/串联类与store/reduce模块注释）
template <typename SrcT>
class Conv3dDwBasicBlockSmallShapeStreamK {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR dedy, GM_ADDR y, GM_ADDR ws,
                                const conv_bp_v2_kernel::Conv3DBackpropFilterV2TilingData* tilingData)
    {
        // dwTiling即用即读；形状/块档直传（singleCoreM/N==baseM/baseN、splitWo=wo，
        // 切K时singleCoreK/singleCoreBatchDout为DoStreamKTiling的BATCHDOUT/HWOUT切分参数，
        // 均由host小shape tiling保证）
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
        // H/W向卷积步长与pad直传（host准入：H/W向stride∈{1,2}、pad∈{0,1,2,3}；D向pad=0/stride=1、
        // dilation恒1——D向dinIdx=oIdx+dkIdx恒有效无须参数）
        config_.strideH = dw.strideH;
        config_.strideW = dw.strideW;
        config_.padU = dw.padUp;
        config_.padL = dw.padLeft;
        config_.padR = dw.padRight;
        config_.baseM = dw.baseM;
        config_.baseK = dw.baseK;
        config_.baseN = dw.baseN;
        config_.coreNum = dw.coreNum;
        // 驻留深度直传：L1集一次装载min(stepKa,stepKb)个baseK分块（多块驻留批装载）
        config_.stepKa = dw.stepKa;
        config_.stepKb = dw.stepKb;
        // 核间切K分核参数（host由DoStreamKTiling产出并经tilingData下发）：
        // streamkType=BATCHDOUT/HWOUT、singleCoreBatchDout=Ceil(bd/N)或bd全量、
        // singleCoreK=Ceil(ho/N)*wo（wo对齐）或ho*wo全量（N=有效分核数，DoStreamkBy*已收敛）
        config_.streamkType = dw.streamkType;
        config_.singleCoreBatchDout = static_cast<uint32_t>(dw.singleCoreBatchDout);
        config_.singleCoreK = dw.singleCoreK;
        // hf32开关直传（host GetShapeAttrsInfo已写入dwTiling.hf32Flag，KB/非KB路径均生效）
        config_.hf32Flag = dw.hf32Flag;
        // 缓冲开关直传：L1集/L0半区乒乓与L0C视图分半按tiling pbuffer联动
        config_.al1Pbuffer = dw.al1Pbuffer;
        config_.bl1Pbuffer = dw.bl1Pbuffer;
        config_.cl0Pbuffer = dw.cl0Pbuffer;
        config_.al0Pbuffer = dw.al0Pbuffer;
        config_.bl0Pbuffer = dw.bl0Pbuffer;
        x_ = x;
        dedy_ = dedy;
        y_ = y;
        ws_ = ws;
    }

    __aicore__ inline void Process()
    {
        // AIV：仅N>=SS_DET_WS_CORE_MIN时参与确定性归约（按行分段，flag纪律见ReduceOut）；
        // 其余场景AIV不触碰（输出清零由入口Conv3dDwInitOutput在AIV完成；事件预置/消费均在AIC内成对）
        if ASCEND_IS_AIV {
            // 与AIC（串联类Process的block_idx >= coreNum守卫）对称：blockDim>coreNum时后续wave的AIV
            // 直接退出，否则配对AIC已提前退出不再Set flag4/8，ReduceOut的WaitFlag(8)将永久阻塞
            if (block_idx >= config_.coreNum) {
                return;
            }
            const uint32_t coreSplitNum = BpSmallShape::CalStreamkCoreNum(
                config_.streamkType, config_.batch, config_.dout, config_.ho, config_.wo, config_.singleCoreBatchDout,
                config_.singleCoreK);
            if (coreSplitNum >= BpSmallShape::SS_DET_WS_CORE_MIN) {
                op_.InitAiv(config_, y_, ws_);
                op_.ReduceProcess();
            }
            return;
        }
        op_.Init(config_, x_, dedy_, y_, ws_);
        op_.Process();
        op_.End();
    }

private:
    BpSmallShape::ConvBackpropFilterSmallShapeStreamK<SrcT> op_;
    BpSmallShape::SmallShapeStreamkConfig config_ = {};
    GM_ADDR x_ = nullptr;
    GM_ADDR dedy_ = nullptr;
    GM_ADDR y_ = nullptr;
    GM_ADDR ws_ = nullptr;
};

#endif // CONV3D_DW_BASIC_BLOCK_SMALL_SHAPE_STREAMK_ARCH35_H
