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
 * \file conv3d_backprop_filter_v2_arch35.h
 * \brief
 */
#ifndef CONV3D_BACKPROP_FILTER_V2_ARCH_35_H
#define CONV3D_BACKPROP_FILTER_V2_ARCH_35_H

#include "conv3d_backprop_filter_v2/conv3d_backprop_filter_v2.h"
#include "conv3d_backprop_filter_v2/conv3d_backprop_filter_v2_init_output_arch35.h"
#include "conv3d_backprop_filter_v2/conv3d_dw_v2_basic_block_arch35.h"
#include "conv3d_backprop_filter_v2/conv3d_dw_v2_basic_block_small_shape_arch35.h"
#include "conv3d_backprop_filter_v2/conv3d_dw_v2_basic_block_small_shape_streamk_arch35.h"
#include "conv3d_backprop_filter_v2/conv3d_backprop_filter_v2_tiling_data.h"
#include "conv3d_backprop_filter_v2/conv3d_dw_winograd.h"
#include "conv3d_backprop_filter_v2/conv3d_dw_dload.h"

using namespace AscendC;

#define CONV3D_DW_INPUT_RUN_OP(...)                      \
    do {                                                 \
        __VA_ARGS__ op;                                  \
        op.Init(x, out_backprop, y, user1, &tilingData); \
        op.Process();                                    \
    } while (0)

template <uint32_t conv3DDWTemplateId, bool isSplitKernelHW, bool groupEnlarge, uint32_t winogradTilingFlag,
          bool winogradResidentFlag>
__global__ __aicore__ void conv3d_backprop_filter_v2_arch35(GM_ADDR x, GM_ADDR filter_size, GM_ADDR out_backprop,
                                                            GM_ADDR y, GM_ADDR workSpace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(conv_bp_v2_kernel::Conv3DBackpropFilterV2TilingData);
    GET_TILING_DATA_WITH_STRUCT(conv_bp_v2_kernel::Conv3DBackpropFilterV2TilingData, tilingData, tiling);

    GM_ADDR user1 = nullptr;
    if (workSpace != nullptr) {
        SetSysWorkspace(workSpace);
        user1 = GetUserWorkspace(workSpace);
    }
    bool needUserWorkspace = false;
    if constexpr (winogradTilingFlag != TPL_WINOGRAD_DISABLE) {
        needUserWorkspace = true;
    } else if constexpr (conv3DDWTemplateId == TPL_STREAM_K) {
        needUserWorkspace = tilingData.dwTiling.streamkType != NO_STREAMK_CALC;
    } else if constexpr (conv3DDWTemplateId == TPL_SMALL_SHAPE_STREAMK) {
        needUserWorkspace = true;
    }
    if (user1 == nullptr && needUserWorkspace) {
#ifdef __CCE_KT_TEST__
        ascendc_assert(user1 != nullptr || !needUserWorkspace,
                       "user workspace is required but the workspace addr is null, templateId:%u, "
                       "winogradTilingFlag:%u, streamkType:%u",
                       conv3DDWTemplateId, winogradTilingFlag, tilingData.dwTiling.streamkType);
#endif
        return;
    }

#if defined(__DAV_C220__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_0);
#else
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
#endif
    // 1982的AscendC::SyncAll()在camodel中不生效，因此在单算子运行camodel时需注释清零动作；

    if constexpr (winogradTilingFlag != TPL_WINOGRAD_DISABLE) {
        // tiling侧仅放通pad小于kd的场景, 每个kdIdx切片均存在合法dout, y全部由计算写入, 无需预清零
        TPipe pipe;
        CONV3D_DW_INPUT_RUN_OP(Conv3dDwWinograd<DTYPE_X, DTYPE_Y, winogradTilingFlag, winogradResidentFlag>);
        return;
    }

    if constexpr (conv3DDWTemplateId == TPL_DLOAD) {
        // 尾轮切K（streamkType==1）需入口清零 y
        if (tilingData.dwTiling.streamkType == BpDLoad::DLOAD_STREAMK_TAIL_K) {
            Conv3dDwInitOutput<DTYPE_Y> opInitOutput;
            opInitOutput.Init(y, &tilingData);
            opInitOutput.Process();
            opInitOutput.Destroy();
        }
        CONV3D_DW_INPUT_RUN_OP(Conv3DDwDLoad<DTYPE_X>);
        return;
    }

    Conv3dDwInitOutput<DTYPE_Y> opInitOutput;
    opInitOutput.Init(y, &tilingData);
    opInitOutput.Process();
    opInitOutput.Destroy();

    if constexpr (conv3DDWTemplateId == TPL_SMALL_SHAPE) {
        if (tilingData.dwTiling.streamkType == NO_STREAMK_CALC) {
            // 小shape模板：核间不切K、每核单轮搬入/计算/搬出、核内无GM累加，无workspace
            Conv3dDwBasicBlockSmallShape<DTYPE_X, false> op;
            op.Init(x, out_backprop, y, &tilingData);
            op.Process();
        } else {
            // 小shape核间切K模板：2个cube核按BATCHDOUT/HWOUT策略各算同一tile的一部分，
            // 块尾直接fixpipe到GM随路(atomic)累加，无vector核间累加、无workspace
            // （依赖上方InitOutput清零前置）
            Conv3dDwBasicBlockSmallShape<DTYPE_X, true> op;
            op.Init(x, out_backprop, y, &tilingData);
            op.Process();
        }
    } else if constexpr (conv3DDWTemplateId == TPL_SMALL_SHAPE_STREAMK) {
        // 小shape通用核间切K模板：N个cube核按BATCHDOUT/HWOUT策略各算同一tile的一部分，
        // N<=2块尾直接fixpipe到GM随路(atomic)累加（无vector核间累加、无workspace）；
        // N>=3各核落盘workspace、AIV按固定slot顺序归约出y（确定性）
        // （依赖上方InitOutput清零前置）
        Conv3dDwBasicBlockSmallShapeStreamK<DTYPE_X> op;
        op.Init(x, out_backprop, y, user1, &tilingData);
        op.Process();
    } else if constexpr (conv3DDWTemplateId == TPL_STREAM_K) {
        // STREAM_K/MN_STREAM_K 模板已合并：统一由MNStreamK类承接（主轮+尾轮streamk，
        // 调度差异由运行期tilingData.streamkType区分）
        CONV3D_DW_INPUT_RUN_OP(Conv3dDwBasicBlockMNStreamK<DTYPE_X, FORMAT_X, DTYPE_OUT_BACKPROP, FORMAT_OUT_BACKPROP,
                                                           DTYPE_Y, FORMAT_Y, isSplitKernelHW, groupEnlarge>);
    }
}
#endif // CONV3D_BACKPROP_FILTER_V2_ARCH35_H
