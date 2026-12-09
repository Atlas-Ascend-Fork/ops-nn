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
 * \file conv3d_backprop_input_v2_arch35_tiling_key.h
 * \brief
 */
#ifndef CONV3D_BACKPROP_INPUT_V2_ARCH35_TILING_KEY_H
#define CONV3D_BACKPROP_INPUT_V2_ARCH35_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

#define TPL_NO_TRANSPOSE_NO_REVERSE 0
#define TPL_TRANSPOSE_AND_REVERSE 1
#define TPL_REVERSE_ONLY 2

#define TPL_NO_SPLIT_KERNEL 0
#define TPL_SPLIT_KERNEL_HW 1
#define TPL_SPLIT_KERNEL_H 2

#define TPL_GM_TO_L1 0
#define TPL_VEC_TO_L1_C04 1
#define TPL_GM_TO_L1_NO_HK 2
#define TPL_GM_TO_L1_NO_HK_WK 3
#define TPL_SMALL_KERNEL 4
#define TPL_POLYPHASE 5

// tiling 字段 enableDxPrefetch 的位定义, 由 host tiling 计算、kernel 读取, 两侧必须使用相同的位值
constexpr uint8_t DX_PREFETCH_BIT_V2 = 0x1;      // bit0: 精简 K 循环
constexpr uint8_t DX_PREFETCH_BIT_XBLK = 0x2;    // bit1: 跨块预取
constexpr uint8_t DX_PREFETCH_BIT_B1_KEEP = 0x4; // bit2: B1 跨块复用
constexpr uint8_t DX_PREFETCH_MASK_V2_XBLK = DX_PREFETCH_BIT_V2 | DX_PREFETCH_BIT_XBLK;
// B1 跨块复用最多保留的 B1 窗口数, 与 kernel 侧 b1KeepHead_/b1KeepG2_ 两个保存槽一一对应
constexpr uint64_t DX_B1_KEEP_MAX_WINDOW = 2;

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510)
#define CONV3D_DX_KERNEL_TYPE_SEL ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2)
#else
#define CONV3D_DX_KERNEL_TYPE_SEL ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_1)
#endif

// 模板参数
ASCENDC_TPL_ARGS_DECL(Conv3dBackPropInputV2Arch35,
                      ASCENDC_TPL_UINT_DECL(loadB2Condition, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST,
                                            TPL_NO_TRANSPOSE_NO_REVERSE, TPL_TRANSPOSE_AND_REVERSE,
                                            TPL_REVERSE_ONLY), // LIST模式, 穷举
                      ASCENDC_TPL_UINT_DECL(kernelSplitMode, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST, TPL_NO_SPLIT_KERNEL,
                                            TPL_SPLIT_KERNEL_HW, TPL_SPLIT_KERNEL_H),
                      ASCENDC_TPL_UINT_DECL(loadB1Condition, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST, TPL_GM_TO_L1,
                                            TPL_VEC_TO_L1_C04, TPL_GM_TO_L1_NO_HK, TPL_GM_TO_L1_NO_HK_WK,
                                            TPL_SMALL_KERNEL, TPL_POLYPHASE));

// 模板参数组合
// 用于调用GET_TPL_TILING_KEY获取TilingKey时，接口内部校验TilingKey是否合法
ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(CONV3D_DX_KERNEL_TYPE_SEL,
                         ASCENDC_TPL_UINT_SEL(loadB2Condition, ASCENDC_TPL_UI_LIST, TPL_REVERSE_ONLY),
                         ASCENDC_TPL_UINT_SEL(kernelSplitMode, ASCENDC_TPL_UI_LIST, TPL_NO_SPLIT_KERNEL),
                         ASCENDC_TPL_UINT_SEL(loadB1Condition, ASCENDC_TPL_UI_LIST, TPL_GM_TO_L1)),
    ASCENDC_TPL_ARGS_SEL(CONV3D_DX_KERNEL_TYPE_SEL,
                         ASCENDC_TPL_UINT_SEL(loadB2Condition, ASCENDC_TPL_UI_LIST, TPL_NO_TRANSPOSE_NO_REVERSE),
                         ASCENDC_TPL_UINT_SEL(kernelSplitMode, ASCENDC_TPL_UI_LIST, TPL_NO_SPLIT_KERNEL),
                         ASCENDC_TPL_UINT_SEL(loadB1Condition, ASCENDC_TPL_UI_LIST, TPL_GM_TO_L1)),
    ASCENDC_TPL_ARGS_SEL(CONV3D_DX_KERNEL_TYPE_SEL,
                         ASCENDC_TPL_UINT_SEL(loadB2Condition, ASCENDC_TPL_UI_LIST, TPL_TRANSPOSE_AND_REVERSE),
                         ASCENDC_TPL_UINT_SEL(kernelSplitMode, ASCENDC_TPL_UI_LIST, TPL_NO_SPLIT_KERNEL),
                         ASCENDC_TPL_UINT_SEL(loadB1Condition, ASCENDC_TPL_UI_LIST, TPL_GM_TO_L1)),
    ASCENDC_TPL_ARGS_SEL(CONV3D_DX_KERNEL_TYPE_SEL,
                         ASCENDC_TPL_UINT_SEL(loadB2Condition, ASCENDC_TPL_UI_LIST, TPL_REVERSE_ONLY),
                         ASCENDC_TPL_UINT_SEL(kernelSplitMode, ASCENDC_TPL_UI_LIST, TPL_SPLIT_KERNEL_HW),
                         ASCENDC_TPL_UINT_SEL(loadB1Condition, ASCENDC_TPL_UI_LIST, TPL_GM_TO_L1)),
    ASCENDC_TPL_ARGS_SEL(CONV3D_DX_KERNEL_TYPE_SEL,
                         ASCENDC_TPL_UINT_SEL(loadB2Condition, ASCENDC_TPL_UI_LIST, TPL_REVERSE_ONLY),
                         ASCENDC_TPL_UINT_SEL(kernelSplitMode, ASCENDC_TPL_UI_LIST, TPL_SPLIT_KERNEL_H),
                         ASCENDC_TPL_UINT_SEL(loadB1Condition, ASCENDC_TPL_UI_LIST, TPL_GM_TO_L1)),
    ASCENDC_TPL_ARGS_SEL(CONV3D_DX_KERNEL_TYPE_SEL,
                         ASCENDC_TPL_UINT_SEL(loadB2Condition, ASCENDC_TPL_UI_LIST, TPL_NO_TRANSPOSE_NO_REVERSE),
                         ASCENDC_TPL_UINT_SEL(kernelSplitMode, ASCENDC_TPL_UI_LIST, TPL_NO_SPLIT_KERNEL),
                         ASCENDC_TPL_UINT_SEL(loadB1Condition, ASCENDC_TPL_UI_LIST, TPL_VEC_TO_L1_C04)),
    ASCENDC_TPL_ARGS_SEL(CONV3D_DX_KERNEL_TYPE_SEL,
                         ASCENDC_TPL_UINT_SEL(loadB2Condition, ASCENDC_TPL_UI_LIST, TPL_TRANSPOSE_AND_REVERSE),
                         ASCENDC_TPL_UINT_SEL(kernelSplitMode, ASCENDC_TPL_UI_LIST, TPL_NO_SPLIT_KERNEL),
                         ASCENDC_TPL_UINT_SEL(loadB1Condition, ASCENDC_TPL_UI_LIST, TPL_GM_TO_L1_NO_HK)),
    ASCENDC_TPL_ARGS_SEL(CONV3D_DX_KERNEL_TYPE_SEL,
                         ASCENDC_TPL_UINT_SEL(loadB2Condition, ASCENDC_TPL_UI_LIST, TPL_REVERSE_ONLY),
                         ASCENDC_TPL_UINT_SEL(kernelSplitMode, ASCENDC_TPL_UI_LIST, TPL_NO_SPLIT_KERNEL),
                         ASCENDC_TPL_UINT_SEL(loadB1Condition, ASCENDC_TPL_UI_LIST, TPL_GM_TO_L1_NO_HK)),
    ASCENDC_TPL_ARGS_SEL(CONV3D_DX_KERNEL_TYPE_SEL,
                         ASCENDC_TPL_UINT_SEL(loadB2Condition, ASCENDC_TPL_UI_LIST, TPL_TRANSPOSE_AND_REVERSE),
                         ASCENDC_TPL_UINT_SEL(kernelSplitMode, ASCENDC_TPL_UI_LIST, TPL_NO_SPLIT_KERNEL),
                         ASCENDC_TPL_UINT_SEL(loadB1Condition, ASCENDC_TPL_UI_LIST, TPL_GM_TO_L1_NO_HK_WK)),
    ASCENDC_TPL_ARGS_SEL(CONV3D_DX_KERNEL_TYPE_SEL,
                         ASCENDC_TPL_UINT_SEL(loadB2Condition, ASCENDC_TPL_UI_LIST, TPL_REVERSE_ONLY),
                         ASCENDC_TPL_UINT_SEL(kernelSplitMode, ASCENDC_TPL_UI_LIST, TPL_NO_SPLIT_KERNEL),
                         ASCENDC_TPL_UINT_SEL(loadB1Condition, ASCENDC_TPL_UI_LIST, TPL_GM_TO_L1_NO_HK_WK)),
    ASCENDC_TPL_ARGS_SEL(CONV3D_DX_KERNEL_TYPE_SEL,
                         ASCENDC_TPL_UINT_SEL(loadB2Condition, ASCENDC_TPL_UI_LIST, TPL_REVERSE_ONLY),
                         ASCENDC_TPL_UINT_SEL(kernelSplitMode, ASCENDC_TPL_UI_LIST, TPL_NO_SPLIT_KERNEL),
                         ASCENDC_TPL_UINT_SEL(loadB1Condition, ASCENDC_TPL_UI_LIST, TPL_SMALL_KERNEL)),
    ASCENDC_TPL_ARGS_SEL(CONV3D_DX_KERNEL_TYPE_SEL,
                         ASCENDC_TPL_UINT_SEL(loadB2Condition, ASCENDC_TPL_UI_LIST, TPL_NO_TRANSPOSE_NO_REVERSE),
                         ASCENDC_TPL_UINT_SEL(kernelSplitMode, ASCENDC_TPL_UI_LIST, TPL_NO_SPLIT_KERNEL),
                         ASCENDC_TPL_UINT_SEL(loadB1Condition, ASCENDC_TPL_UI_LIST, TPL_SMALL_KERNEL)),
    ASCENDC_TPL_ARGS_SEL(CONV3D_DX_KERNEL_TYPE_SEL,
                         ASCENDC_TPL_UINT_SEL(loadB2Condition, ASCENDC_TPL_UI_LIST, TPL_TRANSPOSE_AND_REVERSE),
                         ASCENDC_TPL_UINT_SEL(kernelSplitMode, ASCENDC_TPL_UI_LIST, TPL_NO_SPLIT_KERNEL),
                         ASCENDC_TPL_UINT_SEL(loadB1Condition, ASCENDC_TPL_UI_LIST, TPL_POLYPHASE)));

#endif // CONV3D_BACKPROP_INPUT_V2_ARCH35_TILING_KEY_H
