/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file deep_norm_tiling_key.h
 * \brief ASCENDC_TPL 声明与实例化组合表 for DeepNorm (arch35 / Ascend950).
 *
 * 替代 kernel 入口处运行时 TILING_KEY_IS(n) 数值分支：
 *   - COMPUTE_MODE 单 UINT 参数，枚举值 [0,1,2,3,4]，位编码后 tilingKey = 下标 = 值；
 *   - SEL 分两块：MODE_FULL_LOAD/PARTIAL_LOAD/REDUCE_EMPTY/SHORT_ROWS 为 AIV_ONLY；
 *     MODE_SPLIT_ROW（跨核拆行 + workspace 二次归约）须 MIX_AIV_1_0（1:0 任务比）。
 */

#ifndef OP_KERNEL_DEEP_NORM_TILING_KEY_H
#define OP_KERNEL_DEEP_NORM_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

#define DEEP_NORM_MODE_FULL_LOAD 0
#define DEEP_NORM_MODE_PARTIAL_LOAD 1
#define DEEP_NORM_MODE_REDUCE_EMPTY 2
#define DEEP_NORM_MODE_SHORT_ROWS 3
#define DEEP_NORM_MODE_SPLIT_ROW 4

ASCENDC_TPL_ARGS_DECL(DeepNorm, ASCENDC_TPL_UINT_DECL(COMPUTE_MODE, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST,
                                                      DEEP_NORM_MODE_FULL_LOAD, DEEP_NORM_MODE_PARTIAL_LOAD,
                                                      DEEP_NORM_MODE_REDUCE_EMPTY, DEEP_NORM_MODE_SHORT_ROWS,
                                                      DEEP_NORM_MODE_SPLIT_ROW));

ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIV_ONLY),
                                     ASCENDC_TPL_UINT_SEL(COMPUTE_MODE, ASCENDC_TPL_UI_LIST, DEEP_NORM_MODE_FULL_LOAD,
                                                          DEEP_NORM_MODE_PARTIAL_LOAD, DEEP_NORM_MODE_REDUCE_EMPTY,
                                                          DEEP_NORM_MODE_SHORT_ROWS),
                                     ASCENDC_TPL_TILING_STRUCT_SEL(DeepNormTilingData)),
                ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIV_1_0),
                                     ASCENDC_TPL_UINT_SEL(COMPUTE_MODE, ASCENDC_TPL_UI_LIST, DEEP_NORM_MODE_SPLIT_ROW),
                                     ASCENDC_TPL_TILING_STRUCT_SEL(DeepNormTilingData)));

#endif // OP_KERNEL_DEEP_NORM_TILING_KEY_H
