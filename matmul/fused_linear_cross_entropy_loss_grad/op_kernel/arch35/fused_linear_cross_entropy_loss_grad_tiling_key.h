/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file fused_linear_cross_entropy_loss_grad_tiling_key.h
 * \brief TilingKey / template argument declaration (8 combos).
 * KEY = mode * 4 + inDtype * 2 + idxDtype.
 */

#ifndef FUSED_LINEAR_CROSS_ENTROPY_LOSS_GRAD_TILING_KEY_H
#define FUSED_LINEAR_CROSS_ENTROPY_LOSS_GRAD_TILING_KEY_H

#include "ascendc/host_api/tiling/template_argument.h"

#define FLCEG_MODE_HIGH_PERF 0
#define FLCEG_MODE_MEM_SAVE 1
#define FLCEG_T_IN_FP16 0
#define FLCEG_T_IN_BF16 1
#define FLCEG_T_IDX_INT64 0
#define FLCEG_T_IDX_INT32 1

// Declaration order (low bits first): T_IDX(bit0) -> T_IN(bit1) -> MODE(bit2)
#define FLCEG_TPL_KEY_DECL()                                                                                   \
    ASCENDC_TPL_UINT_DECL(T_IDX, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST, FLCEG_T_IDX_INT64, FLCEG_T_IDX_INT32), \
        ASCENDC_TPL_UINT_DECL(T_IN, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST, FLCEG_T_IN_FP16, FLCEG_T_IN_BF16),  \
        ASCENDC_TPL_UINT_DECL(MODE, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST, FLCEG_MODE_HIGH_PERF, FLCEG_MODE_MEM_SAVE)

#define FLCEG_TPL_COMBO_SEL(idxV, inV, modeV)                                    \
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_UINT_SEL(T_IDX, ASCENDC_TPL_UI_LIST, idxV), \
                         ASCENDC_TPL_UINT_SEL(T_IN, ASCENDC_TPL_UI_LIST, inV),   \
                         ASCENDC_TPL_UINT_SEL(MODE, ASCENDC_TPL_UI_LIST, modeV))

#define FLCEG_TPL_ALL_KEY_SEL()                                                        \
    FLCEG_TPL_COMBO_SEL(FLCEG_T_IDX_INT64, FLCEG_T_IN_FP16, FLCEG_MODE_HIGH_PERF),     \
        FLCEG_TPL_COMBO_SEL(FLCEG_T_IDX_INT32, FLCEG_T_IN_FP16, FLCEG_MODE_HIGH_PERF), \
        FLCEG_TPL_COMBO_SEL(FLCEG_T_IDX_INT64, FLCEG_T_IN_BF16, FLCEG_MODE_HIGH_PERF), \
        FLCEG_TPL_COMBO_SEL(FLCEG_T_IDX_INT32, FLCEG_T_IN_BF16, FLCEG_MODE_HIGH_PERF), \
        FLCEG_TPL_COMBO_SEL(FLCEG_T_IDX_INT64, FLCEG_T_IN_FP16, FLCEG_MODE_MEM_SAVE),  \
        FLCEG_TPL_COMBO_SEL(FLCEG_T_IDX_INT32, FLCEG_T_IN_FP16, FLCEG_MODE_MEM_SAVE),  \
        FLCEG_TPL_COMBO_SEL(FLCEG_T_IDX_INT64, FLCEG_T_IN_BF16, FLCEG_MODE_MEM_SAVE),  \
        FLCEG_TPL_COMBO_SEL(FLCEG_T_IDX_INT32, FLCEG_T_IN_BF16, FLCEG_MODE_MEM_SAVE)

ASCENDC_TPL_ARGS_DECL(FusedLinearCrossEntropyLossGrad, FLCEG_TPL_KEY_DECL());

ASCENDC_TPL_SEL(FLCEG_TPL_ALL_KEY_SEL());

#endif // FUSED_LINEAR_CROSS_ENTROPY_LOSS_GRAD_TILING_KEY_H
