/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file inplace_gemm_symm_tiling_key.h
 * \brief InplaceGemmSymm kernel template argument table. One kernel path
 * (Blaze input-symmetric GEMM, MIX). The key is composed of the API level,
 * the two transpose layout bits, the fill_mode triangle selector and the
 * side selector (cf. gemm_syrk's kernel-type/trans/fill_mode table).
 */

#pragma once

#include "ascendc/host_api/tiling/template_argument.h"
#include "inplace_gemm_symm_tiling_data.h"

#define SYMM_API_LEVEL_TENSOR 2 // matches MAT_MUL_TENSOR_LEVEL
#define SYMM_TRANS_FALSE 0
#define SYMM_TRANS_TRUE 1
// Aligned with Blaze::Gemm::SyrkFillMode (1 = up, 2 = low) and used as the
// compile-time MatmulSymm<FillMode_, Side_> dispatch-policy template args.
#define SYMM_TPL_FILL_MODE_UP 1
#define SYMM_TPL_FILL_MODE_LOW 2
#define SYMM_TPL_SIDE_LEFT 0
#define SYMM_TPL_SIDE_RIGHT 1

// 模板参数
ASCENDC_TPL_ARGS_DECL(InplaceGemmSymm, // 算子OpType
                      ASCENDC_TPL_UINT_DECL(API_LEVEL, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST, SYMM_API_LEVEL_TENSOR),
                      ASCENDC_TPL_BOOL_DECL(TRANS_A, SYMM_TRANS_FALSE, SYMM_TRANS_TRUE),
                      ASCENDC_TPL_BOOL_DECL(TRANS_B, SYMM_TRANS_FALSE, SYMM_TRANS_TRUE),
                      ASCENDC_TPL_UINT_DECL(FILL_MODE, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, SYMM_TPL_FILL_MODE_UP,
                                            SYMM_TPL_FILL_MODE_LOW),
                      ASCENDC_TPL_UINT_DECL(SIDE, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, SYMM_TPL_SIDE_LEFT,
                                            SYMM_TPL_SIDE_RIGHT));

// 模板参数组合
// 用于调用GET_TPL_TILING_KEY获取TilingKey时，接口内部校验TilingKey是否合法
// Kernel task type: Arch3510 is MIX AIC:AIV = 1:2; Arch9201/9202 is MIX
// AIC:AIV = 1:1. The inplace kernel is non-transposed with side="left"; only
// the fill_mode triangle (up/low) varies.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_1),
                                     ASCENDC_TPL_UINT_SEL(API_LEVEL, ASCENDC_TPL_UI_LIST, SYMM_API_LEVEL_TENSOR),
                                     ASCENDC_TPL_BOOL_SEL(TRANS_A, SYMM_TRANS_FALSE),
                                     ASCENDC_TPL_BOOL_SEL(TRANS_B, SYMM_TRANS_FALSE, SYMM_TRANS_TRUE),
                                     ASCENDC_TPL_UINT_SEL(FILL_MODE, ASCENDC_TPL_UI_LIST, SYMM_TPL_FILL_MODE_UP,
                                                          SYMM_TPL_FILL_MODE_LOW),
                                     ASCENDC_TPL_UINT_SEL(SIDE, ASCENDC_TPL_UI_LIST, SYMM_TPL_SIDE_LEFT),
                                     ASCENDC_TPL_TILING_STRUCT_SEL(GemmSymmTilingData)));
#else
ASCENDC_TPL_SEL(ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                                     ASCENDC_TPL_UINT_SEL(API_LEVEL, ASCENDC_TPL_UI_LIST, SYMM_API_LEVEL_TENSOR),
                                     ASCENDC_TPL_BOOL_SEL(TRANS_A, SYMM_TRANS_FALSE),
                                     ASCENDC_TPL_BOOL_SEL(TRANS_B, SYMM_TRANS_FALSE, SYMM_TRANS_TRUE),
                                     ASCENDC_TPL_UINT_SEL(FILL_MODE, ASCENDC_TPL_UI_LIST, SYMM_TPL_FILL_MODE_UP,
                                                          SYMM_TPL_FILL_MODE_LOW),
                                     ASCENDC_TPL_UINT_SEL(SIDE, ASCENDC_TPL_UI_LIST, SYMM_TPL_SIDE_LEFT),
                                     ASCENDC_TPL_TILING_STRUCT_SEL(GemmSymmTilingData)));
#endif
