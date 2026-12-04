/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file fused_quant_mat_mul_tilingkey.h
 * \brief
 */
#pragma once

#include "ascendc/host_api/tiling/template_argument.h"

namespace FusedQuantMatMulTilingKey {

// Batch Mode
#define TPL_WITH_BATCH 0

// Kernel Type
#define TPL_NO_VEC_EPILOGUE_WITH_MMAPI 0
#define TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI 1
#define TPL_VEC_EPILOGUE_WITH_MMAPI 2
#define TPL_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI 3
#define TPL_VEC_EPILOGUE_WITH_CUSTOM_MM 4
#define TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOABL1_WITH_MMAPI 5
#define TPL_NO_VEC_EPILOGUE_WITH_BMMAPI 6
#define TPL_NO_VEC_EPILOGUE_WITH_BMMAPI_NO_BATCH_OUT 7
#define TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOBL1_WITH_MMAPI 8
// DAV_RESV X2 per-group CMCT kernel types sharing the qbmmv3 numbering: 12 streaming,
// 13 A-resident, 14 B-resident. Coupled 1 AIC + 1 AIV, relu in the vector epilogue.
#define TPL_VEC_EPILOGUE_X2_PERGROUP 12
#define TPL_VEC_EPILOGUE_X2_PERGROUP_AFULL 13
#define TPL_VEC_EPILOGUE_X2_PERGROUP_BFULL 14

// fusion op type, RELU需对齐QBMMV3中FusedOpType枚举值
#define F_OPTYPE_NONE 0
#define F_OPTYPE_RELU 1
#define F_OPTYPE_SWIGLU 2

// DAV_RESV X2 per-group binary gate (see quant_batch_matmul_v3_apt_tiling_key.h for the
// qbmmv3 twin): A8 activations, INT8/INT4 NZ weights, FP32 multi-dim scale (AIV-side
// dequant route; qbmmv3 additionally keeps the UINT64 FixPipe route for its
// already-delivered capability). Unlike qbmmv3, y may also be INT8 (requant via the
// new FP32 y_scale).
#if defined(__CCE_AICORE__) && defined(ORIG_DTYPE_X1) && defined(ORIG_DTYPE_X2) && defined(ORIG_DTYPE_X2_SCALE) && \
    defined(ORIG_DTYPE_Y) && defined(DT_INT8) && defined(DT_INT4) && defined(DT_FLOAT) && defined(DT_FLOAT16) &&   \
    defined(FORMAT_X2) && defined(FORMAT_FRACTAL_NZ)
#define FQMM_IS_X2_PERGROUP_DTYPE_TPL                                                              \
    (ORIG_DTYPE_X1 == DT_INT8 && (ORIG_DTYPE_X2 == DT_INT8 || ORIG_DTYPE_X2 == DT_INT4) &&         \
     ORIG_DTYPE_X2_SCALE == DT_FLOAT && (ORIG_DTYPE_Y == DT_INT8 || ORIG_DTYPE_Y == DT_FLOAT16) && \
     FORMAT_X2 == FORMAT_FRACTAL_NZ)
#else
#define FQMM_IS_X2_PERGROUP_DTYPE_TPL false
#endif

ASCENDC_TPL_ARGS_DECL(FusedQuantMatMul, ASCENDC_TPL_UINT_DECL(ATRANS, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, 0, 1),
                      ASCENDC_TPL_UINT_DECL(BTRANS, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, 0, 1),
                      ASCENDC_TPL_UINT_DECL(BATCHMODE, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST, TPL_WITH_BATCH),
                      ASCENDC_TPL_UINT_DECL(KERNELTYPE, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST,
                                            TPL_NO_VEC_EPILOGUE_WITH_MMAPI,
                                            TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOABL1_WITH_MMAPI,
                                            TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI,
                                            TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOBL1_WITH_MMAPI, TPL_VEC_EPILOGUE_X2_PERGROUP,
                                            TPL_VEC_EPILOGUE_X2_PERGROUP_AFULL, TPL_VEC_EPILOGUE_X2_PERGROUP_BFULL),
                      ASCENDC_TPL_UINT_DECL(OPTYPE, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST, F_OPTYPE_NONE, F_OPTYPE_RELU,
                                            F_OPTYPE_SWIGLU));

ASCENDC_TPL_SEL(
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),
                         ASCENDC_TPL_UINT_SEL(ATRANS, ASCENDC_TPL_UI_LIST, 0, 1),
                         ASCENDC_TPL_UINT_SEL(BTRANS, ASCENDC_TPL_UI_LIST, 0, 1),
                         ASCENDC_TPL_UINT_SEL(BATCHMODE, ASCENDC_TPL_UI_LIST, TPL_WITH_BATCH),
                         ASCENDC_TPL_UINT_SEL(KERNELTYPE, ASCENDC_TPL_UI_LIST, TPL_NO_VEC_EPILOGUE_WITH_MMAPI,
                                              TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOABL1_WITH_MMAPI,
                                              TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI,
                                              TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOBL1_WITH_MMAPI),
                         ASCENDC_TPL_UINT_SEL(OPTYPE, ASCENDC_TPL_UI_LIST, F_OPTYPE_NONE, F_OPTYPE_RELU,
                                              F_OPTYPE_SWIGLU)),
#if !defined(__CCE_AICORE__) || \
    (defined(__FIXED_POINT_ONLY_CUBE_TO_L0C__) && __FIXED_POINT_ONLY_CUBE_TO_L0C__ && FQMM_IS_X2_PERGROUP_DTYPE_TPL)
    // DAV_RESV X2 per-group + relu: coupled 1 AIC + 1 AIV CMCT kernel; relu runs in
    // the vector epilogue (FixPipe cannot host it for per-group partial sums).
    // Requant (y INT8) is carried by the FP32 y_scale input; transA is always
    // false and transB is either way, matching the qbmmv3 pergroup template.
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_1),
                         ASCENDC_TPL_UINT_SEL(ATRANS, ASCENDC_TPL_UI_LIST, 0),
                         ASCENDC_TPL_UINT_SEL(BTRANS, ASCENDC_TPL_UI_LIST, 0, 1),
                         ASCENDC_TPL_UINT_SEL(BATCHMODE, ASCENDC_TPL_UI_LIST, TPL_WITH_BATCH),
                         ASCENDC_TPL_UINT_SEL(KERNELTYPE, ASCENDC_TPL_UI_LIST, TPL_VEC_EPILOGUE_X2_PERGROUP,
                                              TPL_VEC_EPILOGUE_X2_PERGROUP_AFULL, TPL_VEC_EPILOGUE_X2_PERGROUP_BFULL),
                         ASCENDC_TPL_UINT_SEL(OPTYPE, ASCENDC_TPL_UI_LIST, F_OPTYPE_RELU)),
#endif
);
} // namespace FusedQuantMatMulTilingKey
