/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/* !
 * \file quant_batch_matmul_v3_apt_tiling_key.h
 * \brief
 */
#pragma once

#if defined(__NPU_ARCH__)
#include "../../inc/macro.h"
#else
#include "../../../../common/inc/op_kernel/macro.h"
#endif

#include "ascendc/host_api/tiling/template_argument.h"

#if defined(__CCE_AICORE__)
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#endif

#if (!defined(__CUBE_S8S4_S4S4__) || !__CUBE_S8S4_S4S4__) && defined(ORIG_DTYPE_X1) && defined(ORIG_DTYPE_X2) && \
    defined(DT_INT4) && ORIG_DTYPE_X1 == DT_INT4 && ORIG_DTYPE_X2 == DT_INT4
#define IS_A4W4I
#undef DTYPE_X1
#undef DTYPE_X2
#undef ORIG_DTYPE_X1
#undef ORIG_DTYPE_X2
#define DTYPE_X1 int8_t
#define DTYPE_X2 int8_t
#define ORIG_DTYPE_X1 DT_INT8
#define ORIG_DTYPE_X2 DT_INT8
#endif

// Mix-kernel task type: DAV_3510 pairs one AIC with two AIVs, DAV_9201/DAV_9202 pair one with one.
#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
#define QBMMV3_MIX_AIC_RATION ASCENDC_TPL_MIX_AIC_1_1
#else
#define QBMMV3_MIX_AIC_RATION ASCENDC_TPL_MIX_AIC_1_2
#endif

namespace QuantBatchMatmulV3Arch35TilingKey {

#if defined(__FIXED_POINT_ONLY_CUBE_TO_L0C__) && __FIXED_POINT_ONLY_CUBE_TO_L0C__
#define QBMMV3_FIXED_POINT_ONLY 1
#else
#define QBMMV3_FIXED_POINT_ONLY 0
#endif

#if defined(ORIG_DTYPE_X1) && defined(ORIG_DTYPE_SCALE) && defined(DT_FLOAT) && ORIG_DTYPE_SCALE == DT_FLOAT && \
    !(defined(ORIG_DTYPE_Y) && defined(DT_HIFLOAT8) && ORIG_DTYPE_Y == DT_HIFLOAT8) &&                          \
    ((defined(DT_HIFLOAT8) && ORIG_DTYPE_X1 == DT_HIFLOAT8) ||                                                  \
     (defined(DT_FLOAT8_E4M3FN) && ORIG_DTYPE_X1 == DT_FLOAT8_E4M3FN) ||                                        \
     (defined(DT_FLOAT8_E5M2) && ORIG_DTYPE_X1 == DT_FLOAT8_E5M2))
#define SUPPORT_PERBLOCK true
#else
#define SUPPORT_PERBLOCK false
#endif

#if defined(DT_HIFLOAT4) && defined(DT_HIFLOAT4_SCALE)
#define QBMMV3_IS_HIF4_DTYPE_TPL \
    (ORIG_DTYPE_X1 == DT_HIFLOAT4 && ORIG_DTYPE_X2 == DT_HIFLOAT4 && ORIG_DTYPE_SCALE == DT_HIFLOAT4_SCALE)
#else
#define QBMMV3_IS_HIF4_DTYPE_TPL false
#endif

#if defined(ORIG_DTYPE_X1) && defined(ORIG_DTYPE_X2) && defined(ORIG_DTYPE_SCALE) && defined(DT_FLOAT8_E4M3FN) && \
    defined(DT_FLOAT8_E5M2) && defined(DT_FLOAT4_E2M1) && defined(DT_FLOAT8_E8M0)
#define QBMMV3_IS_MX_DTYPE_TPL                                                                                     \
    (((ORIG_DTYPE_X1 == DT_FLOAT8_E4M3FN || ORIG_DTYPE_X1 == DT_FLOAT8_E5M2 || ORIG_DTYPE_X1 == DT_FLOAT4_E2M1) && \
      (ORIG_DTYPE_X2 == DT_FLOAT8_E4M3FN || ORIG_DTYPE_X2 == DT_FLOAT8_E5M2 || ORIG_DTYPE_X2 == DT_FLOAT4_E2M1) && \
      ORIG_DTYPE_SCALE == DT_FLOAT8_E8M0))
#else
#define QBMMV3_IS_MX_DTYPE_TPL false
#endif

#define SUPPORT_MX_WITHOUT_BATCH_TILING_KEY (QBMMV3_IS_MX_DTYPE_TPL || QBMMV3_IS_HIF4_DTYPE_TPL)

// This is the compile-time upper bound for non-MX per-tensor StreamK. Host tiling further validates optional
// scale/bias inputs, batch, and the all-SK requirement. Keep the dtype-family guards independent because some
// INT8 compile environments do not define FP8 dtype macros.
#if defined(ORIG_DTYPE_X1) && defined(ORIG_DTYPE_X2) && defined(ORIG_DTYPE_SCALE) && defined(ORIG_DTYPE_Y) && \
    defined(DT_INT8) && defined(DT_UINT64) && defined(DT_INT64) && defined(DT_FLOAT) && defined(DT_BF16) &&   \
    defined(DT_FLOAT16)
#define QBMMV3_IS_INT8_PERTENSOR_STREAMK_TPL                                  \
    ((ORIG_DTYPE_X1 == DT_INT8) && (ORIG_DTYPE_X2 == DT_INT8) &&              \
     ((((ORIG_DTYPE_SCALE == DT_UINT64) || (ORIG_DTYPE_SCALE == DT_INT64)) && \
       ((ORIG_DTYPE_Y == DT_FLOAT16) || (ORIG_DTYPE_Y == DT_BF16))) ||        \
      (((ORIG_DTYPE_SCALE == DT_FLOAT) || (ORIG_DTYPE_SCALE == DT_BF16)) && ORIG_DTYPE_Y == DT_BF16)))
#else
#define QBMMV3_IS_INT8_PERTENSOR_STREAMK_TPL false
#endif

#if defined(ORIG_DTYPE_X1) && defined(ORIG_DTYPE_X2) && defined(ORIG_DTYPE_SCALE) && defined(ORIG_DTYPE_Y) &&  \
    defined(DT_UINT64) && defined(DT_INT64) && defined(DT_FLOAT) && defined(DT_BF16) && defined(DT_FLOAT16) && \
    defined(DT_HIFLOAT8) && defined(DT_FLOAT8_E4M3FN) && defined(DT_FLOAT8_E5M2)
#define QBMMV3_IS_FP8_PERTENSOR_STREAMK_TPL                                                                   \
    ((((ORIG_DTYPE_X1 == DT_HIFLOAT8) && (ORIG_DTYPE_X2 == DT_HIFLOAT8)) ||                                   \
      (((ORIG_DTYPE_X1 == DT_FLOAT8_E4M3FN) || (ORIG_DTYPE_X1 == DT_FLOAT8_E5M2)) &&                          \
       ((ORIG_DTYPE_X2 == DT_FLOAT8_E4M3FN) || (ORIG_DTYPE_X2 == DT_FLOAT8_E5M2)))) &&                        \
     ((ORIG_DTYPE_SCALE == DT_UINT64) || (ORIG_DTYPE_SCALE == DT_INT64) || (ORIG_DTYPE_SCALE == DT_FLOAT)) && \
     ((ORIG_DTYPE_Y == DT_FLOAT16) || (ORIG_DTYPE_Y == DT_BF16) || (ORIG_DTYPE_Y == DT_FLOAT)))
#else
#define QBMMV3_IS_FP8_PERTENSOR_STREAMK_TPL false
#endif

// Match host tiling SetFormat(): valid non-FRACTAL_NZ inputs use the ND path.
// Dense graph inputs may retain NCHW; checking FORMAT_ND alone can exclude
// valid tiling keys or skip kernel execution.
#define SUPPORT_NON_MX_STREAMK_TILING_KEY \
    (!QBMMV3_IS_MX_DTYPE_TPL && (QBMMV3_IS_INT8_PERTENSOR_STREAMK_TPL || QBMMV3_IS_FP8_PERTENSOR_STREAMK_TPL))

// Keep the existing non-MX Cube ND/API-level classification independent from StreamK key selection.
#if defined(__CCE_AICORE__) && defined(ORIG_DTYPE_SCALE) && defined(FORMAT_X2) && defined(FORMAT_FRACTAL_NZ) && \
    defined(DT_UINT64) && defined(DT_INT64) && defined(DT_FLOAT) && defined(DT_BF16)
#define QBMMV3_IS_NON_MX_CUBE_ND_TPL                                                                   \
    (!QBMMV3_IS_MX_DTYPE_TPL &&                                                                        \
     (ORIG_DTYPE_SCALE == DT_UINT64 || ORIG_DTYPE_SCALE == DT_INT64 || ORIG_DTYPE_SCALE == DT_FLOAT || \
      ORIG_DTYPE_SCALE == DT_BF16) &&                                                                  \
     FORMAT_X2 != FORMAT_FRACTAL_NZ)
#else
#define QBMMV3_IS_NON_MX_CUBE_ND_TPL false
#endif

// Ordinary ND and WeightNZ Mix share the Blaze kernel and transpose selectors.
#if !QBMMV3_FIXED_POINT_ONLY && defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201) &&       \
    !defined(IS_A4W4I) && defined(ORIG_DTYPE_X1) && defined(ORIG_DTYPE_X2) && defined(ORIG_DTYPE_Y) &&           \
    defined(ORIG_DTYPE_SCALE) && defined(DT_FLOAT8_E4M3FN) && defined(DT_FLOAT8_E5M2) && defined(DT_HIFLOAT8) && \
    defined(DT_INT8) && defined(DT_FLOAT) && defined(DT_FLOAT16) && defined(DT_BF16)
#define SUPPORT_MIX_TILING_KEY                                                                \
    ((((ORIG_DTYPE_X1 == DT_INT8 && ORIG_DTYPE_X2 == DT_INT8) &&                              \
       (ORIG_DTYPE_Y == DT_FLOAT16 || ORIG_DTYPE_Y == DT_BF16) &&                             \
       (ORIG_DTYPE_SCALE == DT_FLOAT || ORIG_DTYPE_SCALE == DT_BF16)) ||                      \
      (((((ORIG_DTYPE_X1 == DT_FLOAT8_E4M3FN || ORIG_DTYPE_X1 == DT_FLOAT8_E5M2) &&           \
          (ORIG_DTYPE_X2 == DT_FLOAT8_E4M3FN || ORIG_DTYPE_X2 == DT_FLOAT8_E5M2))) ||         \
        (ORIG_DTYPE_X1 == DT_HIFLOAT8 && ORIG_DTYPE_X2 == DT_HIFLOAT8)) &&                    \
       (ORIG_DTYPE_Y == DT_FLOAT16 || ORIG_DTYPE_Y == DT_BF16 || ORIG_DTYPE_Y == DT_FLOAT) && \
       ORIG_DTYPE_SCALE == DT_FLOAT) ||                                                       \
      (__NPU_ARCH__ == 3510 && ORIG_DTYPE_Y == DT_HIFLOAT8 && ORIG_DTYPE_SCALE == DT_FLOAT && \
       ORIG_DTYPE_X1 == DT_HIFLOAT8 && ORIG_DTYPE_X2 == DT_HIFLOAT8)))
#else
#define SUPPORT_MIX_TILING_KEY false
#endif

#if defined(__CCE_AICORE__) && QBMMV3_FIXED_POINT_ONLY && defined(ORIG_DTYPE_X1) && defined(ORIG_DTYPE_X2) && \
    defined(ORIG_DTYPE_SCALE) && defined(FORMAT_X2) && defined(FORMAT_FRACTAL_NZ) && defined(DT_INT8) &&      \
    defined(DT_UINT64) && defined(DT_INT64) && defined(DT_FLOAT) && defined(DT_BF16)
#define QBMMV3_IS_FIXED_POINT_CUBE_ND_INT8_TPL                                                         \
    ((ORIG_DTYPE_X1 == DT_INT8) && (ORIG_DTYPE_X2 == DT_INT8) &&                                       \
     (ORIG_DTYPE_SCALE == DT_UINT64 || ORIG_DTYPE_SCALE == DT_INT64 || ORIG_DTYPE_SCALE == DT_FLOAT || \
      ORIG_DTYPE_SCALE == DT_BF16) &&                                                                  \
     (FORMAT_X2 != FORMAT_FRACTAL_NZ))
#else
#define QBMMV3_IS_FIXED_POINT_CUBE_ND_INT8_TPL false
#endif

#if defined(__CCE_AICORE__) && defined(FORMAT_X2) && defined(FORMAT_FRACTAL_NZ)
#define QBMMV3_IS_NON_MX_WEIGHT_NZ_TPL \
    (!QBMMV3_IS_MX_DTYPE_TPL && !QBMMV3_IS_HIF4_DTYPE_TPL && FORMAT_X2 == FORMAT_FRACTAL_NZ)
#else
#define QBMMV3_IS_NON_MX_WEIGHT_NZ_TPL false
#endif

#if !defined(IS_A4W4I)
#define SUPPORT_CUBE_WITHOUT_BATCH_TILING_KEY (QBMMV3_IS_NON_MX_CUBE_ND_TPL || QBMMV3_IS_NON_MX_WEIGHT_NZ_TPL)
#else
#define SUPPORT_CUBE_WITHOUT_BATCH_TILING_KEY false
#endif

#define SUPPORT_NO_VEC_WITHOUT_BATCH_TILING_KEY \
    (SUPPORT_MX_WITHOUT_BATCH_TILING_KEY || SUPPORT_CUBE_WITHOUT_BATCH_TILING_KEY)

// Kernel type 11 is shared by the MX StreamK path, the non-MX per-tensor StreamK path and the HIF4 StreamK path.
#define SUPPORT_STREAMK_TILING_KEY (SUPPORT_MX_WITHOUT_BATCH_TILING_KEY || SUPPORT_NON_MX_STREAMK_TILING_KEY)

// Keep the host selector and the native S8S4 (DAV_RESV) path unchanged.
#if defined(__CCE_AICORE__) && defined(__NPU_ARCH__) && __NPU_ARCH__ == 3510 && !QBMMV3_FIXED_POINT_ONLY &&      \
    (!defined(__CUBE_S8S4_S4S4__) || !__CUBE_S8S4_S4S4__) && defined(ORIG_DTYPE_X1) && defined(ORIG_DTYPE_X2) && \
    defined(ORIG_DTYPE_SCALE) && defined(ORIG_DTYPE_Y)
// The host rejects transposed X1 for INT4 and for these WeightNZ pairs with FP32 scales.
#if defined(IS_A4W4I) || (QBMMV3_IS_NON_MX_WEIGHT_NZ_TPL && defined(DT_FLOAT) && ORIG_DTYPE_SCALE == DT_FLOAT && \
                          ORIG_DTYPE_X1 == ORIG_DTYPE_X2 &&                                                      \
                          ((defined(DT_HIFLOAT8) && ORIG_DTYPE_X1 == DT_HIFLOAT8) ||                             \
                           (defined(DT_FLOAT8_E4M3FN) && ORIG_DTYPE_X1 == DT_FLOAT8_E4M3FN)))
#define QBMMV3_ATRANS_SEL ASCENDC_TPL_UINT_SEL(ATRANS, ASCENDC_TPL_UI_LIST, 0)
#endif
// INT4 was remapped to INT8 above, but still requires AIV unpacking and cannot use StreamK.
#if defined(IS_A4W4I)
#define QBMMV3_SKIP_STREAMK
#if (defined(DT_FLOAT) && ORIG_DTYPE_SCALE == DT_FLOAT) || (defined(DT_BF16) && ORIG_DTYPE_SCALE == DT_BF16)
#define QBMMV3_SKIP_CUBE
#endif
#elif defined(DT_INT8) && ORIG_DTYPE_X1 == DT_INT8 && ORIG_DTYPE_X2 == DT_INT8
#if defined(DT_INT32) && ORIG_DTYPE_Y == DT_INT32
#define QBMMV3_SKIP_MIX
#elif defined(DT_FLOAT16) && ORIG_DTYPE_Y == DT_FLOAT16 && defined(DT_FLOAT) && ORIG_DTYPE_SCALE == DT_FLOAT
// FP32 scale with FP16 output requires per-token dequantization.
#define QBMMV3_SKIP_CUBE
#endif
#endif
#endif

#ifndef QBMMV3_ATRANS_SEL
#define QBMMV3_ATRANS_SEL ASCENDC_TPL_UINT_SEL(ATRANS, ASCENDC_TPL_UI_LIST, 0, 1)
#endif

// Batch Mode
#define TPL_WITH_BATCH 0
#define TPL_WITHOUT_BATCH 1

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
#define TPL_NO_VEC_EPILOGUE_WITH_MMAPI_MX_L0C_PINGPONG 9
#define TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI_MX_L0C_PINGPONG 10
#define TPL_VEC_EPILOGUE_STREAMK_WITH_MMAPI 11
#define TPL_VEC_EPILOGUE_X2_PERGROUP 12
#define TPL_VEC_EPILOGUE_X2_PERGROUP_AFULL 13
#define TPL_VEC_EPILOGUE_X2_PERGROUP_BFULL 14
#define TPL_VEC_EPILOGUE_X2_PERGROUP_SCALE_FP32 15
#define TPL_VEC_EPILOGUE_X2_PERGROUP_SCALE_FP32_AFULL 16
#define TPL_VEC_EPILOGUE_X2_PERGROUP_SCALE_FP32_BFULL 17

// API Level
#define TPL_API_LEVEL_HIGH 0
#define TPL_API_LEVEL_BASIC 1
#define TPL_API_LEVEL_BLAZE 2

ASCENDC_TPL_ARGS_DECL(
    QuantBatchMatmulV3, ASCENDC_TPL_UINT_DECL(ATRANS, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, 0, 1),
    ASCENDC_TPL_UINT_DECL(BTRANS, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, 0, 1),
    ASCENDC_TPL_UINT_DECL(BATCHMODE, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST, TPL_WITH_BATCH, TPL_WITHOUT_BATCH),
    ASCENDC_TPL_UINT_DECL(KERNELTYPE, ASCENDC_TPL_8_BW, ASCENDC_TPL_UI_LIST, TPL_NO_VEC_EPILOGUE_WITH_MMAPI,
                          TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI, TPL_VEC_EPILOGUE_WITH_MMAPI,
                          TPL_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI, TPL_VEC_EPILOGUE_WITH_CUSTOM_MM,
                          TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOABL1_WITH_MMAPI, TPL_NO_VEC_EPILOGUE_WITH_BMMAPI,
                          TPL_NO_VEC_EPILOGUE_WITH_BMMAPI_NO_BATCH_OUT, TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOBL1_WITH_MMAPI,
                          TPL_NO_VEC_EPILOGUE_WITH_MMAPI_MX_L0C_PINGPONG,
                          TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI_MX_L0C_PINGPONG,
                          TPL_VEC_EPILOGUE_STREAMK_WITH_MMAPI, TPL_VEC_EPILOGUE_X2_PERGROUP,
                          TPL_VEC_EPILOGUE_X2_PERGROUP_AFULL, TPL_VEC_EPILOGUE_X2_PERGROUP_BFULL,
                          TPL_VEC_EPILOGUE_X2_PERGROUP_SCALE_FP32, TPL_VEC_EPILOGUE_X2_PERGROUP_SCALE_FP32_AFULL,
                          TPL_VEC_EPILOGUE_X2_PERGROUP_SCALE_FP32_BFULL),
    ASCENDC_TPL_UINT_DECL(APILEVEL, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, TPL_API_LEVEL_HIGH, TPL_API_LEVEL_BASIC,
                          TPL_API_LEVEL_BLAZE));

ASCENDC_TPL_SEL(
#if !defined(QBMMV3_SKIP_MIX) &&                                                                          \
    ((!defined(__CCE_AICORE__)) || (defined(ORIG_DTYPE_SCALE) && defined(DT_FLOAT) && defined(DT_BF16) && \
                                    (ORIG_DTYPE_SCALE == DT_FLOAT || ORIG_DTYPE_SCALE == DT_BF16)))
#if !defined(__CCE_AICORE__) || SUPPORT_MIX_TILING_KEY
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(QBMMV3_MIX_AIC_RATION), QBMMV3_ATRANS_SEL,
                         ASCENDC_TPL_UINT_SEL(BTRANS, ASCENDC_TPL_UI_LIST, 0, 1),
                         ASCENDC_TPL_UINT_SEL(BATCHMODE, ASCENDC_TPL_UI_LIST, TPL_WITH_BATCH, TPL_WITHOUT_BATCH),
                         ASCENDC_TPL_UINT_SEL(KERNELTYPE, ASCENDC_TPL_UI_LIST, TPL_VEC_EPILOGUE_WITH_MMAPI,
                                              TPL_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI),
                         ASCENDC_TPL_UINT_SEL(APILEVEL, ASCENDC_TPL_UI_LIST, TPL_API_LEVEL_BLAZE)),
#endif
#if !defined(__CCE_AICORE__) || !SUPPORT_MIX_TILING_KEY
    ASCENDC_TPL_ARGS_SEL( // kernel type {2, 3} * BTRANS {0, 1} * APILEVEL {0}
        ASCENDC_TPL_KERNEL_TYPE_SEL(QBMMV3_MIX_AIC_RATION), QBMMV3_ATRANS_SEL,
        ASCENDC_TPL_UINT_SEL(BTRANS, ASCENDC_TPL_UI_LIST, 0, 1),
        ASCENDC_TPL_UINT_SEL(BATCHMODE, ASCENDC_TPL_UI_LIST, TPL_WITH_BATCH), // Batch Mode 只有0
        ASCENDC_TPL_UINT_SEL(KERNELTYPE, ASCENDC_TPL_UI_LIST, TPL_VEC_EPILOGUE_WITH_MMAPI,
                             TPL_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI),
        ASCENDC_TPL_UINT_SEL(APILEVEL, ASCENDC_TPL_UI_LIST, TPL_API_LEVEL_HIGH)),
#endif
#endif
#if ((!defined(__CCE_AICORE__)) || (SUPPORT_PERBLOCK))
    ASCENDC_TPL_ARGS_SEL( // kernel type {4} * BTRANS {0, 1}
        ASCENDC_TPL_KERNEL_TYPE_SEL(QBMMV3_MIX_AIC_RATION), QBMMV3_ATRANS_SEL,
        ASCENDC_TPL_UINT_SEL(BTRANS, ASCENDC_TPL_UI_LIST, 0, 1),
        ASCENDC_TPL_UINT_SEL(BATCHMODE, ASCENDC_TPL_UI_LIST, TPL_WITH_BATCH), // Batch Mode 只有0
        ASCENDC_TPL_UINT_SEL(KERNELTYPE, ASCENDC_TPL_UI_LIST, TPL_VEC_EPILOGUE_WITH_CUSTOM_MM),
        ASCENDC_TPL_UINT_SEL(APILEVEL, ASCENDC_TPL_UI_LIST, TPL_API_LEVEL_BASIC)),
#endif
#if !defined(__CCE_AICORE__) || !QBMMV3_FIXED_POINT_ONLY
#if !defined(__CCE_AICORE__) || (defined(__NPU_ARCH__) &&                                                            \
                                 (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 ||                                    \
                                  (__NPU_ARCH__ == 9202 && (QBMMV3_IS_MX_DTYPE_TPL || QBMMV3_IS_HIF4_DTYPE_TPL))) && \
                                 SUPPORT_NO_VEC_WITHOUT_BATCH_TILING_KEY && !defined(QBMMV3_SKIP_CUBE))
    ASCENDC_TPL_ARGS_SEL( // kernel type {0, 1} * batch mode {1} * BTRANS {0, 1}
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY), QBMMV3_ATRANS_SEL,
        ASCENDC_TPL_UINT_SEL(BTRANS, ASCENDC_TPL_UI_LIST, 0, 1),
        ASCENDC_TPL_UINT_SEL(BATCHMODE, ASCENDC_TPL_UI_LIST, TPL_WITHOUT_BATCH),
        ASCENDC_TPL_UINT_SEL(KERNELTYPE, ASCENDC_TPL_UI_LIST, TPL_NO_VEC_EPILOGUE_WITH_MMAPI,
                             TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI),
        ASCENDC_TPL_UINT_SEL(APILEVEL, ASCENDC_TPL_UI_LIST, TPL_API_LEVEL_BLAZE)),
#endif
// 合并的StreamK实例化块：kernelType{11}无batch，9201/9202（含HIF4）均走TPL_API_LEVEL_BLAZE
#if !defined(__CCE_AICORE__) ||                                                                         \
    (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202) && \
     SUPPORT_STREAMK_TILING_KEY && !defined(QBMMV3_SKIP_STREAMK))
    ASCENDC_TPL_ARGS_SEL( // kernel type {11}: AIC split-K workspace + AIV scale/bias epilogue
        ASCENDC_TPL_KERNEL_TYPE_SEL(QBMMV3_MIX_AIC_RATION), QBMMV3_ATRANS_SEL,
        ASCENDC_TPL_UINT_SEL(BTRANS, ASCENDC_TPL_UI_LIST, 0, 1),
        ASCENDC_TPL_UINT_SEL(BATCHMODE, ASCENDC_TPL_UI_LIST, TPL_WITHOUT_BATCH),
        ASCENDC_TPL_UINT_SEL(KERNELTYPE, ASCENDC_TPL_UI_LIST, TPL_VEC_EPILOGUE_STREAMK_WITH_MMAPI),
        ASCENDC_TPL_UINT_SEL(APILEVEL, ASCENDC_TPL_UI_LIST, TPL_API_LEVEL_BLAZE)),
#endif
#endif
#if !defined(__CCE_AICORE__) || QBMMV3_FIXED_POINT_ONLY
    ASCENDC_TPL_ARGS_SEL( // kernel type {6, 7} * batch mode {0} * api level {0} * ATRANS {0, 1} * BTRANS {0, 1}
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY), ASCENDC_TPL_UINT_SEL(ATRANS, ASCENDC_TPL_UI_LIST, 0, 1),
        ASCENDC_TPL_UINT_SEL(BTRANS, ASCENDC_TPL_UI_LIST, 0, 1),
        ASCENDC_TPL_UINT_SEL(BATCHMODE, ASCENDC_TPL_UI_LIST, TPL_WITH_BATCH),
        ASCENDC_TPL_UINT_SEL(KERNELTYPE, ASCENDC_TPL_UI_LIST, TPL_NO_VEC_EPILOGUE_WITH_BMMAPI,
                             TPL_NO_VEC_EPILOGUE_WITH_BMMAPI_NO_BATCH_OUT),
        ASCENDC_TPL_UINT_SEL(APILEVEL, ASCENDC_TPL_UI_LIST, TPL_API_LEVEL_HIGH)),
#endif
#if !defined(__CCE_AICORE__) || (QBMMV3_FIXED_POINT_ONLY && !QBMMV3_IS_FIXED_POINT_CUBE_ND_INT8_TPL)
    ASCENDC_TPL_ARGS_SEL( // kernel type {0, 1, 5, 8} * api level {0} * ATRANS {0, 1} * BTRANS {0, 1}
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY), ASCENDC_TPL_UINT_SEL(ATRANS, ASCENDC_TPL_UI_LIST, 0, 1),
        ASCENDC_TPL_UINT_SEL(BTRANS, ASCENDC_TPL_UI_LIST, 0, 1),
        ASCENDC_TPL_UINT_SEL(BATCHMODE, ASCENDC_TPL_UI_LIST, TPL_WITH_BATCH), // Batch Mode 只有0
        ASCENDC_TPL_UINT_SEL(KERNELTYPE, ASCENDC_TPL_UI_LIST, TPL_NO_VEC_EPILOGUE_WITH_MMAPI,
                             TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI,
                             TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOABL1_WITH_MMAPI,
                             TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOBL1_WITH_MMAPI),
        ASCENDC_TPL_UINT_SEL(APILEVEL, ASCENDC_TPL_UI_LIST, TPL_API_LEVEL_HIGH)),
#endif
#if !defined(__CCE_AICORE__) || (QBMMV3_FIXED_POINT_ONLY && QBMMV3_IS_FIXED_POINT_CUBE_ND_INT8_TPL)
    ASCENDC_TPL_ARGS_SEL( // kernel type {0, 1, 8} * api level {1} * ATRANS {0, 1} * BTRANS {0, 1}
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY), ASCENDC_TPL_UINT_SEL(ATRANS, ASCENDC_TPL_UI_LIST, 0, 1),
        ASCENDC_TPL_UINT_SEL(BTRANS, ASCENDC_TPL_UI_LIST, 0, 1),
        ASCENDC_TPL_UINT_SEL(BATCHMODE, ASCENDC_TPL_UI_LIST, TPL_WITH_BATCH), // Batch Mode 只有0
        ASCENDC_TPL_UINT_SEL(KERNELTYPE, ASCENDC_TPL_UI_LIST, TPL_NO_VEC_EPILOGUE_WITH_MMAPI,
                             TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI,
                             TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOBL1_WITH_MMAPI),
        ASCENDC_TPL_UINT_SEL(APILEVEL, ASCENDC_TPL_UI_LIST, TPL_API_LEVEL_BASIC)),
#endif
#if !defined(__CCE_AICORE__) || !QBMMV3_FIXED_POINT_ONLY
#if ((!defined(__CCE_AICORE__)) ||                                                                       \
     (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202) && \
      (QBMMV3_IS_MX_DTYPE_TPL || QBMMV3_IS_HIF4_DTYPE_TPL)))
    ASCENDC_TPL_ARGS_SEL( // kernel type {9, 10} * batch mode {0, 1} * api level {2} * ATRANS {0, 1} * BTRANS {0, 1}
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY), ASCENDC_TPL_UINT_SEL(ATRANS, ASCENDC_TPL_UI_LIST, 0, 1),
        ASCENDC_TPL_UINT_SEL(BTRANS, ASCENDC_TPL_UI_LIST, 0, 1),
        ASCENDC_TPL_UINT_SEL(BATCHMODE, ASCENDC_TPL_UI_LIST, TPL_WITH_BATCH, TPL_WITHOUT_BATCH),
        ASCENDC_TPL_UINT_SEL(KERNELTYPE, ASCENDC_TPL_UI_LIST, TPL_NO_VEC_EPILOGUE_WITH_MMAPI_MX_L0C_PINGPONG,
                             TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI_MX_L0C_PINGPONG),
        ASCENDC_TPL_UINT_SEL(APILEVEL, ASCENDC_TPL_UI_LIST, TPL_API_LEVEL_BLAZE)),
#endif
#if ((!defined(__CCE_AICORE__)) ||                                                                 \
     (defined(__NPU_ARCH__) && !defined(QBMMV3_SKIP_CUBE) &&                                       \
      (__NPU_ARCH__ == 3510 || __NPU_ARCH__ == 9201 ||                                             \
       (__NPU_ARCH__ == 9202 && (QBMMV3_IS_MX_DTYPE_TPL || QBMMV3_IS_HIF4_DTYPE_TPL))) &&          \
      (QBMMV3_IS_MX_DTYPE_TPL || QBMMV3_IS_NON_MX_CUBE_ND_TPL || QBMMV3_IS_NON_MX_WEIGHT_NZ_TPL || \
       QBMMV3_IS_HIF4_DTYPE_TPL)))
    ASCENDC_TPL_ARGS_SEL( // kernel type {0, 1} * api level {2} * BTRANS {0, 1}
#ifdef IS_A4W4I
        ASCENDC_TPL_KERNEL_TYPE_SEL(QBMMV3_MIX_AIC_RATION),
#else
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),
#endif
        QBMMV3_ATRANS_SEL, ASCENDC_TPL_UINT_SEL(BTRANS, ASCENDC_TPL_UI_LIST, 0, 1),
        ASCENDC_TPL_UINT_SEL(BATCHMODE, ASCENDC_TPL_UI_LIST, TPL_WITH_BATCH),
        ASCENDC_TPL_UINT_SEL(KERNELTYPE, ASCENDC_TPL_UI_LIST, TPL_NO_VEC_EPILOGUE_WITH_MMAPI,
                             TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI),
        ASCENDC_TPL_UINT_SEL(APILEVEL, ASCENDC_TPL_UI_LIST, TPL_API_LEVEL_BLAZE)),
#endif
#if !defined(__CCE_AICORE__) || (defined(__NPU_ARCH__) && __NPU_ARCH__ == 9202)
#if !defined(__CCE_AICORE__) || QBMMV3_IS_NON_MX_CUBE_ND_TPL
    ASCENDC_TPL_ARGS_SEL( // kernel type {0, 1} * api level {1} * ATRANS {0, 1} * BTRANS {0, 1}
#ifdef IS_A4W4I
        ASCENDC_TPL_KERNEL_TYPE_SEL(QBMMV3_MIX_AIC_RATION),
#else
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),
#endif
        ASCENDC_TPL_UINT_SEL(ATRANS, ASCENDC_TPL_UI_LIST, 0, 1),
        ASCENDC_TPL_UINT_SEL(BTRANS, ASCENDC_TPL_UI_LIST, 0, 1),
        ASCENDC_TPL_UINT_SEL(BATCHMODE, ASCENDC_TPL_UI_LIST, TPL_WITH_BATCH),
        ASCENDC_TPL_UINT_SEL(KERNELTYPE, ASCENDC_TPL_UI_LIST, TPL_NO_VEC_EPILOGUE_WITH_MMAPI,
                             TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI),
        ASCENDC_TPL_UINT_SEL(APILEVEL, ASCENDC_TPL_UI_LIST, TPL_API_LEVEL_BASIC)),
#endif
#if QBMMV3_IS_NON_MX_WEIGHT_NZ_TPL
    ASCENDC_TPL_ARGS_SEL( // kernel type {0, 1} * api level {0} * ATRANS {0, 1} * BTRANS {0, 1}
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY), ASCENDC_TPL_UINT_SEL(ATRANS, ASCENDC_TPL_UI_LIST, 0, 1),
        ASCENDC_TPL_UINT_SEL(BTRANS, ASCENDC_TPL_UI_LIST, 0, 1),
        ASCENDC_TPL_UINT_SEL(BATCHMODE, ASCENDC_TPL_UI_LIST, TPL_WITH_BATCH),
        ASCENDC_TPL_UINT_SEL(KERNELTYPE, ASCENDC_TPL_UI_LIST, TPL_NO_VEC_EPILOGUE_WITH_MMAPI,
                             TPL_NO_VEC_EPILOGUE_CUSTOM_GMTOAL1_WITH_MMAPI),
        ASCENDC_TPL_UINT_SEL(APILEVEL, ASCENDC_TPL_UI_LIST, TPL_API_LEVEL_HIGH)),
#endif
#endif
#endif

// X2 Per-Group (both scale routes): GEIR labels 4-D dense x1 NCHW although its layout is ND, so the x1 gate
// mirrors the host tiling SetFormat() (every non-FRACTAL_NZ input is ND) instead of requiring FORMAT_ND.
#if !defined(__CCE_AICORE__) ||                                                                                       \
    (QBMMV3_FIXED_POINT_ONLY && defined(ORIG_DTYPE_X1) && defined(ORIG_DTYPE_X2) && defined(ORIG_DTYPE_SCALE) &&      \
     defined(ORIG_DTYPE_Y) && defined(FORMAT_X1) && defined(FORMAT_X2) && defined(FORMAT_FRACTAL_NZ) &&               \
     defined(DT_INT8) && defined(DT_UINT64) && defined(DT_FLOAT16) && ORIG_DTYPE_X1 == DT_INT8 &&                     \
     (ORIG_DTYPE_X2 == DT_INT8 || (defined(DT_INT4) && ORIG_DTYPE_X2 == DT_INT4)) && ORIG_DTYPE_SCALE == DT_UINT64 && \
     ORIG_DTYPE_Y == DT_FLOAT16 && FORMAT_X1 != FORMAT_FRACTAL_NZ && FORMAT_X2 == FORMAT_FRACTAL_NZ)
    ASCENDC_TPL_ARGS_SEL( // X2 Per-Group: Host-selected no-full-load/A-full/B-full loading.
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY), ASCENDC_TPL_UINT_SEL(ATRANS, ASCENDC_TPL_UI_LIST, 0),
        ASCENDC_TPL_UINT_SEL(BTRANS, ASCENDC_TPL_UI_LIST, 0, 1),
        ASCENDC_TPL_UINT_SEL(BATCHMODE, ASCENDC_TPL_UI_LIST, TPL_WITH_BATCH),
        ASCENDC_TPL_UINT_SEL(KERNELTYPE, ASCENDC_TPL_UI_LIST, TPL_VEC_EPILOGUE_X2_PERGROUP,
                             TPL_VEC_EPILOGUE_X2_PERGROUP_AFULL, TPL_VEC_EPILOGUE_X2_PERGROUP_BFULL),
        ASCENDC_TPL_UINT_SEL(APILEVEL, ASCENDC_TPL_UI_LIST, TPL_API_LEVEL_BASIC)),
#endif
#if !defined(__CCE_AICORE__) ||                                                                                      \
    (QBMMV3_FIXED_POINT_ONLY && defined(ORIG_DTYPE_X1) && defined(ORIG_DTYPE_X2) && defined(ORIG_DTYPE_SCALE) &&     \
     defined(ORIG_DTYPE_Y) && defined(FORMAT_X1) && defined(FORMAT_X2) && defined(FORMAT_FRACTAL_NZ) &&              \
     defined(DT_INT8) && defined(DT_FLOAT) && defined(DT_FLOAT16) && ORIG_DTYPE_X1 == DT_INT8 &&                     \
     (ORIG_DTYPE_X2 == DT_INT8 || (defined(DT_INT4) && ORIG_DTYPE_X2 == DT_INT4)) && ORIG_DTYPE_SCALE == DT_FLOAT && \
     ORIG_DTYPE_Y == DT_FLOAT16 && FORMAT_X1 != FORMAT_FRACTAL_NZ && FORMAT_X2 == FORMAT_FRACTAL_NZ)
    ASCENDC_TPL_ARGS_SEL( // X2 Per-Group FP32 scale: AIV-side dequant, same three load modes.
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY), ASCENDC_TPL_UINT_SEL(ATRANS, ASCENDC_TPL_UI_LIST, 0),
        ASCENDC_TPL_UINT_SEL(BTRANS, ASCENDC_TPL_UI_LIST, 0, 1),
        ASCENDC_TPL_UINT_SEL(BATCHMODE, ASCENDC_TPL_UI_LIST, TPL_WITH_BATCH),
        ASCENDC_TPL_UINT_SEL(KERNELTYPE, ASCENDC_TPL_UI_LIST, TPL_VEC_EPILOGUE_X2_PERGROUP_SCALE_FP32,
                             TPL_VEC_EPILOGUE_X2_PERGROUP_SCALE_FP32_AFULL,
                             TPL_VEC_EPILOGUE_X2_PERGROUP_SCALE_FP32_BFULL),
        ASCENDC_TPL_UINT_SEL(APILEVEL, ASCENDC_TPL_UI_LIST, TPL_API_LEVEL_BASIC)),
#endif
);
#undef QBMMV3_ATRANS_SEL
// Keep the device selectors available to the kernel entry after template registration.
#if !defined(__CCE_AICORE__)
#undef QBMMV3_SKIP_CUBE
#undef QBMMV3_SKIP_MIX
#undef QBMMV3_SKIP_STREAMK
#undef QBMMV3_IS_HIF4_DTYPE_TPL
#undef QBMMV3_IS_NON_MX_WEIGHT_NZ_TPL
#undef QBMMV3_IS_FIXED_POINT_CUBE_ND_INT8_TPL
#undef QBMMV3_IS_NON_MX_CUBE_ND_TPL
#undef QBMMV3_IS_MX_DTYPE_TPL
#endif
} // namespace QuantBatchMatmulV3Arch35TilingKey
