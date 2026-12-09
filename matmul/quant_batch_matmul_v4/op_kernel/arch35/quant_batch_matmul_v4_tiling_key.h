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
 * \file quant_batch_matmul_v4_tiling_key.h
 * \brief
 */

#pragma once

#if defined(__NPU_ARCH__)
#include "../../inc/macro.h"
#include "../../quant_batch_matmul_v3/arch35/quant_batch_matmul_v3_tiling_data.h"
#else
#include "../../../../common/inc/op_kernel/macro.h"
#include "../../../quant_batch_matmul_v3/op_kernel/arch35/quant_batch_matmul_v3_tiling_data.h"
#endif

#include "ascendc/host_api/tiling/template_argument.h"
#include "quant_batch_matmul_v4_tiling_data_apt.h"

#if defined(DT_FLOAT8_E8M0) && defined(ORIG_DTYPE_X1_SCALE) && (ORIG_DTYPE_X1_SCALE == DT_FLOAT8_E8M0) && \
    defined(ORIG_DTYPE_X2_SCALE) &&                                                                       \
    (ORIG_DTYPE_X2_SCALE == DT_FLOAT8_E8M0 ||                                                             \
     (defined(DT_HIFLOAT4_SCALE) && ORIG_DTYPE_X2_SCALE == DT_HIFLOAT4_SCALE))
#define IS_MX_TYPE
#endif

#if defined(ORIG_DTYPE_X1) && defined(DT_FLOAT8_E4M3FN) && (ORIG_DTYPE_X1 == DT_FLOAT8_E4M3FN) && \
    defined(ORIG_DTYPE_X2) && defined(DT_FLOAT4_E2M1) && (ORIG_DTYPE_X2 == DT_FLOAT4_E2M1)
#define IS_FP8FP4_TYPE
#endif

#define QBMMV4_NOT_TRANS 0
#define QBMMV4_B_TRANS 1
#define QBMMV4_A_TRANS 2
#define QBMMV4_ALL_TRANS 3

#define QBMMV4_QUANT_TYPE_NONE 0
#define QBMMV4_PER_TENSOR 1
#define QBMMV4_PER_CHANNEL 2
#define QBMMV4_PER_GROUP 3
#define QBMMV4_MX 4
#define QBMMV4_PER_TILE 5
#define QBMMV4_INT4_ASYMMETRICAL 6
#define QBMMV4_TCG 7

#define QBMMV4_OPTION_ATTR_NONE 0
#define QBMMV4_HAS_ANTIQUANT_OFFSET 1

#define QBMMV4_NOT_WEIGHT_NZ 0
#define QBMMV4_IS_WEIGHT_NZ 1

#define QBMMV4_SCALE_ND 0
#define QBMMV4_SCALE_NZ 1

#define QBMMV4_BASIS 0
#define QBMMV4_LUT_ASW 1
#define QBMMV4_LUT_AL1FULL 2
#define QBMMV4_ANTIQUANT_VECTOR 3
#define QBMMV4_MX_BLAZE 4
#define QBMMV4_MX_BLAZE_A_FULL_LOAD 5
// DAV_RESV X2 per-group CMCT templates, sharing the kernel-type numbering with qbmmv3
// (12 streaming / 13 A-resident / 14 B-resident). Only compiled for the
// supportMmadS8S4 fixed-point binaries with pergroup dtype combos.
#define QBMMV4_X2_PERGROUP 12
#define QBMMV4_X2_PERGROUP_AFULL 13
#define QBMMV4_X2_PERGROUP_BFULL 14

// DAV_RESV X2 per-group binary gate: A8 activations, INT8/INT4 NZ weights, FP32 multi-dim
// scale (AIV-side dequant route; qbmmv3 additionally keeps the UINT64 FixPipe route for
// its already-delivered capability), and INT8 (requant) or FP16 (no requant) output.
// DTYPE_Y=INT8 is the new capability; qbmmv3 keeps its FP16-only gate in
// quant_batch_matmul_v3_apt_tiling_key.h.
#if defined(__CCE_AICORE__) && defined(ORIG_DTYPE_X1) && defined(ORIG_DTYPE_X2) && defined(ORIG_DTYPE_X2_SCALE) && \
    defined(ORIG_DTYPE_Y) && defined(DT_INT8) && defined(DT_INT4) && defined(DT_FLOAT) && defined(DT_FLOAT16) &&   \
    defined(FORMAT_X2) && defined(FORMAT_FRACTAL_NZ)
#define QBMMV4_IS_X2_PERGROUP_DTYPE_TPL                                                            \
    (ORIG_DTYPE_X1 == DT_INT8 && (ORIG_DTYPE_X2 == DT_INT8 || ORIG_DTYPE_X2 == DT_INT4) &&         \
     ORIG_DTYPE_X2_SCALE == DT_FLOAT && (ORIG_DTYPE_Y == DT_INT8 || ORIG_DTYPE_Y == DT_FLOAT16) && \
     FORMAT_X2 == FORMAT_FRACTAL_NZ)
#else
#define QBMMV4_IS_X2_PERGROUP_DTYPE_TPL false
#endif

ASCENDC_TPL_ARGS_DECL(
    QuantBatchMatmulV4,
    ASCENDC_TPL_UINT_DECL(TRANS, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, QBMMV4_NOT_TRANS, QBMMV4_B_TRANS,
                          QBMMV4_A_TRANS, QBMMV4_ALL_TRANS),
    ASCENDC_TPL_UINT_DECL(QUANT_TYPE, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST, QBMMV4_QUANT_TYPE_NONE, QBMMV4_PER_TENSOR,
                          QBMMV4_PER_CHANNEL, QBMMV4_PER_GROUP, QBMMV4_MX, QBMMV4_PER_TILE, QBMMV4_INT4_ASYMMETRICAL,
                          QBMMV4_TCG),
    ASCENDC_TPL_UINT_DECL(OPTION_ATTRS, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, QBMMV4_OPTION_ATTR_NONE,
                          QBMMV4_HAS_ANTIQUANT_OFFSET),
    ASCENDC_TPL_UINT_DECL(WEIGHTNZ, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST, QBMMV4_NOT_WEIGHT_NZ, QBMMV4_IS_WEIGHT_NZ),
    ASCENDC_TPL_UINT_DECL(SCALEBNZ, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST, QBMMV4_SCALE_ND, QBMMV4_SCALE_NZ),
    ASCENDC_TPL_UINT_DECL(KERNEL_TEMPLATE_TYPE, ASCENDC_TPL_4_BW, ASCENDC_TPL_UI_LIST, QBMMV4_BASIS, QBMMV4_LUT_ASW,
                          QBMMV4_LUT_AL1FULL, QBMMV4_ANTIQUANT_VECTOR, QBMMV4_MX_BLAZE, QBMMV4_MX_BLAZE_A_FULL_LOAD,
                          QBMMV4_X2_PERGROUP, QBMMV4_X2_PERGROUP_AFULL, QBMMV4_X2_PERGROUP_BFULL), );

ASCENDC_TPL_SEL(
#if !defined(__CCE_AICORE__) || (defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202))
#if !defined(__CCE_AICORE__) || (defined(IS_MX_TYPE) || defined(IS_FP8FP4_TYPE))
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),
        ASCENDC_TPL_UINT_SEL(TRANS, ASCENDC_TPL_UI_LIST, QBMMV4_B_TRANS),
        ASCENDC_TPL_UINT_SEL(QUANT_TYPE, ASCENDC_TPL_UI_LIST, QBMMV4_MX),
        ASCENDC_TPL_UINT_SEL(OPTION_ATTRS, ASCENDC_TPL_UI_LIST, QBMMV4_OPTION_ATTR_NONE),
        ASCENDC_TPL_UINT_SEL(WEIGHTNZ, ASCENDC_TPL_UI_LIST, QBMMV4_IS_WEIGHT_NZ),
        ASCENDC_TPL_UINT_SEL(SCALEBNZ, ASCENDC_TPL_UI_LIST, QBMMV4_SCALE_ND),
        ASCENDC_TPL_UINT_SEL(KERNEL_TEMPLATE_TYPE, ASCENDC_TPL_UI_LIST, QBMMV4_MX_BLAZE, QBMMV4_MX_BLAZE_A_FULL_LOAD),
        ASCENDC_TPL_TILING_STRUCT_SEL(DequantBmm::QuantBatchMatmulV3TensorAPIWithoutBatchTilingData), ),

    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_1),
                         ASCENDC_TPL_UINT_SEL(TRANS, ASCENDC_TPL_UI_LIST, QBMMV4_NOT_TRANS),
                         ASCENDC_TPL_UINT_SEL(QUANT_TYPE, ASCENDC_TPL_UI_LIST, QBMMV4_TCG),
                         ASCENDC_TPL_UINT_SEL(OPTION_ATTRS, ASCENDC_TPL_UI_LIST, QBMMV4_OPTION_ATTR_NONE),
                         ASCENDC_TPL_UINT_SEL(WEIGHTNZ, ASCENDC_TPL_UI_LIST, QBMMV4_IS_WEIGHT_NZ),
                         ASCENDC_TPL_UINT_SEL(SCALEBNZ, ASCENDC_TPL_UI_LIST, QBMMV4_SCALE_ND),
                         ASCENDC_TPL_UINT_SEL(KERNEL_TEMPLATE_TYPE, ASCENDC_TPL_UI_LIST, QBMMV4_BASIS),
                         ASCENDC_TPL_TILING_STRUCT_SEL(qbmmv4_tiling::QuantBatchMatmulV4PerGroupTilingDataParams), ),
#endif

#if !defined(__CCE_AICORE__) || (!defined(IS_MX_TYPE) && !defined(IS_FP8FP4_TYPE))
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_1),
                         ASCENDC_TPL_UINT_SEL(TRANS, ASCENDC_TPL_UI_LIST, QBMMV4_NOT_TRANS),
                         ASCENDC_TPL_UINT_SEL(QUANT_TYPE, ASCENDC_TPL_UI_LIST, QBMMV4_PER_GROUP),
                         ASCENDC_TPL_UINT_SEL(OPTION_ATTRS, ASCENDC_TPL_UI_LIST, QBMMV4_OPTION_ATTR_NONE),
                         ASCENDC_TPL_UINT_SEL(WEIGHTNZ, ASCENDC_TPL_UI_LIST, QBMMV4_IS_WEIGHT_NZ),
                         ASCENDC_TPL_UINT_SEL(SCALEBNZ, ASCENDC_TPL_UI_LIST, QBMMV4_SCALE_ND),
                         ASCENDC_TPL_UINT_SEL(KERNEL_TEMPLATE_TYPE, ASCENDC_TPL_UI_LIST, QBMMV4_BASIS,
                                              QBMMV4_ANTIQUANT_VECTOR),
                         ASCENDC_TPL_TILING_STRUCT_SEL(qbmmv4_tiling::QuantBatchMatmulV4PerGroupTilingDataParams), ),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_1),
                         ASCENDC_TPL_UINT_SEL(TRANS, ASCENDC_TPL_UI_LIST, QBMMV4_B_TRANS),
                         ASCENDC_TPL_UINT_SEL(QUANT_TYPE, ASCENDC_TPL_UI_LIST, QBMMV4_INT4_ASYMMETRICAL),
                         ASCENDC_TPL_UINT_SEL(OPTION_ATTRS, ASCENDC_TPL_UI_LIST, QBMMV4_OPTION_ATTR_NONE),
                         ASCENDC_TPL_UINT_SEL(WEIGHTNZ, ASCENDC_TPL_UI_LIST, QBMMV4_NOT_WEIGHT_NZ),
                         ASCENDC_TPL_UINT_SEL(SCALEBNZ, ASCENDC_TPL_UI_LIST, QBMMV4_SCALE_ND),
                         ASCENDC_TPL_UINT_SEL(KERNEL_TEMPLATE_TYPE, ASCENDC_TPL_UI_LIST, QBMMV4_LUT_ASW), ),
#endif
#elif !defined(__CCE_AICORE__) || !__FIXED_POINT_ONLY_CUBE_TO_L0C__
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                         ASCENDC_TPL_UINT_SEL(TRANS, ASCENDC_TPL_UI_LIST, QBMMV4_B_TRANS),
                         ASCENDC_TPL_UINT_SEL(QUANT_TYPE, ASCENDC_TPL_UI_LIST, QBMMV4_PER_GROUP),
                         ASCENDC_TPL_UINT_SEL(OPTION_ATTRS, ASCENDC_TPL_UI_LIST, QBMMV4_OPTION_ATTR_NONE),
                         ASCENDC_TPL_UINT_SEL(WEIGHTNZ, ASCENDC_TPL_UI_LIST, QBMMV4_NOT_WEIGHT_NZ),
                         ASCENDC_TPL_UINT_SEL(SCALEBNZ, ASCENDC_TPL_UI_LIST, QBMMV4_SCALE_ND),
                         ASCENDC_TPL_UINT_SEL(KERNEL_TEMPLATE_TYPE, ASCENDC_TPL_UI_LIST, QBMMV4_BASIS),
                         ASCENDC_TPL_TILING_STRUCT_SEL(qbmmv4_tiling::QuantBatchMatmulV4TilingDataParams), ),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                         ASCENDC_TPL_UINT_SEL(TRANS, ASCENDC_TPL_UI_LIST, QBMMV4_NOT_TRANS),
                         ASCENDC_TPL_UINT_SEL(QUANT_TYPE, ASCENDC_TPL_UI_LIST, QBMMV4_PER_GROUP),
                         ASCENDC_TPL_UINT_SEL(OPTION_ATTRS, ASCENDC_TPL_UI_LIST, QBMMV4_OPTION_ATTR_NONE),
                         ASCENDC_TPL_UINT_SEL(WEIGHTNZ, ASCENDC_TPL_UI_LIST, QBMMV4_IS_WEIGHT_NZ),
                         ASCENDC_TPL_UINT_SEL(SCALEBNZ, ASCENDC_TPL_UI_LIST, QBMMV4_SCALE_ND),
                         ASCENDC_TPL_UINT_SEL(KERNEL_TEMPLATE_TYPE, ASCENDC_TPL_UI_LIST, QBMMV4_BASIS),
                         ASCENDC_TPL_TILING_STRUCT_SEL(qbmmv4_tiling::QuantBatchMatmulV4TilingDataParams), ),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                         ASCENDC_TPL_UINT_SEL(TRANS, ASCENDC_TPL_UI_LIST, QBMMV4_B_TRANS),
                         ASCENDC_TPL_UINT_SEL(QUANT_TYPE, ASCENDC_TPL_UI_LIST, QBMMV4_MX),
                         ASCENDC_TPL_UINT_SEL(OPTION_ATTRS, ASCENDC_TPL_UI_LIST, QBMMV4_OPTION_ATTR_NONE),
                         ASCENDC_TPL_UINT_SEL(WEIGHTNZ, ASCENDC_TPL_UI_LIST, QBMMV4_NOT_WEIGHT_NZ),
                         ASCENDC_TPL_UINT_SEL(SCALEBNZ, ASCENDC_TPL_UI_LIST, QBMMV4_SCALE_ND),
                         ASCENDC_TPL_UINT_SEL(KERNEL_TEMPLATE_TYPE, ASCENDC_TPL_UI_LIST, QBMMV4_BASIS),
                         ASCENDC_TPL_TILING_STRUCT_SEL(qbmmv4_tiling::QuantBatchMatmulV4WeightQuantMxSwatTilingData), ),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                         ASCENDC_TPL_UINT_SEL(TRANS, ASCENDC_TPL_UI_LIST, QBMMV4_B_TRANS),
                         ASCENDC_TPL_UINT_SEL(QUANT_TYPE, ASCENDC_TPL_UI_LIST, QBMMV4_MX),
                         ASCENDC_TPL_UINT_SEL(OPTION_ATTRS, ASCENDC_TPL_UI_LIST, QBMMV4_OPTION_ATTR_NONE),
                         ASCENDC_TPL_UINT_SEL(WEIGHTNZ, ASCENDC_TPL_UI_LIST, QBMMV4_IS_WEIGHT_NZ),
                         ASCENDC_TPL_UINT_SEL(SCALEBNZ, ASCENDC_TPL_UI_LIST, QBMMV4_SCALE_ND, QBMMV4_SCALE_NZ),
                         ASCENDC_TPL_UINT_SEL(KERNEL_TEMPLATE_TYPE, ASCENDC_TPL_UI_LIST, QBMMV4_BASIS),
                         ASCENDC_TPL_TILING_STRUCT_SEL(qbmmv4_tiling::QuantBatchMatmulV4WeightQuantMxSwatTilingData), ),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                         ASCENDC_TPL_UINT_SEL(TRANS, ASCENDC_TPL_UI_LIST, QBMMV4_NOT_TRANS, QBMMV4_B_TRANS,
                                              QBMMV4_A_TRANS, QBMMV4_ALL_TRANS),
                         ASCENDC_TPL_UINT_SEL(QUANT_TYPE, ASCENDC_TPL_UI_LIST, QBMMV4_PER_TILE),
                         ASCENDC_TPL_UINT_SEL(OPTION_ATTRS, ASCENDC_TPL_UI_LIST, QBMMV4_OPTION_ATTR_NONE),
                         ASCENDC_TPL_UINT_SEL(WEIGHTNZ, ASCENDC_TPL_UI_LIST, QBMMV4_NOT_WEIGHT_NZ),
                         ASCENDC_TPL_UINT_SEL(SCALEBNZ, ASCENDC_TPL_UI_LIST, QBMMV4_SCALE_ND),
                         ASCENDC_TPL_UINT_SEL(KERNEL_TEMPLATE_TYPE, ASCENDC_TPL_UI_LIST, QBMMV4_LUT_ASW), ),
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
                         ASCENDC_TPL_UINT_SEL(TRANS, ASCENDC_TPL_UI_LIST, QBMMV4_B_TRANS),
                         ASCENDC_TPL_UINT_SEL(QUANT_TYPE, ASCENDC_TPL_UI_LIST, QBMMV4_INT4_ASYMMETRICAL),
                         ASCENDC_TPL_UINT_SEL(OPTION_ATTRS, ASCENDC_TPL_UI_LIST, QBMMV4_OPTION_ATTR_NONE),
                         ASCENDC_TPL_UINT_SEL(WEIGHTNZ, ASCENDC_TPL_UI_LIST, QBMMV4_NOT_WEIGHT_NZ),
                         ASCENDC_TPL_UINT_SEL(SCALEBNZ, ASCENDC_TPL_UI_LIST, QBMMV4_SCALE_ND),
                         ASCENDC_TPL_UINT_SEL(KERNEL_TEMPLATE_TYPE, ASCENDC_TPL_UI_LIST, QBMMV4_LUT_ASW), ),
#endif

#if !defined(__CCE_AICORE__) || __FIXED_POINT_ONLY_CUBE_TO_L0C__
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_AIC_ONLY),
                         ASCENDC_TPL_UINT_SEL(TRANS, ASCENDC_TPL_UI_LIST, QBMMV4_NOT_TRANS),
                         ASCENDC_TPL_UINT_SEL(QUANT_TYPE, ASCENDC_TPL_UI_LIST, QBMMV4_QUANT_TYPE_NONE),
                         ASCENDC_TPL_UINT_SEL(OPTION_ATTRS, ASCENDC_TPL_UI_LIST, QBMMV4_OPTION_ATTR_NONE),
                         ASCENDC_TPL_UINT_SEL(WEIGHTNZ, ASCENDC_TPL_UI_LIST, QBMMV4_IS_WEIGHT_NZ),
                         ASCENDC_TPL_UINT_SEL(SCALEBNZ, ASCENDC_TPL_UI_LIST, QBMMV4_SCALE_ND),
                         ASCENDC_TPL_UINT_SEL(KERNEL_TEMPLATE_TYPE, ASCENDC_TPL_UI_LIST, QBMMV4_LUT_ASW,
                                              QBMMV4_LUT_AL1FULL)),
#endif
// The defined() guard precedes the __FIXED_POINT_ONLY_CUBE_TO_L0C__ evaluation (C14·6):
// an undefined identifier evaluates to 0 in #if, silently disabling the whole guard on
// builds that do not define the platform macro - aligned with the other two tilingleys.
#if !defined(__CCE_AICORE__) || \
    (defined(__FIXED_POINT_ONLY_CUBE_TO_L0C__) && __FIXED_POINT_ONLY_CUBE_TO_L0C__ && QBMMV4_IS_X2_PERGROUP_DTYPE_TPL)
    // DAV_RESV X2 per-group CMCT: coupled 1 AIC + 1 AIV kernel (same ration as qbmmv3 pergroup),
    // host-selected streaming / A-resident / B-resident K windows; y may be INT8 (requant)
    // or FP16 (requant disabled). transA is always false; transB is either way, matching
    // the qbmmv3 pergroup template.
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_1),
                         ASCENDC_TPL_UINT_SEL(TRANS, ASCENDC_TPL_UI_LIST, QBMMV4_NOT_TRANS, QBMMV4_B_TRANS),
                         ASCENDC_TPL_UINT_SEL(QUANT_TYPE, ASCENDC_TPL_UI_LIST, QBMMV4_QUANT_TYPE_NONE),
                         ASCENDC_TPL_UINT_SEL(OPTION_ATTRS, ASCENDC_TPL_UI_LIST, QBMMV4_OPTION_ATTR_NONE),
                         ASCENDC_TPL_UINT_SEL(WEIGHTNZ, ASCENDC_TPL_UI_LIST, QBMMV4_IS_WEIGHT_NZ),
                         ASCENDC_TPL_UINT_SEL(SCALEBNZ, ASCENDC_TPL_UI_LIST, QBMMV4_SCALE_ND),
                         ASCENDC_TPL_UINT_SEL(KERNEL_TEMPLATE_TYPE, ASCENDC_TPL_UI_LIST, QBMMV4_X2_PERGROUP,
                                              QBMMV4_X2_PERGROUP_AFULL, QBMMV4_X2_PERGROUP_BFULL)),
#endif
);
