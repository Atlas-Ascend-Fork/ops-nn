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
 * \file quant_matmul_activation_quant_tiling_key.h
 * \brief Compile-time transpose, batch, full-load and epilogue keys. Weight layout follows FORMAT_X2.
 */
#pragma once

#if defined(__CCE_AICORE__)
#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif
#endif

#include "ascendc/host_api/tiling/template_argument.h"

namespace QuantMatmulActivationQuantArch35TilingKey {

// Batch broadcasting is omitted when both inputs contain a single matrix.
#define TPL_WITH_BATCH 0
#define TPL_WITHOUT_BATCH 1

// Full-load modes match Blaze::Gemm's NONE_FULL_LOAD_MODE and A_FULL_LOAD_MODE.
#define TPL_NO_FULLLOAD 0
#define TPL_A_FULLLOAD 1

// Activation and MX quantization epilogues.
#define TPL_EPILOGUE_GELU 0
#define TPL_EPILOGUE_SWIGLU 1
#define TPL_EPILOGUE_SILU 2
#define TPL_EPILOGUE_SIGMOID_MUL 3

#if defined(__NPU_ARCH__) && __NPU_ARCH__ == 9201
#define QMMAQ_TASK_TYPE ASCENDC_TPL_MIX_AIC_1_1
#else
#define QMMAQ_TASK_TYPE ASCENDC_TPL_MIX_AIC_1_2
#endif

#if defined(FORMAT_X2) && defined(FORMAT_FRACTAL_NZ) && FORMAT_X2 == FORMAT_FRACTAL_NZ
#define QMMAQ_X2_IS_NZ 1
#else
#define QMMAQ_X2_IS_NZ 0
#endif

// SwiGLU, SiLU and SigmoidMul share FP8 dtype/layout support; host tiling validates inputs.
#if defined(ORIG_DTYPE_X1) && defined(ORIG_DTYPE_X2) && defined(ORIG_DTYPE_Y) && defined(DT_FLOAT8_E4M3FN) && \
    defined(DT_FLOAT8_E5M2) && defined(FORMAT_X2) && defined(FORMAT_ND)
#define QMMAQ_FP8_ACTIVATION_TEMPLATE_SUPPORTED                                \
    ((ORIG_DTYPE_X1 == DT_FLOAT8_E4M3FN || ORIG_DTYPE_X1 == DT_FLOAT8_E5M2) && \
     (ORIG_DTYPE_X2 == DT_FLOAT8_E4M3FN || ORIG_DTYPE_X2 == DT_FLOAT8_E5M2) && \
     (ORIG_DTYPE_Y == DT_FLOAT8_E4M3FN || ORIG_DTYPE_Y == DT_FLOAT8_E5M2) &&   \
     (FORMAT_X2 == FORMAT_ND || (QMMAQ_X2_IS_NZ && ORIG_DTYPE_X2 == DT_FLOAT8_E4M3FN)))
#else
#define QMMAQ_FP8_ACTIVATION_TEMPLATE_SUPPORTED 0
#endif

ASCENDC_TPL_ARGS_DECL(
    QuantMatmulActivationQuant, ASCENDC_TPL_UINT_DECL(ATRANS, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, 0, 1),
    ASCENDC_TPL_UINT_DECL(BTRANS, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, 0, 1),
    ASCENDC_TPL_UINT_DECL(BATCHMODE, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, TPL_WITH_BATCH, TPL_WITHOUT_BATCH),
    ASCENDC_TPL_UINT_DECL(FULLLOADMODE, ASCENDC_TPL_1_BW, ASCENDC_TPL_UI_LIST, TPL_NO_FULLLOAD, TPL_A_FULLLOAD),
    ASCENDC_TPL_UINT_DECL(EPILOGUETYPE, ASCENDC_TPL_2_BW, ASCENDC_TPL_UI_LIST, TPL_EPILOGUE_GELU, TPL_EPILOGUE_SWIGLU,
                          TPL_EPILOGUE_SILU, TPL_EPILOGUE_SIGMOID_MUL));

#define QMMAQ_SEL(atrans, batchMode, fullLoadMode, ...)                                         \
    ASCENDC_TPL_ARGS_SEL(ASCENDC_TPL_KERNEL_TYPE_SEL(QMMAQ_TASK_TYPE),                          \
                         ASCENDC_TPL_UINT_SEL(ATRANS, ASCENDC_TPL_UI_LIST, atrans),             \
                         ASCENDC_TPL_UINT_SEL(BTRANS, ASCENDC_TPL_UI_LIST, 0, 1),               \
                         ASCENDC_TPL_UINT_SEL(BATCHMODE, ASCENDC_TPL_UI_LIST, batchMode),       \
                         ASCENDC_TPL_UINT_SEL(FULLLOADMODE, ASCENDC_TPL_UI_LIST, fullLoadMode), \
                         ASCENDC_TPL_UINT_SEL(EPILOGUETYPE, ASCENDC_TPL_UI_LIST, __VA_ARGS__))

#define QMMAQ_ATRANS_MODES 0, 1
#define QMMAQ_FULLLOAD_MODES TPL_NO_FULLLOAD, TPL_A_FULLLOAD

// With NZ weights, only FP8 GELU supports a transposed x1.
#if QMMAQ_X2_IS_NZ
#define QMMAQ_NON_GELU_ATRANS 0
#else
#define QMMAQ_NON_GELU_ATRANS QMMAQ_ATRANS_MODES
#endif

#if QMMAQ_X2_IS_NZ && defined(ORIG_DTYPE_X1) && defined(ORIG_DTYPE_X2) && defined(DT_FLOAT4_E2M1) && \
    ORIG_DTYPE_X1 == DT_FLOAT4_E2M1 && ORIG_DTYPE_X2 == DT_FLOAT4_E2M1
#define QMMAQ_GELU_ATRANS 0
#else
#define QMMAQ_GELU_ATRANS QMMAQ_ATRANS_MODES
#endif

ASCENDC_TPL_SEL(
// Template preprocessing can supply dtypes without __CCE_AICORE__. Host debug builds have no input dtypes.
#if QMMAQ_FP8_ACTIVATION_TEMPLATE_SUPPORTED || (!defined(__CCE_AICORE__) && !defined(ORIG_DTYPE_X1))
    // A full load requires batchC == 1. SigmoidMul requires 2-D inputs.
    QMMAQ_SEL(QMMAQ_NON_GELU_ATRANS, TPL_WITH_BATCH, TPL_NO_FULLLOAD, TPL_EPILOGUE_SWIGLU, TPL_EPILOGUE_SILU),
    QMMAQ_SEL(QMMAQ_NON_GELU_ATRANS, TPL_WITHOUT_BATCH, QMMAQ_FULLLOAD_MODES, TPL_EPILOGUE_SWIGLU, TPL_EPILOGUE_SILU,
              TPL_EPILOGUE_SIGMOID_MUL),
#endif
    QMMAQ_SEL(QMMAQ_GELU_ATRANS, TPL_WITH_BATCH, TPL_NO_FULLLOAD, TPL_EPILOGUE_GELU),
    QMMAQ_SEL(QMMAQ_GELU_ATRANS, TPL_WITHOUT_BATCH, QMMAQ_FULLLOAD_MODES, TPL_EPILOGUE_GELU));

#undef QMMAQ_GELU_ATRANS
#undef QMMAQ_NON_GELU_ATRANS
#undef QMMAQ_FULLLOAD_MODES
#undef QMMAQ_ATRANS_MODES
#undef QMMAQ_SEL
#undef QMMAQ_FP8_ACTIVATION_TEMPLATE_SUPPORTED
#undef QMMAQ_X2_IS_NZ
#undef QMMAQ_TASK_TYPE
} // namespace QuantMatmulActivationQuantArch35TilingKey
