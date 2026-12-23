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
 * \file inplace_gemm_symm.cpp
 * \brief InplaceGemmSymm kernel entry: C_out = alpha * (A_sym @ B) + beta * C, Blaze triangle-fetch assembly.
 */

#if ASC_DEVKIT_MAJOR >= 9
#include "kernel_basic_intf.h"
#else
#include "kernel_operator.h"
#endif

#include "inplace_gemm_symm_tiling_key.h"
#include "inplace_gemm_symm_basic.h"

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 9201 || __NPU_ARCH__ == 9202)
#define GEMM_SYMM_KERNEL_TYPE_MIX_AIC KERNEL_TYPE_MIX_AIC_1_1
#else
#define GEMM_SYMM_KERNEL_TYPE_MIX_AIC KERNEL_TYPE_MIX_AIC_1_2
#endif

template <int TPL_API_LEVEL, bool TPL_TRANS_A, bool TPL_TRANS_B, int TPL_FILL_MODE, int TPL_SIDE>
__global__ __aicore__ void inplace_gemm_symm(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR y, GM_ADDR workspace,
                                             GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(GemmSymmTilingData);
    KERNEL_TASK_TYPE_DEFAULT(GEMM_SYMM_KERNEL_TYPE_MIX_AIC);
    AscendC::InitSocState();
    GET_TILING_DATA_WITH_STRUCT(GemmSymmTilingData, td, tiling);
    (void)TPL_API_LEVEL;
    GemmSymmBlazeAdvanced::GemmSymmBlazeKernel<DTYPE_A, DTYPE_A, DTYPE_A, TPL_FILL_MODE, TPL_TRANS_A, TPL_TRANS_B,
                                               TPL_SIDE>(a, b, c, y, workspace, td);
}
