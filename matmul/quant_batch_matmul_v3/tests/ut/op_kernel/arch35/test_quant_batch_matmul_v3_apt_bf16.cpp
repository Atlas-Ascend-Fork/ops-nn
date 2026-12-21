/**
 * Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#define DTYPE_X1 int8_t
#define DTYPE_X2 int8_t
#define ORIG_DTYPE_X1 DT_INT8
#define ORIG_DTYPE_X2 DT_INT8
#define DTYPE_Y bfloat16_t
#define ORIG_DTYPE_Y DT_BF16
#define DTYPE_SCALE uint64_t
#define ORIG_DTYPE_SCALE DT_UINT64
#define __CCE_AICORE__ 310
#include "../test_quant_batch_matmul_v3_utils.h"
#include "arch35/quant_batch_matmul_v3_tiling_data.h"

TEST(QBMMV3_dav3510, Int8ToBf16)
{
    const auto params = QuantBatchMatmulV3TestUtils::GetParams("Dav3510", "BF16_FLOW");
    ASSERT_FALSE(params.empty());
    AscendC::SetKernelMode(KernelMode::AIC_MODE);
    for (const auto& param : params) {
        SCOPED_TRACE(param.caseName);
        QuantBatchMatmulV3TestUtils::TestOneParamCaseDav3510<DTYPE_Y>(param, s_funcMapApt);
    }
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
}
