/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software; you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file test_situ_glu_group_quant_hif4_fp16.cpp
 * \brief Kernel UT (smoke) of the hifloat4 quantization path of SituGluGroupQuant with a
 *        float16 input. On this path the activation result is bfloat16 whatever the input type,
 *        so the float16 input is the case that differs from the e4m3fn kernel. ascend960dt / ascend960pr;
 *        empty on other SoCs.
 */

#include <cstdint>
#include <cstdlib>
#include "gtest/gtest.h"

#if (__NPU_ARCH__ == 9201) || (__NPU_ARCH__ == 9202)

#include "tikicpulib.h"
#include "situ_glu_group_quant_tiling_def.h"

// the kernel entry is compiled once per test file; DTYPE_X must be set before it is included
#undef DTYPE_X
#define DTYPE_X half

#ifdef __CCE_KT_TEST__
#include "../../../op_kernel/situ_glu_group_quant.cpp"
#endif

#include "situ_glu_group_quant_hif4_ut.h"

using namespace situ_glu_hif4_ut;

class SituGluGroupQuantHiF4KernelFp16Test : public testing::Test {
protected:
    static void SetUpTestCase() { std::cout << "SituGluGroupQuantHiF4KernelFp16Test SetUp" << std::endl; }
    static void TearDownTestCase() { std::cout << "SituGluGroupQuantHiF4KernelFp16Test TearDown" << std::endl; }
};

// whole row in one UB load, no optional input, activate_left = false, linear_beta disabled
TEST_F(SituGluGroupQuantHiF4KernelFp16Test, test_hif4_fp16_basic)
{
    RunHiF4Kernel<false, false, false, true>(8, 512, 512, 1.0f, 0.0f);
}

// weight, group_index, activate_left and linear_beta all engaged
TEST_F(SituGluGroupQuantHiF4KernelFp16Test, test_hif4_fp16_weight_group_index_activate_left_linear_beta)
{
    RunHiF4Kernel<true, true, true, false>(8, 512, 512, 1.5f, 2.0f);
}

// EPR larger than one UB load: the row is split into two column chunks
TEST_F(SituGluGroupQuantHiF4KernelFp16Test, test_hif4_fp16_row_split_by_column_chunks)
{
    RunHiF4Kernel<false, false, false, true>(4, 1024, 512, 1.0f, 0.0f);
}

#endif // (__NPU_ARCH__ == 9201)
