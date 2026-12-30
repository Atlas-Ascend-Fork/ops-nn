/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

// quant_conv2d op_kernel UT: covers the null-workspace early return
// (quant_conv2d.cpp:42), the only missed line in that kernel entry.
#include <iostream>
#include <vector>
#include <numeric>
#include <functional>
#include "gtest/gtest.h"
#include "tikicpulib.h"
#include "version/asc_devkit_version.h"
#include "quant_conv2d_tiling_def.h"

#ifndef CONV_KERNEL
#include "quant_conv2d/quant_conv2d.cpp"
#define CONV_KERNEL
#endif

class QuantConv2DKernelExtraTest : public testing::Test {
protected:
    static void SetUpTestCase() {}
    static void TearDownTestCase() {}
};

TEST_F(QuantConv2DKernelExtraTest, quant_conv2d_extra_null_workspace)
{
    AscendC::SetKernelMode(KernelMode::MIX_MODE);
    auto quant_conv2dv2_func = [](GM_ADDR x, GM_ADDR filter, GM_ADDR scale, GM_ADDR bias, GM_ADDR offset_w, GM_ADDR y,
                                  GM_ADDR workspace, GM_ADDR tiling) {
        ::quant_conv2d<0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0>(x, filter, scale, bias, offset_w, y, workspace,
                                                                    tiling);
    };
    // The kernel returns before touching any argument when workspace is null.
    ICPU_RUN_KF(quant_conv2dv2_func, 1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
}
