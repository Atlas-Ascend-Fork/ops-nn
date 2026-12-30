/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AICPU_KERNELS_NORMALIZED_AVG_POOL_V2_H
#define AICPU_KERNELS_NORMALIZED_AVG_POOL_V2_H

#include "cpu_kernel.h"

namespace aicpu {
class AvgPoolV2CpuKernel : public CpuKernel {
public:
    AvgPoolV2CpuKernel() = default;
    ~AvgPoolV2CpuKernel() = default;

protected:
    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    uint32_t CheckParam(CpuKernelContext& ctx);
    template <typename T>
    uint32_t AvgPoolV2Compute(CpuKernelContext& ctx);
};
} // namespace aicpu
#endif // AICPU_KERNELS_NORMALIZED_AVG_POOLV2_H
