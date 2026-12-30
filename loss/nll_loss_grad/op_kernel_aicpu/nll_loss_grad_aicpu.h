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
 * \file nllloss_grad.h
 * \brief
 */
#ifndef AICPU_KERNELS_NORMALIZED_NLLLOSS_Grad_H_
#define AICPU_KERNELS_NORMALIZED_NLLLOSS_Grad_H_

#include "cpu_kernel.h"

namespace aicpu {
class NLLLossGradCpuKernel : public CpuKernel {
public:
    ~NLLLossGradCpuKernel() = default;

protected:
    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    template <typename T>
    uint32_t NLLLossGradCheck1(CpuKernelContext& ctx);

    uint32_t NLLLossGradCheck2(CpuKernelContext& ctx);

    template <typename T>
    uint32_t NLLLossGradCompute(CpuKernelContext& ctx);

    template <typename T>
    uint32_t NLLLossGradComputeSizeOne(CpuKernelContext& ctx);
};
} // namespace aicpu
#endif
