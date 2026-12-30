/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AICPU_KERNELS_NORMALIZED_RNNT_LOSS_H
#define AICPU_KERNELS_NORMALIZED_RNNT_LOSS_H

#include "cpu_kernel.h"

namespace aicpu {
class CpuRNNT_index {
public:
    CpuRNNT_index(int U, int maxU, int minibatch, int alphabet_size)
        : U(U), maxU(maxU), minibatch(minibatch), alphabet_size(alphabet_size) {};
    int operator()(int t, int u) { return t * U + u; };
    int operator()(int t, int u, int v) { return (t * maxU + u) * alphabet_size + v; };

private:
    int U;
    int maxU;
    int minibatch;
    int alphabet_size;
};

class RNNTLossCpuKernel : public CpuKernel {
public:
    RNNTLossCpuKernel() = default;
    ~RNNTLossCpuKernel() override = default;

    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    static uint32_t RNNTLossParamCheck(const CpuKernelContext& ctx);

    template <typename ProbT>
    ProbT ComputeAlphas(const ProbT* const log_probs, int T, int U, ProbT* alphas, CpuRNNT_index idx);
    template <typename ProbT>
    ProbT ComputeBatas(const ProbT* const log_probs, int T, int U, ProbT* betas, CpuRNNT_index idx);

    template <typename ProbT>
    uint32_t RNNTLossCompute(const CpuKernelContext& ctx);
};
} // namespace aicpu
#endif
