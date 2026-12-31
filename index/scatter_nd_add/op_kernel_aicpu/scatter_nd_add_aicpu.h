/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AICPU_KERNELS_NORMALIZED_SCATTER_ND_ADD_AICPU_H_
#define AICPU_KERNELS_NORMALIZED_SCATTER_ND_ADD_AICPU_H_

#include <memory>

#include "cpu_kernel.h"
#include "cpu_types.h"

namespace aicpu {
class ScatterNdAddCpuKernel : public CpuKernel {
public:
    ScatterNdAddCpuKernel() = default;
    ~ScatterNdAddCpuKernel() override = default;
    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    uint32_t ParamsCheck(const CpuKernelContext& ctx, const TensorShape& shape_var, const TensorShape& shape_indices,
                         const TensorShape& shape_updates);
    template <typename T, typename TI>
    uint32_t DoCompute(const CpuKernelContext& ctx);
};
} // namespace aicpu

#endif // AICPU_KERNELS_NORMALIZED_SCATTER_ND_ADD_AICPU_H_
