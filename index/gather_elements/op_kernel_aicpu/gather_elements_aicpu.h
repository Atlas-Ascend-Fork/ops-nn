/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef OPS_NN_INDEX_GATHER_ELEMENTS_OP_KERNEL_AICPU_GATHER_ELEMENTS_AICPU_H_
#define OPS_NN_INDEX_GATHER_ELEMENTS_OP_KERNEL_AICPU_GATHER_ELEMENTS_AICPU_H_

#include <cstdint>
#include <vector>

#include "cpu_kernel.h"

namespace aicpu {
class GatherElementsCpuKernel : public CpuKernel {
public:
    GatherElementsCpuKernel() = default;
    ~GatherElementsCpuKernel() override = default;
    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    uint32_t ValidateInputShapes(const CpuKernelContext& ctx, int64_t axis) const;
    uint32_t CoreProcess(DataType indices_data_type, DataType input_data_type, DataType output_data_type,
                         CpuKernelContext& ctx, int64_t axis) const;

    template <typename IndexType>
    uint32_t DispatchByInputType(DataType input_data_type, CpuKernelContext& ctx, int64_t axis) const;

    template <typename T, typename S>
    uint32_t CoreImpl(CpuKernelContext& ctx, int64_t axis) const;
};
} // namespace aicpu

#endif // OPS_NN_INDEX_GATHER_ELEMENTS_OP_KERNEL_AICPU_GATHER_ELEMENTS_AICPU_H_
