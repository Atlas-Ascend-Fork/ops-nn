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
 * \file inplace_index_add_aicpu.h
 * \brief
 */
#ifndef OPS_NN_INDEX_INPLACE_INDEX_ADD_OP_KERNEL_AICPU_H_
#define OPS_NN_INDEX_INPLACE_INDEX_ADD_OP_KERNEL_AICPU_H_

#include "algorithm"
#include "cpu_kernel.h"
#include "map"
#include "vector"

namespace aicpu {
class InplaceIndexAddCpuKernel : public CpuKernel {
public:
    InplaceIndexAddCpuKernel() = default;
    ~InplaceIndexAddCpuKernel() = default;
    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    uint32_t InplaceIndexAddParamCheck(CpuKernelContext& ctx);
    template <typename T, typename U>
    uint32_t InplaceIndexAddCompute(CpuKernelContext& ctx);
    template <typename U>
    uint32_t InplaceIndexAddComputeBool(CpuKernelContext& ctx);
    template <typename T, typename U>
    uint32_t SpecialCompute(CpuKernelContext& ctx, std::vector<int64_t> ind, int64_t start, int64_t end);
    template <typename U>
    uint32_t SpecialComputeBool(CpuKernelContext& ctx, std::vector<int64_t> ind, int64_t start, int64_t end);
    uint32_t DoCompute(std::vector<int64_t>& pos, std::vector<int64_t>& strides, int64_t k, int32_t in);
    uint32_t Select(Tensor* tensor, int32_t dim, int32_t index, std::vector<int64_t>& pos);
    uint32_t Stride(Tensor* tensor, std::vector<int64_t>& strides);
    template <typename U>
    uint32_t Index(CpuKernelContext& ctx, std::vector<int64_t>& x1, std::vector<int64_t>& x2);
};
} // namespace aicpu
#endif // OPS_NN_INDEX_INPLACE_INDEX_ADD_OP_KERNEL_AICPU_H_
