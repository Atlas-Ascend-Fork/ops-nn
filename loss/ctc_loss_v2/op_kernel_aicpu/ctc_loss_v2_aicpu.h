/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#ifndef AICPU_KERNELS_NORMALIZED_CTC_LOSS_V2_H_
#define AICPU_KERNELS_NORMALIZED_CTC_LOSS_V2_H_

#include <algorithm>
#include <cmath>
#include <string>

#include "cpu_kernel.h"
#include "cpu_kernel_utils.h"
#include "cpu_types.h"
#include "log.h"
#include "status.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"

namespace aicpu {
class CTCLossV2CpuKernel : public CpuKernel {
public:
    CTCLossV2CpuKernel() = default;
    ~CTCLossV2CpuKernel() override = default;

protected:
    uint32_t Compute(CpuKernelContext& ctx) override;

private:
    uint32_t ParamCheck(CpuKernelContext& ctx);
    template <typename scalar_t, typename target_t>
    uint32_t LaunchCompute(CpuKernelContext& ctx);
    template <typename scalar_t, typename target_t>
    uint32_t ComputeLoss(CpuKernelContext& ctx, const std::vector<int64_t>& tg_batch_offsets,
                         int64_t max_target_length);
    int64_t batch_size_ = 0;
    int64_t num_labels_ = 0;

    int64_t blank_ = 0;
    std::string reduction_ = "mean";
    bool zero_infinity_ = false;
};
} // namespace aicpu
#endif
