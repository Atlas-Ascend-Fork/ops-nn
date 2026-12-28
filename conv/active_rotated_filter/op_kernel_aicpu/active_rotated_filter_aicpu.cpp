/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include "active_rotated_filter_aicpu.h"
#include "cpu_kernel_utils.h"
#include "utils/kernel_util.h"
#include "active_rotated_filter_common.h"
namespace aicpu {
namespace {
constexpr const char* ACTIVE_ROTATED_FILTER = "ActiveRotatedFilter";
} // namespace
uint32_t ActiveRotatedFilterCpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, rotated_filter::INPUT_COUNT, rotated_filter::OUTPUT_COUNT),
                        "ActiveRotatedFilter expects two inputs and one output.");
    switch (ctx.Input(rotated_filter::INDICES_INPUT)->GetDataType()) {
        case DT_INT32:
            return rotated_filter::Dispatch<false, int32_t>(ctx);
        case DT_INT64:
            return rotated_filter::Dispatch<false, int64_t>(ctx);
        default:
            KERNEL_LOG_ERROR("Indices must be INT32 or INT64.");
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

REGISTER_CPU_KERNEL(ACTIVE_ROTATED_FILTER, ActiveRotatedFilterCpuKernel);
} // namespace aicpu
