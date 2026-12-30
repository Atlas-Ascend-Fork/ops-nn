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
 * \file nllloss.cc
 * \brief
 */
#include "nll_loss_grad_aicpu.h"
#include "aicpu/nn_aicpu_register.h"
#include <securec.h>
#include <limits>
#include <cmath>
#include <numeric>
#include <iostream>
#include "cpu_kernel_utils.h"
#include "utils/kernel_util.h"

namespace {
constexpr uint32_t kYGradInputIndex = 1;
constexpr uint32_t kTargetInputIndex = 2;
constexpr uint32_t kWeightInputIndex = 3;
constexpr uint32_t kTotalWeightInputIndex = 4;

constexpr uint32_t kOutputNum = 1;
constexpr uint32_t kInputNum = 5;
const char* kNLLLossGrad = "NLLLossGrad";
} // namespace

namespace aicpu {
uint32_t NLLLossGradCpuKernel::Compute(CpuKernelContext& ctx)
{
    // check params
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kInputNum, kOutputNum), "NLLLossGrad check input and output number failed.");

    KERNEL_HANDLE_ERROR(NLLLossGradCheck2(ctx), "NLLLossGrad check input shape failed.");
    auto data_type = ctx.Input(kTargetInputIndex)->GetDataType();
    switch (data_type) {
        case DT_INT32:
            KERNEL_HANDLE_ERROR(NLLLossGradCheck1<int32_t>(ctx), "NLLLossGrad check params failed.");
            return NLLLossGradCompute<int32_t>(ctx);
        case DT_INT64:
            KERNEL_HANDLE_ERROR(NLLLossGradCheck1<int64_t>(ctx), "NLLLossGrad check params failed.");
            return NLLLossGradCompute<int64_t>(ctx);
        default:
            KERNEL_LOG_ERROR("NLLLossGrad kernel target data type [%s] not support.", DTypeStr(data_type).c_str());
            return KERNEL_STATUS_PARAM_INVALID;
    }
}

template <typename T>
uint32_t NLLLossGradCpuKernel::NLLLossGradCheck1(CpuKernelContext& ctx)
{
    KERNEL_CHECK_FALSE(
        ctx.Input(0)->GetDataType() == DT_FLOAT && ctx.Input(kYGradInputIndex)->GetDataType() == DT_FLOAT &&
            ctx.Input(kWeightInputIndex)->GetDataType() == DT_FLOAT,
        KERNEL_STATUS_PARAM_INVALID, "NLLLossGrad requires float32 data, weights and upstream gradients.");
    const auto inputShape = ctx.Input(0)->GetTensorShape()->GetDimSizes();
    const auto* targets = static_cast<const T*>(ctx.Input(kTargetInputIndex)->GetData());
    const auto targetCount = ctx.Input(kTargetInputIndex)->NumElements();
    const auto* ignore = ctx.GetAttr("ignore_index");
    const auto ignoreIndex = ignore == nullptr ? -100 : ignore->GetInt();
    for (int64_t i = 0; i < targetCount; ++i) {
        const bool ignored = targets[i] == ignoreIndex;
        KERNEL_CHECK_FALSE(ignored || (targets[i] >= 0 && targets[i] < inputShape.back()), KERNEL_STATUS_PARAM_INVALID,
                           "NLLLossGrad target is out of range.");
    }

    AttrValue* Attr_red = ctx.GetAttr("reduction");
    if (Attr_red != nullptr) {
        std::string reduction = Attr_red->GetString();
        KERNEL_CHECK_FALSE((reduction == "sum" || reduction == "none" || reduction == "mean"),
                           KERNEL_STATUS_PARAM_INVALID,
                           "reduction should choose from 'sum', 'none' and 'mean', but get [%s].", reduction.c_str())
    }
    return KERNEL_STATUS_OK;
}

uint32_t NLLLossGradCpuKernel::NLLLossGradCheck2(CpuKernelContext& ctx)
{
    constexpr int DIM = 2;
    const auto shape_x = ctx.Input(0)->GetTensorShape()->GetDimSizes();
    KERNEL_CHECK_FALSE(!shape_x.empty() && shape_x.size() <= DIM, KERNEL_STATUS_PARAM_INVALID,
                       "NLLLossGrad input tensor must be 1D or 2D.");
    const auto n_classes = shape_x.back();
    KERNEL_CHECK_FALSE(n_classes > 0, KERNEL_STATUS_PARAM_INVALID, "NLLLossGrad invalid class count.");
    const auto dim_y_grad = ctx.Input(kYGradInputIndex)->GetTensorShape()->GetDims();
    const auto dim_target = ctx.Input(kTargetInputIndex)->GetTensorShape()->GetDims();
    const auto num_y_grad = ctx.Input(kYGradInputIndex)->NumElements();
    const auto num_target = ctx.Input(kTargetInputIndex)->NumElements();
    const auto num_w = ctx.Input(kWeightInputIndex)->NumElements();
    const auto num_total_w = ctx.Input(kTotalWeightInputIndex)->NumElements();
    const auto* attr = ctx.GetAttr("reduction");
    const std::string reduction = attr == nullptr ? "mean" : attr->GetString();
    KERNEL_CHECK_FALSE(dim_target <= 1 && num_target == (shape_x.size() == 1 ? 1 : shape_x[0]),
                       KERNEL_STATUS_PARAM_INVALID, "NLLLossGrad target shape does not match the input.");
    KERNEL_CHECK_FALSE((num_total_w == 1), KERNEL_STATUS_PARAM_INVALID,
                       "Expected a single element total_weight tensor, but got: %ld.", num_total_w);
    KERNEL_CHECK_FALSE((num_w == n_classes), KERNEL_STATUS_PARAM_INVALID,
                       "weight tensor should be defined either for all %ld classes or no classes, but got weight "
                       "tensor of shape: %ld.",
                       n_classes, num_w);
    if (reduction == "none" && shape_x.size() == DIM) {
        KERNEL_CHECK_FALSE((dim_y_grad == 1 && num_y_grad == shape_x[0]), KERNEL_STATUS_PARAM_INVALID,
                           "size mismatch: grad_y dim0 and batchsize should be the same.");
    } else {
        KERNEL_CHECK_FALSE((dim_y_grad <= 1 && num_y_grad == 1), KERNEL_STATUS_PARAM_INVALID,
                           "Expected a single element grad_output tensor, but got: %ld.", num_y_grad);
    }
    return KERNEL_STATUS_OK;
}

template <typename T>
uint32_t NLLLossGradCpuKernel::NLLLossGradComputeSizeOne(CpuKernelContext& ctx)
{
    constexpr int ADULT_AGE = 4;
    std::vector<int64_t> shape_x = ctx.Input(0)->GetTensorShape()->GetDimSizes();
    int64_t x_dim = shape_x.size();
    int64_t n_class = ctx.Input(0)->GetTensorShape()->GetDimSize(x_dim - 1);
    int64_t batch_size = ctx.Input(0)->GetTensorShape()->GetDimSize(0);
    auto input_target = reinterpret_cast<T*>(ctx.Input(kTargetInputIndex)->GetData());
    auto input_weight = reinterpret_cast<float*>(ctx.Input(kWeightInputIndex)->GetData());
    auto input_y_grad = reinterpret_cast<float*>(ctx.Input(kYGradInputIndex)->GetData());
    auto x_grad = reinterpret_cast<float*>(ctx.Output(0)->GetData());
    int64_t min_core_num = 1;
    int64_t max_core_num = std::max(min_core_num, (int64_t)aicpu::CpuKernelUtils::GetCPUNum(ctx));
    AttrValue* Attr_ign = ctx.GetAttr("ignore_index");
    const int64_t ignore_index = (Attr_ign == nullptr) ? -100 : Attr_ign->GetInt();

    auto none_dim_two_grad = [&](size_t start, size_t end) {
        int64_t i = start / n_class;
        int64_t j = end / n_class;
        int64_t once_compute_thread_size = j - i;
        for (int64_t m = 0; m < once_compute_thread_size; m++) {
            auto cur_target = input_target[i + m];
            if (cur_target == ignore_index) {
                continue;
            }
            x_grad[(i + m) * n_class + cur_target] = -input_weight[cur_target] * input_y_grad[i + m];
        }
    };

    return CpuKernelUtils::ParallelFor(ctx, ctx.Input(0)->NumElements(),
                                       n_class * ADULT_AGE * (batch_size / max_core_num + 1), none_dim_two_grad);
}

template <typename T>
uint32_t NLLLossGradCpuKernel::NLLLossGradCompute(CpuKernelContext& ctx)
{
    constexpr int DIM = 2;
    constexpr int ADULT_AGE = 4;
    std::vector<int64_t> shape_x = ctx.Input(0)->GetTensorShape()->GetDimSizes();
    int64_t x_dim = shape_x.size();
    int64_t n_class = ctx.Input(0)->GetTensorShape()->GetDimSize(x_dim - 1);
    int64_t batch_size = ctx.Input(0)->GetTensorShape()->GetDimSize(0);
    auto input_y_grad = reinterpret_cast<float*>(ctx.Input(kYGradInputIndex)->GetData());
    auto input_target = reinterpret_cast<T*>(ctx.Input(kTargetInputIndex)->GetData());
    auto input_weight = reinterpret_cast<float*>(ctx.Input(kWeightInputIndex)->GetData());
    auto input_total_weight = reinterpret_cast<float*>(ctx.Input(kTotalWeightInputIndex)->GetData());
    auto x_grad = reinterpret_cast<float*>(ctx.Output(0)->GetData());
    auto length = ctx.Output(0)->NumElements();
    if (length == 0) {
        return KERNEL_STATUS_OK;
    }
    const auto bytes = length * sizeof(*x_grad);
    KERNEL_CHECK_FALSE(memset_s(x_grad, bytes, 0, bytes) == EOK, KERNEL_STATUS_INNER_ERROR,
                       "NLLLossGrad failed to clear the output.");

    AttrValue* Attr_red = ctx.GetAttr("reduction");
    std::string reduction = (Attr_red == nullptr) ? "mean" : Attr_red->GetString();
    AttrValue* Attr_ign = ctx.GetAttr("ignore_index");
    const int64_t ignore_index = (Attr_ign == nullptr) ? -100 : Attr_ign->GetInt();

    if (reduction == "none" && x_dim == DIM) {
        return NLLLossGradComputeSizeOne<T>(ctx);
    }

    float grad = -input_y_grad[0];
    if (reduction == "mean") {
        const auto totalWeight = input_total_weight[0];
        if (totalWeight != 0.0F) {
            grad /= totalWeight;
        } else if (grad == 0.0F || std::isnan(grad)) {
            grad = std::numeric_limits<float>::quiet_NaN();
        } else {
            const bool negative = std::signbit(grad) != std::signbit(totalWeight);
            grad = negative ? -std::numeric_limits<float>::infinity() : std::numeric_limits<float>::infinity();
        }
    }

    if (x_dim == 1) {
        const auto t = input_target[0];
        if (t != ignore_index) {
            x_grad[t] = input_weight[t] * grad;
        }
    } else if (x_dim == DIM) {
        int64_t min_core_num = 1;
        int64_t max_core_num = std::max(min_core_num, (int64_t)aicpu::CpuKernelUtils::GetCPUNum(ctx));
        auto dim_two_grad = [&](size_t start, size_t end) {
            int64_t i = start / n_class;
            int64_t j = end / n_class;
            int64_t once_compute_thread_size = j - i;
            for (int64_t m = 0; m < once_compute_thread_size; m++) {
                auto cur_target = input_target[i + m];
                if (cur_target == ignore_index) {
                    continue;
                }
                x_grad[(i + m) * n_class + cur_target] = input_weight[cur_target] * grad;
            }
        };

        return CpuKernelUtils::ParallelFor(ctx, ctx.Input(0)->NumElements(),
                                           n_class * ADULT_AGE * (batch_size / max_core_num + 1), dim_two_grad);
    }

    return KERNEL_STATUS_OK;
}

OPS_NN_REGISTER_CPU_KERNELV2(kNLLLossGrad, NLLLossGradCpuKernel);
} // namespace aicpu
