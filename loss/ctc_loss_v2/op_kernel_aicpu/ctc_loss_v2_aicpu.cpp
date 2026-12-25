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
 * \file ctc_loss_v2.cc
 * \brief
 */
#include "ctc_loss_v2_aicpu.h"
#include "aicpu/nn_aicpu_register.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace {
constexpr uint32_t kTargetsInputIndex = 1;
constexpr uint32_t kInputLengthsInputIndex = 2;
constexpr uint32_t kTargetLengthsInputIndex = 3;
constexpr uint32_t kLogAlphaOutputIndex = 1;

#define DIM_THREE 3
#define TARGET_MUL 2
const uint32_t kCTCLossV2InputNum = 4;
const uint32_t kCTCLossV2OutputNum = 2;
const char* kCTCLossV2 = "CTCLossV2";
constexpr int64_t kIndex0 = 0;
constexpr int64_t kIndex1 = 1;
constexpr int64_t kIndex2 = 2;
constexpr int64_t kIndex3 = 3;
constexpr int64_t kParallelNum{16};

struct SoftParam {
    int64_t input_length;
    int64_t target_length;
    int64_t offset;
    int64_t blank;
    int64_t batch;
};

template <typename target_t>
static inline int64_t get_target_prime(target_t* target, int64_t offset, int64_t idx, int64_t BLANK)
{
    constexpr int64_t interval = 2;
    int64_t target_offset = offset + (idx / interval);
    if (idx % interval == 0) {
        return BLANK;
    } else if (target_offset < 0) {
        KERNEL_LOG_WARN("CTCLossV2 kernel get_target_prime using neg index for target[%ld], return BLANK instead!",
                        target_offset);
        return BLANK;
    } else {
        return target[target_offset];
    }
}
} // namespace

namespace aicpu {
template <typename scalar_t, typename target_t>
static void StepCompute(typename TTypes<scalar_t, DIM_THREE>::Tensor& log_probs_t,
                        typename TTypes<scalar_t, DIM_THREE>::Tensor& log_alpha_t, target_t* tar_p, SoftParam params,
                        int64_t max_target_length)
{
    constexpr scalar_t neginf = -std::numeric_limits<scalar_t>::infinity();
    int64_t input_length = params.input_length;
    int64_t target_length = params.target_length;
    int64_t blank = params.blank;
    int64_t offset = params.offset;
    int64_t batch = params.batch;
    if (target_length > 0) {
        int64_t current_target = get_target_prime(tar_p, offset, 1, blank);
        if (current_target < 0) {
            KERNEL_LOG_WARN("CTCLossV2 kernel get_target_prime is neg for log_probs[0, %ld, %ld], using "
                            "log_probs[0, %ld, %ld] instead!",
                            batch, current_target, batch, blank);
            log_alpha_t(batch, 0, 1) = log_probs_t(0, batch, blank);
        } else {
            log_alpha_t(batch, 0, 1) = log_probs_t(0, batch, current_target);
        }
    }
    KERNEL_CHECK_FALSE_VOID((target_length <= max_target_length),
                            "when batch = %ld, target_length %ld is larger than max_target_length %ld.", batch,
                            target_length, max_target_length);
    for (int64_t t = 1; t < input_length; t++) {
        for (int64_t s = 0; s < TARGET_MUL * target_length + 1; s++) {
            auto current_target_prime = get_target_prime(tar_p, offset, s, blank);
            scalar_t la1 = log_alpha_t(batch, t - 1, s);
            scalar_t lamax = la1;
            scalar_t la2, la3;
            if (s > 0) {
                la2 = log_alpha_t(batch, t - 1, s - 1);
                lamax = std::max(la2, lamax);
            } else {
                la2 = neginf;
            }
            if ((s > 1) && (get_target_prime(tar_p, offset, s - TARGET_MUL, blank) != current_target_prime)) {
                la3 = log_alpha_t(batch, t - 1, s - TARGET_MUL);
                lamax = std::max(la3, lamax);
            } else {
                la3 = neginf;
            }
            if (lamax == neginf) {
                lamax = 0;
            }
            if (current_target_prime < 0) {
                KERNEL_LOG_WARN("CTCLossV2 kernel get_target_prime is neg for log_probs[%ld, %ld, %ld], using "
                                "log_probs[%ld, %ld, %ld] instead!",
                                t, batch, current_target_prime, t, batch, blank);
                log_alpha_t(batch, t,
                            s) = std::log(std::exp(la1 - lamax) + std::exp(la2 - lamax) + std::exp(la3 - lamax)) +
                                 lamax + log_probs_t(t, batch, blank);
            } else {
                log_alpha_t(batch, t,
                            s) = std::log(std::exp(la1 - lamax) + std::exp(la2 - lamax) + std::exp(la3 - lamax)) +
                                 lamax + log_probs_t(t, batch, current_target_prime);
            }
        }
    }
}

template <typename scalar_t, typename target_t>
static void MergeLoss(typename TTypes<scalar_t, DIM_THREE>::Tensor& log_probs_t,
                      typename TTypes<scalar_t, DIM_THREE>::Tensor& log_alpha_t, scalar_t* neg_log_p, SoftParam params,
                      int64_t max_target_length)
{
    constexpr scalar_t neginf = -std::numeric_limits<scalar_t>::infinity();
    int64_t input_length = params.input_length;
    int64_t target_length = params.target_length;
    int64_t batch = params.batch;
    if (target_length == 0) {
        if (input_length < 1) {
            KERNEL_LOG_WARN("CTCLossV2 kernel using neg index for log_alpha[%ld, %ld, 0], using "
                            "log_alpha[%ld, 0, 0] instead, due to input_length < 1.",
                            batch, input_length - 1, batch);
            neg_log_p[batch] = -log_alpha_t(batch, 0, 0);
        } else {
            neg_log_p[batch] = -log_alpha_t(batch, input_length - 1, 0);
        }
    } else {
        KERNEL_CHECK_FALSE_VOID((target_length <= max_target_length),
                                "when batch = %ld, target_length %ld is larger than max_target_length %ld.", batch,
                                target_length, max_target_length);
        scalar_t l1 = neginf;
        if (input_length < 1 || target_length < 0) {
            KERNEL_LOG_WARN("CTCLossV2 kernel using neg index for log_alpha[%ld, %ld, %ld], using "
                            "log_alpha[%ld, 0, 0] instead, due to input_length < 1 or target_length < 0.",
                            batch, input_length - 1, target_length * TARGET_MUL, batch);
            l1 = log_alpha_t(batch, 0, 0);
        } else {
            l1 = log_alpha_t(batch, input_length - 1, target_length * TARGET_MUL);
        }
        scalar_t l2 = neginf;
        if (input_length < 1 || target_length < 1) {
            KERNEL_LOG_WARN("CTCLossV2 kernel using neg index for log_alpha[%ld, %ld, %ld], using "
                            "log_alpha[%ld, 0, 0] instead, due to input_length < 1 or target_length < 1.",
                            batch, input_length - 1, target_length * TARGET_MUL - 1, batch);
            l2 = log_alpha_t(batch, 0, 0);
        } else {
            l2 = log_alpha_t(batch, input_length - 1, target_length * TARGET_MUL - 1);
        }
        scalar_t m = std::max(l1, l2);
        m = ((m == neginf) ? 0 : m);
        scalar_t log_likelihood = std::log(std::exp(l1 - m) + std::exp(l2 - m)) + m;
        neg_log_p[batch] = -log_likelihood;
    }
}

uint32_t CTCLossV2CpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kCTCLossV2InputNum, kCTCLossV2OutputNum),
                        "[%s] check input and output failed.", kCTCLossV2);
    AttrValue* blank = ctx.GetAttr("blank");
    blank_ = blank == nullptr ? 0 : blank->GetInt();
    AttrValue* zero_infinity = ctx.GetAttr("zero_infinity");
    zero_infinity_ = zero_infinity != nullptr && zero_infinity->GetBool();
    auto log_probs_arg_shape = ctx.Input(kIndex0)->GetTensorShape();
    KERNEL_CHECK_FALSE((log_probs_arg_shape->GetDims() == kIndex3), KERNEL_STATUS_PARAM_INVALID,
                       "log_probs_arg's rank must be 3, but got [%d].", log_probs_arg_shape->GetDims());
    batch_size_ = log_probs_arg_shape->GetDimSize(kIndex1);
    num_labels_ = log_probs_arg_shape->GetDimSize(kIndex2);
    KERNEL_HANDLE_ERROR(ParamCheck(ctx), "[%s] check params failed.", kCTCLossV2);
    blank_ = blank_ % num_labels_;
    uint32_t result;
    auto scalar_type = ctx.Input(kIndex0)->GetDataType();
    auto target_type = ctx.Input(kTargetsInputIndex)->GetDataType();
    if (scalar_type == DT_FLOAT) {
        if (target_type == DT_INT32) {
            result = LaunchCompute<float, int32_t>(ctx);
        } else {
            result = LaunchCompute<float, int64_t>(ctx);
        }
    } else {
        if (target_type == DT_INT32) {
            result = LaunchCompute<double, int32_t>(ctx);
        } else {
            result = LaunchCompute<double, int64_t>(ctx);
        }
    }
    if (result != KERNEL_STATUS_OK) {
        KERNEL_LOG_ERROR("CTCLossV2 kernel compute failed.");
        return result;
    }
    return KERNEL_STATUS_OK;
}

uint32_t CTCLossV2CpuKernel::ParamCheck(CpuKernelContext& ctx)
{
    auto targets_arg_shape = ctx.Input(kTargetsInputIndex)->GetTensorShape();
    KERNEL_CHECK_FALSE((targets_arg_shape->GetDims() < kIndex3 && targets_arg_shape->GetDims() >= 1),
                       KERNEL_STATUS_PARAM_INVALID, "targets_arg_shape's rank must be 1 or 2 but got [%d]",
                       targets_arg_shape->GetDims());
    KERNEL_CHECK_FALSE((0 <= blank_), KERNEL_STATUS_PARAM_INVALID, "blank must be nonnegative number, but got [%ld] ",
                       blank_);
    KERNEL_CHECK_FALSE((0 < num_labels_), KERNEL_STATUS_PARAM_INVALID,
                       "num_labels must be greater than 0, but got [%ld] ", num_labels_);
    auto input_lengths_shape = ctx.Input(kInputLengthsInputIndex)->GetTensorShape();
    auto target_lengths_shape = ctx.Input(kTargetLengthsInputIndex)->GetTensorShape();
    KERNEL_CHECK_FALSE((input_lengths_shape->NumElements() == batch_size_), KERNEL_STATUS_PARAM_INVALID,
                       "input_lengths must be of size batch_size [%ld],but got [%ld]", batch_size_,
                       input_lengths_shape->NumElements());
    KERNEL_CHECK_FALSE((target_lengths_shape->NumElements() == batch_size_), KERNEL_STATUS_PARAM_INVALID,
                       "target_lengths must be of size batch_size [%ld],but got [%ld]", batch_size_,
                       target_lengths_shape->NumElements());
    KERNEL_CHECK_FALSE(
        (ctx.Input(kIndex0)->GetDataType() == DT_FLOAT || ctx.Input(kIndex0)->GetDataType() == DT_DOUBLE),
        KERNEL_STATUS_PARAM_INVALID, "The type of input `log_probs` must be float or double, but got [%s].",
        DTypeStr(ctx.Input(kIndex0)->GetDataType()).c_str());
    auto target_type = ctx.Input(kTargetsInputIndex)->GetDataType();
    KERNEL_CHECK_FALSE((target_type == DT_INT32 || target_type == DT_INT64), KERNEL_STATUS_PARAM_INVALID,
                       "The type of input `targets` must be int32 or int64, but "
                       "got [%s].",
                       DTypeStr(target_type).c_str());
    KERNEL_CHECK_FALSE((ctx.Input(kInputLengthsInputIndex)->GetDataType() == target_type), KERNEL_STATUS_PARAM_INVALID,
                       "The type of input `input_lengths` must be the same as input `target`, "
                       "but got [%s].",
                       DTypeStr(ctx.Input(kInputLengthsInputIndex)->GetDataType()).c_str());
    KERNEL_CHECK_FALSE((ctx.Input(kTargetLengthsInputIndex)->GetDataType() == target_type), KERNEL_STATUS_PARAM_INVALID,
                       "The type of input `target_lengths` must be the same as input `target`, "
                       "but got [%s].",
                       DTypeStr(ctx.Input(kTargetLengthsInputIndex)->GetDataType()).c_str());
    return KERNEL_STATUS_OK;
}

template <typename scalar_t, typename target_t>
uint32_t CTCLossV2CpuKernel::LaunchCompute(CpuKernelContext& ctx)
{
    auto in_targets = ctx.Input(kTargetsInputIndex);
    auto in_len_p = reinterpret_cast<target_t*>(ctx.Input(kInputLengthsInputIndex)->GetData());
    auto tar_len_p = reinterpret_cast<target_t*>(ctx.Input(kTargetLengthsInputIndex)->GetData());
    const int64_t batch_size = batch_size_;
    int64_t max_target_length = 0;
    std::vector<int64_t> tg_batch_offsets(batch_size);
    int64_t max_length = ctx.Input(0)->GetTensorShape()->GetDimSize(0);
    if (in_targets->GetTensorShape()->GetDims() == 1) {
        int64_t pos = 0;
        for (int64_t i = 0; i < batch_size; i++) {
            tg_batch_offsets[i] = pos;
            pos += tar_len_p[i];
            if (max_target_length < tar_len_p[i]) {
                max_target_length = tar_len_p[i];
            }
        }
        KERNEL_CHECK_FALSE((in_targets->GetTensorShape()->GetDimSize(0) == pos), KERNEL_STATUS_PARAM_INVALID,
                           "Excepted the input `target` have [%ld] size in 0 dimension", pos);
    } else {
        int64_t tg_batch_stride = in_targets->GetTensorShape()->GetDimSize(1);
        for (int64_t i = 0; i < batch_size; i++) {
            tg_batch_offsets[i] = i * tg_batch_stride;
            if (max_target_length < tar_len_p[i]) {
                max_target_length = tar_len_p[i];
            }
        }
        KERNEL_CHECK_FALSE((in_targets->GetTensorShape()->GetDimSize(0) == batch_size), KERNEL_STATUS_PARAM_INVALID,
                           "Excepted the input `target` have [%ld] size at dim 0", batch_size);
        KERNEL_CHECK_FALSE((in_targets->GetTensorShape()->GetDimSize(1) >= max_target_length),
                           KERNEL_STATUS_PARAM_INVALID,
                           "Expected `target` to have size at least [%ld] at dim 1, but got [%ld]", max_target_length,
                           in_targets->GetTensorShape()->GetDimSize(1));
    }
    for (int64_t b = 0; b < batch_size; b++) {
        KERNEL_CHECK_FALSE((in_len_p[b] <= max_length), KERNEL_STATUS_PARAM_INVALID,
                           "Excepted input_lengths to have value at most [%ld] ", max_length);
    }
    return ComputeLoss<scalar_t, target_t>(ctx, tg_batch_offsets, max_target_length);
}

template <typename scalar_t, typename target_t>
uint32_t CTCLossV2CpuKernel::ComputeLoss(CpuKernelContext& ctx, const std::vector<int64_t>& tg_batch_offsets,
                                         int64_t max_target_length)
{
    constexpr scalar_t neginf = -std::numeric_limits<scalar_t>::infinity();
    EigenTensor log_probs_et(ctx.Input(kIndex0), ctx.Input(kIndex0)->GetData());
    auto log_probs_t = log_probs_et.tensor<scalar_t, DIM_THREE>();
    auto tar_p = reinterpret_cast<target_t*>(ctx.Input(kTargetsInputIndex)->GetData());
    auto in_len_p = reinterpret_cast<target_t*>(ctx.Input(kInputLengthsInputIndex)->GetData());
    auto tar_len_p = reinterpret_cast<target_t*>(ctx.Input(kTargetLengthsInputIndex)->GetData());
    auto neg_log_p = reinterpret_cast<scalar_t*>(ctx.Output(kIndex0)->GetData());
    EigenTensor log_alpha_et(ctx.Output(kLogAlphaOutputIndex), ctx.Output(kLogAlphaOutputIndex)->GetData());
    auto log_alpha_t = log_alpha_et.tensor<scalar_t, DIM_THREE>();
    // The recurrence only writes valid time steps and states, leaving alignment padding untouched.
    log_alpha_t.setConstant(neginf);
    auto loss_compute = [&](int64_t start, int64_t end) {
        for (int64_t b = start; b < end; b++) {
            int64_t input_length = in_len_p[b];
            int64_t target_length = tar_len_p[b];
            int64_t offset = tg_batch_offsets[b];
            log_alpha_t(b, 0, 0) = log_probs_t(0, b, blank_);
            SoftParam param = {input_length, target_length, offset, blank_, b};
            StepCompute<scalar_t, target_t>(log_probs_t, log_alpha_t, tar_p, param, max_target_length);
            MergeLoss<scalar_t, target_t>(log_probs_t, log_alpha_t, neg_log_p, param, max_target_length);
        }
    };
    const int64_t total = batch_size_;
    if (total < kParallelNum) {
        loss_compute(0, total);
    } else {
        uint32_t cores = CpuKernelUtils::GetCPUNum(ctx);
        int64_t per_unit_size = (total / std::min(std::max(1L, cores - 2L), total));
        uint32_t ret = CpuKernelUtils::ParallelFor(ctx, total, per_unit_size, loss_compute);
        KERNEL_CHECK_FALSE((ret == KERNEL_STATUS_OK), KERNEL_STATUS_INNER_ERROR, "CTCLossV2 compute failed.");
    }
    if (zero_infinity_) {
        constexpr scalar_t zero = static_cast<scalar_t>(0);
        std::replace(neg_log_p, neg_log_p + total, -neginf, zero);
    }
    return KERNEL_STATUS_OK;
}

OPS_NN_REGISTER_CPU_KERNELV2(kCTCLossV2, CTCLossV2CpuKernel);
} // namespace aicpu
