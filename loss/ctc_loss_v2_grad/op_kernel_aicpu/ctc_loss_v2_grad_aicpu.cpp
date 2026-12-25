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
 * \file ctc_loss_v2_grad.cc
 * \brief
 */
#include "ctc_loss_v2_grad_aicpu.h"
#include "aicpu/nn_aicpu_register.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace {
constexpr uint32_t kLogProbsInputIndex = 1;
constexpr uint32_t kTargetsInputIndex = 2;
constexpr uint32_t kInputLengthsInputIndex = 3;
constexpr uint32_t kTargetLengthsInputIndex = 4;
constexpr uint32_t kNegLogLikelihoodInputIndex = 5;
constexpr uint32_t kLogAlphaInputIndex = 6;

#define DIM_THREE 3
#define TARGET_MUL 2
const uint32_t kCTCLossV2GradInputNum = 7;
const uint32_t kCTCLossV2GradOutputNum = 1;
const char* kCTCLossV2Grad = "CTCLossV2Grad";
constexpr int64_t kIndex0 = 0;
constexpr int64_t kIndex1 = 1;
constexpr int64_t kIndex2 = 2;
constexpr int64_t kIndex3 = 3;
constexpr int64_t kIndex4 = 4;
constexpr int64_t kIndex5 = 5;
constexpr int64_t kIndex6 = 6;
constexpr int64_t even = 2;
constexpr int64_t kParallelNum{16};

struct SoftParam {
    int64_t input_length;
    int64_t target_length;
    int64_t offset;
    int64_t blank;
    int64_t batch;
    int64_t num_labels;
    int64_t max_input_length;
    void* tar_p;
};

template <typename target_t>
static inline int64_t get_target_prime(target_t* target, int64_t offset, int64_t idx, int64_t BLANK)
{
    if (idx % even == 0) {
        return BLANK;
    } else {
        if (offset + (idx / even) < 0) {
            KERNEL_LOG_WARN("[%s] get_target_prime target using neg index (%ld) continue", kCTCLossV2Grad,
                            offset + (idx / even));
            return BLANK;
        }
        return target[offset + (idx / even)];
    }
}
} // namespace

namespace aicpu {
template <typename scalar_t, typename target_t>
static void ComputeLogBeta(typename TTypes<scalar_t, DIM_THREE>::Tensor& log_probs_t,
                           typename TTypes<scalar_t, DIM_THREE>::Tensor& log_alpha_t,
                           Eigen::Tensor<scalar_t, DIM_THREE, Eigen::RowMajor>& log_beta_t,
                           typename TTypes<scalar_t, DIM_THREE>::Tensor& grad_t, SoftParam params)
{
    int64_t input_length = params.input_length;
    if (input_length > 0) {
        int64_t target_length = params.target_length;
        int64_t blank = params.blank;
        int64_t batch = params.batch;
        for (int s = 0; s < log_beta_t.dimension(kIndex2); s++) {
            log_beta_t(batch, input_length - 1, s) = -std::numeric_limits<scalar_t>::infinity();
        }
        if (target_length < 0) {
            KERNEL_LOG_WARN("[%s] ComputeLogBeta log_beta_t using neg index (%ld, %ld, %ld) return", kCTCLossV2Grad,
                            batch, input_length - 1, TARGET_MUL * target_length);
            return;
        }
        log_beta_t(batch, input_length - 1, TARGET_MUL * target_length) = log_probs_t(input_length - 1, batch, blank);
        grad_t(input_length - 1, batch, blank) = log_alpha_t(batch, input_length - 1, TARGET_MUL * target_length) +
                                                 log_beta_t(batch, input_length - 1, TARGET_MUL * target_length);
        if (target_length > 0) {
            int64_t offset = params.offset;
            target_t* tar_p = reinterpret_cast<target_t*>(params.tar_p);
            auto current_target_prime = get_target_prime(tar_p, offset, TARGET_MUL * target_length - 1, blank);
            if (current_target_prime < 0) {
                KERNEL_LOG_WARN("[%s] ComputeLogBeta log_probs_t using neg index (%ld, %ld, %ld) return",
                                kCTCLossV2Grad, input_length - 1, batch, current_target_prime);
                return;
            }
            log_beta_t(batch, input_length - 1, TARGET_MUL * target_length - 1) = log_probs_t(input_length - 1, batch,
                                                                                              current_target_prime);
            grad_t(input_length - 1, batch,
                   current_target_prime) = log_alpha_t(batch, input_length - 1, TARGET_MUL * target_length - 1) +
                                           log_beta_t(batch, input_length - 1, TARGET_MUL * target_length - 1);
        }
    }
}

template <typename scalar_t, typename target_t>
static void ComputeGrad(typename TTypes<scalar_t, DIM_THREE>::Tensor& log_probs_t,
                        typename TTypes<scalar_t, DIM_THREE>::Tensor& log_alpha_t,
                        Eigen::Tensor<scalar_t, DIM_THREE, Eigen::RowMajor>& log_beta_t,
                        typename TTypes<scalar_t, DIM_THREE>::Tensor& grad_t, SoftParam params)
{
    constexpr scalar_t neginf = -std::numeric_limits<scalar_t>::infinity();
    target_t* tar_p = reinterpret_cast<target_t*>(params.tar_p);
    int64_t input_length = params.input_length;
    int64_t target_length = params.target_length;
    int64_t blank = params.blank;
    int64_t offset = params.offset;
    int64_t batch = params.batch;
    for (int64_t t = input_length - TARGET_MUL; t >= 0; t--) {
        for (int64_t s = TARGET_MUL * target_length; s >= 0; s--) {
            scalar_t lb1 = log_beta_t(batch, t + 1, s);
            scalar_t lbmax = lb1;
            scalar_t lb2, lb3;
            auto current_target_prime = get_target_prime(tar_p, offset, s, blank);
            if (current_target_prime < 0) {
                KERNEL_LOG_WARN("[%s] ComputeGrad current_target_prime is neg index (%ld) continue", kCTCLossV2Grad,
                                current_target_prime);
                continue;
            }
            if (s < TARGET_MUL * target_length) {
                lb2 = log_beta_t(batch, t + 1, s + 1);
                lbmax = std::max(lb2, lbmax);
            } else {
                lb2 = neginf;
            }
            if ((s < TARGET_MUL * target_length - 1) &&
                (get_target_prime(tar_p, offset, s + TARGET_MUL, blank) != current_target_prime)) {
                lb3 = log_beta_t(batch, t + 1, s + TARGET_MUL);
                lbmax = std::max(lb3, lbmax);
            } else {
                lb3 = neginf;
            }
            if (lbmax == neginf) {
                lbmax = 0;
            }
            log_beta_t(batch, t, s) = std::log(std::exp(lb1 - lbmax) + std::exp(lb2 - lbmax) + std::exp(lb3 - lbmax)) +
                                      lbmax + log_probs_t(t, batch, current_target_prime);
            scalar_t log_alpha_beta = log_alpha_t(batch, t, s) + log_beta_t(batch, t, s);
            scalar_t& lcab = grad_t(t, batch, current_target_prime);
            if (lcab == neginf) {
                lcab = log_alpha_beta;
            } else {
                scalar_t max = std::max(lcab, log_alpha_beta);
                lcab = std::log(std::exp(lcab - max) + std::exp(log_alpha_beta - max)) + max;
            }
        }
    }
}

template <typename scalar_t, typename target_t>
static void ResetGrad(typename TTypes<scalar_t, DIM_THREE>::Tensor& log_probs_t,
                      typename TTypes<scalar_t, DIM_THREE>::Tensor& grad_out_t,
                      typename TTypes<scalar_t, DIM_THREE>::Tensor& grad_t, scalar_t nll, SoftParam params)
{
    int64_t input_length = params.input_length;
    int64_t batch = params.batch;
    int64_t num_labels = params.num_labels;
    int64_t max_input_length = params.max_input_length;
    scalar_t gr = grad_out_t(batch);
    for (int64_t t = 0; t < input_length; t++) {
        for (int64_t c = 0; c < num_labels; c++) {
            scalar_t& res = grad_t(t, batch, c);
            scalar_t lp = log_probs_t(t, batch, c);
            res = (std::exp(lp) - std::exp(res + nll - lp)) * gr;
        }
    }
    for (auto l = input_length; l < max_input_length; l++) {
        for (int c = 0; c < num_labels; c++) {
            if (l < 0) {
                KERNEL_LOG_WARN("[%s] ResetGrad grad_t(l, batch, c) = 0 using neg index (%ld, %ld, %d) continue",
                                kCTCLossV2Grad, l, batch, c);
                continue;
            }
            grad_t(l, batch, c) = 0;
        }
    }
}

template <typename scalar_t>
static void SetGradZero(const int64_t T_, const int64_t num_labels, const int64_t b,
                        typename TTypes<scalar_t, DIM_THREE>::Tensor& grad_t)
{
    for (int t = 0; t < T_; t++) {
        for (int c = 0; c < num_labels; c++) {
            grad_t(t, b, c) = 0;
        }
    }
}

uint32_t CTCLossV2GradCpuKernel::PrepareParam(CpuKernelContext& ctx)
{
    AttrValue* blank = ctx.GetAttr("blank");
    blank_ = blank == nullptr ? 0 : blank->GetInt();
    KERNEL_CHECK_FALSE((0 <= blank_), KERNEL_STATUS_PARAM_INVALID, "blank must be nonnegative number, but got [%d] ",
                       blank_);
    AttrValue* zero_infinity = ctx.GetAttr("zero_infinity");
    zero_infinity_ = zero_infinity != nullptr && zero_infinity->GetBool();
    constexpr int max_dim = 3;
    auto log_probs_arg_shape = ctx.Input(kLogProbsInputIndex)->GetTensorShape();
    KERNEL_CHECK_FALSE((log_probs_arg_shape->GetDims() == max_dim), KERNEL_STATUS_PARAM_INVALID,
                       "log_probs_arg's rank must be 3");
    auto targets_arg_shape = ctx.Input(kTargetsInputIndex)->GetTensorShape();
    KERNEL_CHECK_FALSE((targets_arg_shape->GetDims() < max_dim && targets_arg_shape->GetDims() >= 1),
                       KERNEL_STATUS_PARAM_INVALID, "targets_arg_shape's rank must be 1 or 2");
    T_ = log_probs_arg_shape->GetDimSize(0);
    batch_size_ = log_probs_arg_shape->GetDimSize(1);
    num_labels_ = log_probs_arg_shape->GetDimSize(kIndex2);
    KERNEL_CHECK_FALSE((0 < num_labels_), KERNEL_STATUS_PARAM_INVALID,
                       "num_labels must be greater than 0, but got [%ld] ", num_labels_);
    blank_ = blank_ % num_labels_;
    return KERNEL_STATUS_OK;
}

uint32_t CTCLossV2GradCpuKernel::ParamsCheck(CpuKernelContext& ctx)
{
    auto grad_out_shape = ctx.Input(kIndex0)->GetTensorShape();
    auto input_lengths_shape = ctx.Input(kInputLengthsInputIndex)->GetTensorShape();
    auto target_lengths_shape = ctx.Input(kTargetLengthsInputIndex)->GetTensorShape();
    auto neg_log_likelihood_shape = ctx.Input(kNegLogLikelihoodInputIndex)->GetTensorShape();
    KERNEL_CHECK_FALSE((grad_out_shape->NumElements() == batch_size_), KERNEL_STATUS_PARAM_INVALID,
                       "grad_out must be of size batch_size");
    KERNEL_CHECK_FALSE((input_lengths_shape->NumElements() == batch_size_), KERNEL_STATUS_PARAM_INVALID,
                       "input_lengths must be of size batch_size");
    KERNEL_CHECK_FALSE((target_lengths_shape->NumElements() == batch_size_), KERNEL_STATUS_PARAM_INVALID,
                       "target_lengths must be of size batch_size");
    KERNEL_CHECK_FALSE((neg_log_likelihood_shape->NumElements() == batch_size_), KERNEL_STATUS_PARAM_INVALID,
                       "neg_log_likelihood must be of size batch_size");
    KERNEL_CHECK_FALSE(
        (ctx.Input(kIndex0)->GetDataType() == DT_FLOAT || ctx.Input(kIndex0)->GetDataType() == DT_DOUBLE),
        KERNEL_STATUS_PARAM_INVALID, "The type of input `grad_out` must be float or double");
    KERNEL_CHECK_FALSE(ctx.Input(kIndex0)->GetDataType() == ctx.Input(kLogProbsInputIndex)->GetDataType(),
                       KERNEL_STATUS_PARAM_INVALID,
                       "The type of input `grad_out` must be same as the type of "
                       "input 'log_probs'");
    KERNEL_CHECK_FALSE(ctx.Input(kIndex0)->GetDataType() == ctx.Input(kNegLogLikelihoodInputIndex)->GetDataType(),
                       KERNEL_STATUS_PARAM_INVALID,
                       "The type of input `grad_out` must be same as the type of "
                       "input 'neg_log_likelihood'");
    KERNEL_CHECK_FALSE(ctx.Input(kIndex0)->GetDataType() == ctx.Input(kLogAlphaInputIndex)->GetDataType(),
                       KERNEL_STATUS_PARAM_INVALID,
                       "The type of input `grad_out` must be same as the type of "
                       "input 'log_alpha'");
    const auto targetType = ctx.Input(kTargetsInputIndex)->GetDataType();
    KERNEL_CHECK_FALSE(targetType == DT_INT32 || targetType == DT_INT64, KERNEL_STATUS_PARAM_INVALID,
                       "The type of input `targets` must be int32 or int64");
    return KERNEL_STATUS_OK;
}

uint32_t CTCLossV2GradCpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kCTCLossV2GradInputNum, kCTCLossV2GradOutputNum),
                        "[%s] check input and output failed.", kCTCLossV2Grad);
    KERNEL_HANDLE_ERROR(PrepareParam(ctx), "[%s] read params failed.", kCTCLossV2Grad);
    KERNEL_HANDLE_ERROR(ParamsCheck(ctx), "[%s] check params failed.", kCTCLossV2Grad);
    auto scalar_type = ctx.Input(kLogProbsInputIndex)->GetDataType();
    auto target_type = ctx.Input(kTargetsInputIndex)->GetDataType();
    if (scalar_type == DT_FLOAT) {
        if (target_type == DT_INT32) {
            return LaunchCompute<float, int32_t>(ctx);
        } else {
            return LaunchCompute<float, int64_t>(ctx);
        }
    } else {
        if (target_type == DT_INT32) {
            return LaunchCompute<double, int32_t>(ctx);
        } else {
            return LaunchCompute<double, int64_t>(ctx);
        }
    }
    return KERNEL_STATUS_OK;
}

// GE allows each length tensor to use its own integer width, independently of targets.
static auto MakeLengthReader(Tensor* tensor)
{
    const auto* data = tensor->GetData();
    const bool isInt32 = tensor->GetDataType() == DT_INT32;
    return [data, isInt32](int64_t batch) -> int64_t {
        return isInt32 ? static_cast<const int32_t*>(data)[batch] : static_cast<const int64_t*>(data)[batch];
    };
}

template <typename scalar_t, typename target_t>
uint32_t CTCLossV2GradCpuKernel::LaunchCompute(CpuKernelContext& ctx)
{
    auto in_targets = ctx.Input(kTargetsInputIndex);
    const auto inputLength = MakeLengthReader(ctx.Input(kInputLengthsInputIndex));
    const auto targetLength = MakeLengthReader(ctx.Input(kTargetLengthsInputIndex));
    const int64_t batch_size = batch_size_;
    int64_t max_target_length = 0;
    std::vector<int64_t> tg_batch_offsets(batch_size);
    if (in_targets->GetTensorShape()->GetDims() == 1) {
        int64_t pos = 0;
        for (int64_t i = 0; i < batch_size; i++) {
            tg_batch_offsets[i] = pos;
            const auto length = targetLength(i);
            pos += length;
            max_target_length = std::max(max_target_length, length);
        }
        KERNEL_CHECK_FALSE((in_targets->GetTensorShape()->GetDimSize(0) == pos), KERNEL_STATUS_PARAM_INVALID,
                           "Excepted the input `target` have [%ld] size in 0 dimension", pos);
    } else {
        int64_t tg_batch_stride = in_targets->GetTensorShape()->GetDimSize(1);
        for (int64_t i = 0; i < batch_size; i++) {
            tg_batch_offsets[i] = i * tg_batch_stride;
            max_target_length = std::max(max_target_length, targetLength(i));
        }
        KERNEL_CHECK_FALSE((in_targets->GetTensorShape()->GetDimSize(0) == batch_size), KERNEL_STATUS_PARAM_INVALID,
                           "Excepted the input `target` have [%ld] size at dim 0", batch_size);
        KERNEL_CHECK_FALSE((in_targets->GetTensorShape()->GetDimSize(1) >= max_target_length),
                           KERNEL_STATUS_PARAM_INVALID,
                           "Expected `target` to have size at least [%ld] at dim 1, but got [%ld]", max_target_length,
                           in_targets->GetTensorShape()->GetDimSize(1));
    }
    int64_t max_length = ctx.Input(kLogProbsInputIndex)->GetTensorShape()->GetDimSize(0);
    for (int64_t b = 0; b < batch_size; b++) {
        KERNEL_CHECK_FALSE((inputLength(b) <= max_length), KERNEL_STATUS_PARAM_INVALID,
                           "Excepted input_lengths to have value at most [%ld] ", max_length);
    }
    return GradCompute<scalar_t, target_t>(ctx, tg_batch_offsets);
}

template <typename scalar_t, typename target_t>
uint32_t CTCLossV2GradCpuKernel::GradCompute(CpuKernelContext& ctx, const std::vector<int64_t>& tg_batch_offsets)
{
    EigenTensor grad_out_et(ctx.Input(kIndex0), ctx.Input(kIndex0)->GetData());
    auto grad_out_t = grad_out_et.tensor<scalar_t, DIM_THREE>();
    EigenTensor log_probs_et(ctx.Input(kLogProbsInputIndex), ctx.Input(kLogProbsInputIndex)->GetData());
    auto log_probs_t = log_probs_et.tensor<scalar_t, DIM_THREE>();
    auto tar_p = reinterpret_cast<target_t*>(ctx.Input(kTargetsInputIndex)->GetData());
    const auto inputLength = MakeLengthReader(ctx.Input(kInputLengthsInputIndex));
    const auto targetLength = MakeLengthReader(ctx.Input(kTargetLengthsInputIndex));
    auto neg_log_p = reinterpret_cast<scalar_t*>(ctx.Input(kNegLogLikelihoodInputIndex)->GetData());
    EigenTensor log_alpha_et(ctx.Input(kLogAlphaInputIndex), ctx.Input(kLogAlphaInputIndex)->GetData());
    auto log_alpha_t = log_alpha_et.tensor<scalar_t, DIM_THREE>();
    EigenTensor grad_et(ctx.Output(kIndex0), ctx.Output(kIndex0)->GetData());
    auto log_alpha_dims = ctx.Input(kLogAlphaInputIndex)->GetTensorShape()->GetDimSizes();
    Eigen::Tensor<scalar_t, DIM_THREE, Eigen::RowMajor> log_beta_t(log_alpha_dims[0], log_alpha_dims[1],
                                                                   log_alpha_dims[kIndex2]);
    auto grad_t = grad_et.tensor<scalar_t, DIM_THREE>();
    grad_t.setConstant(-std::numeric_limits<scalar_t>::infinity());
    auto grad_compute = [&](int64_t start, int64_t end) {
        for (int64_t b = start; b < end; b++) {
            scalar_t nll = neg_log_p[b];
            SoftParam param = {inputLength(b),
                               targetLength(b),
                               tg_batch_offsets[b],
                               blank_,
                               b,
                               num_labels_,
                               T_,
                               reinterpret_cast<void*>(tar_p)};
            if (zero_infinity_ && nll == std::numeric_limits<scalar_t>::infinity()) {
                SetGradZero<scalar_t>(T_, num_labels_, b, grad_t);
                continue;
            }
            ComputeLogBeta<scalar_t, target_t>(log_probs_t, log_alpha_t, log_beta_t, grad_t, param);
            ComputeGrad<scalar_t, target_t>(log_probs_t, log_alpha_t, log_beta_t, grad_t, param);
            ResetGrad<scalar_t, target_t>(log_probs_t, grad_out_t, grad_t, nll, param);
        }
    };
    if (batch_size_ < kParallelNum) {
        grad_compute(0, batch_size_);
    } else {
        uint32_t cores = CpuKernelUtils::GetCPUNum(ctx);
        int64_t per_unit_size = (batch_size_ / std::min(std::max(1L, cores - 2L), batch_size_));
        uint32_t ret = CpuKernelUtils::ParallelFor(ctx, batch_size_, per_unit_size, grad_compute);
        KERNEL_CHECK_FALSE((ret == KERNEL_STATUS_OK), KERNEL_STATUS_INNER_ERROR, "CTCLossV2Grad compute failed.");
    }
    return KERNEL_STATUS_OK;
}
OPS_NN_REGISTER_CPU_KERNELV2(kCTCLossV2Grad, CTCLossV2GradCpuKernel);
} // namespace aicpu
