/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <atomic>
#include <cmath>
#include <limits>
#include "aicpu/nn_aicpu_register.h"
#include "securec.h"
#include "cpu_kernel_utils.h"
#include "utils/eigen_tensor.h"
#include "utils/kernel_util.h"
#include "rnnt_loss_aicpu.h"

namespace {
constexpr uint32_t kLabelsInputIndex = 1;
constexpr uint32_t kInputLengthsInputIndex = 2;
constexpr uint32_t kLabelLengthsInputIndex = 3;
constexpr uint32_t kGradsOutputIndex = 1;

const char* const kRNNTLoss = "RNNTLoss";
const size_t kRnttLossOutputNum = 2;
const size_t kRnttLossInputNum = 4;
constexpr int32_t kRank = 2;

} // namespace

namespace aicpu {
uint32_t RNNTLossCpuKernel::Compute(CpuKernelContext& ctx)
{
    KERNEL_HANDLE_ERROR(NormalCheck(ctx, kRnttLossInputNum, kRnttLossOutputNum),
                        "[RNNT_LOSS] check input and output number failed.");
    const auto dataType = ctx.Input(0)->GetDataType();
    KERNEL_CHECK_FALSE(dataType == DT_FLOAT, KERNEL_STATUS_PARAM_INVALID, "RNNTLoss requires float32 acts.");
    return RNNTLossCompute<float>(ctx);
}

template <typename ProbT>
inline ProbT neg_inf()
{
    return -ProbT(INFINITY);
}

template <typename ProbT>
inline ProbT log_sum_exp(ProbT a, ProbT b)
{
    if (a == neg_inf<ProbT>()) {
        return b;
    }
    if (b == neg_inf<ProbT>()) {
        return a;
    }
    if (a > b) {
        return log1p(exp(b - a)) + a;
    } else {
        return log1p(exp(a - b)) + b;
    }
}

template <typename ProbT>
ProbT RNNTLossCpuKernel::ComputeAlphas(const ProbT* const log_probs, int T, int U, ProbT* alphas, CpuRNNT_index idx)
{
    alphas[0] = 0;
    for (int t = 0; t < T; ++t) {
        for (int u = 0; u < U; ++u) {
            if (u == 0 && t > 0) {
                alphas[idx(t, 0)] = alphas[idx(t - 1, 0)] + log_probs[idx(t - 1, 0) * kRank];
            }
            if (t == 0 && u > 0) {
                alphas[idx(0, u)] = alphas[idx(0, u - 1)] + log_probs[idx(0, u - 1) * kRank + 1];
            }
            if (t > 0 && u > 0) {
                ProbT no_emit = alphas[idx(t - 1, u)] + log_probs[idx(t - 1, u) * kRank];
                ProbT emit = alphas[idx(t, u - 1)] + log_probs[idx(t, u - 1) * kRank + 1];
                alphas[idx(t, u)] = log_sum_exp<ProbT>(emit, no_emit);
            }
        }
    }

    return alphas[idx(T - 1, U - 1)] + log_probs[idx(T - 1, U - 1) * kRank];
}

template <typename ProbT>
ProbT RNNTLossCpuKernel::ComputeBatas(const ProbT* const log_probs, int T, int U, ProbT* betas, CpuRNNT_index idx)
{
    betas[idx(T - 1, U - 1)] = log_probs[idx(T - 1, U - 1) * kRank];
    for (int t = T - 1; t >= 0; --t) {
        for (int u = U - 1; u >= 0; --u) {
            if (u == U - 1 && t < T - 1) {
                betas[idx(t, U - 1)] = betas[idx(t + 1, U - 1)] + log_probs[idx(t, U - 1) * kRank];
            }
            if (t == T - 1 && u < U - 1) {
                betas[idx(T - 1, u)] = betas[idx(T - 1, u + 1)] + log_probs[idx(T - 1, u) * kRank + 1];
            }
            if (t < T - 1 && u < U - 1) {
                ProbT no_emit = betas[idx(t + 1, u)] + log_probs[idx(t, u) * kRank];
                ProbT emit = betas[idx(t, u + 1)] + log_probs[idx(t, u) * kRank + 1];
                betas[idx(t, u)] = log_sum_exp<ProbT>(emit, no_emit);
            }
        }
    }
    return betas[0];
}

template <typename ProbT>
uint32_t RNNTLossCpuKernel::RNNTLossCompute(const CpuKernelContext& ctx)
{
    Tensor* input_tensor0 = ctx.Input(0);
    Tensor* input_tensor1 = ctx.Input(kLabelsInputIndex);
    Tensor* input_tensor2 = ctx.Input(kInputLengthsInputIndex);
    Tensor* input_tensor3 = ctx.Input(kLabelLengthsInputIndex);
    Tensor* output_forward = ctx.Output(0);
    Tensor* output_backward = ctx.Output(kGradsOutputIndex);

    ProbT* logits = reinterpret_cast<ProbT*>(input_tensor0->GetData());
    auto input_shape = input_tensor0->GetTensorShape()->GetDimSizes();
    int* target = reinterpret_cast<int*>(input_tensor1->GetData());
    int* logit_lengths = reinterpret_cast<int*>(input_tensor2->GetData());
    int* target_lengths = reinterpret_cast<int*>(input_tensor3->GetData());
    int64_t blank = 0;
    AttrValue* pattr_blank = ctx.GetAttr("blank_label");
    if (pattr_blank != nullptr) {
        blank = pattr_blank->GetInt();
    }

    KERNEL_CHECK_FALSE(input_shape.size() == 4, KERNEL_STATUS_PARAM_INVALID, "RNNTLoss acts must have rank 4.");
    auto minibatch = input_shape[0];
    auto max_T = input_shape[1];
    auto max_U = input_shape[2];
    auto alphabet_size = input_shape[3];

    KERNEL_CHECK_FALSE(minibatch > 0 && max_T > 0 && max_U > 0 && blank >= 0 && blank < alphabet_size,
                       KERNEL_STATUS_PARAM_INVALID, "RNNTLoss invalid acts dimensions or blank label.");
    const auto length = input_tensor0->NumElements();
    KERNEL_CHECK_FALSE(length > 0 && length <= std::numeric_limits<int>::max() &&
                           max_T <= std::numeric_limits<int>::max() / max_U / (kRank * kRank),
                       KERNEL_STATUS_PARAM_INVALID, "RNNTLoss acts exceed the supported element count.");
    const std::vector<int64_t> batchShape{minibatch};
    KERNEL_CHECK_FALSE(input_tensor2->GetTensorShape()->GetDimSizes() == batchShape &&
                           input_tensor3->GetTensorShape()->GetDimSizes() == batchShape,
                       KERNEL_STATUS_PARAM_INVALID, "RNNTLoss inconsistent length tensor shapes.");
    // The source kernel reads a flat label buffer with a fixed stride per sample.
    const auto labelShape = input_tensor1->GetTensorShape()->GetDimSizes();
    KERNEL_CHECK_FALSE(
        labelShape.size() == 1 || (labelShape.size() == 2 && labelShape[0] == minibatch && labelShape[1] == max_U - 1),
        KERNEL_STATUS_PARAM_INVALID, "RNNTLoss labels must be flat or have shape [batch, max_U - 1].");
    const int64_t labelCount = input_tensor1->NumElements();
    for (int64_t sample = 0; sample < minibatch; ++sample) {
        KERNEL_CHECK_FALSE(logit_lengths[sample] > 0 && logit_lengths[sample] <= max_T && target_lengths[sample] >= 0 &&
                               target_lengths[sample] < max_U,
                           KERNEL_STATUS_PARAM_INVALID, "RNNTLoss sequence length is out of range.");
        const int64_t labelOffset = sample * (max_U - 1);
        KERNEL_CHECK_FALSE(target_lengths[sample] == 0 || labelOffset + target_lengths[sample] <= labelCount,
                           KERNEL_STATUS_PARAM_INVALID, "RNNTLoss label buffer is too small.");
        for (int64_t index = 0; index < target_lengths[sample]; ++index) {
            const auto label = target[labelOffset + index];
            KERNEL_CHECK_FALSE(label >= 0 && label < alphabet_size, KERNEL_STATUS_PARAM_INVALID,
                               "RNNTLoss label is out of range.");
        }
    }
    ProbT* costs = reinterpret_cast<ProbT*>(output_forward->GetData());
    ProbT* grads = reinterpret_cast<ProbT*>(output_backward->GetData());

    int batch_size = alphabet_size * max_T * max_U;
    // zero grads
    auto ret = memset_s(grads, length * sizeof(ProbT), 0, length * sizeof(ProbT));
    KERNEL_CHECK_FALSE(ret == EOK, KERNEL_STATUS_INNER_ERROR, "[RNNT_LOSS] memeset_s failed.")

    uint32_t min_core_num = 1;
    uint32_t max_core_num = std::max(min_core_num, aicpu::CpuKernelUtils::GetCPUNum(ctx));
    uint32_t data_num = minibatch;
    max_core_num = std::min(max_core_num, data_num);
    KERNEL_CHECK_FALSE(max_core_num != 0, KERNEL_STATUS_PARAM_INVALID, "[RNNT_LOSS] max_core_num is 0.")

    std::atomic<uint32_t> status{KERNEL_STATUS_OK};
    auto shard_compute = [&](std::int64_t start, std::int64_t end) {
        for (int mb = start; mb < end; ++mb) {
            const int T = logit_lengths[mb];
            const int U = target_lengths[mb] + 1;

            ProbT* log_probs = logits + mb * batch_size;
            ProbT* batch_grads = grads + mb * batch_size;
            const int* labels = U == 1 ? target : target + mb * (max_U - 1);
            CpuRNNT_index idx(U, max_U, minibatch, alphabet_size);

            ProbT* workspace = new (std::nothrow) ProbT[T * U * kRank * kRank]();
            if (workspace == nullptr) {
                KERNEL_LOG_ERROR("[RNNT_LOSS] new workspace failed.");
                status = KERNEL_STATUS_INNER_ERROR;
                break;
            }
            ProbT* alphas = workspace;
            ProbT* betas = workspace + T * U;
            ProbT* log_probs2 = workspace + T * U * kRank;

            for (int i = 0; i < T * U; ++i) {
                int u = i % U;
                int t = i / U;
                int offset = i * kRank;
                log_probs2[offset] = log_probs[idx(t, u, blank)];
                if (u < U - 1)
                    log_probs2[offset + 1] = log_probs[idx(t, u, labels[u])];
            }

            ProbT llForward = ComputeAlphas<ProbT>(log_probs2, T, U, alphas, idx);
            ProbT llBackward = ComputeBatas<ProbT>(log_probs2, T, U, betas, idx);

            ProbT loglike = betas[0];
            for (int i = 0; i < T * U; ++i) {
                int u = i % U;
                int t = i / U;
                if (t < T - 1) {
                    ProbT g = alphas[idx(t, u)] + betas[idx(t + 1, u)];
                    batch_grads[idx(t, u, blank)] = -std::exp(log_probs2[idx(t, u) * kRank] + g - loglike);
                }
                if (u < U - 1) {
                    ProbT g = alphas[idx(t, u)] + betas[idx(t, u + 1)];
                    batch_grads[idx(t, u, labels[u])] = -std::exp(log_probs2[idx(t, u) * kRank + 1] + g - loglike);
                }
            }
            batch_grads[idx(T - 1, U - 1, blank)] = -std::exp(log_probs2[idx(T - 1, U - 1) * kRank] +
                                                              alphas[idx(T - 1, U - 1)] - loglike);

            ProbT diff = std::abs(llForward - llBackward);
            if (diff > 1e-1) {
                KERNEL_LOG_WARN("WARNING: [RNNT_LOSS] Forward backward likelihood mismatch [%f]", diff);
            }
            costs[mb] = -llForward;
            delete[] workspace;
        }
    };
    KERNEL_HANDLE_ERROR(aicpu::CpuKernelUtils::ParallelFor(ctx, data_num, data_num / max_core_num, shard_compute),
                        "[RNNT_LOSS] CpuKernelUtils::ParallelFor failed.");
    return status.load();
}

OPS_NN_REGISTER_CPU_KERNELV2(kRNNTLoss, RNNTLossCpuKernel);
} // namespace aicpu
