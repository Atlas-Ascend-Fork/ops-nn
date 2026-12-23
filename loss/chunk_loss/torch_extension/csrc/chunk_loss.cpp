/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#include <torch/extension.h>
#include "aclnn_common.h"

namespace {
void CheckInputs(const at::Tensor& hidden, const at::Tensor& weight, const at::Tensor& labels)
{
    TORCH_CHECK(
        torch_npu::utils::is_npu(hidden) && weight.device() == hidden.device() && labels.device() == hidden.device(),
        "ChunkLoss inputs must be on the same NPU");
    TORCH_CHECK(hidden.dim() == 2 && weight.dim() == 2 && labels.dim() == 1 && hidden.size(1) == weight.size(1) &&
                    hidden.size(0) == labels.size(0),
                "Expected hidden [M,H], weight [V,H], labels [M]");
}

auto ChunkLoss(const at::Tensor& hidden, const at::Tensor& weight, const at::Tensor& labels, double alpha,
               int64_t ignoreIndex)
{
    CheckInputs(hidden, weight, labels);
    const c10::OptionalDeviceGuard device_guard(hidden.device());
    auto options = hidden.options().dtype(at::kFloat);
    auto loss = at::empty({}, options);
    auto maximum = at::empty(labels.sizes(), options);
    auto sum = at::empty(labels.sizes(), options);
    auto dh = at::empty(hidden.sizes(), hidden.options());
    ACLNN_CMD(aclnnChunkLoss, hidden, weight, labels, alpha, ignoreIndex, loss, maximum, sum, dh);
    return std::make_tuple(loss, maximum, sum, dh);
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("chunk_loss", &ChunkLoss); }
