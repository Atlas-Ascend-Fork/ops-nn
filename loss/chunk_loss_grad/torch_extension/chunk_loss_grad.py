# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import torch
from cann_ops_nn.op_builder import OpBuilder, get_as_library
from torch.library import impl


class ChunkLossGradOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("chunk_loss_grad")

    def sources(self):
        return [self.resolve_source("chunk_loss_grad.cpp")]

    def schema(self):
        return (
            "chunk_loss_grad(Tensor hidden, Tensor weight, Tensor labels, "
            "Tensor softmax_max, Tensor softmax_sum, "
            "Tensor grad_output, float alpha=1.0, int ignore_index=-100) -> Tensor"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def chunk_loss_grad_meta(
            hidden,
            weight,
            labels,
            softmax_max,
            softmax_sum,
            grad_output,
            alpha=1.0,
            ignore_index=-100,
        ):
            torch._check(
                hidden.dtype in (torch.float16, torch.bfloat16),
                lambda: "hidden must be float16 or bfloat16",
            )
            torch._check(
                weight.dtype == hidden.dtype,
                lambda: "weight and hidden must have the same dtype",
            )
            torch._check(
                grad_output.dtype == torch.float32,
                lambda: "grad_output must be float32",
            )
            inputs = (hidden, weight, labels, softmax_max, softmax_sum, grad_output)
            torch._check(
                all(t.device == hidden.device for t in inputs),
                lambda: "all inputs must be on the same device",
            )
            torch._check(
                all(t.layout == torch.strided for t in inputs),
                lambda: "all inputs must have strided layout",
            )
            torch._check(hidden.dim() == 2, lambda: "hidden must have shape [N, H]")
            torch._check(weight.dim() == 2, lambda: "weight must have shape [V, H]")
            n, h = hidden.shape
            v = weight.size(0)
            torch._check(
                weight.size(1) == h,
                lambda: "weight and hidden must have the same hidden size",
            )
            for name, tensor, dtype in (
                ("labels", labels, torch.int64),
                ("softmax_max", softmax_max, torch.float32),
                ("softmax_sum", softmax_sum, torch.float32),
            ):
                torch._check(
                    tensor.dtype == dtype,
                    lambda name=name, dtype=dtype: f"{name} must have dtype {dtype}",
                )
                torch._check(
                    tensor.dim() == 1 and tensor.size(0) == n,
                    lambda name=name: f"{name} must have shape [N]",
                )
            torch._check(
                grad_output.dim() == 0
                or (grad_output.dim() == 1 and grad_output.size(0) == 1),
                lambda: "grad_output must be a scalar or have shape [1]",
            )

            for name, size in (("N", n), ("H", h), ("V", v)):
                torch._check(size > 0, lambda name=name: f"{name} must be positive")
                torch._check(
                    size <= torch.iinfo(torch.int32).max,
                    lambda name=name: f"{name} must fit in int32",
                )
            # ACLNN uses int64 byte offsets for float32 intermediates.
            max_elements = torch.iinfo(torch.int64).max // 4
            torch._check(
                n * h <= max_elements, lambda: "N * H exceeds the float32 element limit"
            )
            torch._check(
                v * h <= max_elements, lambda: "V * H exceeds the float32 element limit"
            )

            # Half the smallest float32 subnormal rounds to zero.
            fp32 = torch.finfo(torch.float32)
            torch._check(
                fp32.tiny * fp32.eps / 2 < alpha <= fp32.max,
                lambda: "alpha must be finite and positive after conversion to float32",
            )
            return weight.new_empty(weight.shape)


builder = ChunkLossGradOpBuilder()
builder._ensure_initialized()


@impl(get_as_library(), builder.name, "PrivateUse1")
def chunk_loss_grad(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    softmax_max: torch.Tensor,
    softmax_sum: torch.Tensor,
    grad_output: torch.Tensor,
    alpha: float = 1.0,
    ignore_index: int = -100,
) -> torch.Tensor:
    """计算 ChunkLoss 对投影权重的梯度。

    Args:
        hidden: 前向隐藏状态，shape 为 ``[N, H]``，dtype 为 float16 或 bfloat16。
        weight: 投影权重，shape 为 ``[V, H]``，dtype 与 ``hidden`` 一致。
        labels: 标签，shape 为 ``[N]``，dtype 为 int64。
        softmax_max: 前向 Softmax 的逐行最大值，shape 为 ``[N]``，dtype 为 float32。
        softmax_sum: 前向 Softmax 的逐行指数和，shape 为 ``[N]``，dtype 为 float32。
        grad_output: 上游梯度，shape 为 ``[]`` 或 ``[1]``，dtype 为 float32。
        alpha: 损失归一化系数，默认值为 1.0。
        ignore_index: 忽略的标签值，默认值为 -100。

    Returns:
        shape 和 dtype 与 ``weight`` 相同的权重梯度。
    """
    if grad_output.dim() == 0:
        grad_output = grad_output.reshape(1)
    op_module = builder.load()
    return op_module.chunk_loss_grad(
        hidden,
        weight,
        labels,
        softmax_max,
        softmax_sum,
        grad_output,
        alpha,
        ignore_index,
    )
