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
from torch.library import impl

from cann_ops_nn.op_builder import OpBuilder, get_as_library


class ChunkLossOpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("chunk_loss")

    def sources(self):
        return [self.resolve_source("chunk_loss.cpp")]

    def schema(self):
        return (
            "chunk_loss(Tensor hidden, Tensor weight, Tensor labels, float alpha=1.0, "
            "int ignore_index=-100) -> (Tensor, Tensor, Tensor, Tensor)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def forward_meta(hidden, weight, labels, alpha=1.0, ignore_index=-100):
            loss = hidden.new_empty((), dtype=torch.float32)
            shape = (hidden.size(0),)
            return (
                loss,
                loss.new_empty(shape),
                loss.new_empty(shape),
                hidden.new_empty(hidden.shape),
            )


builder = ChunkLossOpBuilder()
builder._ensure_initialized()


@impl(get_as_library(), builder.name, "PrivateUse1")
def chunk_loss(hidden, weight, labels, alpha=1.0, ignore_index=-100):
    return builder.load().chunk_loss(hidden, weight, labels, alpha, ignore_index)


def _setup_context(ctx, inputs, output):
    hidden, weight, labels, ctx.alpha, ctx.ignore_index = inputs
    _, maximum, total, dh = output
    ctx.mark_non_differentiable(maximum, total, dh)
    ctx.set_materialize_grads(False)
    state = (hidden, weight, labels, maximum, total) if ctx.needs_input_grad[1] else ()
    if ctx.needs_input_grad[0]:
        state += (dh,)
    ctx.save_for_backward(*state)


def _backward(ctx, grad_loss, *unused):
    state = ctx.saved_tensors
    # The forward kernel has already applied alpha to dh.
    grad_hidden = None
    if ctx.needs_input_grad[0]:
        dh = state[-1]
        grad_hidden = (dh.float() * grad_loss).to(dh.dtype)
    grad_weight = None
    if ctx.needs_input_grad[1]:
        if not hasattr(torch.ops.cann_ops_nn, "chunk_loss_grad"):
            raise RuntimeError(
                "ChunkLoss weight gradients require chunk_loss_grad. "
                "Build with --ops=chunk_loss,chunk_loss_grad."
            )
        hidden, weight, labels, maximum, total = state[:5]
        grad_weight = torch.ops.cann_ops_nn.chunk_loss_grad(
            hidden,
            weight,
            labels,
            maximum,
            total,
            grad_loss,
            ctx.alpha,
            ctx.ignore_index,
        )
    return grad_hidden, grad_weight, None, None, None


torch.library.register_autograd(
    "cann_ops_nn::chunk_loss",
    _backward,
    setup_context=_setup_context,
    lib=get_as_library(),
)
