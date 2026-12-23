# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import pytest
import torch


@pytest.fixture(scope="module")
def grad_op():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("Requires an Ascend NPU")
    import cann_ops_nn

    return cann_ops_nn.chunk_loss_grad


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "tokens,hidden,vocab",
    [
        (512, 128, 2),
        (1024, 129, 64),
        (2048, 129, 4096),
        (4096, 2048, 4096),
        (8192, 2048, 4096),
        (4096, 2049, 128),  # Reuse both slots, including a one-column tail.
        (8192, 128, 2),
        (8193, 128, 2),  # One zero row in the last window.
        (16384, 128, 2),
    ],
)
def test_dw_window_cancellation(grad_op, tokens, hidden, vocab, dtype):
    # With zero logits, every row has exactly the same softmax gradient.
    # Opposite outer quarters cancel. Only the small middle rows contribute.
    window = min(tokens, 8192)
    quarter = window // 4
    large = 65536.0 / window
    values = torch.zeros(tokens, dtype=dtype)
    for start in range(0, tokens - window + 1, window):
        values[start : start + quarter] = large
        values[start + quarter : start + 3 * quarter] = 2.0**-14
        values[start + 3 * quarter : start + window] = -large
    x = values[:, None].expand(-1, hidden).contiguous().npu()
    w = torch.zeros((vocab, hidden), device="npu", dtype=dtype)
    labels = torch.zeros(tokens, device="npu", dtype=torch.int64)
    maximum = torch.zeros(tokens, device="npu", dtype=torch.float32)
    denominator = torch.full_like(maximum, vocab)
    grad = torch.ones(1, device="npu", dtype=torch.float32)
    actual = grad_op(x, w, labels, maximum, denominator, grad)

    total = (tokens // window) * 2 * quarter * 2.0**-14
    expected = torch.full((vocab, hidden), total / vocab, dtype=dtype)
    expected[0] = total * (1.0 / vocab - 1.0)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("tokens", [512, 1024, 1025, 2048])
def test_dw_wide_short_window(grad_op, tokens, dtype):
    # Cover one block, a one-row tail and two full blocks with the same
    # output shape. Dyadic inputs keep the expected sum exact in FP32.
    hidden, vocab = 2048, 4096
    generator = torch.Generator().manual_seed(507)
    x = torch.randint(-8, 9, (tokens, hidden), generator=generator).to(dtype) / 4
    labels = torch.zeros(tokens, dtype=torch.int64)
    labels[1::7] = -100
    w = torch.zeros((vocab, hidden), device="npu", dtype=dtype)
    maximum = torch.zeros(tokens, device="npu", dtype=torch.float32)
    denominator = torch.full_like(maximum, vocab)
    grad = torch.ones(1, device="npu", dtype=torch.float32)
    actual = grad_op(x.npu(), w, labels.npu(), maximum, denominator, grad)

    row_sum = x[labels != -100].float().sum(dim=0)
    # The GEMM takes the softmax gradient in the input dtype.
    coeff = torch.full((vocab, 1), 1.0 / vocab, dtype=dtype)
    coeff[0] = 1.0 / vocab - 1.0
    expected = (coeff.float() * row_sum).to(dtype)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
