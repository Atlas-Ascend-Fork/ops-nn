# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check eager dispatch and the documented TorchAir GE limitation."""

import pytest
import torch


@pytest.fixture
def inputs():
    pytest.importorskip("torch_npu")
    if not torch.npu.is_available():
        pytest.skip("An Ascend NPU is required")
    import cann_ops_nn  # noqa: F401

    m, k, n = 2, 64, 128
    x1 = torch.full((m, k), 0.125).to(torch.float8_e4m3fn).npu()
    x2 = torch.full((k, n), 0.125).to(torch.float8_e4m3fn).npu()
    x1_scale = (
        torch.full((m, 1, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()
    )
    x2_scale = (
        torch.full((1, n, 2), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu).npu()
    )
    return x1, x2, x1_scale, x2_scale


def _run_op(x1, x2, x1_scale, x2_scale):
    return torch.ops.cann_ops_nn.quant_matmul_activation_quant.default(
        x1, x2, x2_scale, x1_scale=x1_scale, activation_type="gelu_tanh"
    )


def test_eager_dispatches_to_npu(inputs):
    y, y_scale = _run_op(*inputs)
    torch.npu.synchronize()
    assert y.shape == (2, 128)
    assert y_scale.shape == (2, 2, 2)
    assert y.dtype == torch.float8_e4m3fn
    assert y_scale.dtype == torch.float8_e8m0fnu
    assert y.device == y_scale.device == inputs[0].device


def test_torchair_ge_reports_missing_converter(inputs):
    torchair = pytest.importorskip("torchair")
    from torch._dynamo.exc import BackendCompilerFailed

    compiled = torch.compile(
        _run_op, backend=torchair.get_npu_backend(), fullgraph=True
    )
    op = r"cann_ops_nn\.quant_matmul_activation_quant\.default"
    with pytest.raises(
        BackendCompilerFailed,
        match=rf"{op} ge_converter is not implemented|Failed to auto-generated converter for {op} to AscendIR",
    ):
        compiled(*inputs)
