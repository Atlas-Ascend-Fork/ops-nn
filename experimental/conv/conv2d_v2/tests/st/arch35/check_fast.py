# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Run against the installed custom OPP with the intended NPU visible as device 0."""

import torch
import torch.nn.functional as F
import torch_npu  # noqa: F401


def operand(value):
    if value.dtype == torch.float32 and torch.npu.conv.allow_hf32:
        # The random inputs are finite. Keep the top ten fraction bits with ties to even.
        bits = value.view(torch.int32)
        return ((bits + 4095 + ((bits >> 13) & 1)) & -8192).view(torch.float32)
    return value.float()


def check(dtype, channels, length, taps, pad, dilation, biased, nlc=False, batch=1):
    x = torch.randn(batch, channels, length).to(dtype)
    w = torch.randn(channels, 1, taps).to(dtype)
    b = torch.randn(channels).to(dtype) if biased else None
    options = dict(padding=pad, dilation=dilation, groups=channels)
    ref = F.conv1d(operand(x), operand(w), b.float() if biased else None, **options).to(
        dtype
    )
    src = x.transpose(1, 2).contiguous().npu().transpose(1, 2) if nlc else x.npu()
    actual = F.conv1d(src, w.npu(), b.npu() if biased else None, **options).cpu()
    tol = 1e-4 if dtype == torch.float32 else 0.01
    torch.testing.assert_close(
        actual,
        ref,
        atol=tol,
        rtol=tol,
        msg=lambda msg: f"{dtype} N={batch} C={channels} L={length} K={taps} bias={biased} nlc={nlc}\n{msg}",
    )


if __name__ == "__main__":
    torch.manual_seed(3510)
    torch.set_num_threads(1)
    torch.npu.set_device(0)
    cases = [
        (16, 3, 4, 1, 1),
        (17, 4, 4, 0, 1),
        (65, 5, 4, 0, 1),
        (3, 16, 2, 1, 1),
        (31, 63, 3, 2, 2),
        (91, 127, 5, 4, 2),
        (19, 129, 6, 5, 1),
        (35, 4096, 7, 3, 1),
        (57, 4099, 8, 7, 2),
        (5, 8193, 9, 4, 1),
        (128, 4096, 4, 3, 1),
        (7, 513, 16, 7, 16),
    ]
    for dt, hf32 in (
        (torch.float32, True),
        (torch.float32, False),
        (torch.bfloat16, False),
    ):
        torch.npu.conv.allow_hf32 = hf32
        # On Ascend 950, batch two and inputs shorter than the filter exercise the fallback.
        for batch in (1, 2):
            for shape in cases:
                for bias in (False, True):
                    check(dt, *shape, bias, batch=batch)
    for bias in (False, True):
        check(torch.bfloat16, 256, 5, 4, 0, 1, bias, batch=1)
    for batch in (1, 2):
        for length in (1, 126, 127, 128, 129, 257, 4096):
            for bias in (False, True):
                check(torch.bfloat16, 256, length, 4, 3, 1, bias, nlc=True, batch=batch)
    x = torch.randn(2, 3, 23, 21)
    w = torch.randn(5, 3, 3, 3)
    torch.testing.assert_close(
        F.conv2d(x.npu(), w.npu()).cpu(), F.conv2d(x, w), atol=1e-4, rtol=1e-4
    )
    # Reuse each tensor to check that the depthwise fast path switches precision
    # on every launch.
    x = torch.randn(1, 128, 4096)
    w = torch.randn(128, 1, 8)
    xn, wn = x.npu(), w.npu()
    for hf32 in (True, False, True, False):
        torch.npu.conv.allow_hf32 = hf32
        ref = F.conv1d(operand(x), operand(w), padding=3, groups=128)
        actual = F.conv1d(xn, wn, padding=3, groups=128).cpu()
        torch.testing.assert_close(actual, ref, atol=1e-4, rtol=1e-4)

    # Reuse each tensor to check dense fallback behavior on every launch.
    x = torch.randn(2, 64, 128)
    w = torch.randn(64, 64, 3)
    xn, wn = x.npu(), w.npu()
    for hf32 in (False, True, False):
        torch.npu.conv.allow_hf32 = hf32
        actual = F.conv1d(xn, wn, padding=1).cpu()
        ref_fp32 = F.conv1d(x, w, padding=1)
        if not hf32:
            torch.testing.assert_close(actual, ref_fp32, atol=1e-4, rtol=1e-4)
            continue
        ref_hf32 = F.conv1d(operand(x), operand(w), padding=1)
        # The stock Conv2DV2 fallback permits either FP32 or HF32 precision when
        # enabled.
        if not torch.allclose(actual, ref_fp32, atol=1e-4, rtol=1e-4):
            torch.testing.assert_close(actual, ref_hf32, atol=1e-4, rtol=1e-4)
    print("All extra depthwise cases and dense Conv1d and Conv2d fallbacks passed")
