#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import importlib.util
from pathlib import Path

import numpy as np
import torch

_REFERENCE_PATH = (
    Path(__file__).resolve().with_name("add_layer_norm_quant_reference.py")
)
_REFERENCE_SPEC = importlib.util.spec_from_file_location(
    "_add_lnq_reference_kernel", _REFERENCE_PATH
)
_REFERENCE = importlib.util.module_from_spec(_REFERENCE_SPEC)
_REFERENCE_SPEC.loader.exec_module(_REFERENCE)

__spec__ = {"add_layer_norm_quant": "AddLayerNormQuantTestSpec"}


def _tensor(value):
    """Storage-only NumPy bridge; arithmetic belongs to the Torch reference."""
    if value is None or isinstance(value, torch.Tensor):
        return value
    array = np.ascontiguousarray(value)
    if str(array.dtype) == "bfloat16":
        return torch.from_numpy(array.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(array)


def _numpy(value, bfloat_dtype=None):
    value = value.detach().cpu().contiguous()
    if value.dtype == torch.bfloat16:
        if bfloat_dtype is None:
            raise TypeError("BF16 output requires the physical NumPy BF16 carrier")
        return value.view(torch.uint16).numpy().view(bfloat_dtype)
    return value.numpy()


def golden(
    x1,
    x2,
    gamma,
    beta,
    bias,
    scales1,
    scales2,
    zero_points1,
    zero_points2,
    quant_mode="dynamic",
    epsilon=1e-5,
    additional_output=False,
    div_mode=True,
    **kwargs,
):
    """Five positional references; None marks only contract-undefined outputs."""
    physical_dtype = getattr(x1, "dtype", None)
    tensors = tuple(
        _tensor(v)
        for v in (
            x1,
            x2,
            gamma,
            beta,
            bias,
            scales1,
            scales2,
            zero_points1,
            zero_points2,
        )
    )
    mode = kwargs.get("golden_mode", "Enable")
    if mode == "Promote":
        # Actual TTK 9a05 supplies promoted carriers, not original dtype metadata.
        # Do not invent a physical KT or cast promoted intermediates to low precision.
        kt = 3
        compute_dtype = torch.float64
        tensors = tuple(v.to(compute_dtype) if v is not None else None for v in tensors)
    else:
        kt = {torch.float16: 1, torch.bfloat16: 2, torch.float32: 3}.get(
            tensors[0].dtype
        )
        if kt is None:
            raise TypeError("Enable requires physical FP16, BF16 or FP32 inputs")
        compute_dtype = torch.float32
    outputs = list(
        _REFERENCE.add_layer_norm_quant_golden(
            *tensors, quant_mode, epsilon, div_mode, kt, compute_dtype=compute_dtype
        )
    )
    if scales2 is None:
        outputs[1] = None
    if not additional_output:
        outputs[2] = None
    if quant_mode == "static":
        outputs[3] = outputs[4] = None
    elif scales2 is None:
        outputs[4] = None
    return tuple(None if v is None else _numpy(v, physical_dtype) for v in outputs)


class AddLayerNormQuantTestSpec:
    # y1/y2 为 int8 量化输出，按 1 LSB 量化判据比较；ptol 容忍量化阶跃边界。
    # 浮点输出与 out_scales 按相对误差统计判（同 add_rms_norm_quant）；本机无 XPU 三方腿，不用 cross_check。
    tolerance = {
        "int8": {"standard": "quant", "ptol": 0.001},
        "float16": {"standard": "stat_rel_err"},
        "bfloat16": {"standard": "stat_rel_err"},
        "float32": {"standard": "stat_rel_err"},
    }
    golden = staticmethod(golden)
