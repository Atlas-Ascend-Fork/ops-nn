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

# Kernel / GEIR 用 op_name 注册；ACLNN 按实际 API 名注册。
__spec__ = {
    "add_layer_norm_quant": "AddLayerNormQuantTestSpec",
    "aclnnAddLayerNormQuant": "AclnnAddLayerNormQuantTestSpec",
}


def _tensor(value):
    """Storage-only NumPy bridge; arithmetic belongs to the Torch reference."""
    if value is None or isinstance(value, torch.Tensor):
        return value
    array = np.ascontiguousarray(value)
    if str(array.dtype) == "bfloat16":
        return torch.from_numpy(array.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(array)


def _normalize_quant_mode(quant_mode):
    """对齐 executor 的字符串属性归一化：去引号、strip、小写，避免 '"static"'
    或 'Static' 被误判为 dynamic。"""
    if isinstance(quant_mode, str):
        return quant_mode.strip().strip('"').strip("'").lower()
    return quant_mode


def _numpy(value, bfloat_dtype=None):
    value = value.detach().cpu().contiguous()
    if value.dtype == torch.bfloat16:
        if bfloat_dtype is None:
            raise TypeError("BF16 output requires the physical NumPy BF16 carrier")
        return value.view(torch.uint16).numpy().view(bfloat_dtype)
    return value.numpy()


def _compute_torch(
    tensors, quant_mode, epsilon, div_mode, kt, compute_dtype, additional_output
):
    """调用参考实现并把未定义输出位置为 None。

    tensors 为 9 元 torch 张量（None 表示可选输入缺失）。返回 (y1, y2, x,
    out_scales1, out_scales2) 5 元组，未定义位为 None（TTK SUPPRESSED 跳过比对）。
    """
    quant_mode = _normalize_quant_mode(quant_mode)
    x1, x2, gamma, beta, bias, scales1, scales2, zero_points1, zero_points2 = tensors
    outputs = list(
        _REFERENCE.add_layer_norm_quant_golden(
            x1,
            x2,
            gamma,
            beta,
            bias,
            scales1,
            scales2,
            zero_points1,
            zero_points2,
            quant_mode,
            epsilon,
            div_mode,
            kt,
            compute_dtype=compute_dtype,
        )
    )
    # y2 仅在 scales2 存在时有效；x 仅在 additional_output 开启时有效。
    if scales2 is None:
        outputs[1] = None
    if not additional_output:
        outputs[2] = None
    # out_scales 仅在 dynamic 模式有效；dynamic 且 scales2 缺失时 out_scales2 无效。
    if quant_mode == "static":
        outputs[3] = outputs[4] = None
    elif scales2 is None:
        outputs[4] = None
    return tuple(outputs)


def _kt_and_compute_dtype(x1_dtype, golden_mode):
    """由 x1 的物理 dtype 与 golden 模式推导内核 dtype 标记与计算精度。"""
    if golden_mode == "Promote":
        # Promote 传入的是已抬升的载体，不臆造低精度 KT，也不把中间量降回低精度。
        return 3, torch.float64
    kt = {torch.float16: 1, torch.bfloat16: 2, torch.float32: 3}.get(x1_dtype)
    if kt is None:
        raise TypeError("Enable requires physical FP16, BF16 or FP32 inputs")
    return kt, torch.float32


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
    """Kernel / GEIR golden：收 numpy.ndarray，回 numpy.ndarray（5 输出）。"""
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
    kt, compute_dtype = _kt_and_compute_dtype(tensors[0].dtype, mode)
    if mode == "Promote":
        tensors = tuple(v.to(compute_dtype) if v is not None else None for v in tensors)
    outputs = _compute_torch(
        tensors, quant_mode, epsilon, div_mode, kt, compute_dtype, additional_output
    )
    return tuple(None if v is None else _numpy(v, physical_dtype) for v in outputs)


def aclnn_add_layer_norm_quant_golden(
    x1,
    x2,
    gamma,
    beta,
    biasOptional=None,
    scales1Optional=None,
    scales2Optional=None,
    zeroPoints1Optional=None,
    zeroPoints2Optional=None,
    quantMode="dynamic",
    epsilon=1e-5,
    additionalOutput=False,
    divMode=True,
    y1Out=None,
    y2Out=None,
    xOut=None,
    outScales1Out=None,
    outScales2Out=None,
    **kwargs,
):
    """ACLNN golden：收 torch.Tensor（C 头文件形参序），回 5 元 torch 张量列表。

    参数序对齐 aclnnAddLayerNormQuantGetWorkspaceSize（不含 workspaceSize/executor）：
    x1, x2, gamma, beta, biasOptional, scales1Optional, scales2Optional,
    zeroPoints1Optional, zeroPoints2Optional, quantMode, epsilon, additionalOutput,
    divMode, y1Out, y2Out, xOut, outScales1Out, outScales2Out。
    """
    if isinstance(additionalOutput, str):
        additionalOutput = additionalOutput.lower() == "true"
    additional_output = bool(additionalOutput)
    if isinstance(divMode, str):
        divMode = divMode.lower() == "true"

    tensors = (
        x1,
        x2,
        gamma,
        beta,
        biasOptional,
        scales1Optional,
        scales2Optional,
        zeroPoints1Optional,
        zeroPoints2Optional,
    )
    mode = kwargs.get("golden_mode", "Enable")
    kt, compute_dtype = _kt_and_compute_dtype(tensors[0].dtype, mode)
    if mode == "Promote":
        tensors = tuple(v.to(compute_dtype) if v is not None else None for v in tensors)
    return list(
        _compute_torch(
            tensors, quantMode, epsilon, divMode, kt, compute_dtype, additional_output
        )
    )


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


class AclnnAddLayerNormQuantTestSpec(AddLayerNormQuantTestSpec):
    # 仅将 CPU golden 换成接收 torch.Tensor 的入口，tolerance 沿用。
    golden = staticmethod(aclnn_add_layer_norm_quant_golden)
