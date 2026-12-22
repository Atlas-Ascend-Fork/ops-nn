#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""QuantizedBatchNorm golden：QuantizedBatchNorm 单算子参考实现。

kernel / GEIR = ``QuantizedBatchNorm``（numpy 入/出）：输入为 4D NCHW，公式为
    x' = (x - inputZeroPoint) * inputScale
    y  = (x' - mean) / sqrt(var + epsilon) * weight + bias   （按 channel 广播）
    output = round(y / outputScale + outputZeroPoint)
``round`` 为四舍五入（round half away from zero，round(0.5) = 1、
round(-0.5) = -1），随后按输出 dtype 饱和（INT8 → [-128, 127]）。计算在
FLOAT32 中完成；实现逐位镜像内核 ``CalAlphaAndBetaWithQuantTensor`` 的
alpha/beta 融合运算序，避免 fp32 边界上的 round 翻转差异。kernel 流程的
scale / zeroPoint 为 (1,) 张量。

aclnn = ``aclnnQuantizedBatchNorm``（torch 入/出）：scale / zeroPoint 为标量，
输出与输入同 shape 同 dtype。
"""

import numpy as np
import torch

__golden__ = {
    "kernel": {"quantized_batch_norm": "quantized_batch_norm_golden"},
    "aclnn": {"aclnnQuantizedBatchNorm": "aclnn_quantized_batch_norm_golden"},
}

__spec__ = {
    "quantized_batch_norm": "QuantizedBatchNormSpec",  # Kernel / GEIR（键与 csv op_name 一致）
    "aclnnQuantizedBatchNorm": "AclnnQuantizedBatchNormSpec",  # ACLNN
}

_INT_BOUNDS = {
    "int8": (-128, 127),
    "uint8": (0, 255),
    "int32": (-2147483648, 2147483647),
}


def _scalar(value):
    """取标量值：兼容 python 标量、0-d 张量与 (1,) 数组。"""
    array = np.asarray(value)
    return array.reshape(-1)[0].item()


def _round_half_away(z):
    """四舍五入（round half away from zero）：round(0.5)=1、round(-0.5)=-1。"""
    return np.sign(z) * np.floor(np.abs(z) + np.float32(0.5))


def _core(
    x,
    mean,
    var,
    input_scale,
    input_zero_point,
    output_scale,
    output_zero_point,
    weight,
    bias,
    epsilon,
):
    """核心计算（numpy，FLOAT32）：返回量化后的整数结果（已按 dtype 饱和）。

    运算序逐位镜像 ``quantized_batch_norm_welford.h`` 的内核实现，避免
    golden 与内核在 fp32 边界（round 半途翻转）上的差异：

    - ``CalAlphaAndBetaWithQuantTensor``：alpha = (weight/sqrt(var+eps)) *
      (inputScale/outputScale)；beta = ((-(weight/sqrt(var+eps))*mean)+bias) *
      (1/outputScale)；inputScale 折叠进 alpha（x 只减 inputZeroPoint）。
    - ``CalcYAndCopyOut`` + ``QuantX``：y_f = alpha*(x-inputZeroPoint) +
      beta + outputZeroPoint；CAST_ROUND 四舍五入（half away from zero）后
      按输出 dtype 饱和。
    """
    dtype_name = x.dtype.name
    in_scale = np.float32(_scalar(input_scale))
    out_scale = np.float32(_scalar(output_scale))
    in_zp = np.float32(_scalar(input_zero_point))
    out_zp = np.float32(_scalar(output_zero_point))

    channel_shape = [1] * x.ndim
    channel_shape[1] = x.shape[1]
    mean_c = mean.astype(np.float32).reshape(channel_shape)
    var_c = var.astype(np.float32).reshape(channel_shape)
    weight_c = (
        weight.astype(np.float32).reshape(channel_shape)
        if weight is not None
        else np.ones(channel_shape, np.float32)
    )
    bias_c = (
        bias.astype(np.float32).reshape(channel_shape)
        if bias is not None
        else np.zeros(channel_shape, np.float32)
    )

    # CalAlphaAndBetaWithQuantTensor（fp32 链，逐位镜像内核运算序）
    rstd = np.sqrt(var_c + np.float32(epsilon))
    wr = weight_c / rstd
    neg_wr = wr * np.float32(-1.0)
    alpha = wr * np.float32(in_scale / out_scale)
    beta = (neg_wr * mean_c + bias_c) * np.float32(np.float32(1.0) / out_scale)

    # CalcYAndCopyOut + QuantX
    y_f = alpha * (x.astype(np.float32) - in_zp) + beta + out_zp
    y_out = _round_half_away(y_f)
    lo, hi = _INT_BOUNDS[dtype_name]
    return np.clip(y_out, lo, hi).astype(x.dtype)


def quantized_batch_norm_golden(
    x,
    mean,
    var,
    input_scale,
    input_zero_point,
    output_scale,
    output_zero_point,
    weight=None,
    bias=None,
    epsilon=1e-5,
    **kwargs,
):
    """Kernel/GEIR golden：numpy 入/出，返回 [y]。"""
    y_out = _core(
        x,
        mean,
        var,
        input_scale,
        input_zero_point,
        output_scale,
        output_zero_point,
        weight,
        bias,
        epsilon,
    )
    return [y_out]


def aclnn_quantized_batch_norm_golden(
    input,
    mean,
    var,
    inputScale,
    inputZeroPoint,
    outputScale,
    outputZeroPoint,
    weight=None,
    bias=None,
    epsilon=1e-5,
    output=None,
    **kwargs,
):
    """ACLNN golden：torch 入/出，返回 [output]。

    参数位置跟随 aclnnQuantizedBatchNormGetWorkspaceSize（不含 workspaceSize
    与 executor）；scale / zeroPoint 为标量。
    """
    x_np = np.ascontiguousarray(input.detach().numpy())
    weight_np = (
        None if weight is None else np.ascontiguousarray(weight.detach().numpy())
    )
    bias_np = None if bias is None else np.ascontiguousarray(bias.detach().numpy())
    y_out = _core(
        x_np,
        np.ascontiguousarray(mean.detach().numpy()),
        np.ascontiguousarray(var.detach().numpy()),
        inputScale,
        inputZeroPoint,
        outputScale,
        outputZeroPoint,
        weight_np,
        bias_np,
        epsilon,
    )
    return [torch.from_numpy(y_out)]


def quantized_batch_norm_compare(y_npu, y_gold, compare_context=None, **kwargs):
    """量化输出判定：|npu - golden| <= 1。

    golden 与内核同为 fp32 计算链，差异只出现在 round 半途边界上的 ±1
    翻转（运算序 ULP 差异，量化语义可接受）；绝对误差 >= 2 判 FAIL，
    真实缺陷不会漏报。int8/uint8/int32 三种量化输出统一使用本判据
    （TTK 内建 quant 标准仅覆盖 int4/int8，故经 Spec.compare 自定义）。

    round 语义探针用例（``qbn_round_probe_`` 前缀）例外：以退化区间构造
    确定性输入，使 y_f 精确落在 k+0.5 舍入边界（全 fp32 精确表示，无
    ULP 噪声），此时按 0 误差判定——若内核实际舍入模式与文档的
    round-half-away-from-zero 不符（如 CAST_RINT 的 half-even），
    探针会以 ±1 差异 FAIL，从而锁死 round 语义不被常规容差掩盖。
    """
    exact = False
    if compare_context is not None:
        name = str(getattr(compare_context, "testcase_name", "") or "")
        exact = name.startswith("qbn_round_probe")
    a = np.asarray(y_npu)
    e = np.asarray(y_gold)
    if a.size != e.size:
        return {
            "pass": False,
            "precision": 0.0,
            "error_info": f"y size mismatch: {a.size} vs {e.size}",
        }
    diff = np.abs(a.astype(np.int64) - e.astype(np.int64))
    threshold = 0 if exact else 1
    bad = int(np.count_nonzero(diff > threshold))
    total = int(a.size)
    precision = 100.0 if total == 0 else (total - bad) / total * 100.0
    return {
        "pass": bad == 0,
        "precision": precision,
        "error_info": None
        if bad == 0
        else f"y |err|>{threshold}: {bad}/{total} elements",
    }


class QuantizedBatchNormSpec:
    """kernel/GEIR 流程：numpy 入/出，1 输出（量化整型，自定义判据）。"""

    golden = quantized_batch_norm_golden
    compare = quantized_batch_norm_compare


class AclnnQuantizedBatchNormSpec:
    """aclnn 流程：torch 入/出，1 输出（量化整型，自定义判据）。"""

    golden = aclnn_quantized_batch_norm_golden
    compare = quantized_batch_norm_compare
