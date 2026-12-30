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

import numpy as np

__golden__ = {
    "kernel": {"rms_norm": "rms_norm_golden"},
    "aclnn": {"aclnnRmsNorm": "aclnn_rms_norm_golden"},
    "e2e": {"torch_npu.npu_rms_norm": "aclnn_rms_norm_golden"},
}


# Kernel / GEIR 共用算子名；ACLNN / Torch 按实际 API 名注册。
__spec__ = {
    "rms_norm": "RmsNormSpec",
    "aclnnRmsNorm": "AclnnRmsNormSpec",
    "torch_npu.npu_rms_norm": "TorchRmsNormSpec",
}


def _rms_norm_reference(x, gamma, epsilon):
    """Reference for ACLNN/E2E: preserves FP64 in Promote mode for normal rows,
    while reproducing FP32 overflow (rstd=0, y=0/NaN) and underflow (rstd=Inf, y=Inf/NaN)."""
    import torch

    calc_dtype = (
        torch.float64 if torch.float64 in (x.dtype, gamma.dtype) else torch.float32
    )
    with np.errstate(over="ignore", under="ignore"):
        eps_val = float(np.float32(epsilon))
    x_calc = x.to(calc_dtype)
    gamma_calc = gamma.to(calc_dtype)
    axes = tuple(range(x.dim() - gamma.dim(), x.dim()))
    variance = x_calc.square().mean(dim=axes, keepdim=True)
    rstd = torch.rsqrt(variance + eps_val)
    y = (x_calc * rstd) * gamma_calc

    if calc_dtype == torch.float64 and x.numel() > 0:
        # RmsNorm 仅支持 FP16/BF16/FP32，FP64 输入来自 TTK Promote。
        # 常规行保留 FP64 高精度真值；若该行在 FP32 语义下分母（均方值 + epsilon）
        # 溢出为 Inf 或下溢为 0，回落 FP32 语义（溢出 rstd=0/y=0或NaN，下溢 rstd=Inf/y=Inf或NaN）。
        x_f32 = x.to(torch.float32)
        var_f32 = x_f32.square().mean(dim=axes, keepdim=True)
        denom_f32 = var_f32 + eps_val
        row_f32_fallback = torch.isinf(denom_f32) | (denom_f32 == 0)
        if row_f32_fallback.any():
            rstd_f32 = torch.rsqrt(denom_f32)
            y_f32 = (x_f32 * rstd_f32) * gamma.to(torch.float32)
            rstd = torch.where(row_f32_fallback, rstd_f32.to(calc_dtype), rstd)
            y = torch.where(row_f32_fallback, y_f32.to(calc_dtype), y)

    return y, rstd


def rms_norm_golden(x, gamma, *, epsilon=1e-6, **kwargs):
    """
    Golden function for rms_norm.
    All the parameters (names and order) follow @rms_norm_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        y with the input dtype, and rstd with the calculation dtype.
    """
    # 归约 gamma 覆盖的末尾各维并保留维度。R 为空时 mean 产生 NaN，
    # A 为空时 rstd 也为空；不使用 reshape(..., -1)，避免零维歧义。
    # TTK Promote 传入 FP64 时，常规行保留 FP64 高精度真值；若某行在 FP32 语义下
    # 分母（均方值 + epsilon）溢出为 Inf 或下溢为 0，则回落 FP32 语义。
    calc_dtype = np.float64 if np.float64 in (x.dtype, gamma.dtype) else np.float32
    x_calc = x.astype(calc_dtype)
    gamma_calc = gamma.astype(calc_dtype)
    axes = tuple(range(x.ndim - gamma.ndim, x.ndim))
    with np.errstate(over="ignore", under="ignore", divide="ignore", invalid="ignore"):
        eps_f32 = np.float32(epsilon)
        eps_val = calc_dtype(eps_f32)
        variance = np.mean(np.square(x_calc), axis=axes, keepdims=True)
        rstd = calc_dtype(1.0) / np.sqrt(variance + eps_val)
        y = (x_calc * rstd) * gamma_calc

        if calc_dtype == np.float64 and x.size > 0:
            x_f32 = x.astype(np.float32)
            var_f32 = np.mean(np.square(x_f32), axis=axes, keepdims=True)
            denom_f32 = var_f32 + eps_f32
            row_f32_fallback = np.isinf(denom_f32) | (denom_f32 == 0)
            if np.any(row_f32_fallback):
                rstd_f32 = np.float32(1.0) / np.sqrt(denom_f32)
                y_f32 = (x_f32 * rstd_f32) * gamma.astype(np.float32)
                rstd = np.where(row_f32_fallback, rstd_f32.astype(np.float64), rstd)
                y = np.where(row_f32_fallback, y_f32.astype(np.float64), y)

    return y.astype(x.dtype, copy=False), rstd


def aclnn_rms_norm_golden(x, gamma, epsilon=1e-6, y_out=None, rstd_out=None, **kwargs):
    """
    Aclnn golden for aclnnRmsNorm.
    All the parameters (name & order) follow
        function `aclnnRmsNormGetWorkspaceSize` in aclnn_rms_norm.h
        without `workspaceSize` & `executor`.
    Inputs are torch.Tensor. Optional output placeholders are unused.
    The same entry also serves torch_npu.npu_rms_norm.

    Args:
        kwargs: tensor_{dtypes, formats}, scalar_dtypes, short_soc_version, testcase_name

    Returns:
        Output tensors.
    """
    y, rstd = _rms_norm_reference(x, gamma, epsilon)
    return y.to(x.dtype), rstd


class RmsNormXpuRef:
    """Actual Torch RMSNorm competitor; keep its FP32 arithmetic and overflow behavior."""

    def __call__(self, x, gamma, epsilon=1e-6, **kwargs):
        import torch

        norm_shape = tuple(gamma.shape)
        outer_shape = x.shape[: x.dim() - gamma.dim()]
        rstd_shape = (*outer_shape, *([1] * gamma.dim()))
        fused = getattr(torch.ops.aten, "_fused_rms_norm", None)
        fused_dtypes = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
        if fused is not None and x.device.type in ("cuda", "xpu"):
            if x.dtype == gamma.dtype and x.dtype in fused_dtypes:
                y, rstd = fused(x, norm_shape, gamma, epsilon)
                return y.to(x.dtype), rstd.reshape(rstd_shape)
            calc_dtype = (
                torch.float64
                if torch.float64 in (x.dtype, gamma.dtype)
                else torch.float32
            )
            y, rstd = fused(x.to(calc_dtype), norm_shape, gamma.to(calc_dtype), epsilon)
            return y.to(x.dtype), rstd.reshape(rstd_shape)

        calc_dtype = (
            torch.float64 if torch.float64 in (x.dtype, gamma.dtype) else torch.float32
        )
        x_calc = x.to(calc_dtype)
        y = torch.rms_norm(x_calc, norm_shape, gamma.to(calc_dtype), epsilon)
        # 框架 RMSNorm 只返回 y，补充接口要求的 rstd。
        rstd = torch.rsqrt(
            x_calc.reshape((*outer_shape, gamma.numel()))
            .square()
            .mean(-1, keepdim=True)
            + epsilon
        ).reshape(rstd_shape)
        return y.to(x.dtype), rstd


class TorchRmsNormXpuRef(RmsNormXpuRef):
    """Match the e2e API's ``input`` name for TTK's name-based XPU dispatch."""

    def __call__(self, input, gamma, epsilon=1e-6, **kwargs):
        return super().__call__(input, gamma, epsilon, **kwargs)


class RmsNormSpec:
    # 沿用 TTK 默认精度标准；GPU 参考由 xpu-server 在目标设备上实例化。
    golden = staticmethod(rms_norm_golden)
    third_party = {"torch": RmsNormXpuRef}


class AclnnRmsNormSpec(RmsNormSpec):
    golden = staticmethod(aclnn_rms_norm_golden)


class TorchRmsNormSpec(AclnnRmsNormSpec):
    third_party = {"torch": TorchRmsNormXpuRef}
