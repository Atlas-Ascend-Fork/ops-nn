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

# Kernel / GEIR 共用算子名；ACLNN / Torch 按实际 API 名注册。
__golden__ = {
    "kernel": {"rms_norm_grad": "rms_norm_grad_golden"},
    "aclnn": {"aclnnRmsNormGrad": "aclnn_rms_norm_grad_golden"},
    "e2e": {"torch_npu.npu_rms_norm_backward": "torch_rms_norm_grad_golden"},
}

__spec__ = {
    "rms_norm_grad": "RmsNormGradSpec",
    "aclnnRmsNormGrad": "AclnnRmsNormGradSpec",
    "torch_npu.npu_rms_norm_backward": "TorchRmsNormGradSpec",
}


def _rms_norm_grad_reference(dy, x, rstd, gamma):
    """Reference shared by all golden entries; preserves FP64 in Promote mode, else FP32.

    Uses the unified dx computation order matching the kernel:
        stats_x2 = sum(((dy * gamma) * x) * rstd)
        dx = (D * gamma * dy - (x * rstd) * stats_x2) * ((1 / D) * rstd)
    """
    import torch

    calc_dtype = (
        torch.float64
        if torch.float64 in (dy.dtype, x.dtype, rstd.dtype, gamma.dtype)
        else torch.float32
    )
    rows = rstd.numel()
    cols = gamma.numel()
    if cols == 0:
        return (
            torch.empty(x.shape, dtype=calc_dtype),
            torch.empty(gamma.shape, dtype=calc_dtype),
        )

    dy_calc = dy.to(calc_dtype).reshape(rows, cols)
    x_calc = x.to(calc_dtype).reshape(rows, cols)
    rstd_calc = rstd.to(calc_dtype).reshape(rows, 1)
    gamma_calc = gamma.to(calc_dtype).reshape(1, cols)

    x_rstd = x_calc * rstd_calc
    dgamma = ((dy_calc * x_calc) * rstd_calc).sum(0)
    stats_x2 = (((dy_calc * gamma_calc) * x_calc) * rstd_calc).sum(-1, keepdim=True)
    cols_val = torch.tensor(float(cols), dtype=calc_dtype)
    term1 = (torch.tensor(1.0, dtype=calc_dtype) / cols_val) * rstd_calc
    dx = (cols_val * gamma_calc * dy_calc - x_rstd * stats_x2) * term1
    return dx.reshape(x.shape), dgamma.reshape(gamma.shape)


def rms_norm_grad_golden(dy, x, rstd, gamma, **kwargs):
    """
    Golden function for rms_norm_grad.
    All the parameters (names and order) follow @rms_norm_grad_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor
    """
    import torch

    def _to_torch(arr):
        if arr.dtype.name == "bfloat16":
            return torch.from_numpy(arr.view(np.int16)).view(torch.bfloat16)
        return torch.from_numpy(arr)

    def _torch_to_np(t):
        if t.dtype == torch.bfloat16:
            return t.view(torch.int16).numpy().view(np.dtype("bfloat16"))
        return t.numpy()

    ori_dtype = x.dtype
    _np_to_torch = {
        np.float16: torch.float16,
        np.float32: torch.float32,
        np.float64: torch.float64,
        np.int8: torch.int8,
        np.int16: torch.int16,
        np.int32: torch.int32,
    }

    dx, dgamma = _rms_norm_grad_reference(
        _to_torch(dy), _to_torch(x), torch.tensor(rstd), _to_torch(gamma)
    )

    if ori_dtype.name == "bfloat16":
        dx = _torch_to_np(dx.to(torch.bfloat16))
    else:
        dx = dx.to(_np_to_torch[ori_dtype.type]).numpy()
    return dx, dgamma.numpy()


def aclnn_rms_norm_grad_golden(
    dy, x, rstd, gamma, dx_out=None, dgamma_out=None, **kwargs
):
    """
    Aclnn golden for aclnnRmsNormGrad.
    All the parameters (name & order) follow
        function `aclnnRmsNormGradGetWorkspaceSize` in aclnn_rms_norm_grad.h
        without `workspaceSize` & `executor`.
    Inputs are torch.Tensor. Optional output placeholders are unused.

    Args:
        kwargs: tensor_{dtypes, formats}, scalar_dtypes, short_soc_version, testcase_name

    Returns:
        Output tensors.
    """
    dx, dgamma = _rms_norm_grad_reference(dy, x, rstd, gamma)
    return dx.to(x.dtype), dgamma


def torch_rms_norm_grad_golden(dy, input, gamma, rstd, **kwargs):
    """Golden for torch_npu.npu_rms_norm_backward; argument order follows that API."""
    return aclnn_rms_norm_grad_golden(dy, input, rstd, gamma)


def _rms_norm_grad_torch(dy, x, rstd, gamma):
    """torch 三方参考：全程保持 FP32 计算，返回 (dx, dgamma)。

    CUDA/XPU 端优先调用 PyTorch 原生融合反向算子
    ``torch.ops.aten._fused_rms_norm_backward``（直接以给定 rstd 为入参，
    执行 rms_norm=true 的 CUDA 内核，避免借道 LayerNorm 反向先减均值再加回
    在大动态范围输入下产生大数相消丢精度）；在 CPU 或旧版 PyTorch（无该融合
    算子）环境下，按与 PyTorch CUDA 内核等价的 FP32 公式回退。
    """
    import torch

    rows = rstd.numel()
    cols = gamma.numel()
    if cols == 0:
        return (
            torch.empty(x.shape, dtype=torch.float32, device=x.device),
            torch.empty(gamma.shape, dtype=torch.float32, device=gamma.device),
        )
    if rows == 0:
        return (
            torch.empty(x.shape, dtype=torch.float32, device=x.device),
            torch.zeros(gamma.shape, dtype=torch.float32, device=gamma.device),
        )

    dy_calc = dy.to(torch.float32).reshape(rows, cols).contiguous()
    x_calc = x.to(torch.float32).reshape(rows, cols).contiguous()
    rstd_calc = rstd.to(torch.float32).reshape(rows, 1).contiguous()
    gamma_calc = gamma.to(torch.float32).reshape(cols).contiguous()

    fused_bwd = getattr(torch.ops.aten, "_fused_rms_norm_backward", None)
    if fused_bwd is not None and dy_calc.device.type in ("cuda", "xpu"):
        dx, dgamma = fused_bwd(
            dy_calc, x_calc, [cols], rstd_calc, gamma_calc, [True, True]
        )
        return dx.reshape(x.shape), dgamma.reshape(gamma.shape)

    # CPU 或旧版 PyTorch 回退：与 PyTorch CUDA RMSNormBackwardKernelImpl 等价的 FP32 计算，
    # 不经过 LayerNorm 减均值再加回，且不抬升至 FP64 以维持竞品 FP32 精度口径。
    gamma_2d = gamma_calc.reshape(1, cols)
    x_rstd = x_calc * rstd_calc
    dgamma = ((dy_calc * x_calc) * rstd_calc).sum(0)
    stats_x2 = (((dy_calc * gamma_2d) * x_calc) * rstd_calc).sum(-1, keepdim=True)
    cols_f32 = float(np.float32(cols))
    inv_cols_f32 = float(np.float32(1.0) / np.float32(cols))
    term1 = inv_cols_f32 * rstd_calc
    dx = (cols_f32 * gamma_2d * dy_calc - x_rstd * stats_x2) * term1
    return dx.reshape(x.shape), dgamma.reshape(gamma.shape)


class RmsNormGradXpuRef:
    """torch 三方标杆（GPU 参考，用于 cross_check）。

    kernel / GEIR 与 aclnn 接口的入参顺序相同（dy, x, rstd, gamma），共用本类；
    e2e 接口的 gamma 与 rstd 顺序相反，由 TorchRmsNormGradXpuRef 重排。
    按接口文档与算子定义，dx 输出与 x 同 dtype，dgamma 恒为 FLOAT32。
    """

    def __call__(self, dy, x, rstd, gamma, **kwargs):
        dx, dgamma = _rms_norm_grad_torch(dy, x, rstd, gamma)
        return [dx.to(x.dtype), dgamma]


class TorchRmsNormGradXpuRef(RmsNormGradXpuRef):
    """torch 三方标杆（e2e 形态）：参数顺序同 torch_npu.npu_rms_norm_backward(dy, input, gamma, rstd)。"""

    def __call__(self, dy, input, gamma, rstd, **kwargs):
        return super().__call__(dy, input, rstd, gamma)


class RmsNormGradSpec:
    golden = staticmethod(rms_norm_grad_golden)
    third_party = {"torch": RmsNormGradXpuRef}


class AclnnRmsNormGradSpec(RmsNormGradSpec):
    golden = staticmethod(aclnn_rms_norm_grad_golden)
    third_party = {"torch": RmsNormGradXpuRef}


class TorchRmsNormGradSpec(AclnnRmsNormGradSpec):
    # e2e 接口的 gamma 与 rstd 顺序和 aclnn 接口相反，golden 与 third_party 均不能复用 aclnn 入口。
    golden = staticmethod(torch_rms_norm_grad_golden)
    third_party = {"torch": TorchRmsNormGradXpuRef}
