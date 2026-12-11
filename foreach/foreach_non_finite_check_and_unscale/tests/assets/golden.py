#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.


import numpy as np


__golden__ = {
    "kernel": {
        # TTK kernel 路由按执行 CSV 的 op_name 原样查找：仓内 CSV 用蛇形，
        # 冻结设计 CSV 用驼峰 ForeachNonFiniteCheckAndUnscale，两者都注册。
        "foreach_non_finite_check_and_unscale": "foreach_non_finite_check_and_unscale_golden",
        "ForeachNonFiniteCheckAndUnscale": "foreach_non_finite_check_and_unscale_golden",
    },
    "aclnn": {
        "aclnnForeachNonFiniteCheckAndUnscale": "aclnn_foreach_non_finite_check_and_unscale_golden"
    },
    "e2e": {
        "torch._amp_foreach_non_finite_check_and_unscale_": "e2e_foreach_non_finite_check_and_unscale_golden",
        "torch._amp_foreach_non_finite_check_and_unscale": "e2e_foreach_non_finite_check_and_unscale_golden",
    },
}


def foreach_non_finite_check_and_unscale_golden(
    scaled_grads, found_inf, inv_scale, **kwargs
):
    """Kernel/GEIR golden：参考数学全部在 torch 中完成（问题 11912）。

    语义与 torch._amp_foreach_non_finite_check_and_unscale_ 一致：每个梯度先乘
    inv_scale，任一原始梯度含 inf/nan 时把 found_inf 首位写 1；返回顺序为
    （缩放后的梯度列表, found_inf）。
    """
    import torch
    from ml_dtypes import bfloat16

    inv_scale_val = (
        inv_scale.reshape(-1)[0].item()
        if isinstance(inv_scale, np.ndarray)
        else float(inv_scale)
    )

    input_dtype = scaled_grads[0].dtype
    input_dtype_str = str(input_dtype)
    output_dtypes = kwargs.get("output_dtypes", [])

    # Handle output_dtypes format (may be nested list)
    if output_dtypes:
        if isinstance(output_dtypes[0], (list, tuple)):
            out_dtype_name = output_dtypes[0][0] if output_dtypes[0] else None
        else:
            out_dtype_name = output_dtypes[0]
    else:
        out_dtype_name = None

    if out_dtype_name == "bfloat16":
        out_type = bfloat16
    elif out_dtype_name and isinstance(out_dtype_name, str):
        out_type = getattr(np, out_dtype_name)
    else:
        out_type = input_dtype

    def _as_torch(value):
        array = np.ascontiguousarray(np.asarray(value))
        if array.dtype.kind == "V" and array.dtype.itemsize == 2:
            return torch.from_numpy(array.view(np.uint16)).view(torch.bfloat16)
        return torch.from_numpy(array)

    found_inf_copy = found_inf.copy()
    has_inf_or_nan = False
    inv_scale_tensor = torch.as_tensor(float(inv_scale_val))

    input_pts = []
    for inp in scaled_grads:
        tensor = _as_torch(inp)
        calc = (
            tensor.to(torch.float32)
            if "bfloat16" in input_dtype_str or "float16" in input_dtype_str
            else tensor
        )
        if bool((torch.isinf(calc) | torch.isnan(calc)).any()):
            has_inf_or_nan = True
        scaled = (calc * inv_scale_tensor).detach().cpu().numpy()
        input_pts.append(scaled.astype(out_type))

    if has_inf_or_nan:
        found_inf_copy.reshape(-1)[0] = 1.0

    input_pts.append(found_inf_copy)

    return tuple(input_pts)


def aclnn_foreach_non_finite_check_and_unscale_golden(
    scaled_grads, found_inf, inv_scale, **kwargs
):
    """
    ACLNN golden for aclnnForeachNonFiniteCheckAndUnscale (torch or numpy inputs).

    In-place operator: output = scaled_grads * inv_scale, and found_inf is set to 1
    when any element of scaled_grads is inf/nan. Mirrors the semantics of
    torch._amp_foreach_non_finite_check_and_unscale_ (always scales, then flags).
    """
    import torch

    def _scalar(value):
        if isinstance(value, torch.Tensor):
            return value.reshape(-1)[0].item()
        if isinstance(value, np.ndarray):
            return value.reshape(-1)[0].item()
        return value

    inv_scale_val = _scalar(inv_scale)
    has_inf_or_nan = False
    outputs = []

    for grad in scaled_grads:
        if isinstance(grad, torch.Tensor):
            calc = grad.to(torch.float32)
            if not bool(torch.isfinite(calc).all()):
                has_inf_or_nan = True
            outputs.append((calc * inv_scale_val).to(grad.dtype))
        else:
            dtype = grad.dtype
            calc = (
                grad.astype(np.float32)
                if str(dtype) in ("float16", "bfloat16")
                else grad
            )
            if not bool(np.all(np.isfinite(calc))):
                has_inf_or_nan = True
            outputs.append((calc * inv_scale_val).astype(dtype))

    found_inf_out = (
        found_inf.clone() if isinstance(found_inf, torch.Tensor) else found_inf.copy()
    )
    if has_inf_or_nan:
        found_inf_out.reshape(-1)[0] = 1.0
    outputs.append(found_inf_out)

    return tuple(outputs)


# 显式 TestSpec 注册：kernel / aclnn 两条通路均声明，避免仅依赖 __golden__ 旧约定扫描。
__spec__ = {
    "foreach_non_finite_check_and_unscale": "ForeachNonFiniteCheckAndUnscaleKernelSpec",
    "ForeachNonFiniteCheckAndUnscale": "ForeachNonFiniteCheckAndUnscaleKernelSpec",
    "aclnnForeachNonFiniteCheckAndUnscale": "AclnnForeachNonFiniteCheckAndUnscaleSpec",
    "torch._amp_foreach_non_finite_check_and_unscale_": "TorchForeachNonFiniteCheckAndUnscaleSpec",
    "torch._amp_foreach_non_finite_check_and_unscale": "TorchForeachNonFiniteCheckAndUnscaleSpec",
}


def _to_torch(value):
    import torch

    if isinstance(value, torch.Tensor):
        return value
    array = np.ascontiguousarray(np.asarray(value))
    if array.dtype.kind == "V" and array.dtype.itemsize == 2:
        return torch.from_numpy(array.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(array)


class _TorchAmpUnscaleImpl:
    """TestSpec.third_party：以 torch AMP 原地算子作为跨实现参考。

    语义与 torch 一致：先按 inv_scale 缩放每个梯度，再置 found_inf；
    返回顺序与 golden 相同（缩放后的梯度列表 + found_inf）。
    """

    def __call__(self, scaled_grads, found_inf, inv_scale, **kwargs):
        del kwargs
        import torch

        grads = [_to_torch(g).clone() for g in scaled_grads]
        found = _to_torch(found_inf).clone()
        inv = torch.as_tensor(float(np.asarray(_to_torch(inv_scale).reshape(-1)[0])))
        torch._amp_foreach_non_finite_check_and_unscale_(grads, found, inv)
        return tuple(grads) + (found,)


class ForeachNonFiniteCheckAndUnscaleKernelSpec:
    """Kernel/GEIR 路径 — (list[np.ndarray], found_inf, inv_scale) -> 梯度列表 + found_inf。"""

    def golden(scaled_grads, found_inf, inv_scale, **kwargs):
        return foreach_non_finite_check_and_unscale_golden(
            scaled_grads, found_inf, inv_scale, **kwargs
        )

    third_party = {"torch": _TorchAmpUnscaleImpl}


class AclnnForeachNonFiniteCheckAndUnscaleSpec:
    """ACLNN 路径 — aclnnForeachNonFiniteCheckAndUnscale（原地算子，无独立输出）。"""

    def golden(scaled_grads, found_inf, inv_scale, **kwargs):
        return aclnn_foreach_non_finite_check_and_unscale_golden(
            scaled_grads, found_inf, inv_scale, **kwargs
        )

    third_party = {"torch": _TorchAmpUnscaleImpl}


def e2e_foreach_non_finite_check_and_unscale_golden(
    scaled_grads, found_inf, inv_scale, **kwargs
):
    """e2e（torch 图模式）golden：以 torch AMP 原地算子为参考。

    原地算子语义：先对每个梯度乘 inv_scale，再按 inf/nan 置 found_inf；
    为避免污染被测输入，先 clone 再计算。返回顺序与 kernel/aclnn golden 一致：
    缩放后的梯度列表 + found_inf。
    """
    del kwargs
    import torch

    grads = [t.clone() for t in scaled_grads]
    found = found_inf.clone()
    inv = torch.as_tensor(
        inv_scale.reshape(-1)[0].item()
        if isinstance(inv_scale, torch.Tensor)
        else np.asarray(inv_scale).reshape(-1)[0].item()
    )
    torch._amp_foreach_non_finite_check_and_unscale_(grads, found, inv)
    return tuple(grads) + (found,)


class TorchForeachNonFiniteCheckAndUnscaleSpec:
    """E2E 路径（torch._amp_foreach_non_finite_check_and_unscale_）。"""

    def golden(scaled_grads, found_inf, inv_scale, **kwargs):
        return e2e_foreach_non_finite_check_and_unscale_golden(
            scaled_grads, found_inf, inv_scale, **kwargs
        )

    third_party = {"torch": _TorchAmpUnscaleImpl}
