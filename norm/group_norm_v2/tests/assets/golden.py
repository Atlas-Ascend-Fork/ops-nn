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

"""GroupNormV2 golden：kernel/GEIR = group_norm_v2（numpy），aclnn = aclnnGroupNorm，
无 e2e 注册。

x 通道为 dim[1]（与 data_format 属性取值无关）；gamma/beta 可选（缺省全 1/全 0）；
支持 x fp16/bf16 + gamma/beta fp32 混合精度。mean/rstd 输出形状：
kernel/aclnn/e2e 三条路径统一为 (N, group) 二维。"""

import numpy as np
import torch

try:
    import ml_dtypes  # noqa: F401
except ImportError:  # pragma: no cover
    ml_dtypes = None

__spec__ = {
    "group_norm_v2": "GroupNormV2Spec",
    "aclnnGroupNorm": "AclnnGroupNormSpec",
}


def _np_to_torch(array):
    """numpy → torch CPU 张量（bf16 经 uint16 位视图无损转换）。"""
    array = np.ascontiguousarray(array)
    if ml_dtypes is not None and array.dtype == np.dtype(ml_dtypes.bfloat16):
        return torch.from_numpy(array.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(array)


def _compute_dtype(*tensors):
    """计算精度：任一入参 fp64 则整体 fp64（Promote），否则 fp32。"""
    for tensor in tensors:
        if tensor.dtype == torch.float64:
            return torch.float64
    return torch.float32


def _torch_to_numpy(tensor, dtype_name):
    """结果 → numpy，cast 到输出 dtype。"""
    array = tensor.detach().cpu().numpy()
    return np.ascontiguousarray(array.astype(dtype_name, copy=False))


def _nchw(x_tensor):
    """(N, C, ...) → (N, C, HxW)。0 元素张量无法用 -1 维推断，按原始后缀维乘积折叠。"""
    n, c = x_tensor.shape[0], x_tensor.shape[1]
    if x_tensor.numel() != 0:
        return x_tensor.reshape(n, c, -1)
    hw = 1
    for dim in x_tensor.shape[2:]:
        hw *= int(dim)
    return x_tensor.reshape(n, c, hw)


_TORCH_DTYPES = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
    "float64": torch.float64,
}


def _dtype_from_name(name):
    """dtype 名 → torch dtype（bf16 等非 numpy 原生类型按名字映射）。"""
    return _TORCH_DTYPES[str(name).replace("torch.", "")]


def _unify_for_aten(*tensors):
    """混合精度时统一升到最宽 dtype 并保证连续（aten 要求连续输入），
    输出由调用方 cast 回原 dtype。"""
    dtypes = [t.dtype for t in tensors if t is not None]
    if not dtypes:
        return tensors
    widest = dtypes[0]
    for d in dtypes[1:]:
        widest = torch.promote_types(widest, d)
    return tuple(t.to(widest).contiguous() if t is not None else None for t in tensors)


def _aten_group_norm(xv, w, b, n, c, hw, group, eps):
    """aten 真值；weight/bias 为 None 时按算子语义取全 1/全 0。"""
    if w is None:
        w = torch.ones([c], dtype=xv.dtype)
    if b is None:
        b = torch.zeros([c], dtype=xv.dtype)
    return torch.ops.aten.native_group_norm(
        xv.contiguous(), w.contiguous(), b.contiguous(), n, c, hw, group, eps
    )


def _dtype_names(values):
    """output_dtypes → dtype 名列表；元素为 (dtype, format) 时取 dtype。"""
    return [str(v[0]) if isinstance(v, (tuple, list)) else str(v) for v in values]


class GroupNormV2Spec:
    """kernel/GEIR 流程：numpy 入/出；mean/rstd 为 (N, group) 二维。"""

    def golden(
        x,
        gamma=None,
        beta=None,
        *,
        num_groups,
        data_format="NHWC",
        eps=1e-5,
        is_training=True,
        **kwargs,
    ):
        """参数跟随 group_norm_v2_def.cpp，num_groups 必选。"""
        n, c = x.shape[0], x.shape[1]
        if int(num_groups) <= 0 or c % int(num_groups) != 0:
            raise ValueError(
                f"channel {c} must be divisible by num_groups {num_groups}"
            )

        x_raw = _np_to_torch(x)
        gamma_raw = _np_to_torch(gamma) if gamma is not None else None
        beta_raw = _np_to_torch(beta) if beta is not None else None
        raw = [x_raw] + [t for t in (gamma_raw, beta_raw) if t is not None]
        compute = _compute_dtype(*raw)
        xv = _nchw(x_raw.to(compute))
        hw = xv.shape[2]
        w = gamma_raw.to(compute) if gamma_raw is not None else None
        b = beta_raw.to(compute) if beta_raw is not None else None

        y, mean, rstd = _aten_group_norm(
            xv, w, b, n, c, hw, int(num_groups), float(eps)
        )
        y = y.reshape(tuple(x.shape))

        out_dtypes = _dtype_names(kwargs.get("output_dtypes") or ())
        defaults = [str(x.dtype)] * 3
        outputs = []
        for i, result in enumerate((y, mean, rstd)):
            target = out_dtypes[i] if i < len(out_dtypes) else defaults[i]
            outputs.append(_torch_to_numpy(result, target))
        return outputs

    class ThirdPartyImpl:
        """torch 三方标杆：num_groups → group 适配；yOut 与 x 同 dtype，meanOut、rstdOut 与 gamma 同 dtype。"""

        def __init__(self, *, num_groups=None, eps=1e-5, output_dtypes=None, **kwargs):
            self.group = int(num_groups) if num_groups is not None else 1
            self.eps = float(eps)
            self.out_dtypes = (
                [_dtype_from_name(d) for d in output_dtypes] if output_dtypes else None
            )

        def __call__(self, x, gamma=None, beta=None, **kwargs):
            y_dtype = self.out_dtypes[0] if self.out_dtypes else x.dtype
            stat_dtype = (
                self.out_dtypes[1]
                if self.out_dtypes and len(self.out_dtypes) > 1
                else gamma.dtype
                if gamma is not None
                else x.dtype
            )
            n, c = x.shape[0], x.shape[1]
            if x.numel() == 0:
                stat_shape = (n, self.group)
                return [
                    torch.empty_like(x, dtype=y_dtype),
                    torch.zeros(stat_shape, dtype=stat_dtype, device=x.device),
                    torch.full(
                        stat_shape, float("nan"), dtype=stat_dtype, device=x.device
                    ),
                ]
            x, gamma, beta = _unify_for_aten(x, gamma, beta)
            hw = x.numel() // (n * c)
            y, mean, rstd = torch.ops.aten.native_group_norm(
                x, gamma, beta, n, c, hw, self.group, self.eps
            )
            return [y.to(y_dtype), mean.to(stat_dtype), rstd.to(stat_dtype)]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }


class AclnnGroupNormSpec:
    """aclnn 流程：torch 入/出；mean/rstd 为 (N, group)。"""

    def golden(
        selfT,
        gamma,
        beta,
        N,
        C,
        HxW,
        group,
        eps,
        out=None,
        meanOut=None,
        rstdOut=None,
        **kwargs,
    ):
        """参数跟随 aclnnGroupNormGetWorkspaceSize（不含 workspaceSize 与 executor）。"""
        if selfT.numel() == 0:
            dtype = selfT.dtype
            dtypes = [
                o.dtype if o is not None else dtype for o in (out, meanOut, rstdOut)
            ]
            stat_shape = (int(N), int(group))
            return [
                torch.zeros(tuple(selfT.shape), dtype=dtypes[0]),
                torch.zeros(stat_shape, dtype=dtypes[1]),
                torch.full(stat_shape, float("nan"), dtype=dtypes[2]),
            ]
        raw = [selfT] + [t for t in (gamma, beta) if t is not None]
        compute = _compute_dtype(*raw)
        xv = selfT.to(compute).reshape(int(N), int(C), int(HxW))
        w = gamma.to(compute) if gamma is not None else None
        b = beta.to(compute) if beta is not None else None

        y, mean, rstd = _aten_group_norm(
            xv, w, b, int(N), int(C), int(HxW), int(group), float(eps)
        )
        y = y.reshape(tuple(selfT.shape))

        outputs = []
        for result, o in zip((y, mean, rstd), (out, meanOut, rstdOut)):
            if o is not None:
                outputs.append(result.to(o.dtype))
            else:
                outputs.append(result)
        return outputs

    class ThirdPartyImpl:
        """torch 三方标杆：N/C/HxW/group/eps 直传。"""

        def __init__(self, *, N=1, C=1, HxW=1, group=1, eps=1e-5, **kwargs):
            self.n, self.c, self.hw = int(N), int(C), int(HxW)
            self.group, self.eps = int(group), float(eps)

        def __call__(self, selfT, gamma=None, beta=None, **kwargs):
            if selfT.numel() == 0:
                stat_shape = (self.n, self.group)
                return [
                    torch.empty_like(selfT),
                    torch.zeros(stat_shape, dtype=selfT.dtype, device=selfT.device),
                    torch.full(
                        stat_shape, float("nan"), dtype=selfT.dtype, device=selfT.device
                    ),
                ]
            orig_dtype = selfT.dtype
            selfT, gamma, beta = _unify_for_aten(selfT, gamma, beta)
            y, mean, rstd = torch.ops.aten.native_group_norm(
                selfT, gamma, beta, self.n, self.c, self.hw, self.group, self.eps
            )
            return [y.to(orig_dtype), mean.to(orig_dtype), rstd.to(orig_dtype)]

    third_party = {"torch": ThirdPartyImpl}
    tolerance = {
        "float16": {"standard": "mix_tolerance"},
        "bfloat16": {"standard": "mix_tolerance"},
        "float32": {"standard": "mix_tolerance"},
    }
