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
"""group_norm_silu 多通路 golden（TestSpec 范式）。

第一性原则：golden 计算逻辑与 NPU kernel 一致，只升精度(fp64)作为真值；third_party 用比赛竞品(fp32, 与 NPU 同精度)。
NPU kernel 算法（op_kernel/arch35）：
  mean/var：Welford（biased var）；rstd：CalRstdByHighPrecision（Newton 求 1/sqrt(var+eps)，特判
  (var+eps)==inf→0、(var+eps)==0→+inf）；归一化 y=(x-mean)*rstd；gamma/beta **各自独立**仿射；
  activate_silu 时 y=y*sigmoid(y)。输出 y/mean[N,G]/rstd[N,G]。
"""

import numpy as np

__spec__ = {
    "group_norm_silu": "GroupNormSiluKernelSpec",
    "GroupNormSilu": "GroupNormSiluKernelSpec",
    "aclnnGroupNormSilu": "GroupNormSiluAclnnSpec",
    "aclnnGroupNormSiluV2": "GroupNormSiluAclnnV2Spec",
    "torch_npu.npu_group_norm_silu": "GroupNormSiluTorchSpec",
}

_TOL = {
    "float32": {"standard": "cross_check", "level": "L1"},
    "float16": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}


def _attr(kwargs, name, default):
    v = kwargs.get(name, default)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in ("true", "false", "yes", "no", "1", "0"):
            return s in ("true", "yes", "1")
        try:
            return type(default)(v)
        except Exception:
            return default
    return v


def _spatial(x):
    p = 1
    for d in x.shape[2:]:
        p *= int(d)
    return p


def _dtype_name(d):
    """dtype(字符串/torch dtype/numpy dtype) -> 统一短名（float32/bfloat16/...）。"""
    if isinstance(d, str):
        return d.replace("torch.", "")
    name = getattr(d, "name", None)
    if name:
        return str(name)
    return str(d).replace("torch.", "")


def _np_out(arr, target):
    """numpy(任意精度) -> target(字符串或 numpy dtype)，支持 bfloat16（ml_dtypes）。"""
    if target is None:
        return arr
    tname = _dtype_name(target)
    if tname in ("bfloat16", "bf16"):
        try:
            import ml_dtypes

            return arr.astype(ml_dtypes.bfloat16)
        except ImportError:
            return arr
    return arr.astype(tname)


def _torch_to(t, target):
    """torch -> 目标 dtype(字符串/名)；target 为空则原样返回。"""
    import torch

    if target is None:
        return t
    tname = _dtype_name(target)
    if tname in ("bfloat16", "bf16"):
        return t.to(torch.bfloat16)
    if tname == "float16":
        return t.to(torch.float16)
    if tname == "float32":
        return t.to(torch.float32)
    if tname == "float64":
        return t.to(torch.float64)
    return t


def _present(t):
    if t is None:
        return False
    try:
        return int(t.numel()) > 0  # torch.Tensor
    except AttributeError:
        return np.asarray(t).size > 0


def _stat_dtype(x, gamma, beta):
    """mean/rstd 输出 dtype：有 gamma/beta 取其一 dtype，否则同 x（950 口径）。"""
    for t in (gamma, beta):
        if _present(t):
            return _dtype_name(t.dtype)
    return _dtype_name(x.dtype)


def _compute(x, gamma, beta, num_groups, eps, activate_silu):
    """NPU kernel 公式的高精度(fp64)实现，torch 进/出；返回 fp64 的 [y, mean, rstd]（不降精度）。"""
    import torch

    xf = x.to(torch.float64)
    n, c = int(xf.shape[0]), int(xf.shape[1])
    sp = _spatial(xf)
    g = int(num_groups)
    cg = c // g if g > 0 else c
    m = cg * sp
    if g <= 0 or c % g != 0 or cg <= 0 or m <= 0:
        gg = max(g, 0)
        z = torch.full((n, gg), float("nan"), dtype=torch.float64, device=x.device)
        return [x.clone().to(torch.float64), z, z.clone()]
    xg = xf.reshape(n, g, m)
    mean = xg.mean(dim=2, keepdim=True)
    d = xg - mean
    var = (d * d).mean(dim=2, keepdim=True)
    ve = var + float(eps)
    rstd = torch.where(
        torch.isinf(ve),
        torch.zeros_like(ve),
        torch.where(ve == 0, torch.full_like(ve, float("inf")), 1.0 / torch.sqrt(ve)),
    )
    y = ((xg - mean) * rstd).reshape(xf.shape)
    shape = [1, c] + [1] * (xf.ndim - 2)
    if gamma is not None and gamma.numel() > 0:  # gamma/beta 各自独立
        y = y * gamma.to(torch.float64).reshape(shape)
    if beta is not None and beta.numel() > 0:
        y = y + beta.to(torch.float64).reshape(shape)
    if bool(activate_silu):
        y = y * torch.sigmoid(y)
    return [y, mean.reshape(n, g), rstd.reshape(n, g)]


class _Compose:
    """third_party 竞品（fp32、与 NPU 同精度；兼容 kernel def 名 x 与 aclnn 头名 self）。"""

    def __init__(
        self,
        *,
        num_groups=1,
        eps=0.00001,
        activate_silu=True,
        group=None,
        activateSilu=None,
        **kwargs,
    ):
        g = num_groups if group is None else group
        a = activate_silu if activateSilu is None else activateSilu
        self.num_groups = int(g)
        self.eps = float(eps)
        self.activate_silu = bool(a)

    def __call__(self, /, *args, **kwargs):
        # 按名绑定：kernel 用 x、aclnn 用 self、e2e 用 input；按位置下发同样兜住
        import torch

        vals = list(args)
        x = vals.pop(0) if vals else kwargs.pop("self", None)
        if x is None:
            x = kwargs.pop("x", None)
        if x is None:
            x = kwargs.pop("input", None)
        gamma = vals.pop(0) if vals else kwargs.get("gamma")
        if gamma is None:
            gamma = kwargs.get("weight")
        beta = vals.pop(0) if vals else kwargs.get("beta")
        if beta is None:
            beta = kwargs.get("bias")

        xt = x if torch.is_tensor(x) else torch.as_tensor(x)
        y_dtype = xt.dtype
        s_dtype = (
            gamma.dtype
            if _present(gamma)
            else (beta.dtype if _present(beta) else y_dtype)
        )
        xf = xt.to(torch.float32)  # 竞品用 NPU 精度计算；fp64 会过准导致 ratio 假红
        n, c = int(xf.shape[0]), int(xf.shape[1])
        hw = _spatial(xf)
        g = self.num_groups
        cg = c // g if g > 0 else 0
        if g <= 0 or cg <= 0 or hw <= 0 or c % g != 0:
            gg = max(g, 0)
            z = torch.full((n, gg), float("nan"), dtype=s_dtype, device=xt.device)
            return [xt.clone().to(y_dtype), z, z.clone()]
        wt = gamma.to(torch.float32) if _present(gamma) else None
        bs = beta.to(torch.float32) if _present(beta) else None
        y, mean, rstd = torch.ops.aten.native_group_norm(
            xf, wt, bs, n, c, hw, g, self.eps
        )
        if self.activate_silu:
            y = y * torch.sigmoid(y)
        return [y.to(y_dtype), mean.to(s_dtype), rstd.to(s_dtype)]


def _to_torch(a):
    """numpy -> torch；bfloat16(ml_dtypes) 用 uint16 view 互转（torch.from_numpy 不支持 ml_dtypes.bf16）。"""
    if a is None:
        return None
    import torch

    arr = np.ascontiguousarray(a)
    if getattr(arr.dtype, "name", "") == "bfloat16":
        return torch.from_numpy(arr.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(arr)


class GroupNormSiluKernelSpec:
    """kernel + geir 共用。numpy 进/出；属性名取自 def.cpp（num_groups/eps/activate_silu）。"""

    def golden(
        x,
        gamma=None,
        beta=None,
        *,
        num_groups=1,
        eps=0.00001,
        activate_silu=True,
        **kwargs,
    ):
        outs = _compute(
            _to_torch(x),
            _to_torch(gamma),
            _to_torch(beta),
            int(_attr(kwargs, "num_groups", num_groups)),
            float(_attr(kwargs, "eps", eps)),
            bool(_attr(kwargs, "activate_silu", activate_silu)),
        )
        od = kwargs.get("output_dtypes") or []
        od = [d[0] if isinstance(d, (list, tuple)) else str(d) for d in od]
        xn = np.asarray(x)
        xdtype = getattr(xn.dtype, "name", str(xn.dtype))
        stat = None
        for t in (gamma, beta):
            if t is not None and np.asarray(t).size > 0:
                stat = getattr(np.asarray(t).dtype, "name", str(np.asarray(t).dtype))
                break
        stat = stat or xdtype
        res = []
        for i, o in enumerate(outs):
            arr = o.detach().cpu().numpy()  # fp64 numpy，不经 fp32 中转
            target = od[i] if (i < len(od) and od[i]) else (xdtype if i == 0 else stat)
            res.append(_np_out(arr, target))
        return res

    third_party = {"torch": _Compose}
    tolerance = _TOL


def _aclnn_compute_and_cast(self, gamma, beta, group, eps, activate_silu, kwargs):
    outs = _compute(
        self,
        gamma,
        beta,
        int(_attr(kwargs, "group", group)),
        float(_attr(kwargs, "eps", eps)),
        bool(activate_silu),
    )
    y_dt = self.dtype
    od = kwargs.get("output_dtypes") or []
    od = [d[0] if isinstance(d, (list, tuple)) else str(d) for d in od]
    stat_dt = _stat_dtype(self, gamma, beta)
    targets = [
        od[0] if (len(od) > 0 and od[0]) else y_dt,
        od[1] if (len(od) > 1 and od[1]) else stat_dt,
        od[2] if (len(od) > 2 and od[2]) else stat_dt,
    ]
    return [_torch_to(o, targets[i]) for i, o in enumerate(outs)]


class GroupNormSiluAclnnSpec:
    """aclnn V1（无 activateSilu，固定 Silu）。形参按 aclnn 头文件位置：self,gamma,beta,group,eps,out,meanOut,rstdOut。"""

    def golden(
        self,
        gamma=None,
        beta=None,
        group=1,
        eps=0.00001,
        out=None,
        meanOut=None,
        rstdOut=None,
        **kwargs,
    ):
        return _aclnn_compute_and_cast(self, gamma, beta, group, eps, True, kwargs)

    third_party = {"torch": _Compose}
    tolerance = _TOL


class GroupNormSiluAclnnV2Spec:
    """aclnn V2（含 activateSilu）。形参按头文件位置：self,gamma,beta,group,eps,activateSilu,out,meanOut,rstdOut。"""

    def golden(
        self,
        gamma=None,
        beta=None,
        group=1,
        eps=0.00001,
        activateSilu=True,
        out=None,
        meanOut=None,
        rstdOut=None,
        **kwargs,
    ):
        return _aclnn_compute_and_cast(
            self, gamma, beta, group, eps, activateSilu, kwargs
        )

    third_party = {"torch": _Compose}
    tolerance = _TOL


def _as_torch(a):
    import torch

    if a is None:
        return None
    return a if torch.is_tensor(a) else _to_torch(a)


class GroupNormSiluTorchSpec:
    """e2e（torch_npu.npu_group_norm_silu，固定执行 Silu）。形参：input,weight,bias,group,eps。"""

    def golden(
        input=None,
        weight=None,
        bias=None,
        group=1,
        eps=0.00001,
        **kwargs,
    ):
        x = input if input is not None else kwargs.pop("self", None)
        if x is None:
            x = kwargs.pop("x", None)
        gamma = weight if weight is not None else kwargs.get("gamma")
        beta = bias if bias is not None else kwargs.get("beta")
        xt = _as_torch(x)
        gt = _as_torch(gamma)
        bt = _as_torch(beta)
        outs = _compute(
            xt,
            gt,
            bt,
            int(_attr(kwargs, "group", group)),
            float(_attr(kwargs, "eps", eps)),
            True,
        )
        y_dt = _dtype_name(xt.dtype)
        stat_dt = _stat_dtype(xt, gt, bt)
        od = kwargs.get("output_dtypes") or []
        od = [d[0] if isinstance(d, (list, tuple)) else str(d) for d in od]
        targets = [
            od[0] if (len(od) > 0 and od[0]) else y_dt,
            od[1] if (len(od) > 1 and od[1]) else stat_dt,
            od[2] if (len(od) > 2 and od[2]) else stat_dt,
        ]
        return [_torch_to(o, targets[i]) for i, o in enumerate(outs)]

    third_party = {"torch": _Compose}
    tolerance = _TOL
