#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""softmax_cross_entropy_loss 在 kernel/geir/aclnn 测试路径下的 golden 编写。

Kernel/GEIR 的 golden 收到 numpy.ndarray，转 torch tensor 后计算：
  loss  = nll_loss(log_softmax(scores_fp32), labels, weight, ignore_index,
                   reduction)（第三方真值：torch.nn.functional，语义与
           PyTorch F.cross_entropy 一致）
  log_prop = log_softmax(scores_fp32)
ACLNN 的 golden 直接收到 torch.Tensor，调同一核心实现，返回 torch.Tensor；
third_party 的 torch vendor 收到 torch.Tensor，复用核心实现，无需 numpy 转换。

数值契约（与 op_kernel/softmax_cross_entropy_loss.py 冻结的 SPEC 一致）：
  - log_softmax 数值稳定形式：lse = max_c(x) + log(sum_c exp(x - max_c))
  - FP16 输入在入口拓宽到 FP32 计算，出口窄化回原 dtype（与 kernel 片上
    FP32 累积链、单次收窄一致）
  - W_i = (label_i == ignore_index) ? 0 : (weights ? weights[y_i] : 1)；
    mean 分母 = sum(W)（与 PyTorch 语义一致），全掩蔽 mean 为 0/0 = NaN
  - 高维 scores (..., C) 展平为 (N, C) 处理，labels (...) 展平为 (N,)；
    loss 依 reduction 为 labels 形状（none）或 1 元素标量（sum/mean）

pypto 约束：kernel 路径的 golden 与 TTK 在线编译同进程，golden 加载前
sys.modules["torch"] 可能已被 MagicMock 替换，因此所有入口先经
_real_torch() 恢复真实模块（含模块全局 torch 绑定的修正，见其 docstring）。
"""

import math

import numpy as np

import torch

# TTK compatibility layer: __golden__ dict expected by ttk's scanner
__golden__ = {
    "kernel": {"softmax_cross_entropy_loss": "_kernel_golden_wrapper"},
    "aclnn": {"aclnnSoftmaxCrossEntropyLoss": "_aclnn_golden_wrapper"},
}


def _kernel_golden_wrapper(
    scores, labels, weights=None, *, ignore_index=0, reduction="mean", **kwargs
):
    return SoftmaxCrossEntropyLossTestSpec.golden(
        scores,
        labels,
        weights,
        ignore_index=ignore_index,
        reduction=reduction,
        **kwargs,
    )


def _aclnn_golden_wrapper(
    scores, labels, weights, ignoreIndex, reduction, lossOut, logProbOut, **kwargs
):
    return AclnnSoftmaxCrossEntropyLossTestSpec.golden(
        scores, labels, weights, ignoreIndex, reduction, lossOut, logProbOut, **kwargs
    )


__spec__ = {
    "softmax_cross_entropy_loss": "SoftmaxCrossEntropyLossTestSpec",
    "aclnnSoftmaxCrossEntropyLoss": "AclnnSoftmaxCrossEntropyLossTestSpec",
}

# sce_compare hook parameters (element rule mirrors TTK mix_tolerance).
_COMPARE_RTOL = {"bfloat16": 0.01, "float16": 0.001, "float32": 1e-05}
_COMPARE_ATOL = {"bfloat16": 0.01, "float16": 0.001, "float32": 1e-05}
_COMPARE_REQUIRED_RATIO = 0.99
_FIXED_ABS_CAP = {"bfloat16": 2.0, "float16": 2.0, "float32": 0.1}
# bf16 尾数 7bit、fp16 10bit、fp32 23bit（用于按输出量级算 ulp cap）
_MANTISSA_BITS = {"bfloat16": 7, "float16": 10, "float32": 23}


def _dtype_name(x):
    dt = getattr(x, "dtype", None)
    if dt is None:
        return ""
    return getattr(dt, "name", str(dt).replace("torch.", ""))


def _to_torch(torch_mod, x):
    """numpy 无原生 bf16：golden/输出里的 bf16 是 ml_dtypes.bfloat16，
    torch.as_tensor 不能直接吃，先无损升到 float32 再转 torch。"""
    try:
        import numpy as _np
    except Exception:
        return torch_mod.as_tensor(x)
    if isinstance(x, _np.ndarray):
        if _dtype_name(x) not in (
            "float64",
            "float32",
            "float16",
            "int64",
            "int32",
            "int16",
            "int8",
            "uint64",
            "uint32",
            "uint16",
            "uint8",
            "bool",
            "complex64",
            "complex128",
        ):
            return torch_mod.as_tensor(x.astype(_np.float32))
    return torch_mod.as_tensor(x)


_REDUCTIONS = ("none", "sum", "mean")

_TORCH = None


def _real_torch():
    """Return the real torch module, recovering from the pypto build stub.

    The pypto opc dynamic-compile wrapper (custom_transformer_impl/dynamic/
    <op>.py) replaces sys.modules["torch"] with a MagicMock at import time so
    the DSL kernel can be loaded without a real torch. TTK's kernel mode
    compiles and computes the golden in the SAME process, so the module-global
    `torch` binding (and any later `import torch`) would silently compute on
    mocks. A fresh re-import is NOT possible either: torch._C is still loaded
    and re-executing torch's __init__ aborts on double TORCH_LIBRARY
    registration. Instead, the real module object is recovered from any
    torch.* submodule imported before the stub (their module globals keep the
    parent reference, e.g. torch._utils); sys.modules["torch"] and the
    module-global `torch` binding are both restored so the rest of the process
    (including the nll_loss core below, which uses the global name directly)
    gets the real module.
    """
    global _TORCH
    global torch
    if _TORCH is not None:
        if torch is not _TORCH:
            torch = _TORCH
        return _TORCH
    import sys

    mod = sys.modules.get("torch")
    if mod is not None and not type(mod).__module__.startswith("unittest.mock"):
        _TORCH = mod
        torch = mod
        return mod
    for name in list(sys.modules):
        if not name.startswith("torch."):
            continue
        cand = getattr(sys.modules[name], "__dict__", {}).get("torch", None)
        if (
            cand is not None
            and hasattr(cand, "from_numpy")
            and hasattr(cand, "__version__")
        ):
            _TORCH = cand
            sys.modules["torch"] = cand  # un-stub for the rest of the process
            torch = cand
            return cand
    raise RuntimeError(
        "softmax_cross_entropy_loss golden: real torch module not recoverable "
        "(pypto stub active and no pre-imported torch.* submodule)"
    )


def _validate(scores, labels, weights, ignore_index, reduction):
    """共同校验 (kernel/aclnn 链路均拒绝)：rank/逐维一致/weights[C]/reduction。

    非法参数抛 ValueError，模拟算子 tiling 的 bad params 行为（TTK 将该
    用例按预期参数错误处理）。
    """
    if scores.ndim < 1:
        raise ValueError(
            f"bad params: scores must be rank >= 1 (last dim = classes), got {scores.shape}"
        )
    if labels.ndim != scores.ndim - 1:
        raise ValueError(
            f"bad params: labels rank {labels.ndim} must equal scores rank minus 1 "
            f"({scores.ndim - 1})"
        )
    for i in range(labels.ndim):
        if labels.shape[i] != scores.shape[i]:
            raise ValueError(
                f"bad params: labels dim {i} ({labels.shape[i]}) must equal "
                f"scores dim {i} ({scores.shape[i]})"
            )
    if int(scores.shape[-1]) < 1:
        raise ValueError(
            f"bad params: class dim of scores must be >= 1, got {scores.shape[-1]}"
        )
    if weights is not None and (
        weights.ndim != 1 or weights.shape[0] != scores.shape[-1]
    ):
        raise ValueError(
            f"bad params: weights must be [C]=[{scores.shape[-1]}], got {tuple(weights.shape)}"
        )
    if reduction not in _REDUCTIONS:
        raise ValueError(
            f"bad params: reduction only supports none/mean/sum, got {reduction!r}"
        )


def _sce_core(scores_t, labels_t, weights_t, ignore_index, reduction):
    """核心实现：torch tensor 进、torch tensor 出，FP32 计算、出口窄化。

    scores_t:  (..., C) 任意 rank；labels_t: (...)；weights_t: (C,) 或 None。
    返回 (loss_t, log_prob_t)：log_prob 与 scores 同形；loss 依 reduction 为
    labels 形状（none）或 1 元素标量（sum/mean，含 NaN 语义）。
    """
    if reduction is None:
        reduction = "mean"
    _validate(scores_t, labels_t, weights_t, int(ignore_index), reduction)

    orig_dtype = scores_t.dtype
    n = scores_t.numel() // scores_t.shape[-1] if scores_t.shape[-1] else 0
    c = scores_t.shape[-1]
    # 计算精度跟随输入：fp64 输入按 fp64 计算（TTK golden-mode Enable/Promote 会把
    # fp32 用例升精度为 fp64 喂给 golden，即"CPU 高精度标杆"契约）；fp16/fp32 输入
    # 统一 fp32 计算，与 kernel 片上 FP32 累积链同口径
    work_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    x = scores_t.reshape(n, c).to(work_dtype)  # widen at entry
    target = labels_t.reshape(n).to(torch.int64)

    log_prob = torch.nn.functional.log_softmax(x, dim=-1)

    w32 = None
    if weights_t is not None:
        w32 = weights_t.to(work_dtype)

    # loss 语义与 PyTorch F.cross_entropy 一致：nll_loss 对 ignore_index 置 0
    # 且不计入归约分母；mean 分母 = Σ weight[y_i]（无权时为有效样本数）；
    # 全掩蔽 mean 为 0/0 = NaN；none 时逐样本、形状与 labels 一致。
    # 空样本（N=0）显式短路：none -> 空；sum -> 0；mean -> NaN。
    if n == 0:
        if reduction == "none":
            loss = torch.zeros(labels_t.shape, dtype=work_dtype)
        elif reduction == "sum":
            loss = torch.zeros(1, dtype=work_dtype)
        else:
            loss = torch.full((1,), float("nan"), dtype=work_dtype)
    else:
        loss = torch.nn.functional.nll_loss(
            log_prob,
            target,
            weight=w32,
            ignore_index=int(ignore_index),
            reduction=reduction,
        )

    if reduction == "none":
        loss = loss.reshape(labels_t.shape)
    else:
        loss = loss.reshape(1)

    log_prob = log_prob.reshape(scores_t.shape)
    return loss.to(orig_dtype), log_prob.to(orig_dtype)  # narrow at exit


def _dtype_ulp(dtype_str, value):
    """1 ulp of |value| in dtype (power-of-two approximation)."""
    if value <= 0.0 or not math.isfinite(value):
        return 0.0
    return 2.0 ** (math.floor(math.log2(value)) - _MANTISSA_BITS.get(dtype_str, 23))


def sce_compare(*tensors, **kwargs):
    """TestSpec `compare` hook: mix_tolerance with an output-magnitude-scaled cap.

    Same element rule as TTK mix_tolerance (|a-g| <= atol + rtol*|g|, same-NaN /
    same-Inf counted equal, matched_ratio >= 0.99). The single deviation is the
    global absolute cap: instead of a fixed max_abs_error_limit it is
    max(fixed, 2 * ulp(max|golden|)), so the cap tracks the exit-rounding ulp of
    the largest actual output instead of an assumed small-magnitude output
    (fp16 出口窄化 / fp32 直写的舍入噪声上限）。全掩蔽 mean 的 NaN loss 由
    same-NaN 规则判等。Shared by the kernel / aclnn / geir pathways
    (outputs..., goldens...).
    """
    torch_mod = _real_torch()
    half = len(tensors) // 2
    results = []
    for output, golden in zip(tensors[:half], tensors[half:]):
        # 容差按“参与比对的较低精度原始 dtype”选；bf16 的 numpy 是
        # ml_dtypes.bfloat16，torch 不能直接转，先无损升 f32 再比。
        out_dt = _dtype_name(output)
        gold_dt = _dtype_name(golden)
        a = _to_torch(torch_mod, output)
        g = _to_torch(torch_mod, golden)
        dtype_str = (
            out_dt
            if _COMPARE_RTOL.get(out_dt, -1.0) >= _COMPARE_RTOL.get(gold_dt, -1.0)
            else gold_dt
        )
        rtol = _COMPARE_RTOL.get(dtype_str, 1e-05)
        atol = _COMPARE_ATOL.get(dtype_str, 1e-05)
        if a.numel() == 0 or g.numel() == 0:
            same_size = a.numel() == g.numel()
            results.append(
                {
                    "pass": same_size,
                    "precision": 100.0 if same_size else 0.0,
                    "metrics": {"standard": "sce_scaled_mix", "note": "empty output"},
                }
            )
            continue
        work = torch_mod.promote_types(a.dtype, g.dtype)
        if work.itemsize < 4:
            work = torch_mod.float32  # at least fp32, matching the fp32 widen chain
        a = a.to(work)
        g = g.to(work)
        err = (a - g).abs()
        a_nan, g_nan = torch_mod.isnan(a), torch_mod.isnan(g)
        a_inf, g_inf = torch_mod.isinf(a), torch_mod.isinf(g)
        same_nan = a_nan & g_nan
        same_inf = a_inf & g_inf & (torch_mod.sign(a) == torch_mod.sign(g))
        finite = torch_mod.isfinite(a) & torch_mod.isfinite(g)
        elem_ok = same_nan | same_inf | (finite & (err <= atol + rtol * g.abs()))
        matched_ratio = elem_ok.sum().item() / a.numel()
        mismatch = (a_nan | g_nan | a_inf | g_inf) & ~same_nan & ~same_inf
        if bool(mismatch.any()):
            max_abs_error = float("inf")
        else:
            finite_err = err[finite]
            max_abs_error = (
                float(finite_err.max().item()) if finite_err.numel() else 0.0
            )
        gmax = float(g.abs()[finite].max().item()) if bool(finite.any()) else 0.0
        cap = max(_FIXED_ABS_CAP.get(dtype_str, 1.0), 2.0 * _dtype_ulp(dtype_str, gmax))
        passed = matched_ratio >= _COMPARE_REQUIRED_RATIO and max_abs_error <= cap
        item = {
            "pass": bool(passed),
            "precision": matched_ratio * 100.0,
            "metrics": {
                "standard": "sce_scaled_mix",
                "matched_ratio": matched_ratio,
                "max_abs_error": None if math.isinf(max_abs_error) else max_abs_error,
                "scaled_max_abs_error_limit": cap,
                "golden_max_abs": gmax,
            },
        }
        if not passed:
            item["diff_indices"] = (~elem_ok).nonzero(as_tuple=False).flatten().tolist()
        results.append(item)
    return results


class SoftmaxCrossEntropyLossTestSpec:
    """Kernel / GEIR 流程 — golden 收到 numpy.ndarray。"""

    def golden(
        scores=None,
        labels=None,
        weights=None,
        ignore_index=0,
        reduction="mean",
        **kwargs,
    ):
        """
        Golden function for softmax_cross_entropy_loss.
        All the parameters (names and order) follow @softmax_cross_entropy_loss_def.cpp
        without outputs; attributes (ignore_index/reduction) come in as keywords.
        All the input Tensors are numpy.ndarray.

        Args:
            scores: numpy array, shape (D0, ..., Dk-2, C), fp16/fp32 logits
            labels: numpy array, shape (D0, ..., Dk-2), int32/int64 class indices,
                    value in [0, C) or == ignore_index
            weights: numpy array (optional), shape (C,), same dtype as scores
            ignore_index: int, masked label value (op_proto default 0)
            reduction: str, "none"/"sum"/"mean" (op_proto default "mean")
            **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                      full_soc_version, short_soc_version, testcase_name

        Returns:
            [loss, log_prop]: list of numpy.ndarray; loss follows labels shape
            when reduction == "none", else shape (1,); log_prop equals scores
            shape; both follow the scores dtype (TTK Promote 升精度用例下为
            float64/float32，与 promoted output_dtypes 对齐)。
        """
        _real_torch()
        if scores is None:
            scores = kwargs.pop("scores", None)
        scores_np = np.asarray(scores)
        labels_np = np.asarray(labels)
        weights_np = None if weights is None else np.asarray(weights)
        # TTK golden-mode Enable/Promote 按 DTYPE_PROMOTE_MAP 升精度喂入：
        # fp32 用例 -> float64、fp16 用例 -> float32；golden 按到达精度接受并计算
        if scores_np.dtype not in (np.float16, np.float32, np.float64):
            raise ValueError(
                f"bad params: scores dtype must be float16/float32/float64, got {scores_np.dtype}"
            )
        if labels_np.dtype not in (np.int32, np.int64):
            raise ValueError(
                f"bad params: labels dtype must be int32/int64, got {labels_np.dtype}"
            )

        scores_t = torch.from_numpy(np.ascontiguousarray(scores_np))
        labels_t = torch.from_numpy(np.ascontiguousarray(labels_np))
        weights_t = (
            None
            if weights_np is None
            else torch.from_numpy(np.ascontiguousarray(weights_np))
        )

        loss_t, log_prob_t = _sce_core(
            scores_t, labels_t, weights_t, int(ignore_index), str(reduction)
        )
        return [loss_t.cpu().numpy(), log_prob_t.cpu().numpy()]

    class ThirdPartyImpl:
        """torch 竞品实现 — kernel 通路。

        ttk _run_perf 按 api 原型名喂参（输入与属性同名两喂），签名白名单
        仅接受输入名/属性名；__call__ 为 staticmethod，以原型名
        （softmax_cross_entropy_loss_def.cpp: 输入 scores/labels/weights /
        属性 ignore_index/reduction）作签名。
        """

        def __init__(self, *args, **kwargs):
            self.ignore_index = int(kwargs.get("ignore_index", 0))
            self.reduction = str(kwargs.get("reduction", "mean") or "mean")

        @staticmethod
        def __call__(*args, **kwargs):
            scores = kwargs.get("scores")
            labels = kwargs.get("labels")
            weights = kwargs.get("weights")
            if scores is None and args:
                scores = args[0]
            if labels is None and len(args) > 1:
                labels = args[1]
            if weights is None and len(args) > 2:
                weights = args[2]
            loss_t, log_prob_t = _sce_core(
                scores.detach(),
                labels.detach(),
                weights.detach() if weights is not None else None,
                int(kwargs.get("ignore_index", 0)),
                str(kwargs.get("reduction", "mean") or "mean"),
            )
            return [loss_t, log_prob_t]

    third_party = {"torch": ThirdPartyImpl}
    # SPEC machine contract tolerance（真机实测依据）：fp32 长链 sum 归约
    # max diff ~2.5e-5、none ~1.6e-6；fp16 输出为出口单次窄化，与 golden
    # 同口径相差 ≤ ~2 ulp（|v|∈[8,16) 时 1 ulp = 7.8125e-3）。
    # The fixed max_abs_error_limit values are the SMALL-magnitude backstop of
    # the scaled cap enforced by the sce_compare hook (TestSpec `compare`).
    tolerance = {
        "float16": {
            "standard": "mix_tolerance",
            "rtol": 0.001,
            "atol": 0.001,
            "max_abs_error_limit": 2.0,
        },
        "float32": {
            "standard": "mix_tolerance",
            "rtol": 1e-05,
            "atol": 1e-05,
            "max_abs_error_limit": 0.1,
        },
    }
    compare = staticmethod(sce_compare)


class AclnnSoftmaxCrossEntropyLossTestSpec:
    """ACLNN 流程 — golden 收到 torch.Tensor（已在设备上）。"""

    class ThirdPartyImpl:
        """torch 竞品实现 — aclnn 通路。

        ttk _run_perf 按 api 原型名喂参（输入与属性同名两喂），签名白名单
        仅接受输入名/属性名；__call__ 为 staticmethod，以 aclnn 原型名
        （aclnn_softmax_cross_entropy_loss.h: 输入 scores/labels/weights /
        属性 ignoreIndex/reduction）作签名。
        """

        def __init__(self, *args, **kwargs):
            self.ignoreIndex = int(kwargs.get("ignoreIndex", 0))
            self.reduction = str(kwargs.get("reduction", "mean") or "mean")

        @staticmethod
        def __call__(*args, **kwargs):
            scores = kwargs.get("scores")
            labels = kwargs.get("labels")
            weights = kwargs.get("weights")
            if scores is None and args:
                scores = args[0]
            if labels is None and len(args) > 1:
                labels = args[1]
            if weights is None and len(args) > 2:
                weights = args[2]
            loss_t, log_prob_t = _sce_core(
                scores.detach(),
                labels.detach(),
                weights.detach() if weights is not None else None,
                int(kwargs.get("ignoreIndex", 0)),
                str(kwargs.get("reduction", "mean") or "mean"),
            )
            return [loss_t, log_prob_t]

    third_party = {"torch": ThirdPartyImpl}

    def golden(
        selfT=None,
        labels=None,
        weights=None,
        ignoreIndex=0,
        reduction="mean",
        lossOut=None,
        logProbOut=None,
        **kwargs,
    ):
        """
        Aclnn golden for aclnnSoftmaxCrossEntropyLoss.
        All the parameters (name & order) follow \
            function `aclnnSoftmaxCrossEntropyLossGetWorkspaceSize` in \
            @aclnn_softmax_cross_entropy_loss.h \
            without `workspaceSize` & `executor`. \
        `lossOut` / `logProbOut` are the output buffer slots declared by the \
            api and are ignored by the golden (results are returned fresh).
        The Tensors in the parameters are torch.Tensor.

        Args:
            selfT: torch.Tensor, shape (D0, ..., Dk-2, C), fp16/fp32 scores
                   (原型首参名 scores，TTK 位置喂参时落到首参)
            labels: torch.Tensor, shape (D0, ..., Dk-2), int32/int64
            weights: torch.Tensor or None (optional), shape (C,)
            ignoreIndex: int64_t, masked label value
            reduction: char*, "none"/"sum"/"mean" (None -> "mean")
            lossOut/logProbOut: output buffer slots (ignored)
            kwargs: tensor_{dtypes, formats}, scalar_dtypes, short_soc_version,
                    testcase_name

        Returns:
            [loss, log_prop]: list of torch.Tensor; loss follows labels shape \
            when reduction == "none", else shape (1,); log_prop equals scores \
            shape; both follow the scores dtype.
        """
        _real_torch()
        if selfT is None:
            selfT = kwargs.pop("scores", None)
        if selfT is None:
            raise ValueError(
                "bad params: softmax_cross_entropy_loss golden scores tensor not provided"
            )
        if labels is None:
            labels = kwargs.pop("labels", None)
        if labels is None:
            raise ValueError(
                "bad params: softmax_cross_entropy_loss golden labels tensor not provided"
            )
        weights = weights if weights is not None else kwargs.pop("weights", None)

        reduction_str = "mean" if reduction is None else str(reduction)

        loss_t, log_prob_t = _sce_core(
            selfT.detach(),
            labels.detach(),
            weights.detach() if weights is not None else None,
            int(ignoreIndex),
            reduction_str,
        )
        return [loss_t, log_prob_t]

    tolerance = SoftmaxCrossEntropyLossTestSpec.tolerance
    compare = staticmethod(sce_compare)
