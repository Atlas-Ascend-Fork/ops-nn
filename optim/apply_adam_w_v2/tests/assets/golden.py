#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import numpy as np


__spec__ = {
    "apply_adam_w_v2": "ApplyAdamWV2TestSpec",  # kernel CSV op_name
    "ApplyAdamWV2": "ApplyAdamWV2TestSpec",  # op_graph REG_OP type name (GEIR)
    "aclnnApplyAdamWV2": "ApplyAdamWV2TestSpec",  # aclnn api name (op_api header)
    "torch._fused_adamw_": "ApplyAdamWV2TestSpec",  # e2e torch reference api
}

# Keep the legacy TTK loader working: newer runners resolve ``__spec__``, older
# probes only inspect ``__golden__``. Both may coexist; ``__spec__`` wins.
__golden__ = {
    "kernel": {
        "apply_adam_w_v2": "apply_adam_w_v2_golden",
        "ApplyAdamWV2": "apply_adam_w_v2_golden",
    },
    "aclnn": {"aclnnApplyAdamWV2": "apply_adam_w_v2_golden"},
}

_TOLERANCE = {
    "float32": {"standard": "mix_tolerance"},
    "float16": {"standard": "mix_tolerance"},
    "bfloat16": {"standard": "mix_tolerance"},
}


def _is_low_precision(dtype):
    return dtype.name in ("bfloat16", "float16")


def apply_adam_w_v2_golden(
    var,
    m,
    v,
    grad,
    step,
    max_grad_norm=None,  # inputs (follow def.cpp Input order)
    lr: float = 0.1,
    beta1: float = 0.1,
    beta2: float = 0.1,
    weight_decay: float = 0.1,
    eps: float = 1e-8,
    amsgrad: bool = False,
    maximize: bool = False,  # attributes
    **kwargs,
):
    """
    Golden function for apply_adam_w_v2.

    Parameter names/order follow @apply_adam_w_v2_def.cpp Input declarations
    (var, m, v, grad, step, max_grad_norm) followed by the float/bool attributes.
    All input Tensors are numpy.ndarray; lr/beta1/beta2/weight_decay/eps are float
    scalar attributes; step is a tensor (INT64 or FLOAT32) with a single element.

    Compute contract is verified against the AICore kernel
    (op_kernel/apply_adam_w_v2_fp.h and op_kernel/arch35/apply_adam_w_v2_dag.h):
      - step is incremented by 1 internally before bias correction
      - maximize negates grad
      - mixed precision: promote to float32 for the whole computation, cast back at the end

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        (var_out, m_out, v_out, max_grad_norm_out) aligned with output_shapes and
        output_inplace_indexes=(0, 1, 2, 5).
    """
    var_dtype = var.dtype
    grad_dtype = grad.dtype

    var_low = _is_low_precision(var_dtype)
    grad_low = _is_low_precision(grad_dtype)

    # Mixed-precision promotion, mirroring executor_apply_adam_w_v2.py:
    #   - var low precision -> promote every tensor to float32
    #   - else grad low precision -> promote only grad and max_grad_norm to float32
    if var_low:
        var = var.astype("float32")
        m = m.astype("float32")
        v = v.astype("float32")
        grad = grad.astype("float32")
        if max_grad_norm is not None:
            max_grad_norm = max_grad_norm.astype("float32")
    elif grad_low:
        grad = grad.astype("float32")
        if max_grad_norm is not None:
            max_grad_norm = max_grad_norm.astype("float32")

    # scalar attributes computed in float32
    lr = np.float32(lr)
    beta1 = np.float32(beta1)
    beta2 = np.float32(beta2)
    weight_decay = np.float32(weight_decay)
    eps = np.float32(eps)

    # step tensor -> scalar; interface adds 1 internally (see kernel step_ += 1)
    step_val = float(np.asarray(step).reshape(-1)[0]) + 1.0

    if maximize:
        grad = -grad

    # weight decay: param.mul_(1 - lr * weight_decay)
    var_t = var * (1.0 - lr * weight_decay)

    # exp_avg.lerp_(grad, 1 - beta1): m_out = beta1 * m + (1 - beta1) * grad
    m_out = beta1 * m + (1.0 - beta1) * grad
    # exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
    v_out = beta2 * v + (1.0 - beta2) * grad * grad

    bias_correction1 = 1.0 - np.float32(beta1) ** step_val
    bias_correction2 = 1.0 - np.float32(beta2) ** step_val
    bias_correction2_sqrt = np.sqrt(bias_correction2)

    if amsgrad and max_grad_norm is not None:
        max_grad_norm_out = np.maximum(max_grad_norm, v_out)
        denom = np.sqrt(max_grad_norm_out) / bias_correction2_sqrt + eps
    else:
        max_grad_norm_out = max_grad_norm
        denom = np.sqrt(v_out) / bias_correction2_sqrt + eps

    step_size = lr / bias_correction1
    # param.addcdiv_(exp_avg, denom, value=-step_size)
    var_out = var_t - step_size * (m_out / denom)

    # Cast back to target precision, mirroring executor_apply_adam_w_v2.py
    if var_low:
        var_out = var_out.astype(var_dtype, copy=False)
        m_out = m_out.astype(var_dtype, copy=False)
        v_out = v_out.astype(var_dtype, copy=False)
        if max_grad_norm_out is not None:
            max_grad_norm_out = max_grad_norm_out.astype(var_dtype, copy=False)
    elif grad_low:
        if max_grad_norm_out is not None:
            max_grad_norm_out = max_grad_norm_out.astype(grad_dtype, copy=False)

    return var_out, m_out, v_out, max_grad_norm_out


class _ApplyAdamWV2TorchFused:
    """torch third-party provider: the native fused decoupled AdamW kernel.

    Calls ``torch._fused_adamw_`` — the torch-native decoupled-AdamW semantics
    (``theta = theta * (1 - lr * weight_decay)`` kept as an independent term),
    which matches the operator formula exactly. It never calls the operator
    under test (no aclnn, no npu dispatch, no reuse of DUT outputs), so it is
    an independent formulation from the NumPy golden above.

    Device discipline: torch inputs are kept exactly where they are. Nothing
    is detoured through ``.cpu()`` or numpy, so a device leg stays on its
    device. In-place states (m / v / max_grad_norm) are written back in place
    when the caller passed torch Tensors, mirroring the golden's
    ``output_inplace_indexes=(0, 1, 2, 5)`` contract.

    Contract details verified by bit-exact comparison against the golden:
      - ``torch._fused_adamw_`` consumes the step counter AFTER its internal
        increment, so the operator's step input (kernel does ``step_ += 1``
        before bias correction) maps to ``state_steps = step_input + 1``;
        passing the raw input yields ``1 - beta^0 == 0`` and NaN updates.
      - eps joins the denominator as ``sqrt(v) / sqrt(bc2) + eps`` (bit-exact
        with the golden's ``sqrt(v_out) / bias_correction2_sqrt + eps``).
      - torch requires ``grads.dtype == params.dtype``; for the operator's
        grad-low mixed precision (var/m/v FLOAT32, grad/max_grad_norm
        FLOAT16/BFLOAT16) the leg casts grad / max_grad_norm up to the var
        dtype — the same promotion the golden applies before computing.
    """

    def __call__(
        self,
        var,
        m,
        v,
        grad,
        step,
        max_grad_norm=None,
        lr: float = 0.1,
        beta1: float = 0.1,
        beta2: float = 0.1,
        weight_decay: float = 0.1,
        eps: float = 1e-8,
        amsgrad: bool = False,
        maximize: bool = False,
        **kwargs,
    ):
        import torch

        def t(x):
            if isinstance(x, torch.Tensor):
                return x
            arr = np.asarray(x)
            if arr.dtype.name == "bfloat16":
                # bit-exact bridge: numpy bf16 -> int16 bit view -> torch bf16
                return torch.from_numpy(arr.view("int16")).view(torch.bfloat16)
            return torch.from_numpy(arr)

        var_t = t(var)
        m_t = t(m)
        v_t = t(v)
        grad_t = t(grad)
        mgn_t = t(max_grad_norm) if max_grad_norm is not None else None

        # torch contract: grads (and max_exp_avg_sqs) share the params dtype;
        # for grad-low mixed precision this cast-up equals the golden's
        # promotion, and for matching dtypes it is a no-op.
        grad_c = grad_t.to(var_t.dtype)
        mgn_c = mgn_t.to(var_t.dtype) if mgn_t is not None else None

        # state step: operator input + 1 (kernel increments before use).
        step_scalar = t(step).reshape(-1)[0].to(torch.float32) + 1.0
        state_step = step_scalar.reshape(())

        # m / v are same-dtype as var by the operator constraint, so the
        # in-place update keeps their dtype; snapshot the caller dtypes for
        # the max_grad_norm write-back (it follows the grad dtype).
        grad_dtype = grad_t.dtype

        torch._fused_adamw_(
            (var_t,),
            (grad_c,),
            (m_t,),
            (v_t,),
            ((mgn_c,) if (amsgrad and mgn_c is not None) else ()),
            (state_step,),
            lr=lr,
            beta1=beta1,
            beta2=beta2,
            weight_decay=weight_decay,
            eps=eps,
            amsgrad=amsgrad,
            maximize=maximize,
        )

        mgn_out = None
        if mgn_t is not None:
            mgn_out = mgn_c.to(grad_dtype)
            if isinstance(max_grad_norm, torch.Tensor):
                with torch.no_grad():
                    max_grad_norm.copy_(mgn_out)
        if isinstance(m, torch.Tensor) and m_t is not m:
            with torch.no_grad():
                m.copy_(m_t.to(m.dtype))
        if isinstance(v, torch.Tensor) and v_t is not v:
            with torch.no_grad():
                v.copy_(v_t.to(v.dtype))
        if isinstance(var, torch.Tensor) and var_t is not var:
            with torch.no_grad():
                var.copy_(var_t.to(var.dtype))
        return var_t, m_t, v_t, mgn_out


class ApplyAdamWV2TestSpec:
    """kernel / GEIR / aclnn 共用；e2e torch 参照同一 TestSpec。"""

    golden = staticmethod(apply_adam_w_v2_golden)

    third_party = {
        "torch": _ApplyAdamWV2TorchFused,
    }
    tolerance = _TOLERANCE


# 通路交付情况
# 已注册: kernel + GEIR —— __spec__ 同时注册 CSV op_name "apply_adam_w_v2" 与
#   op_graph REG_OP 类型名 "ApplyAdamWV2"，两者指向同一 ApplyAdamWV2TestSpec；
#   __golden__ 保留旧 loader 的 kernel 键并补 GEIR 类型名键。
# aclnn: 仅注册 golden 键（api_name "aclnnApplyAdamWV2"）—— 标准安装包
#   libopapi.so 未暴露 aclnnApplyAdamWV2 公开符号（CMake 声明 aclnn_exclude，
#   正式目录产出 Inner 接口），故不新增 ttk_aclnn CSV 用例资产；golden 声明与
#   实际通路资产保持一致口径。
# e2e: 注册 torch 参照键 "torch._fused_adamw_"（decoupled AdamW 原生 fused
#   算子，与算子公式精确同语义）；仓内无被测算子的 torch/TF 框架适配，TF 亦无
#   decoupled+amsgrad 对应 raw op，故不注册 tf 键。
# 三方腿: torch 单腿 torch._fused_adamw_，独立于 NumPy golden（不调用被测算子，
#   不复用 golden 代码路径），设备保持原位；已对 fp32/fp16/bf16 与 golden 逐位
#   对拍（step 输入 +1 传参、grad-low 混合精度 cast 提升、amsgrad/maximize 分支）。
# tolerance: 三 dtype 显式声明 mix_tolerance（与 TTK 默认判据一致，显式化交付
#   义务）；CSV 每用例 precision_tolerances / absolute_precision 单独注入，不变。
