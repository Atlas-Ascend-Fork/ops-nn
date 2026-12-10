#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Standalone CPU and CUDA FP32 references for RmsNormQuantV2 (Kernel/GEIR) on Ascend 950.

- Primary golden (CPU): evaluates in float64 to remain strictly accurate under TTK
  Promote mode and avoid FP32 square-sum overflow on large finite inputs.
- Third-party reference (GPU): executes in native CUDA float32 on input_x.device without
  CPU round-trips or forced float64 casts, converting only non-PyTorch storage dtypes
  (ml_dtypes.int4 / en_dtypes.hifloat8) at final encoding.
- Self-contained: no ttk or torch_npu import is required.
"""

import en_dtypes
import ml_dtypes
import numpy as np


__golden__ = {"kernel": {"rms_norm_quant_v2": "rms_norm_quant_v2"}}
__spec__ = {"rms_norm_quant_v2": "RmsNormQuantV2TestSpec"}

_DST_TYPE_MAP = {
    2: "int8",
    29: "int4",
    34: "hifloat8",
    35: "float8_e5m2",
    36: "float8_e4m3fn",
}
_DST_SAT_MAX = {
    "int8": 127.0,
    "int4": 7.0,
    "float8_e5m2": 57344.0,
    "float8_e4m3fn": 448.0,
    "hifloat8": 32768.0,
}
_DST_SAT_MIN = {
    "int8": -128.0,
    "int4": -8.0,
    "float8_e5m2": -57344.0,
    "float8_e4m3fn": -448.0,
    "hifloat8": -32768.0,
}

_TOLERANCE = {
    "int8": {"standard": "quant"},
    "int4": {"standard": "quant"},
    # float8 uses TTK official mix_tolerance ("requant" is CLI-only in Spec validator);
    # hifloat8 is omitted so TTK resolve._dtype_policy natively routes it to requant.
    "float8_e4m3fn": {"standard": "mix_tolerance"},
    "float8_e5m2": {"standard": "mix_tolerance"},
}


def _dtype_name(value):
    if value is None:
        return ""
    try:
        return np.dtype(value).name
    except (TypeError, ValueError):
        return str(value).lower().removeprefix("torch.").removeprefix("dt_")


def _to_numpy_float64(value):
    if value is None:
        return None
    if hasattr(value, "detach"):
        import torch

        return value.detach().to(device="cpu", dtype=torch.float64).numpy()
    return np.asarray(value, dtype=np.float64)


def _to_torch_float32(value, device):
    import torch

    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().to(device=device, dtype=torch.float32)
    arr = np.asarray(value, dtype=np.float32)
    return torch.from_numpy(np.ascontiguousarray(arr)).to(
        device=device, dtype=torch.float32
    )


def _resolve_output_dtypes(output_dtypes, dst_type, kwargs):
    q_default = _DST_TYPE_MAP.get(dst_type, "int8")
    resolved = kwargs.get("original_output_dtypes")
    if resolved is None:
        resolved = output_dtypes
    if resolved is None:
        return q_default, q_default
    y1_name = (
        _dtype_name(resolved[0])
        if len(resolved) > 0 and resolved[0] is not None
        else ""
    )
    y2_name = (
        _dtype_name(resolved[1])
        if len(resolved) > 1 and resolved[1] is not None
        else ""
    )
    # TTK Kernel Promote mode promotes float8_e4m3fn/float8_e5m2 output_dtypes to 'float32'.
    # Never treat promoted non-quant float dtypes as the quantization target; fall back to dst_type.
    y1_dt = y1_name if y1_name in _DST_SAT_MAX else q_default
    y2_dt = y2_name if y2_name in _DST_SAT_MAX else y1_dt
    return y1_dt, y2_dt


def _empty_quant_numpy(shape, dtype_str):
    dtype_map = {
        "int8": np.int8,
        "int4": ml_dtypes.int4,
        "float8_e5m2": ml_dtypes.float8_e5m2,
        "float8_e4m3fn": ml_dtypes.float8_e4m3fn,
        "hifloat8": en_dtypes.hifloat8,
    }
    return np.empty(shape, dtype=dtype_map[dtype_str])


def _quant_numpy(y_quant, target_dtype):
    sat_max = _DST_SAT_MAX[target_dtype]
    sat_min = _DST_SAT_MIN[target_dtype]
    y_quant = np.nan_to_num(y_quant, nan=0.0, posinf=sat_max, neginf=sat_min)
    if target_dtype in ("int8", "int4"):
        y_quant = np.clip(np.rint(y_quant), sat_min, sat_max)
    else:
        y_quant = np.clip(y_quant, sat_min, sat_max)

    if target_dtype == "int8":
        return y_quant.astype(np.int8)
    if target_dtype == "int4":
        return y_quant.astype(ml_dtypes.int4)
    if target_dtype == "float8_e5m2":
        return y_quant.astype(ml_dtypes.float8_e5m2)
    if target_dtype == "float8_e4m3fn":
        return y_quant.astype(ml_dtypes.float8_e4m3fn)
    if target_dtype == "hifloat8":
        return y_quant.astype(en_dtypes.hifloat8)
    raise ValueError(f"Unsupported output dtype: {target_dtype}")


def _quant_torch(y_quant, target_dtype):
    import torch

    sat_max = _DST_SAT_MAX[target_dtype]
    sat_min = _DST_SAT_MIN[target_dtype]
    y_quant = torch.nan_to_num(y_quant, nan=0.0, posinf=sat_max, neginf=sat_min)
    if target_dtype in ("int8", "int4"):
        y_quant = torch.round(y_quant).clamp(sat_min, sat_max)
    else:
        y_quant = y_quant.clamp(sat_min, sat_max)

    if target_dtype == "int8":
        return y_quant.to(torch.int8)
    if target_dtype == "float8_e5m2":
        return y_quant.to(torch.float8_e5m2)
    if target_dtype == "float8_e4m3fn":
        return y_quant.to(torch.float8_e4m3fn)
    host = y_quant.detach().float().cpu().numpy()
    if target_dtype == "int4":
        return host.astype(ml_dtypes.int4)
    if target_dtype == "hifloat8":
        return host.astype(en_dtypes.hifloat8)
    raise ValueError(f"Unsupported output dtype: {target_dtype}")


def rms_norm_quant_v2(
    input_x,
    input_gamma,
    input_scales1,
    input_scales2=None,
    input_zero_points1=None,
    input_zero_points2=None,
    input_beta=None,
    epsilon=1e-6,
    div_mode=True,
    output_dtypes=None,
    dst_type=2,
    **kwargs,
):
    """Primary CPU reference for rms_norm_quant_v2 (evaluated in float64)."""
    y1_dtype, y2_dtype = _resolve_output_dtypes(output_dtypes, dst_type, kwargs)
    x_np = _to_numpy_float64(input_x)
    original_x_shape = x_np.shape

    if x_np.size == 0:
        return (
            _empty_quant_numpy(original_x_shape, y1_dtype),
            _empty_quant_numpy(original_x_shape, y2_dtype)
            if input_scales2 is not None
            else None,
        )

    gamma_raw = _to_numpy_float64(input_gamma)
    norm_dim_num = max(1, gamma_raw.ndim)
    n = x_np.ndim - norm_dim_num
    gamma_flat = gamma_raw.reshape(-1)
    x_flat = x_np.reshape(original_x_shape[:n] + (gamma_flat.size,))

    mean_sq = np.mean(x_flat * x_flat, axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(mean_sq + np.float64(epsilon))
    y_arr = (x_flat * rstd) * gamma_flat

    if input_beta is not None:
        y_arr = y_arr + _to_numpy_float64(input_beta).reshape(gamma_flat.shape)

    y_arr = y_arr.reshape(original_x_shape)

    scales1 = _to_numpy_float64(input_scales1)
    y1_quant = (y_arr / scales1) if div_mode else (y_arr * scales1)
    if input_zero_points1 is not None:
        y1_quant = y1_quant + _to_numpy_float64(input_zero_points1)

    y2_out = None
    if input_scales2 is not None:
        scales2 = _to_numpy_float64(input_scales2)
        y2_quant = (y_arr / scales2) if div_mode else (y_arr * scales2)
        if input_zero_points2 is not None:
            y2_quant = y2_quant + _to_numpy_float64(input_zero_points2)
        y2_out = _quant_numpy(y2_quant, y2_dtype)

    return _quant_numpy(y1_quant, y1_dtype), y2_out


class RmsNormQuantV2TorchReference:
    """Natural FP32 PyTorch reference executed on caller device (CUDA on A100 xpu_server)."""

    def __call__(
        self,
        x,
        gamma,
        scales1,
        scales2=None,
        zero_points1=None,
        zero_points2=None,
        beta=None,
        epsilon=1e-6,
        div_mode=True,
        output_dtypes=None,
        dst_type=2,
        **kwargs,
    ):
        y1_dtype, y2_dtype = _resolve_output_dtypes(output_dtypes, dst_type, kwargs)
        import torch

        device = x.device if isinstance(x, torch.Tensor) else torch.device("cpu")
        x_f = _to_torch_float32(x, device)
        original_x_shape = tuple(x_f.shape)

        if x_f.numel() == 0:
            return (
                _empty_quant_numpy(original_x_shape, y1_dtype),
                _empty_quant_numpy(original_x_shape, y2_dtype)
                if scales2 is not None
                else None,
            )

        gamma_raw = _to_torch_float32(gamma, device)
        norm_dim_num = max(1, gamma_raw.ndim)
        n = x_f.ndim - norm_dim_num
        gamma_flat = gamma_raw.reshape(-1)
        x_flat = x_f.reshape(*original_x_shape[:n], gamma_flat.numel())

        mean_sq = torch.mean(x_flat * x_flat, dim=-1, keepdim=True)
        rstd = torch.rsqrt(mean_sq + float(np.float32(epsilon)))
        y_arr = (x_flat * rstd) * gamma_flat

        if beta is not None:
            y_arr = y_arr + _to_torch_float32(beta, device).reshape(gamma_flat.shape)

        y_arr = y_arr.reshape(original_x_shape)

        scales1_f = _to_torch_float32(scales1, device)
        y1_quant = (y_arr / scales1_f) if div_mode else (y_arr * scales1_f)
        if zero_points1 is not None:
            y1_quant = y1_quant + _to_torch_float32(zero_points1, device)

        y2_out = None
        if scales2 is not None:
            scales2_f = _to_torch_float32(scales2, device)
            y2_quant = (y_arr / scales2_f) if div_mode else (y_arr * scales2_f)
            if zero_points2 is not None:
                y2_quant = y2_quant + _to_torch_float32(zero_points2, device)
            y2_out = _quant_torch(y2_quant, y2_dtype)

        return _quant_torch(y1_quant, y1_dtype), y2_out


class RmsNormQuantV2TestSpec:
    golden = staticmethod(rms_norm_quant_v2)
    third_party = {"torch": RmsNormQuantV2TorchReference}
    tolerance = _TOLERANCE
