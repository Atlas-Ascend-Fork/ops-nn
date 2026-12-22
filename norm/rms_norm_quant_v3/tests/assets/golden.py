#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Standalone CPU and CUDA FP32 references for RmsNormQuantV3 (Kernel/GEIR + ACLNN) on Ascend 950.

- Primary golden (CPU): evaluates in float64 to remain strictly accurate under TTK
  Promote mode (cross_check / mix_tolerance) and avoid FP32 square-sum overflow on
  large finite inputs; returns rstd in float64 when TTK signals Promote mode
  (kwargs['golden_mode']=='Promote' or float64-promoted inputs/outputs) and
  float32 otherwise.
- Third-party reference (GPU): executes in native CUDA float32 on x.device without
  CPU round-trips or forced float64 casts, converting only non-PyTorch storage dtypes
  (ml_dtypes.int4 / en_dtypes.hifloat8) at final encoding.
- Self-contained: no ttk or torch_npu import is required.
- Comparison: uses native Spec.tolerance + Spec.pre_compare (for packed quint4x2 int32
  nibble unpacking in ACLNN) with no Spec.compare hook so TTK --compare cross_check
  works natively on float32 rstd.
"""

import en_dtypes
import ml_dtypes
import numpy as np


__golden__ = {
    "kernel": {"rms_norm_quant_v3": "rms_norm_quant_v3"},
    "aclnn": {"aclnnRmsNormQuantV3": "aclnn_rms_norm_quant_v3_golden"},
}
__spec__ = {
    "rms_norm_quant_v3": "RmsNormQuantV3TestSpec",
    "aclnnRmsNormQuantV3": "AclnnRmsNormQuantV3TestSpec",
    "torch_npu.npu_rms_norm_quant_v2": "NpuRmsNormQuantV2Spec",
}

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
    "int32": 7.0,
    "float8_e5m2": 57344.0,
    "float8_e4m3fn": 448.0,
    "hifloat8": 32768.0,
}
_DST_SAT_MIN = {
    "int8": -128.0,
    "int4": -8.0,
    "int32": -8.0,
    "float8_e5m2": -57344.0,
    "float8_e4m3fn": -448.0,
    "hifloat8": -32768.0,
}
_INT4_VALUES_PER_INT32 = 8

_KERNEL_TOLERANCE = {
    "int8": {"standard": "quant"},
    "int4": {"standard": "quant"},
    # float8 uses TTK official mix_tolerance ("requant" is CLI-only in Spec validator);
    # hifloat8 is omitted so TTK resolve._dtype_policy natively routes it to requant.
    "float8_e4m3fn": {"standard": "mix_tolerance"},
    "float8_e5m2": {"standard": "mix_tolerance"},
    "float32": {"standard": "mix_tolerance"},
}

_ACLNN_TOLERANCE = {
    "int8": {"standard": "quant"},
    "int4": {"standard": "quant"},
    # int32 carries packed quint4x2 (8 signed int4 nibbles per word); TTK rejects
    # standard="quant" on int32, so keep official binary_equal + pre_compare
    # unpack with 1-LSB tolerance (matching quant on int8 and unpacked int4).
    "int32": {"standard": "binary_equal"},
    "float8_e4m3fn": {"standard": "mix_tolerance"},
    "float8_e5m2": {"standard": "mix_tolerance"},
    "float32": {"standard": "mix_tolerance"},
}


def _dtype_name(value):
    if value is None:
        return ""
    try:
        return np.dtype(value).name
    except (TypeError, ValueError):
        return str(value).lower().removeprefix("torch.").removeprefix("dt_")


def _is_promoted_input(value, kwargs, output_dtypes=None):
    if str(kwargs.get("golden_mode") or "").lower() == "promote":
        return True
    cur = _dtype_name(getattr(value, "dtype", None))
    if cur == "float64":
        return True
    if output_dtypes and any(
        _dtype_name(dt) == "float64" for dt in output_dtypes if dt is not None
    ):
        return True
    if cur == "float32":
        for key in ("original_input_dtypes", "original_tensor_dtypes"):
            orig = kwargs.get(key)
            if orig:
                if _dtype_name(orig[0]) in ("float16", "bfloat16"):
                    return True
    return False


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


def _pack_int4_to_int32_numpy(int4_values):
    """Pack signed INT4 values [-8, 7] into int32 words, 8 nibbles per word, low nibble first."""
    if int4_values.ndim == 0 or int4_values.shape[-1] % _INT4_VALUES_PER_INT32 != 0:
        raise ValueError(
            f"INT4 last dimension must be divisible by {_INT4_VALUES_PER_INT32}, "
            f"but got shape {int4_values.shape}"
        )
    nibbles = (int4_values.astype(np.int32) & 0xF).astype(np.uint32)
    nibbles = nibbles.reshape(
        *int4_values.shape[:-1],
        int4_values.shape[-1] // _INT4_VALUES_PER_INT32,
        _INT4_VALUES_PER_INT32,
    )
    shifts = np.arange(0, 32, 4, dtype=np.uint32)
    words = np.bitwise_or.reduce(nibbles << shifts, axis=-1)
    return words.view(np.int32)


def _pack_int4_to_int32_torch(int4_values):
    """Pack signed INT4 values [-8, 7] into int32 words on the current torch device."""
    import torch

    if int4_values.ndim == 0 or int4_values.shape[-1] % _INT4_VALUES_PER_INT32 != 0:
        raise ValueError(
            f"INT4 last dimension must be divisible by {_INT4_VALUES_PER_INT32}, "
            f"but got shape {tuple(int4_values.shape)}"
        )
    nibbles = int4_values.to(torch.int64) & 0xF
    nibbles = nibbles.reshape(
        *int4_values.shape[:-1],
        int4_values.shape[-1] // _INT4_VALUES_PER_INT32,
        _INT4_VALUES_PER_INT32,
    )
    shifts = torch.arange(0, 32, 4, device=int4_values.device, dtype=torch.int64)
    return torch.sum(nibbles << shifts, dim=-1).to(torch.int32)


def _unpack_int4(words):
    """Unpack packed quint4x2 int32 words into signed int8 nibbles, low nibble first."""
    raw = np.asarray(
        words.detach().cpu() if hasattr(words, "detach") else words
    ).astype(np.uint32)
    nibbles = np.stack([(raw >> s) & 0xF for s in range(0, 32, 4)], axis=-1)
    nibbles = nibbles.reshape(
        raw.shape[:-1] + (raw.shape[-1] * _INT4_VALUES_PER_INT32,)
    )
    signed = nibbles.astype(np.int8)
    return np.where(nibbles >= 8, signed - 16, signed).astype(np.int8)


def _unpack_int4_pre_compare(*arrays):
    """Unpack packed quint4x2 int32 slots into signed int8 nibbles with 1-LSB tolerance."""
    half = len(arrays) // 2
    outputs = list(arrays[:half])
    goldens = list(arrays[half:])
    for idx, (out, gold) in enumerate(zip(outputs, goldens)):
        if (
            out is not None
            and gold is not None
            and _dtype_name(getattr(out, "dtype", None)) == "int32"
            and _dtype_name(getattr(gold, "dtype", None)) == "int32"
        ):
            unpacked_out = _unpack_int4(out)
            unpacked_gold = _unpack_int4(gold)
            if unpacked_out.shape == unpacked_gold.shape:
                within_1lsb = (
                    np.abs(
                        unpacked_out.astype(np.int16) - unpacked_gold.astype(np.int16)
                    )
                    <= 1
                )
                unpacked_out = np.where(within_1lsb, unpacked_gold, unpacked_out)
            outputs[idx] = unpacked_out
            goldens[idx] = unpacked_gold
    return outputs + goldens


def _empty_quant_numpy(shape, target_dtype):
    if target_dtype == "int32":
        if len(shape) == 0 or shape[-1] % _INT4_VALUES_PER_INT32 != 0:
            raise ValueError(
                f"INT4 packed int32 last dim must be divisible by 8, got {shape}"
            )
        return np.empty(
            shape[:-1] + (shape[-1] // _INT4_VALUES_PER_INT32,), dtype=np.int32
        )
    dtype_map = {
        "int8": np.int8,
        "int4": ml_dtypes.int4,
        "float8_e5m2": ml_dtypes.float8_e5m2,
        "float8_e4m3fn": ml_dtypes.float8_e4m3fn,
        "hifloat8": en_dtypes.hifloat8,
    }
    return np.empty(shape, dtype=dtype_map[target_dtype])


def _quant_numpy(y_quant, target_dtype):
    sat_max = _DST_SAT_MAX[target_dtype]
    sat_min = _DST_SAT_MIN[target_dtype]
    y_quant = np.nan_to_num(y_quant, nan=0.0, posinf=sat_max, neginf=sat_min)
    if target_dtype in ("int8", "int4", "int32"):
        y_quant = np.clip(np.rint(y_quant), sat_min, sat_max)
    else:
        y_quant = np.clip(y_quant, sat_min, sat_max)

    if target_dtype == "int8":
        return y_quant.astype(np.int8)
    if target_dtype == "int4":
        return y_quant.astype(ml_dtypes.int4)
    if target_dtype == "int32":
        return _pack_int4_to_int32_numpy(y_quant)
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
    if target_dtype in ("int8", "int4", "int32"):
        y_quant = torch.round(y_quant).clamp(sat_min, sat_max)
    else:
        y_quant = y_quant.clamp(sat_min, sat_max)

    if target_dtype == "int8":
        return y_quant.to(torch.int8)
    if target_dtype == "int32":
        return _pack_int4_to_int32_torch(y_quant)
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


def _np_to_aclnn_output(arr):
    import torch

    if arr is None:
        return None
    dt = _dtype_name(arr.dtype)
    if dt in ("int4", "hifloat8"):
        return arr
    if dt == "float8_e5m2":
        return torch.from_numpy(np.ascontiguousarray(arr).view(np.uint8)).view(
            torch.float8_e5m2
        )
    if dt == "float8_e4m3fn":
        return torch.from_numpy(np.ascontiguousarray(arr).view(np.uint8)).view(
            torch.float8_e4m3fn
        )
    return torch.from_numpy(np.ascontiguousarray(arr))


def _resolve_kernel_output_dtypes(output_dtypes, dst_type, kwargs):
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


def _infer_aclnn_y_dtype(y, dst_type, kwargs):
    candidates = []
    out_dtypes = kwargs.get("output_dtypes")
    if out_dtypes:
        candidates.append(out_dtypes[0])
    for key in ("original_tensor_dtypes", "tensor_dtypes"):
        td = kwargs.get(key)
        if td and len(td) > 5:
            candidates.append(td[5])
    if y is not None and hasattr(y, "dtype"):
        candidates.append(y.dtype)

    for cand in candidates:
        name = _dtype_name(cand)
        if "int8" in name:
            return "int8"
        if "hifloat8" in name:
            return "hifloat8"
        if "e5m2" in name:
            return "float8_e5m2"
        if "e4m3" in name:
            return "float8_e4m3fn"
        if "int32" in name:
            return "int32"
        if "int4" in name:
            return "int4"

    mapped = _DST_TYPE_MAP.get(dst_type, "int8")
    return "int32" if mapped == "int4" else mapped


def _resolve_aclnn_rstd_shape(x_shape, rstd, kwargs):
    default_shape = x_shape[:-1] + (1,)
    if rstd is not None and hasattr(rstd, "shape"):
        if tuple(rstd.shape) == () and len(x_shape) == 1:
            return ()
    for key in ("tensor_shapes", "tensor_view_shapes"):
        shapes = kwargs.get(key)
        if shapes and len(shapes) > 6 and shapes[6] is not None:
            if tuple(shapes[6]) == () and len(x_shape) == 1:
                return ()
    return default_shape


def rms_norm_quant_v3(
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
    output_rstd=False,
    **kwargs,
):
    """Primary CPU reference for rms_norm_quant_v3 (evaluated in float64)."""
    y1_dtype, y2_dtype = _resolve_kernel_output_dtypes(output_dtypes, dst_type, kwargs)
    rstd_dtype = (
        np.float64
        if _is_promoted_input(input_x, kwargs, output_dtypes=output_dtypes)
        else np.float32
    )
    x_np = _to_numpy_float64(input_x)
    gamma_raw = _to_numpy_float64(input_gamma)
    original_x_shape = x_np.shape
    norm_dim_num = max(1, gamma_raw.ndim)
    n = x_np.ndim - norm_dim_num
    rstd_shape = original_x_shape[:n] + (1,) * norm_dim_num

    if x_np.size == 0:
        if output_rstd and int(np.prod(rstd_shape)) != 0:
            raise ValueError("Empty x with nonempty rstd is not supported")
        return (
            _empty_quant_numpy(original_x_shape, y1_dtype),
            _empty_quant_numpy(original_x_shape, y2_dtype)
            if input_scales2 is not None
            else None,
            np.empty(rstd_shape, dtype=rstd_dtype) if output_rstd else None,
        )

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

    rstd_out = (
        rstd.reshape(rstd_shape).astype(rstd_dtype, copy=False) if output_rstd else None
    )
    return _quant_numpy(y1_quant, y1_dtype), y2_out, rstd_out


class RmsNormQuantV3TorchReference:
    """Natural FP32 PyTorch reference for rms_norm_quant_v3 on caller device (CUDA)."""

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
        output_rstd=False,
        **kwargs,
    ):
        y1_dtype, y2_dtype = _resolve_kernel_output_dtypes(
            output_dtypes, dst_type, kwargs
        )
        import torch

        device = x.device if isinstance(x, torch.Tensor) else torch.device("cpu")
        x_f = _to_torch_float32(x, device)
        gamma_raw = _to_torch_float32(gamma, device)
        original_x_shape = tuple(x_f.shape)
        norm_dim_num = max(1, gamma_raw.ndim)
        n = x_f.ndim - norm_dim_num
        rstd_shape = original_x_shape[:n] + (1,) * norm_dim_num

        if x_f.numel() == 0:
            if output_rstd and int(np.prod(rstd_shape)) != 0:
                raise ValueError("Empty x with nonempty rstd is not supported")
            return (
                _empty_quant_numpy(original_x_shape, y1_dtype),
                _empty_quant_numpy(original_x_shape, y2_dtype)
                if scales2 is not None
                else None,
                np.empty(rstd_shape, dtype=np.float32) if output_rstd else None,
            )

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

        rstd_out = rstd.reshape(rstd_shape).to(torch.float32) if output_rstd else None
        return _quant_torch(y1_quant, y1_dtype), y2_out, rstd_out


# Positional parameters align strictly with aclnnRmsNormQuantV3GetWorkspaceSize:
# attributes (epsilon, div_mode, output_rstd) precede output slots (y, rstd).
def aclnn_rms_norm_quant_v3_golden(
    x,
    gamma,
    scale,
    offset=None,
    beta=None,
    epsilon=1e-6,
    div_mode=True,
    output_rstd=False,
    y=None,
    rstd=None,
    dst_type=2,
    **kwargs,
):
    """Primary CPU reference for aclnnRmsNormQuantV3 (evaluated in float64)."""
    if "divMode" in kwargs:
        div_mode = kwargs["divMode"]
    if "outputRstd" in kwargs:
        output_rstd = kwargs["outputRstd"]

    target_dtype = _infer_aclnn_y_dtype(y, dst_type, kwargs)
    rstd_dtype = np.float64 if _is_promoted_input(x, kwargs) else np.float32
    x_np = _to_numpy_float64(x)
    rstd_shape = _resolve_aclnn_rstd_shape(x_np.shape, rstd, kwargs)

    if x_np.size == 0:
        if output_rstd and int(np.prod(rstd_shape)) != 0:
            raise ValueError("Empty x with nonempty rstd is not supported")
        return [
            _np_to_aclnn_output(_empty_quant_numpy(x_np.shape, target_dtype)),
            _np_to_aclnn_output(np.empty(rstd_shape, dtype=rstd_dtype))
            if output_rstd
            else None,
        ]

    gamma_np = _to_numpy_float64(gamma).reshape(-1)
    beta_np = _to_numpy_float64(beta).reshape(-1) if beta is not None else None
    scale_np = _to_numpy_float64(scale) if scale is not None else None
    offset_np = _to_numpy_float64(offset) if offset is not None else None

    mean_sq = np.mean(x_np * x_np, axis=-1, keepdims=True)
    rstd_val = 1.0 / np.sqrt(mean_sq + np.float64(epsilon))
    y_arr = (x_np * rstd_val) * gamma_np
    if beta_np is not None:
        y_arr = y_arr + beta_np

    if scale_np is not None:
        y_quant = (y_arr / scale_np) if div_mode else (y_arr * scale_np)
    else:
        y_quant = y_arr
    if offset_np is not None:
        y_quant = y_quant + offset_np

    y_out = _np_to_aclnn_output(_quant_numpy(y_quant, target_dtype))
    rstd_out = (
        _np_to_aclnn_output(rstd_val.reshape(rstd_shape).astype(rstd_dtype, copy=False))
        if output_rstd
        else None
    )
    return [y_out, rstd_out]


class AclnnRmsNormQuantV3TorchReference:
    """Natural FP32 PyTorch reference for aclnnRmsNormQuantV3 on caller device (CUDA)."""

    def __call__(
        self,
        x,
        gamma,
        scale,
        offset=None,
        beta=None,
        epsilon=1e-6,
        div_mode=True,
        output_rstd=False,
        y=None,
        rstd=None,
        dst_type=2,
        **kwargs,
    ):
        if "divMode" in kwargs:
            div_mode = kwargs["divMode"]
        if "outputRstd" in kwargs:
            output_rstd = kwargs["outputRstd"]

        target_dtype = _infer_aclnn_y_dtype(y, dst_type, kwargs)
        import torch

        device = x.device if isinstance(x, torch.Tensor) else torch.device("cpu")
        x_f = _to_torch_float32(x, device)
        x_shape = tuple(x_f.shape)
        rstd_shape = _resolve_aclnn_rstd_shape(x_shape, rstd, kwargs)

        if x_f.numel() == 0:
            if output_rstd and int(np.prod(rstd_shape)) != 0:
                raise ValueError("Empty x with nonempty rstd is not supported")
            return [
                _empty_quant_numpy(x_shape, target_dtype),
                np.empty(rstd_shape, dtype=np.float32) if output_rstd else None,
            ]

        gamma_f = _to_torch_float32(gamma, device).reshape(-1)
        beta_f = (
            _to_torch_float32(beta, device).reshape(-1) if beta is not None else None
        )
        scale_f = _to_torch_float32(scale, device) if scale is not None else None
        offset_f = _to_torch_float32(offset, device) if offset is not None else None

        mean_sq = torch.mean(x_f * x_f, dim=-1, keepdim=True)
        rstd_val = torch.rsqrt(mean_sq + float(np.float32(epsilon)))
        y_arr = (x_f * rstd_val) * gamma_f
        if beta_f is not None:
            y_arr = y_arr + beta_f

        if scale_f is not None:
            y_quant = (y_arr / scale_f) if div_mode else (y_arr * scale_f)
        else:
            y_quant = y_arr
        if offset_f is not None:
            y_quant = y_quant + offset_f

        y_out = _quant_torch(y_quant, target_dtype)
        rstd_out = (
            rstd_val.reshape(rstd_shape).to(torch.float32) if output_rstd else None
        )
        return [y_out, rstd_out]


class RmsNormQuantV3TestSpec:
    golden = staticmethod(rms_norm_quant_v3)
    third_party = {"torch": RmsNormQuantV3TorchReference}
    tolerance = _KERNEL_TOLERANCE


class AclnnRmsNormQuantV3TestSpec:
    golden = staticmethod(aclnn_rms_norm_quant_v3_golden)
    third_party = {"torch": AclnnRmsNormQuantV3TorchReference}
    tolerance = _ACLNN_TOLERANCE
    pre_compare = staticmethod(_unpack_int4_pre_compare)


_E2E_DST_DTYPE_MAP = {
    None: "int8",
    1: "int8",
    16: "int32",  # torch.quint4x2 打包进 int32
    290: "hifloat8",
    291: "float8_e5m2",
    292: "float8_e4m3fn",
}


def _npu_rms_norm_quant_v2_torch(
    x, gamma, scale, offset, beta, epsilon, div_mode, target_dtype
):
    """torch_npu.npu_rms_norm_quant_v2 的共享 torch 实现（单路量化 + rstd）。

    RmsNorm: rstd = 1/sqrt(mean(x^2)+eps)，norm = x*rstd*gamma(+beta)；
    量化: quant = norm/scale(+offset)（div_mode=True）或 norm*scale(+offset)。
    """
    import torch

    device = x.device if isinstance(x, torch.Tensor) else torch.device("cpu")
    x_f = _to_torch_float32(x, device)
    gamma_f = _to_torch_float32(gamma, device).reshape(-1)
    scale_f = _to_torch_float32(scale, device).reshape(-1)
    offset_f = (
        _to_torch_float32(offset, device).reshape(-1) if offset is not None else None
    )
    beta_f = _to_torch_float32(beta, device).reshape(-1) if beta is not None else None

    mean_sq = torch.mean(x_f * x_f, dim=-1, keepdim=True)
    rstd = torch.rsqrt(mean_sq + float(epsilon))
    norm = (x_f * rstd) * gamma_f
    if beta_f is not None:
        norm = norm + beta_f

    quant = (norm / scale_f) if div_mode else (norm * scale_f)
    if offset_f is not None:
        quant = quant + offset_f

    y = _quant_torch(quant, target_dtype)
    if target_dtype == "hifloat8":
        # torch_npu 的 npu_rms_norm_quant_v2 对 hifloat8 输出 tensor 的 torch dtype
        # 是 Byte(uint8)（torch 无原生 hifloat8，ACL_HIFLOAT8 映射到 ScalarType::Byte），
        # golden 用 uint8 承载同一 8-bit 字节与算子输出对齐，避免比对 dtype 失配。
        y = y.view(np.uint8)
    rstd_out = rstd.reshape(x_f.shape[:-1] + (1,) * max(1, gamma_f.ndim)).to(
        torch.float32
    )
    return [y, rstd_out]


def _npu_rms_norm_quant_v2_target(dst_dtype):
    return _E2E_DST_DTYPE_MAP.get(None if dst_dtype is None else int(dst_dtype), "int8")


def npu_rms_norm_quant_v2_golden(
    x,
    gamma,
    scale,
    offset=None,
    beta=None,
    epsilon=1e-6,
    div_mode=True,
    dst_dtype=None,
    **kwargs,
):
    """torch_npu.npu_rms_norm_quant_v2 的 CPU 真值。

    对齐 schema npu_rms_norm_quant_v2(x, gamma, scale, *, offset=None, beta=None,
    epsilon=1e-6, div_mode=True, dst_dtype=None) -> (y, rstd)。y 为量化结果，
    rstd 仅当 x.requires_grad 时有效（否则设备返回空 [0]，此处对齐）。
    """
    import torch

    target = _npu_rms_norm_quant_v2_target(dst_dtype)
    y, rstd = _npu_rms_norm_quant_v2_torch(
        x, gamma, scale, offset, beta, epsilon, div_mode, target
    )
    if not getattr(x, "requires_grad", False):
        rstd = torch.empty(0, dtype=torch.float32)
    return [y, rstd]


class NpuRmsNormQuantV2TorchReference:
    """torch_npu.npu_rms_norm_quant_v2 三方标杆：caller device 上原生 FP32 计算。"""

    def __call__(
        self,
        x,
        gamma,
        scale,
        offset=None,
        beta=None,
        epsilon=1e-6,
        div_mode=True,
        dst_dtype=None,
        **kwargs,
    ):
        import torch

        target = _npu_rms_norm_quant_v2_target(dst_dtype)
        y, rstd = _npu_rms_norm_quant_v2_torch(
            x, gamma, scale, offset, beta, epsilon, div_mode, target
        )
        if not getattr(x, "requires_grad", False):
            rstd = torch.empty(0, dtype=torch.float32)
        return [y, rstd]


class NpuRmsNormQuantV2Spec:
    golden = staticmethod(npu_rms_norm_quant_v2_golden)
    third_party = {"torch": NpuRmsNormQuantV2TorchReference}
    tolerance = _ACLNN_TOLERANCE
    pre_compare = staticmethod(_unpack_int4_pre_compare)
