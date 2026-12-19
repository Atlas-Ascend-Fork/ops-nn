#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Standalone CPU and CUDA FP32 references for RmsNormQuant V1 (aclnnRmsNormQuant) on Ascend 950.

- Primary golden (CPU): evaluates in float64 to remain strictly accurate under TTK
  Promote mode and avoid FP32 square-sum overflow on large finite inputs.
- Third-party reference (GPU): executes in native CUDA float32 on x.device without
  CPU round-trips or forced float64 casts, converting only non-PyTorch storage dtypes
  (ml_dtypes.int4 / en_dtypes.hifloat8) at final encoding.
- Self-contained: no ttk or torch_npu import is required.
- Comparison: uses native Spec.tolerance + Spec.pre_compare (for packed quint4x2 int32
  nibble unpacking) with no Spec.compare hook.
"""

import en_dtypes
import ml_dtypes
import numpy as np


__golden__ = {"aclnn": {"aclnnRmsNormQuant": "aclnn_rms_norm_quant_golden"}}
__spec__ = {"aclnnRmsNormQuant": "AclnnRmsNormQuantTestSpec"}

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

_TOLERANCE = {
    "int8": {"standard": "quant"},
    "int4": {"standard": "quant"},
    # int32 carries packed quint4x2 (8 signed int4 nibbles per word); TTK rejects
    # standard="quant" on int32, so keep official binary_equal + pre_compare
    # unpack with 1-LSB tolerance (matching quant on int8 and unpacked int4).
    "int32": {"standard": "binary_equal"},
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


def _infer_aclnn_y_dtype(y, dst_type, kwargs):
    """Infer logical storage dtype of ACLNN output y."""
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


def _empty_numpy(shape, target_dtype):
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


def _np_to_aclnn_output(arr):
    """Return Torch tensor for torch-native dtypes; preserve NumPy for int4/hifloat8."""
    import torch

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


def aclnn_rms_norm_quant_golden(
    x, gamma, beta, scale, offset, epsilon=1e-6, y=None, dst_type=2, **kwargs
):
    """Primary CPU reference for aclnnRmsNormQuant (evaluated in float64)."""
    target_dtype = _infer_aclnn_y_dtype(y, dst_type, kwargs)
    x_np = _to_numpy_float64(x)
    if x_np.size == 0:
        return _np_to_aclnn_output(_empty_numpy(x_np.shape, target_dtype))

    gamma_np = _to_numpy_float64(gamma).reshape(-1)
    beta_np = _to_numpy_float64(beta).reshape(-1) if beta is not None else None
    scale_np = _to_numpy_float64(scale) if scale is not None else None
    offset_np = _to_numpy_float64(offset) if offset is not None else None

    mean_sq = np.mean(x_np * x_np, axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(mean_sq + np.float64(epsilon))
    y_arr = (x_np * rstd) * gamma_np
    if beta_np is not None:
        y_arr = y_arr + beta_np

    y_quant = y_arr / scale_np if scale_np is not None else y_arr
    if offset_np is not None:
        y_quant = y_quant + offset_np

    return _np_to_aclnn_output(_quant_numpy(y_quant, target_dtype))


class AclnnRmsNormQuantTorchReference:
    """Natural FP32 PyTorch reference executed on caller device (CUDA on A100 xpu_server)."""

    def __call__(
        self,
        x,
        gamma,
        beta=None,
        scale=None,
        offset=None,
        epsilon=1e-6,
        y=None,
        dst_type=2,
        **kwargs,
    ):
        target_dtype = _infer_aclnn_y_dtype(y, dst_type, kwargs)
        import torch

        device = x.device if isinstance(x, torch.Tensor) else torch.device("cpu")
        x_f = _to_torch_float32(x, device)
        if x_f.numel() == 0:
            return _empty_numpy(tuple(x_f.shape), target_dtype)

        gamma_f = _to_torch_float32(gamma, device).reshape(-1)
        beta_f = (
            _to_torch_float32(beta, device).reshape(-1) if beta is not None else None
        )
        scale_f = _to_torch_float32(scale, device) if scale is not None else None
        offset_f = _to_torch_float32(offset, device) if offset is not None else None

        mean_sq = torch.mean(x_f * x_f, dim=-1, keepdim=True)
        rstd = torch.rsqrt(mean_sq + float(np.float32(epsilon)))
        y_arr = (x_f * rstd) * gamma_f
        if beta_f is not None:
            y_arr = y_arr + beta_f

        y_quant = y_arr / scale_f if scale_f is not None else y_arr
        if offset_f is not None:
            y_quant = y_quant + offset_f

        return _quant_torch(y_quant, target_dtype)


class AclnnRmsNormQuantTestSpec:
    golden = staticmethod(aclnn_rms_norm_quant_golden)
    third_party = {"torch": AclnnRmsNormQuantTorchReference}
    tolerance = _TOLERANCE
    pre_compare = staticmethod(_unpack_int4_pre_compare)
