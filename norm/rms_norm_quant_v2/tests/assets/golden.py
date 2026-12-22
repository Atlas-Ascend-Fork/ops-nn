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


__golden__ = {
    "kernel": {"rms_norm_quant_v2": "rms_norm_quant_v2"},
    "aclnn": {"aclnnRmsNormQuant": "aclnn_rms_norm_quant_golden"},
    "e2e": {"torch_npu.npu_rms_norm_quant": "npu_rms_norm_quant_golden"},
}
__spec__ = {
    "rms_norm_quant_v2": "RmsNormQuantV2TestSpec",
    "aclnnRmsNormQuant": "AclnnRmsNormQuantTestSpec",
    "torch_npu.npu_rms_norm_quant": "TorchNpuRmsNormQuantSpec",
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
    # e2e (torch_npu.npu_rms_norm_quant) 对 hifloat8 输出 tensor 的 torch dtype 是
    # Byte(uint8)（torch 无原生 hifloat8），输出 dtype 被 TTK 识别为 uint8 走
    # binary_equal，1 ULP 舍入边界会误报。hifloat8 本质是浮点，按 uint8 量化语义
    # 绝对误差 <= 1（= 1 ULP 位差）比对，与 kernel/aclnn 的 requant 路由一致。
    "uint8": {"standard": "quant"},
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


def _to_numpy_float32(value):
    """torch/Numpy → numpy FP32（aclnn CPU 真值用，与设备 FP32 计算对齐）。"""
    if value is None:
        return None
    if hasattr(value, "detach"):
        import torch

        return value.detach().to(device="cpu", dtype=torch.float32).numpy()
    return np.asarray(value, dtype=np.float32)


def _pack_int4_to_int32(int4_array):
    """将 ml_dtypes.int4（尾轴 N）按低 nibble 优先打包成 int32（尾轴 N/8）。

    aclnnRmsNormQuant 的 INT32 出参承载 INT4 量化结果，尾轴大小为 x 尾轴的 1/8。
    """
    int8_data = np.asarray(int4_array, dtype=np.uint8)
    n = int8_data.shape[-1]
    if n % 8 != 0:
        raise ValueError("Packed INT4 requires a last dimension divisible by 8")
    reshaped = int8_data.reshape(*int8_data.shape[:-1], n // 8, 8).astype(np.uint32)
    packed = np.zeros(reshaped.shape[:-1], dtype=np.uint32)
    for i in range(8):
        packed |= (reshaped[..., i] & 0xF) << (4 * i)
    return packed.astype(np.int32)


def aclnn_rms_norm_quant_golden(x, gamma, beta, scale, offset, epsilon, y, **kwargs):
    """aclnnRmsNormQuant 的 CPU 真值（torch 入/numpy 出）。

    语义（见 docs/aclnnRmsNormQuant.md）：归一化沿 x 最后一维进行，
    quant_in = x / Rms(x) * gamma + beta，y = round(quant_in / scale + offset)。
    scale 可为 [1]（广播）或 [H]；out dtype 由 tensor_dtypes 尾元素决定，
    INT32 出参承载打包后的 INT4（尾轴 1/8）。
    """
    td = kwargs.get("tensor_dtypes")
    out_name = _dtype_name(td[-1]) if td is not None and len(td) else "int8"
    pack_int4 = out_name == "int32"
    y_dtype = "int4" if pack_int4 else out_name

    x_np = _to_numpy_float32(x)
    original_x_shape = x_np.shape

    if x_np.size == 0:
        if pack_int4:
            return np.empty(
                original_x_shape[:-1] + (original_x_shape[-1] // 8,), dtype=np.int32
            )
        return _empty_quant_numpy(original_x_shape, y_dtype)

    gamma_np = _to_numpy_float32(gamma).reshape(-1)
    beta_np = _to_numpy_float32(beta).reshape(-1)
    scale_np = _to_numpy_float32(scale).reshape(-1)
    offset_np = _to_numpy_float32(offset).reshape(-1)

    h = int(gamma_np.shape[0])
    # scale / offset 均按尾轴 H 对齐（[1] 广播到 [H]）
    scale_b = np.broadcast_to(scale_np, (h,))
    offset_b = np.broadcast_to(offset_np, (h,))

    x_flat = x_np.reshape(-1, h)
    mean_sq = np.mean(x_flat * x_flat, axis=-1, keepdims=True)
    rstd = 1.0 / np.sqrt(mean_sq + np.float32(epsilon))
    norm = x_flat * rstd * gamma_np + beta_np

    quant = (norm / scale_b) + offset_b
    quant = quant.reshape(original_x_shape)

    result = _quant_numpy(quant, y_dtype)
    if pack_int4:
        result = _pack_int4_to_int32(result)
    return result


class RmsNormQuantV2TestSpec:
    golden = staticmethod(rms_norm_quant_v2)
    third_party = {"torch": RmsNormQuantV2TorchReference}
    tolerance = _TOLERANCE


class AclnnRmsNormQuantTorchReference:
    """aclnnRmsNormQuant 三方标杆：在 caller device（CUDA）上以原生 FP32 计算。"""

    def __call__(self, x, gamma, beta, scale, offset, epsilon, y, **kwargs):
        import torch

        td = kwargs.get("tensor_dtypes")
        out_name = _dtype_name(td[-1]) if td is not None and len(td) else "int8"
        pack_int4 = out_name == "int32"
        y_dtype = "int4" if pack_int4 else out_name

        device = x.device if isinstance(x, torch.Tensor) else torch.device("cpu")
        x_f = _to_torch_float32(x, device)
        original_x_shape = tuple(x_f.shape)

        if x_f.numel() == 0:
            if pack_int4:
                return np.empty(
                    original_x_shape[:-1] + (original_x_shape[-1] // 8,), dtype=np.int32
                )
            return _empty_quant_numpy(original_x_shape, y_dtype)

        gamma_f = _to_torch_float32(gamma, device).reshape(-1)
        beta_f = _to_torch_float32(beta, device).reshape(-1)
        scale_f = _to_torch_float32(scale, device).reshape(-1)
        offset_f = _to_torch_float32(offset, device).reshape(-1)

        h = int(gamma_f.shape[0])
        scale_b = scale_f.expand(h)
        offset_b = offset_f.expand(h)

        x_flat = x_f.reshape(-1, h)
        mean_sq = torch.mean(x_flat * x_flat, dim=-1, keepdim=True)
        rstd = torch.rsqrt(mean_sq + float(np.float32(epsilon)))
        norm = x_flat * rstd * gamma_f + beta_f

        quant = (norm / scale_b) + offset_b
        quant = quant.reshape(original_x_shape)

        result = _quant_torch(quant, y_dtype)
        if pack_int4:
            result = _pack_int4_to_int32(result)
        return result


class AclnnRmsNormQuantTestSpec:
    golden = staticmethod(aclnn_rms_norm_quant_golden)
    third_party = {"torch": AclnnRmsNormQuantTorchReference}
    tolerance = _TOLERANCE


_E2E_DST_DTYPE_MAP = {
    None: "int8",
    1: "int8",
    290: "hifloat8",
    291: "float8_e5m2",
    292: "float8_e4m3fn",
}


def _rms_norm_quant_v1_torch(x, gamma, beta, scale, offset, epsilon, y_dtype="int8"):
    """torch_npu.npu_rms_norm_quant 的共享 torch 实现：RmsNorm + 单路量化。

    与 aclnnRmsNormQuant 语义一致：norm = rsqrt(mean(x^2)+eps) * x * gamma + beta，
    quant = norm / scale + offset，round 后饱和到目标 dtype。在 caller device 上执行。
    """
    import torch

    device = x.device if isinstance(x, torch.Tensor) else torch.device("cpu")
    x_f = _to_torch_float32(x, device)
    gamma_f = _to_torch_float32(gamma, device).reshape(-1)
    beta_f = _to_torch_float32(beta, device).reshape(-1)
    scale_f = _to_torch_float32(scale, device).reshape(-1)
    offset_f = _to_torch_float32(offset, device).reshape(-1)

    mean_sq = torch.mean(x_f * x_f, dim=-1, keepdim=True)
    rstd = torch.rsqrt(mean_sq + float(epsilon))
    norm = (x_f * rstd) * gamma_f + beta_f
    quant = norm / scale_f + offset_f
    result = _quant_torch(quant, y_dtype)
    if y_dtype == "hifloat8":
        # torch_npu 的 npu_rms_norm_quant 对 hifloat8 输出 tensor 的 torch dtype 是
        # Byte(uint8)：torch 无原生 hifloat8，ACL_HIFLOAT8 映射到 at::ScalarType::Byte。
        # golden 用 uint8 承载同一 8-bit 字节，与算子输出 dtype 对齐，避免比对失配。
        result = result.view(np.uint8)
    return result


def npu_rms_norm_quant_golden(
    x,
    gamma,
    beta,
    scale,
    offset,
    epsilon=1e-6,
    dst_dtype=None,
    **kwargs,
):
    """torch_npu.npu_rms_norm_quant 的 CPU 真值（torch 入 / torch 出，单输出）。

    对齐 torch_npu 签名 npu_rms_norm_quant(x, gamma, beta, scale, offset,
    epsilon=1e-6, *, dst_dtype=None)，dst_dtype 缺省 / 1 时输出 int8。
    """
    y_dtype = _E2E_DST_DTYPE_MAP.get(
        None if dst_dtype is None else int(dst_dtype), "int8"
    )
    return [_rms_norm_quant_v1_torch(x, gamma, beta, scale, offset, epsilon, y_dtype)]


class TorchNpuRmsNormQuantReference:
    """torch_npu.npu_rms_norm_quant 三方标杆：在 caller device 上以原生 FP32 计算。"""

    def __call__(
        self,
        x,
        gamma,
        beta,
        scale,
        offset,
        epsilon=1e-6,
        dst_dtype=None,
        **kwargs,
    ):
        y_dtype = _E2E_DST_DTYPE_MAP.get(
            None if dst_dtype is None else int(dst_dtype), "int8"
        )
        return [
            _rms_norm_quant_v1_torch(x, gamma, beta, scale, offset, epsilon, y_dtype)
        ]


class TorchNpuRmsNormQuantSpec:
    golden = staticmethod(npu_rms_norm_quant_golden)
    third_party = {"torch": TorchNpuRmsNormQuantReference}
    tolerance = _TOLERANCE
