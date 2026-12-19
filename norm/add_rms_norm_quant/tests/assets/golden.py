# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Self-contained CPU and CUDA FP32 references for AddRmsNormQuant (V1 only) on Ascend 950.

- Primary golden (CPU NumPy): retains FP32 intermediates in normal mode and promotes
  to FP64 intermediates when TTK promotes inputs to float64 (golden_mode=Promote under
  --compare cross_check / mix_tolerance).
- Third-party reference (GPU PyTorch): executes natively on x1.device (CUDA FP32 on
  A100 XPU servers) with zero CPU round-trips during computation, converting only the
  non-PyTorch hifloat8 storage dtype at final encoding.
- Comparison: uses TTK 033cc5ab+ compliant Spec.tolerance (no CLI-only 'requant' key
  and no custom Spec.compare hook, so --compare cross_check works natively on xOut).
- Usage: pass this single .py file to TTK via --plugin (do NOT pass the golden/ dir)
  and always specify --pc=1.
"""

import numpy as np
import ml_dtypes
from en_dtypes import hifloat8

__spec__ = {
    "add_rms_norm_quant": "AddRmsNormQuantTestSpec",
    "aclnnAddRmsNormQuant": "AclnnAddRmsNormQuantTestSpec",
    "torch_npu.npu_add_rms_norm_quant": "TorchAddRmsNormQuantTestSpec",
}

_DST_TYPES = {2: "int8", 34: "hifloat8", 35: "float8_e5m2", 36: "float8_e4m3fn"}
# torch_npu.npu_add_rms_norm_quant uses the public torch ScalarType enum values
# (None/1=int8, 290=hifloat8, 291=float8_e5m2, 292=float8_e4m3fn) instead of the
# kernel dst_type codes above.
_TORCH_DST_TYPES = {
    1: "int8",
    290: "hifloat8",
    291: "float8_e5m2",
    292: "float8_e4m3fn",
}
_NUMPY_TYPES = {
    "int8": np.int8,
    "hifloat8": hifloat8,
    "float8_e5m2": ml_dtypes.float8_e5m2,
    "float8_e4m3fn": ml_dtypes.float8_e4m3fn,
}
_SATURATION = {
    "int8": (-128.0, 127.0),
    "hifloat8": (-32768.0, 32768.0),
    "float8_e5m2": (-57344.0, 57344.0),
    "float8_e4m3fn": (-448.0, 448.0),
}
# float8 uses TTK official mix_tolerance ("requant" is CLI-only in Spec validator);
# hifloat8 is omitted so TTK resolve._dtype_policy natively routes it to requant.
_TOLERANCE = {
    "int8": {"standard": "quant"},
    "float8_e4m3fn": {"standard": "mix_tolerance"},
    "float8_e5m2": {"standard": "mix_tolerance"},
    "float16": {"standard": "mix_tolerance"},
    "bfloat16": {"standard": "mix_tolerance"},
    "float32": {"standard": "mix_tolerance"},
}


def _dtype_name(value):
    if value is None:
        return ""
    if isinstance(value, str):
        return value.removeprefix("torch.")
    try:
        return np.dtype(value).name
    except (TypeError, ValueError):
        return str(value).removeprefix("torch.")


def _numpy(value):
    if value is None or isinstance(value, np.ndarray):
        return value
    if hasattr(value, "detach"):
        import torch

        t = value.detach().cpu().contiguous()
        if t.dtype == torch.bfloat16:
            return t.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        if t.dtype == torch.float8_e5m2:
            return t.view(torch.uint8).numpy().view(ml_dtypes.float8_e5m2)
        if t.dtype == torch.float8_e4m3fn:
            return t.view(torch.uint8).numpy().view(ml_dtypes.float8_e4m3fn)
        return t.numpy()
    return np.asarray(value)


def _quant_dtype(
    dst_type=None,
    output_dtypes=None,
    output=None,
    tensor_dtypes=None,
    out_idx=7,
    original_output_dtypes=None,
    original_tensor_dtypes=None,
):
    candidates = []
    if original_output_dtypes:
        candidates.append(original_output_dtypes[0])
    if (
        original_tensor_dtypes
        and len(original_tensor_dtypes) > out_idx
        and original_tensor_dtypes[out_idx] is not None
    ):
        candidates.append(original_tensor_dtypes[out_idx])
    if output is not None:
        candidates.append(getattr(output, "dtype", None))
    if output_dtypes:
        candidates.append(output_dtypes[0])
    if (
        tensor_dtypes
        and len(tensor_dtypes) > out_idx
        and tensor_dtypes[out_idx] is not None
    ):
        candidates.append(tensor_dtypes[out_idx])
    for cand in candidates:
        name = _dtype_name(cand)
        if name in _NUMPY_TYPES:
            return name
    if dst_type is not None:
        code = int(dst_type)
        if code in _DST_TYPES:
            return _DST_TYPES[code]
        if code in _TORCH_DST_TYPES:
            return _TORCH_DST_TYPES[code]
    raise ValueError(
        f"Unsupported quantized output dtype: candidates={candidates!r}, dst_type={dst_type!r}"
    )


def _quantize_numpy(value, scale, zero_point, div_mode, dtype, comp):
    scale_arr = np.asarray(scale, dtype=comp)
    scaled = value / scale_arr if div_mode else value * scale_arr
    if zero_point is not None:
        scaled = scaled + np.asarray(zero_point, dtype=comp)
    low, high = _SATURATION[dtype]
    scaled = np.nan_to_num(scaled, nan=comp(0.0), neginf=comp(low), posinf=comp(high))
    if dtype == "int8":
        scaled = np.rint(scaled)
    return np.clip(scaled, comp(low), comp(high)).astype(_NUMPY_TYPES[dtype])


def _numpy_reference(
    x1,
    x2,
    gamma,
    scales1,
    scales2,
    zero_points1,
    zero_points2,
    beta,
    epsilon,
    div_mode,
    dtype,
):
    x1 = _numpy(x1)
    x2 = _numpy(x2)
    gamma = _numpy(gamma)
    scales1 = _numpy(scales1)
    scales2 = _numpy(scales2)
    zero_points1 = _numpy(zero_points1)
    zero_points2 = _numpy(zero_points2)
    beta = _numpy(beta)

    promoted = _dtype_name(x1.dtype) == "float64"
    comp = np.float64 if promoted else np.float32
    x_out_dtype = np.float64 if promoted else x1.dtype

    x_sum = x1.astype(comp) + x2.astype(comp)
    if x_sum.size:
        # gamma describes the entire normalized suffix; axis is quantization's
        # axis and does not restrict RMS normalization to the final dimension.
        if x_sum.ndim == 0:
            axes = ()
        else:
            norm_rank = min(max(gamma.ndim, 1), x_sum.ndim)
            axes = tuple(range(x_sum.ndim - norm_rank, x_sum.ndim))
        variance = np.mean(x_sum * x_sum, axis=axes, keepdims=True)
        eps = comp(np.float32(epsilon))
        normalized = x_sum / np.sqrt(variance + eps)
        normalized = (normalized * gamma.astype(comp)).reshape(x1.shape)
    else:
        normalized = x_sum.copy()

    value = normalized if beta is None else normalized + beta.astype(comp)
    y1 = _quantize_numpy(value, scales1, zero_points1, div_mode, dtype, comp).reshape(
        x1.shape
    )
    y2 = None
    if scales2 is not None or zero_points2 is not None:
        eff_scales2 = np.array(1.0, dtype=comp) if scales2 is None else scales2
        y2 = _quantize_numpy(
            value, eff_scales2, zero_points2, div_mode, dtype, comp
        ).reshape(x1.shape)
    return [y1, y2, x_sum.astype(x_out_dtype)]


def _torch_dtype_for_name(name):
    import torch

    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
        "float64": torch.float64,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported floating dtype for torch cast: {name!r}")
    return mapping[name]


def _to_fp32_tensor(value, device):
    import torch

    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().to(device=device, dtype=torch.float32)
    arr = _numpy(value)
    return torch.as_tensor(
        np.asarray(arr, dtype=np.float32), device=device, dtype=torch.float32
    )


def _encode_quantized_torch(scaled, dtype):
    import torch

    if dtype == "int8":
        return scaled.to(torch.int8)
    if dtype == "float8_e4m3fn":
        return scaled.to(torch.float8_e4m3fn)
    if dtype == "float8_e5m2":
        return scaled.to(torch.float8_e5m2)
    if dtype == "hifloat8":
        return scaled.detach().cpu().numpy().astype(hifloat8)
    raise ValueError(f"Unsupported quantized output dtype: {dtype!r}")


def _torch_reference(
    x1,
    x2,
    gamma,
    scales1,
    scales2,
    zero_points1,
    zero_points2,
    beta,
    epsilon,
    div_mode,
    dtype,
):
    import torch

    device = x1.device if isinstance(x1, torch.Tensor) else torch.device("cpu")
    x_torch_dtype = (
        x1.dtype
        if isinstance(x1, torch.Tensor)
        else _torch_dtype_for_name(_dtype_name(np.asarray(x1).dtype))
    )

    x1_f = _to_fp32_tensor(x1, device)
    x2_f = _to_fp32_tensor(x2, device)
    gamma_f = _to_fp32_tensor(gamma, device)
    s1_f = _to_fp32_tensor(scales1, device)
    s2_f = _to_fp32_tensor(scales2, device)
    zp1_f = _to_fp32_tensor(zero_points1, device)
    zp2_f = _to_fp32_tensor(zero_points2, device)
    beta_f = _to_fp32_tensor(beta, device)

    x_sum = x1_f + x2_f
    if x_sum.numel():
        if x_sum.ndim == 0:
            axes = ()
        else:
            norm_rank = min(max(gamma_f.ndim, 1), x_sum.ndim)
            axes = tuple(range(x_sum.ndim - norm_rank, x_sum.ndim))
        variance = torch.mean(torch.square(x_sum), dim=axes, keepdim=True)
        rstd = torch.rsqrt(variance + float(np.float32(epsilon)))
        normalized = (x_sum * rstd * gamma_f).reshape(x1_f.shape)
    else:
        normalized = x_sum.clone()

    value = normalized if beta_f is None else normalized + beta_f
    low, high = _SATURATION[dtype]

    def quant(scale_t, zp_t):
        scaled = value / scale_t if div_mode else value * scale_t
        if zp_t is not None:
            scaled = scaled + zp_t
        scaled = torch.nan_to_num(scaled, nan=0.0, neginf=low, posinf=high)
        if dtype == "int8":
            scaled = torch.round(scaled)
        scaled = scaled.clamp(low, high).reshape(x1_f.shape)
        return _encode_quantized_torch(scaled, dtype)

    y1 = quant(s1_f, zp1_f)
    y2 = None
    if s2_f is not None or zp2_f is not None:
        eff_s2 = (
            torch.ones((), device=device, dtype=torch.float32) if s2_f is None else s2_f
        )
        y2 = quant(eff_s2, zp2_f)
    return [y1, y2, x_sum.to(x_torch_dtype)]


def add_rms_norm_quant(
    x1,
    x2,
    gamma,
    scales1,
    scales2=None,
    zero_points1=None,
    zero_points2=None,
    beta=None,
    axis=-1,
    epsilon=1e-6,
    div_mode=True,
    dst_type=2,
    output_dtypes=None,
    **kwargs,
):
    dtype = _quant_dtype(
        dst_type=dst_type,
        output_dtypes=output_dtypes,
        original_output_dtypes=kwargs.get("original_output_dtypes"),
    )
    return _numpy_reference(
        x1,
        x2,
        gamma,
        scales1,
        scales2,
        zero_points1,
        zero_points2,
        beta,
        epsilon,
        div_mode,
        dtype,
    )


def aclnn_add_rms_norm_quant(
    x1,
    x2,
    gamma,
    scales1,
    scales2_optional=None,
    zero_points1_optional=None,
    zero_points2_optional=None,
    axis=-1,
    epsilon=1e-6,
    div_mode=True,
    y1_out=None,
    y2_out=None,
    x_out=None,
    dst_type=None,
    output_dtypes=None,
    tensor_dtypes=None,
    **kwargs,
):
    s2 = (
        scales2_optional
        if scales2_optional is not None
        else kwargs.get("scales2Optional")
    )
    zp1 = (
        zero_points1_optional
        if zero_points1_optional is not None
        else kwargs.get("zeroPoints1Optional")
    )
    zp2 = (
        zero_points2_optional
        if zero_points2_optional is not None
        else kwargs.get("zeroPoints2Optional")
    )
    dm = kwargs.get("divMode", div_mode)
    y1 = y1_out if y1_out is not None else kwargs.get("y1Out")
    dtype = _quant_dtype(
        dst_type=dst_type if dst_type is not None else 2,
        output_dtypes=output_dtypes,
        output=y1,
        tensor_dtypes=tensor_dtypes,
        out_idx=7,
        original_output_dtypes=kwargs.get("original_output_dtypes"),
        original_tensor_dtypes=kwargs.get("original_tensor_dtypes"),
    )
    return _numpy_reference(
        x1, x2, gamma, scales1, s2, zp1, zp2, None, epsilon, dm, dtype
    )


def torch_npu_add_rms_norm_quant(
    x1,
    x2,
    gamma,
    scales1,
    zero_points1=None,
    beta=None,
    scales2=None,
    zero_points2=None,
    axis=-1,
    epsilon=1e-6,
    div_mode=True,
    dst_type=None,
    **kwargs,
):
    dtype = _quant_dtype(
        dst_type=dst_type if dst_type is not None else 1,
        output_dtypes=kwargs.get("output_dtypes"),
        tensor_dtypes=kwargs.get("tensor_dtypes"),
        original_output_dtypes=kwargs.get("original_output_dtypes"),
        original_tensor_dtypes=kwargs.get("original_tensor_dtypes"),
    )
    return _numpy_reference(
        x1,
        x2,
        gamma,
        scales1,
        scales2,
        zero_points1,
        zero_points2,
        beta,
        epsilon,
        div_mode,
        dtype,
    )


class TorchNativeReference:
    def __call__(
        self,
        x1,
        x2,
        gamma,
        scales1,
        scales2=None,
        zero_points1=None,
        zero_points2=None,
        beta=None,
        axis=-1,
        epsilon=1e-6,
        div_mode=True,
        dst_type=2,
        output_dtypes=None,
        **kwargs,
    ):
        dtype = _quant_dtype(
            dst_type=dst_type,
            output_dtypes=output_dtypes,
            original_output_dtypes=kwargs.get("original_output_dtypes"),
        )
        return _torch_reference(
            x1,
            x2,
            gamma,
            scales1,
            scales2,
            zero_points1,
            zero_points2,
            beta,
            epsilon,
            div_mode,
            dtype,
        )


class TorchAclnnReference:
    def __call__(
        self,
        x1,
        x2,
        gamma,
        scales1,
        scales2Optional=None,
        zeroPoints1Optional=None,
        zeroPoints2Optional=None,
        axis=-1,
        epsilon=1e-6,
        divMode=True,
        y1Out=None,
        y2Out=None,
        xOut=None,
        dst_type=None,
        output_dtypes=None,
        tensor_dtypes=None,
        **kwargs,
    ):
        s2 = (
            scales2Optional
            if scales2Optional is not None
            else kwargs.get("scales2_optional")
        )
        zp1 = (
            zeroPoints1Optional
            if zeroPoints1Optional is not None
            else kwargs.get("zero_points1_optional")
        )
        zp2 = (
            zeroPoints2Optional
            if zeroPoints2Optional is not None
            else kwargs.get("zero_points2_optional")
        )
        dm = kwargs.get("div_mode", divMode)
        y1 = y1Out if y1Out is not None else kwargs.get("y1_out")
        if (
            y1 is None
            and dst_type is None
            and output_dtypes is None
            and tensor_dtypes is None
        ):
            raise ValueError(
                "ACLNN third_party requires output dtype metadata (output_dtypes, tensor_dtypes, y1Out, or dst_type)"
            )
        dtype = _quant_dtype(
            dst_type=dst_type,
            output_dtypes=output_dtypes,
            output=y1,
            tensor_dtypes=tensor_dtypes,
            out_idx=7,
            original_output_dtypes=kwargs.get("original_output_dtypes"),
            original_tensor_dtypes=kwargs.get("original_tensor_dtypes"),
        )
        return _torch_reference(
            x1, x2, gamma, scales1, s2, zp1, zp2, None, epsilon, dm, dtype
        )


class TorchNpuAddRmsNormQuantReference:
    def __call__(
        self,
        x1,
        x2,
        gamma,
        scales1,
        zero_points1=None,
        beta=None,
        scales2=None,
        zero_points2=None,
        axis=-1,
        epsilon=1e-6,
        div_mode=True,
        dst_type=None,
        **kwargs,
    ):
        dtype = _quant_dtype(
            dst_type=dst_type if dst_type is not None else 1,
            output_dtypes=kwargs.get("output_dtypes"),
            tensor_dtypes=kwargs.get("tensor_dtypes"),
            original_output_dtypes=kwargs.get("original_output_dtypes"),
            original_tensor_dtypes=kwargs.get("original_tensor_dtypes"),
        )
        return _torch_reference(
            x1,
            x2,
            gamma,
            scales1,
            scales2,
            zero_points1,
            zero_points2,
            beta,
            epsilon,
            div_mode,
            dtype,
        )


class AddRmsNormQuantTestSpec:
    golden = staticmethod(add_rms_norm_quant)
    third_party = {"torch": TorchNativeReference}
    tolerance = _TOLERANCE


class AclnnAddRmsNormQuantTestSpec:
    golden = staticmethod(aclnn_add_rms_norm_quant)
    third_party = {"torch": TorchAclnnReference}
    tolerance = _TOLERANCE


def _torch_npu_hifloat8_pre_compare(y1, y2, x, g_y1, g_y2, g_x):
    """Reinterpret torch_npu's uint8 carrier back to the golden's hifloat8 dtype.

    torch_npu exposes hifloat8 outputs as torch.uint8 (1-byte storage), while the
    golden produces en_dtypes hifloat8. Without realignment TTK routes uint8 to
    binary_equal and rejects the cross-dtype pair. The bit patterns are identical
    (verified on-device), so a zero-copy view makes both sides comparable.
    """

    def _reinterpret(output, golden):
        if output is None or golden is None:
            return output
        out_dtype = _dtype_name(getattr(output, "dtype", None))
        gold_dtype = _dtype_name(getattr(golden, "dtype", None))
        if out_dtype == "uint8" and "hifloat8" in gold_dtype:
            return _numpy(output).view(golden.dtype)
        return output

    return [
        _reinterpret(y1, g_y1),
        _reinterpret(y2, g_y2),
        x,
        g_y1,
        g_y2,
        g_x,
    ]


class TorchAddRmsNormQuantTestSpec:
    golden = staticmethod(torch_npu_add_rms_norm_quant)
    third_party = {"torch": TorchNpuAddRmsNormQuantReference}
    tolerance = _TOLERANCE
    pre_compare = staticmethod(_torch_npu_hifloat8_pre_compare)
