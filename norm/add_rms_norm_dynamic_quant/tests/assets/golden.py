# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# /
"""CPU and CUDA FP32 references for AddRmsNormDynamicQuant (V1 only) on Ascend 950.

All defined outputs participate in comparison. Disabled output slots return None.
ACLNN INT32 outputs store eight signed INT4 values per word, low nibble first.

- Primary golden (CPU): retains FP32 intermediates in normal mode and promotes to
  FP64 intermediates when inputs are promoted by TTK (golden_mode=Promote under
  --compare cross_check or mix_tolerance).
- Third-party reference (GPU): executes in native CUDA FP32 on x1.device without
  CPU round-trips or forced FP64 casts, converting only non-PyTorch storage dtypes
  (ml_dtypes.int4 / en_dtypes.hifloat8) at final encoding.
- Comparison: uses native Spec.tolerance + Spec.pre_compare (unpacking quint4x2
  int32 into signed int4 nibbles with 1-LSB tolerance matching quant on int8/int4)
  with no Spec.compare hook so TTK --compare cross_check works natively on float
  outputs (x_out / scale1 / scale2).
"""

import en_dtypes
import ml_dtypes
import numpy as np


__spec__ = {
    "add_rms_norm_dynamic_quant": "NativeV1TestSpec",
    "aclnnAddRmsNormDynamicQuant": "AclnnV1TestSpec",
    "torch_npu.npu_add_rms_norm_dynamic_quant": "TorchTestSpec",
    "torch.ops.npu.npu_add_rms_norm_dynamic_quant": "TorchTestSpec",
}

_DTYPES = {
    "int8": np.int8,
    "int4": ml_dtypes.int4,
    "int32": np.int32,
    "float8_e4m3fn": ml_dtypes.float8_e4m3fn,
    "float8_e5m2": ml_dtypes.float8_e5m2,
    "hifloat8": en_dtypes.hifloat8,
}
_MAXIMUM = {
    "int8": 127.0,
    "int4": 7.0,
    "int32": 7.0,
    "float8_e4m3fn": 448.0,
    "float8_e5m2": 57344.0,
    "hifloat8": 32768.0,
}
_DST_TYPES = {
    2: "int8",
    29: "int4",
    34: "hifloat8",
    35: "float8_e5m2",
    36: "float8_e4m3fn",
}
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
    "float16": {"standard": "mix_tolerance"},
    "bfloat16": {"standard": "mix_tolerance"},
    "float32": {"standard": "mix_tolerance"},
}


def _dtype_name(value):
    if value is None:
        return ""
    try:
        return np.dtype(value).name
    except (TypeError, ValueError):
        return str(value).split(".")[-1]


def _array(value, compute_dtype=np.float32):
    if hasattr(value, "detach"):
        t = value.detach().to(device="cpu")
        if compute_dtype == np.float64:
            return t.double().numpy()
        return t.float().numpy()
    return np.asarray(value, dtype=compute_dtype)


def _is_promoted_input(value):
    name = _dtype_name(getattr(value, "dtype", None))
    return name in ("float32", "float64")


def _input_dtype(value, metadata, *, prefer_original=False):
    keys = (
        (
            "original_input_dtypes",
            "original_tensor_dtypes",
            "input_dtypes",
            "tensor_dtypes",
        )
        if prefer_original
        else (
            "input_dtypes",
            "tensor_dtypes",
            "original_input_dtypes",
            "original_tensor_dtypes",
        )
    )
    first = None
    for key in keys:
        cand = metadata.get(key)
        if not cand:
            continue
        item = cand.get("x1") if isinstance(cand, dict) else cand[0]
        if isinstance(item, (list, tuple)) and item:
            item = item[0]
        if item is not None:
            first = item
            break
    name = _dtype_name(first if first is not None else value.dtype)
    return ml_dtypes.bfloat16 if name == "bfloat16" else np.dtype(name)


def _encode_quantized_numpy(value, dtype):
    if dtype == "int32":
        if value.shape[-1] % 8:
            raise ValueError("Packed INT4 requires a last dimension divisible by 8")
        nibbles = (value.astype(np.int32) & 15).astype(np.uint32)
        nibbles = nibbles.reshape(*value.shape[:-1], value.shape[-1] // 8, 8)
        words = np.bitwise_or.reduce(
            nibbles << np.arange(0, 32, 4, dtype=np.uint32), axis=-1
        )
        return words.view(np.int32)
    if dtype in ("float8_e4m3fn", "float8_e5m2"):
        max_val = _MAXIMUM[dtype]
        value = np.clip(value, -max_val, max_val)
    return value.astype(_DTYPES[dtype])


def _encode_quantized_torch(value, dtype):
    import torch

    if dtype == "int8":
        return value.to(torch.int8)
    if dtype == "int32":
        if value.shape[-1] % 8:
            raise ValueError("Packed INT4 requires a last dimension divisible by 8")
        nibbles = value.to(torch.int64) & 15
        nibbles = nibbles.reshape(*value.shape[:-1], value.shape[-1] // 8, 8)
        shifts = torch.arange(0, 32, 4, device=value.device, dtype=torch.int64)
        return torch.sum(nibbles << shifts, dim=-1).to(torch.int32)
    if dtype == "float8_e4m3fn":
        return value.clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    if dtype == "float8_e5m2":
        return value.clamp(-57344.0, 57344.0).to(torch.float8_e5m2)
    host = value.detach().float().cpu().numpy()
    if dtype == "int4":
        return host.astype(ml_dtypes.int4)
    if dtype == "hifloat8":
        return host.astype(en_dtypes.hifloat8)
    return host.astype(_DTYPES[dtype])


def _cast_torch_input_dtype(tensor, input_dtype):
    import torch

    name = _dtype_name(input_dtype)
    if name == "float16":
        return tensor.to(torch.float16)
    if name == "bfloat16":
        return tensor.to(torch.bfloat16)
    if name == "float32":
        return tensor.to(torch.float32)
    if name == "float64":
        return tensor.to(torch.float64)
    return tensor.detach().float().cpu().numpy().astype(input_dtype)


def _numpy_reference(
    x1,
    x2,
    gamma,
    smooth1,
    smooth2,
    beta,
    epsilon,
    flags,
    dtype,
    input_dtype,
    *,
    golden_mode=None,
):
    promoted = (
        golden_mode == "Promote" if golden_mode is not None else _is_promoted_input(x1)
    )
    comp = np.float64 if promoted else np.float32
    scale_out_dtype = np.float64 if promoted else np.float32
    x_out_dtype = np.float64 if promoted else input_dtype

    residual = _array(x1, comp) + _array(x2, comp)
    if residual.size == 0:
        normalized = np.empty_like(residual, dtype=comp)
    else:
        rstd = np.reciprocal(
            np.sqrt(
                np.mean(residual * residual, axis=-1, keepdims=True)
                + comp(np.float32(epsilon))
            )
        )
        normalized = residual * rstd * _array(gamma, comp)
    value = normalized if beta is None else normalized + _array(beta, comp)
    quantized = []
    scales = []
    for enabled, smooth in zip(flags[:2], (smooth1, smooth2)):
        if not enabled:
            quantized.append(None)
            scales.append(None)
            continue
        if residual.size == 0:
            quantized.append(_encode_quantized_numpy(value, dtype))
            scale_shape = residual.shape[:-1]
            if residual.ndim > 0 and residual.shape[-1] == 0:
                scales.append(np.full(scale_shape, -np.inf, dtype=scale_out_dtype))
            else:
                scales.append(np.empty(scale_shape, dtype=scale_out_dtype))
            continue
        smoothed = value if smooth is None else value * _array(smooth, comp)
        scale = np.max(np.abs(smoothed), axis=-1, keepdims=True) / comp(_MAXIMUM[dtype])
        q = smoothed / np.where(scale == 0, comp(1.0), scale)
        if dtype in ("int8", "int4", "int32"):
            q = np.clip(np.rint(q), -_MAXIMUM[dtype] - 1.0, _MAXIMUM[dtype])
        quantized.append(_encode_quantized_numpy(q, dtype))
        scales.append(scale.squeeze(-1).astype(scale_out_dtype))
    return [*quantized, residual.astype(x_out_dtype), *scales]


def _torch_reference(
    x1,
    x2,
    gamma,
    smooth1,
    smooth2,
    beta,
    epsilon,
    flags,
    dtype,
    input_dtype,
    *,
    golden_mode=None,
):
    import torch

    if isinstance(x1, torch.Tensor):
        device = x1.device
    else:
        device = torch.device("cpu")

    def to_fp32(value):
        if isinstance(value, torch.Tensor):
            return value.detach().to(device=device, dtype=torch.float32)
        return torch.as_tensor(
            np.asarray(value, dtype=np.float32), device=device, dtype=torch.float32
        )

    residual = to_fp32(x1) + to_fp32(x2)
    if residual.numel() == 0:
        normalized = torch.empty_like(residual)
    else:
        energy = torch.mean(residual * residual, dim=-1, keepdim=True)
        rstd = torch.rsqrt(energy + float(np.float32(epsilon)))
        normalized = residual * rstd * to_fp32(gamma)
    value = normalized if beta is None else normalized + to_fp32(beta)

    quantized = []
    scales = []
    max_val = float(_MAXIMUM[dtype])
    for enabled, smooth in zip(flags[:2], (smooth1, smooth2)):
        if not enabled:
            quantized.append(None)
            scales.append(None)
            continue
        if residual.numel() == 0:
            quantized.append(_encode_quantized_torch(value, dtype))
            scale_shape = residual.shape[:-1]
            if residual.ndim > 0 and residual.shape[-1] == 0:
                scales.append(
                    torch.full(
                        scale_shape,
                        float("-inf"),
                        device=device,
                        dtype=torch.float32,
                    )
                )
            else:
                scales.append(
                    torch.empty(scale_shape, device=device, dtype=torch.float32)
                )
            continue
        smoothed = value if smooth is None else value * to_fp32(smooth)
        scale = torch.amax(torch.abs(smoothed), dim=-1, keepdim=True) / max_val
        safe_scale = torch.where(scale == 0, torch.ones_like(scale), scale)
        q = smoothed / safe_scale
        if dtype in ("int8", "int4", "int32"):
            q = torch.round(q).clamp(-max_val - 1.0, max_val)
        quantized.append(_encode_quantized_torch(q, dtype))
        scales.append(scale.squeeze(-1).to(torch.float32))

    x_out = _cast_torch_input_dtype(residual, input_dtype)
    return [*quantized, x_out, *scales]


def _flags(mask, smooth1, smooth2, count):
    if mask is not None and len(mask):
        if len(mask) != count:
            raise ValueError(f"output mask must contain {count} flags")
        return [bool(value) for value in mask]
    return [True, smooth1 is not None and smooth2 is not None] + [True] * (count - 2)


def _infer_aclnn_v1_dtype(y1_out, kwargs):
    output_dtypes = kwargs.get("output_dtypes")
    if output_dtypes:
        return _dtype_name(output_dtypes[0])
    tensor_dtypes = kwargs.get("tensor_dtypes")
    if tensor_dtypes and len(tensor_dtypes) > 5:
        return _dtype_name(tensor_dtypes[5])
    if y1_out is not None:
        return _dtype_name(y1_out.dtype)
    raise ValueError("Cannot infer y1 dtype for aclnnAddRmsNormDynamicQuant")


def _unpack_int4(words):
    """quint4x2 output: each int32 packs 8 signed int4 values, low nibble first."""
    raw = np.asarray(
        words.detach().cpu() if hasattr(words, "detach") else words
    ).astype(np.uint32)
    nibbles = np.stack([(raw >> s) & 0xF for s in range(0, 32, 4)], axis=-1)
    nibbles = nibbles.reshape(raw.shape[:-1] + (raw.shape[-1] * 8,))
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


def native_v1(
    x1,
    x2,
    gamma,
    smooth_scale1=None,
    smooth_scale2=None,
    beta=None,
    epsilon=1e-6,
    output_mask=None,
    dst_type=2,
    **kwargs,
):
    flags = _flags(output_mask, smooth_scale1, smooth_scale2, 2)
    ref = _torch_reference if kwargs.get("_independent_reference") else _numpy_reference
    return ref(
        x1,
        x2,
        gamma,
        smooth_scale1,
        smooth_scale2,
        beta,
        epsilon,
        flags,
        _DST_TYPES[dst_type],
        _input_dtype(
            x1, kwargs, prefer_original=bool(kwargs.get("_independent_reference"))
        ),
        golden_mode=kwargs.get("golden_mode"),
    )


def aclnn_v1(
    x1,
    x2,
    gamma,
    smooth_scale1_optional=None,
    smooth_scale2_optional=None,
    epsilon=1e-6,
    y1_out=None,
    y2_out=None,
    x_out=None,
    scale1_out=None,
    scale2_out=None,
    **kwargs,
):
    ndim = x1.ndim if hasattr(x1, "ndim") else np.asarray(x1).ndim
    if ndim not in range(2, 9):
        return [None] * 5
    dtype = _infer_aclnn_v1_dtype(y1_out, kwargs)
    ref = _torch_reference if kwargs.get("_independent_reference") else _numpy_reference
    return ref(
        x1,
        x2,
        gamma,
        smooth_scale1_optional,
        smooth_scale2_optional,
        None,
        epsilon,
        [True, smooth_scale2_optional is not None],
        dtype,
        _input_dtype(
            x1, kwargs, prefer_original=bool(kwargs.get("_independent_reference"))
        ),
        golden_mode=kwargs.get("golden_mode"),
    )


def torch_api(
    x1,
    x2,
    gamma,
    *,
    smooth_scale1=None,
    smooth_scale2=None,
    beta=None,
    epsilon=1e-6,
    output_mask=None,
    y_dtype=None,
    **kwargs,
):
    dtype = "int8" if y_dtype is None else _dtype_name(y_dtype)
    if dtype == "quint4x2":
        dtype = "int32"
    flags = _flags(output_mask, smooth_scale1, smooth_scale2, 2)
    ref = _torch_reference if kwargs.get("_independent_reference") else _numpy_reference
    return ref(
        x1,
        x2,
        gamma,
        smooth_scale1,
        smooth_scale2,
        beta,
        epsilon,
        flags,
        dtype,
        _input_dtype(
            x1, kwargs, prefer_original=bool(kwargs.get("_independent_reference"))
        ),
        golden_mode=kwargs.get("golden_mode"),
    )


class NativeV1TorchReference:
    def __call__(
        self,
        x1,
        x2,
        gamma,
        smooth_scale1=None,
        smooth_scale2=None,
        beta=None,
        epsilon=1e-6,
        output_mask=None,
        dst_type=2,
        output_dtypes=None,
        **kwargs,
    ):
        return native_v1(
            x1,
            x2,
            gamma,
            smooth_scale1=smooth_scale1,
            smooth_scale2=smooth_scale2,
            beta=beta,
            epsilon=epsilon,
            output_mask=output_mask,
            dst_type=dst_type,
            output_dtypes=output_dtypes,
            _independent_reference=True,
            **kwargs,
        )


class AclnnV1TorchReference:
    def __call__(
        self,
        x1,
        x2,
        gamma,
        smoothScale1Optional=None,
        smoothScale2Optional=None,
        epsilon=1e-6,
        output_dtypes=None,
        tensor_dtypes=None,
        **kwargs,
    ):
        return aclnn_v1(
            x1,
            x2,
            gamma,
            smoothScale1Optional,
            smoothScale2Optional,
            epsilon,
            output_dtypes=output_dtypes,
            tensor_dtypes=tensor_dtypes,
            _independent_reference=True,
            **kwargs,
        )


class TorchApiReference:
    def __call__(
        self,
        x1,
        x2,
        gamma,
        smooth_scale1=None,
        smooth_scale2=None,
        beta=None,
        epsilon=1e-6,
        output_mask=None,
        y_dtype=None,
        **kwargs,
    ):
        return torch_api(
            x1,
            x2,
            gamma,
            smooth_scale1=smooth_scale1,
            smooth_scale2=smooth_scale2,
            beta=beta,
            epsilon=epsilon,
            output_mask=output_mask,
            y_dtype=y_dtype,
            _independent_reference=True,
            **kwargs,
        )


class NativeV1TestSpec:
    golden = staticmethod(native_v1)
    tolerance = _TOLERANCE
    third_party = {"torch": NativeV1TorchReference}
    pre_compare = staticmethod(_unpack_int4_pre_compare)


class AclnnV1TestSpec:
    golden = staticmethod(aclnn_v1)
    tolerance = _TOLERANCE
    third_party = {"torch": AclnnV1TorchReference}
    pre_compare = staticmethod(_unpack_int4_pre_compare)


class TorchTestSpec:
    golden = staticmethod(torch_api)
    tolerance = _TOLERANCE
    third_party = {"torch": TorchApiReference}
    pre_compare = staticmethod(_unpack_int4_pre_compare)
