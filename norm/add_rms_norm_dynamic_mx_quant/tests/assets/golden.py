#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------


"""Self-contained Add + RMSNorm + MX quantization reference for Ascend 950.

Inputs, reductions and affine arithmetic use fp32. The reciprocal square root
of the fp32 variance-plus-epsilon is evaluated in fp64 and rounded back to fp32
before use, avoiding an extra rounding error at cancellation points. The
normalized value is rounded to the original x1 storage dtype before MX
quantization. Under TTK's Promote mode, the original fp16/bf16 storage dtype is
recovered from metadata when supplied or inferred from bounded exact 16-bit
representability without raising or losing the pre-quantization storage cast.

The MX encoding helpers come from quant/dynamic_mx_quant/tests/assets/golden.py
at the frozen baseline 7429363a. The OCP exponent rule and RMSNorm calculation
come from the operator's original golden at the same commit. No sibling golden
module, TTK, torch_npu, or top-level torch module is imported here.

Output order is y, x, mxscale, rstd. Only output_rstd=False suppresses rstd;
for an empty reduction axis, an enabled rstd contains NaN (REDUCE_EMPTY path).
The device-side PyTorch third_party reference chunks rows by padded block width
so tall-skinny shapes stay bounded in VRAM.
"""

import copy
import re

import numpy as np
from ml_dtypes import bfloat16


__spec__ = {
    "add_rms_norm_dynamic_mx_quant": "AddRmsNormDynamicMxQuantTestSpec",
    "aclnnAddRmsNormDynamicMxQuant": "AclnnAddRmsNormDynamicMxQuantTestSpec",
    "aclnnAddRmsNormDynamicMxQuantV2": "AclnnAddRmsNormDynamicMxQuantV2TestSpec",
    "torch.ops.cann_ops_nn.add_rms_norm_dynamic_quant": "AddRmsNormDynamicMxQuantE2ESpec",
}

DATA_TYPE_INT_TO_STR = {
    35: "float8_e5m2",
    36: "float8_e4m3fn",
    40: "float4_e2m1",
    41: "float4_e1m2",
}
_EMAX_MAP = {
    "float8_e4m3fn": 8,
    "float8_e5m2": 15,
    "float4_e2m1": 2,
    "float4_e1m2": 0,
}


def _numpy_mx_dtype(mx_ele_dtype):
    if mx_ele_dtype == "float4_e2m1":
        from en_dtypes import float4_e2m1

        return float4_e2m1
    if mx_ele_dtype == "float4_e1m2":
        from en_dtypes import float4_e1m2

        return float4_e1m2
    if mx_ele_dtype == "float8_e4m3fn":
        from ml_dtypes import float8_e4m3fn

        return float8_e4m3fn
    if mx_ele_dtype == "float8_e5m2":
        from ml_dtypes import float8_e5m2

        return float8_e5m2
    if mx_ele_dtype == "float8_e8m0":
        from en_dtypes import float8_e8m0

        return float8_e8m0
    raise ValueError(f"Unsupported mx dtype: {mx_ele_dtype}")


def _get_dtype_range(dt):
    if "bfloat16" in str(dt):
        return -float.fromhex("0x1.FEp127"), float.fromhex("0x1.FEp127")
    if "uint4" in str(dt):
        return 0, 15
    if "int4" in str(dt):
        return -8, 7
    if "bool" in str(dt):
        return 0, 1
    if "float4_e2m1" in str(dt):
        return -float.fromhex("0x1.8p2"), float.fromhex("0x1.8p2")
    if "float4_e1m2" in str(dt):
        return -float.fromhex("0x1.Cp0"), float.fromhex("0x1.Cp0")
    if "float8_e8m0" in str(dt):
        return float.fromhex("0x1.p-127"), float.fromhex("0x1.p127")
    if "float8_e5m2" in str(dt):
        return -float.fromhex("0x1.Cp15"), float.fromhex("0x1.Cp15")
    if "float8_e4m3fn" in str(dt):
        return -float.fromhex("0x1.Cp8"), float.fromhex("0x1.Cp8")
    if "hifloat8" in str(dt):
        return -float.fromhex("0x1.p15"), float.fromhex("0x1.p15")
    if "complex32" in str(dt):
        dt = "float16"
    numpy_dtype = np.dtype(dt)
    if numpy_dtype.kind in "iu":
        numpy_info = np.iinfo(numpy_dtype)
    else:
        numpy_info = np.finfo(numpy_dtype)
    return numpy_info.min, numpy_info.max


def _mx_reshape_to_blocks(fp_array, axis, block_size):
    fp_array = np.expand_dims(fp_array, axis=axis + 1)
    orig_shape = fp_array.shape
    pad = [[0, 0] for _ in range(len(orig_shape))]
    pad_size = orig_shape[axis] % block_size
    pad[axis][1] = block_size - pad_size
    if pad_size > 0:
        fp_array = np.pad(fp_array, pad, "constant")
    padded_shape = fp_array.shape
    reshape = list(padded_shape)
    reshape[axis + 1] = block_size
    reshape[axis] = reshape[axis] // block_size
    fp_array = fp_array.reshape(reshape)
    return fp_array, orig_shape, padded_shape


def _mx_undo_reshape_to_blocks(fp_array, axis, orig_shape, padded_shape):
    fp_array = fp_array.reshape(padded_shape)
    if tuple(padded_shape) != tuple(orig_shape):
        slices = [slice(0, x) for x in orig_shape]
        fp_array = fp_array[tuple(slices)]
    fp_array = np.squeeze(fp_array, axis=axis + 1)
    return fp_array


def _mx_calculate_share_exp(fp_array, scale_axis, mx_ele_dtype):
    emax = _EMAX_MAP[mx_ele_dtype]
    arr = np.abs(fp_array)

    if fp_array.dtype.name == "float16":
        fp16_bits = arr.view(np.uint16)
        fp16_exp = (fp16_bits >> 10) & 0x1F
        fp16_man = fp16_bits & 0x3FF
        is_inf_nan = fp16_exp == 0x1F
        is_zero = (fp16_exp == 0) & (fp16_man == 0)
        bf16_exp = fp16_exp.astype(np.int32) + 112
        bf16_exp[is_inf_nan] = 255
        bf16_exp[is_zero] = 0
    elif fp_array.dtype.name == "bfloat16":
        bf16_bits = arr.view(np.uint16)
        bf16_exp = ((bf16_bits >> 7) & 0xFF).astype(np.int32)
        is_inf_nan = bf16_exp == 255
        is_zero = (bf16_exp == 0) & ((bf16_bits & 0x7F) == 0)
        bf16_exp[is_inf_nan] = 255
        bf16_exp[is_zero] = 0
    else:
        fp32_bits = arr.view(np.uint32)
        bf16_exp = ((fp32_bits >> 23) & 0xFF).astype(np.int32)
        is_inf_nan = bf16_exp == 255
        is_zero = (bf16_exp == 0) & ((fp32_bits & 0x7FFFFF) == 0)
        bf16_exp[is_inf_nan] = 255
        bf16_exp[is_zero] = 0

    max_exp_np = np.max(bf16_exp, axis=scale_axis, keepdims=True).astype(np.float32)
    share_exp = max_exp_np - float(127 + emax)
    share_exp[max_exp_np == 0] = -float("inf")
    share_exp[max_exp_np == 255] = float("NaN")
    return share_exp


def _mx_calculate_share_exp_nv(fp_array, scale_axis, mx_ele_dtype):
    max_norm = _get_dtype_range(mx_ele_dtype)[1]
    fp_abs_max = np.max(np.abs(fp_array), axis=scale_axis, keepdims=True).astype(
        np.float32
    )
    s_fp32 = fp_abs_max / max_norm
    binary_ints = np.array(s_fp32.view(np.uint32))
    exponent_mask = np.uint32(0x7F800000)
    mantissa_mask = np.uint32(0x007FFFFF)
    exponents = (binary_ints & exponent_mask) >> 23
    exponents_int16 = exponents.astype(np.int16)
    mantissas = binary_ints & mantissa_mask
    condition_1 = (exponents_int16 > 0) & (exponents_int16 < 254) & (mantissas > 0)
    condition_2 = (exponents_int16 == 0) & (mantissas > 2**22)
    exponents_int16 = np.where(
        (condition_1 | condition_2), exponents_int16 + 1, exponents_int16
    )
    res = (exponents_int16 - 127).astype(np.float32)
    res[fp_abs_max == 0] = -float("inf")
    return res


def _mx_round_mantissa(fp_array, round_mode):
    if round_mode in ("rint", "even"):
        fp_array = np.rint(fp_array)
    elif round_mode in ("round", "nearest"):
        sign = np.signbit(fp_array)
        rounded_abs = np.floor(np.abs(fp_array) + np.array([0.5], dtype=fp_array.dtype))
        fp_array = np.where(sign, -rounded_abs, rounded_abs)
    elif round_mode == "floor":
        fp_array = np.floor(fp_array)
    elif round_mode == "ceil":
        fp_array = np.ceil(fp_array)
    elif round_mode == "trunc":
        fp_array = np.trunc(fp_array)
    else:
        raise Exception(f"Unrecognized round method {round_mode}")
    return fp_array


def _mx_quantize_to_element_format(fp_array, share_exp, mx_ele_dtype, round_mode):
    mx_dtype = str(mx_ele_dtype)
    match = re.search(r"e(\d+)m(\d+)", mx_dtype)
    if match:
        exp_bits = int(match.group(1))
        mantissa_bits = int(match.group(2))
    else:
        raise ValueError(f"mx element dtype [{mx_ele_dtype}] is not recognized.")

    ret = fp_array / (2**share_exp)
    private_exp = np.floor(np.log2(np.abs(ret.astype(np.float32)) + (ret == 0))).astype(
        fp_array.dtype, copy=False
    )
    min_exp = 0 if "float4_e1m2" in mx_dtype else -(2 ** (exp_bits - 1)) + 2
    private_exp = private_exp.clip(min=min_exp)
    ret = ret / (2**private_exp) * (2**mantissa_bits)
    ret = _mx_round_mantissa(ret, round_mode)
    ret = ret / (2**mantissa_bits) * (2**private_exp)
    max_norm = _get_dtype_range(mx_dtype)[1]
    np.clip(ret, a_min=-max_norm, a_max=max_norm, out=ret)
    return ret


def _pad_to_even(tensor, axis):
    if not isinstance(tensor, np.ndarray):
        raise ValueError("Input must be a numpy ndarray.")
    if axis < 0 or axis >= tensor.ndim:
        raise ValueError(
            f"Axis {axis} is out of bounds for tensor with {tensor.ndim} dimensions."
        )

    shape = tensor.shape
    length = shape[axis]

    if length % 2 == 0:
        return tensor

    pad_width = [(0, 0)] * tensor.ndim
    pad_width[axis] = (0, 1)

    padded_tensor = np.pad(tensor, pad_width, mode="constant", constant_values=2**-127)
    return padded_tensor


def _interleave(tensor, axis, n_group=2):
    if not isinstance(tensor, np.ndarray):
        raise ValueError("Input must be a numpy ndarray.")
    if axis < 0 or axis >= tensor.ndim:
        raise ValueError(
            f"Axis {axis} is out of bounds for tensor with {tensor.ndim} dimensions."
        )
    length = tensor.shape[axis]
    if length % n_group != 0:
        raise ValueError(
            f"Axis length ({length}) must be divisible by n_group ({n_group})"
        )

    group_length = length // n_group
    shape = list(tensor.shape)

    new_shape = shape[:axis] + [group_length, 2] + shape[axis + 1 :]
    reshaped = tensor.reshape(new_shape)

    transpose_order = (
        list(range(0, axis + 1))
        + list(range(axis + 2, len(new_shape)))
        + [
            axis + 1,
        ]
    )

    transposed = reshaped.transpose(transpose_order)
    return transposed


def _mx_quantize(
    fp_array,
    mx_ele_dtype="float4_e2m1",
    axis=-1,
    block_size=32,
    round_mode="rint",
    scale_alg=0,
):
    if not isinstance(fp_array, np.ndarray):
        raise RuntimeError(
            f"Input tensor to be quantized should be numpy array. But got {type(fp_array)}"
        )
    if fp_array.dtype.name not in ("bfloat16", "float16", "float32"):
        raise RuntimeError(
            f"Dtype of input tensor to be quantized is not supported: {fp_array.dtype.name}"
        )
    if mx_ele_dtype not in (
        "float4_e2m1",
        "float4_e1m2",
        "float8_e4m3fn",
        "float8_e5m2",
    ):
        raise NotImplementedError(f"Not support {mx_ele_dtype} yet!")

    axis = len(fp_array.shape) + axis if axis < 0 else axis
    fp_array, orig_shape, padded_shape = _mx_reshape_to_blocks(
        fp_array, axis, block_size
    )
    if scale_alg == 0 or (mx_ele_dtype in ("float4_e2m1", "float4_e1m2")):
        share_exp = _mx_calculate_share_exp(
            fp_array, scale_axis=axis + 1, mx_ele_dtype=mx_ele_dtype
        )
    else:
        share_exp = _mx_calculate_share_exp_nv(
            fp_array, scale_axis=axis + 1, mx_ele_dtype=mx_ele_dtype
        )
    scale_emax = 2 ** (8 - 1) - 1  # 8 for E8M0
    share_exp[share_exp > scale_emax] = float("NaN")
    share_exp[share_exp < -scale_emax] = -scale_emax

    ele_array = _mx_quantize_to_element_format(
        fp_array, share_exp, mx_ele_dtype, round_mode
    )
    ele_array = _mx_undo_reshape_to_blocks(ele_array, axis, orig_shape, padded_shape)
    share_exp = np.squeeze(share_exp, axis=axis + 1)
    ele_dtype_np = _numpy_mx_dtype(mx_ele_dtype)
    scale_array = 2**share_exp
    if ele_array.dtype.name == "bfloat16":
        ele_array = ele_array.astype("float32", copy=False)

    ele_array = np.nan_to_num(ele_array, nan=0.0, copy=False)
    ele_array = ele_array.astype(ele_dtype_np, copy=False)
    scale_array_pad = _pad_to_even(scale_array, axis=axis)

    result_shape = copy.deepcopy(list(scale_array_pad.shape))
    result_shape.append(2)

    result_shape[axis] = scale_array_pad.shape[axis] // 2
    if axis != (len(fp_array.shape) - 1):
        scale_array_pad = _interleave(scale_array_pad, axis=axis)
    scale_array_pad = scale_array_pad.reshape(result_shape)

    scale_array = scale_array_pad.astype(_numpy_mx_dtype("float8_e8m0"), copy=False)

    return scale_array, ele_array


_DTYPE_PROBE_LIMIT = 65536
_DEVICE_CHUNK_PADDED_ELEMENTS = 1 << 23


def _to_numpy(value):
    if value is None or isinstance(value, np.ndarray):
        return value
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if str(value.dtype) == "torch.bfloat16":
            import torch

            return value.view(torch.uint16).numpy().view(bfloat16)
        return value.numpy()
    return np.asarray(value)


def _dtype_from_name(name):
    if isinstance(name, np.dtype):
        return name
    if name is bfloat16:
        return np.dtype(bfloat16)
    if name is np.float16:
        return np.dtype(np.float16)
    if isinstance(name, type):
        return np.dtype(name)
    text = str(name).strip().removeprefix("torch.").lower()
    if text in ("bfloat16", "bf16"):
        return np.dtype(bfloat16)
    if text in ("float16", "fp16", "half"):
        return np.dtype(np.float16)
    return np.dtype(text)


def _array_dtype(value):
    if hasattr(value, "dtype"):
        return _dtype_from_name(value.dtype)
    return np.asarray(value).dtype


def _tensor_size(value):
    if hasattr(value, "numel"):
        return int(value.numel())
    return int(np.asarray(value).size)


def _probe_fp32_sample(value):
    """Take up to _DTYPE_PROBE_LIMIT row-major elements as contiguous FP32."""
    if hasattr(value, "detach"):
        tensor = value.detach()
        if tensor.is_contiguous():
            sample = tensor.view(-1)[:_DTYPE_PROBE_LIMIT]
        else:
            slices = []
            rem = int(tensor.numel())
            for dim_size in tensor.shape:
                if rem <= _DTYPE_PROBE_LIMIT:
                    slices.append(slice(None))
                else:
                    sub = rem // dim_size
                    if sub >= _DTYPE_PROBE_LIMIT:
                        slices.append(slice(0, 1))
                        rem = sub
                    else:
                        keep = min(
                            dim_size,
                            max(1, (_DTYPE_PROBE_LIMIT + sub - 1) // sub),
                        )
                        slices.append(slice(0, keep))
                        rem = keep * sub
                        break
            sample = tensor[tuple(slices)].reshape(-1)[:_DTYPE_PROBE_LIMIT]
        return np.ascontiguousarray(sample.cpu().float().numpy(), dtype=np.float32)
    arr = np.asarray(value)
    return np.ascontiguousarray(arr.reshape(-1)[:_DTYPE_PROBE_LIMIT], dtype=np.float32)


_MIN_DISTINCT_BF16_LOW_MANTISSA = 3
_BF16_LOW_MANTISSA_MASK = np.uint32(0x000F0000)


def _has_finite_nonzero(value):
    """Return True if value has any finite nonzero element (bounded-memory scan)."""
    if value is None or _tensor_size(value) == 0:
        return False
    if hasattr(value, "detach") and hasattr(value, "device"):
        flat = value.detach().reshape(-1)
        total = int(flat.numel())
        for start in range(0, total, _DTYPE_PROBE_LIMIT):
            chunk = flat[start : start + _DTYPE_PROBE_LIMIT]
            if bool((chunk.isfinite() & (chunk != 0)).any().item()):
                return True
        return False
    flat = np.asarray(value).reshape(-1)
    for start in range(0, flat.size, _DTYPE_PROBE_LIMIT):
        chunk = flat[start : start + _DTYPE_PROBE_LIMIT]
        if bool(np.any(np.isfinite(chunk) & (chunk != 0))):
            return True
    return False


def _exact_16bit_match(sample, target_dtype):
    finite = np.isfinite(sample)
    if not np.any(finite):
        return False, False
    vals = sample[finite]
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        roundtrip = vals.astype(target_dtype).astype(np.float32)
    return bool(np.array_equal(vals, roundtrip)), True


def _distinct_bf16_low_mantissa_count(samples):
    """Count distinct finite nonzero values occupying BF16 low mantissa bits 16..19."""
    seen = set()
    for sample in samples:
        finite = sample[np.isfinite(sample) & (sample != 0)]
        if finite.size:
            u32 = finite.view(np.uint32)
            low = u32[(u32 & _BF16_LOW_MANTISSA_MASK) != 0]
            if low.size:
                seen.update(int(v) for v in np.unique(low))
                if len(seen) >= _MIN_DISTINCT_BF16_LOW_MANTISSA:
                    return len(seen)
    return len(seen)


def _storage_dtype(
    x1,
    x2=None,
    gamma=None,
    beta=None,
    x3=None,
    metadata=None,
    x_out=None,
    x_out_slot=None,
):
    """Recover original x1 storage dtype (fp16/bf16) even under TTK Promote mode."""
    x1_dtype = _array_dtype(x1)
    if x1_dtype.name in ("float16", "bfloat16"):
        return x1_dtype
    if metadata:
        for key in ("original_input_dtypes", "original_tensor_dtypes", "tensor_dtypes"):
            dtypes = metadata.get(key)
            if dtypes:
                first = dtypes.get("x1") if isinstance(dtypes, dict) else dtypes[0]
                if isinstance(first, (list, tuple)) and first:
                    first = first[0]
                if first is not None:
                    recovered = _dtype_from_name(first)
                    if recovered.name in ("float16", "bfloat16"):
                        return recovered
        # ACLNN Promote preserves pure output dtypes untouched; x_out always shares T_X.
        if x_out_slot is not None:
            t_dtypes = metadata.get("tensor_dtypes")
            if (
                isinstance(t_dtypes, (list, tuple))
                and len(t_dtypes) > x_out_slot
                and t_dtypes[x_out_slot] is not None
            ):
                recovered = _dtype_from_name(t_dtypes[x_out_slot])
                if recovered.name in ("float16", "bfloat16"):
                    return recovered
        out_dtypes = metadata.get("output_dtypes")
        if (
            isinstance(out_dtypes, (list, tuple))
            and len(out_dtypes) > 1
            and out_dtypes[1] is not None
        ):
            recovered = _dtype_from_name(out_dtypes[1])
            if recovered.name in ("float16", "bfloat16"):
                return recovered
    if x_out is not None:
        x_out_dtype = _array_dtype(x_out)
        if x_out_dtype.name in ("float16", "bfloat16"):
            return x_out_dtype

    if x1_dtype != np.float32:
        raise ValueError(
            f"Unsupported x1 storage dtype: {x1_dtype}; expected float16 or bfloat16."
        )
    if _tensor_size(x1) == 0:
        return x1_dtype

    # Upstream TTK Promote lifts fp16/bf16 -> fp32 without passing original_*_dtypes.
    # Evaluate primary T_X inputs (x1, x2, x3) first; gamma/beta may be native float32
    # and must never veto primary representability.
    primary_samples = []
    for arr in (x1, x2, x3):
        if arr is None or _array_dtype(arr) != np.float32 or _tensor_size(arr) == 0:
            continue
        sample = _probe_fp32_sample(arr)
        is_bf16, has_finite = _exact_16bit_match(sample, bfloat16)
        if not has_finite:
            continue
        is_fp16, _ = _exact_16bit_match(sample, np.float16)
        if is_bf16 and not is_fp16:
            return np.dtype(bfloat16)
        if is_fp16 and not is_bf16:
            return np.dtype(np.float16)
        if not is_bf16 and not is_fp16:
            raise ValueError(
                "Promoted float32 x1/x2/x3 is not representable in float16 or bfloat16; "
                "pass original_input_dtypes/original_tensor_dtypes or use --golden-mode Enable."
            )
        primary_samples.append(sample)

    evidence_samples = list(primary_samples)
    for arr in (gamma, beta):
        if arr is None or _array_dtype(arr) != np.float32 or _tensor_size(arr) == 0:
            continue
        sample = _probe_fp32_sample(arr)
        is_bf16, has_finite = _exact_16bit_match(sample, bfloat16)
        if not has_finite:
            continue
        is_fp16, _ = _exact_16bit_match(sample, np.float16)
        if not is_bf16 and not is_fp16:
            # Native float32 gamma/beta is valid; ignore instead of poisoning x1.
            continue
        if is_bf16 and not is_fp16:
            return np.dtype(bfloat16)
        if is_fp16 and not is_bf16:
            return np.dtype(np.float16)
        evidence_samples.append(sample)

    if evidence_samples and (
        _distinct_bf16_low_mantissa_count(evidence_samples)
        >= _MIN_DISTINCT_BF16_LOW_MANTISSA
    ):
        return np.dtype(bfloat16)

    if not any(_has_finite_nonzero(arr) for arr in (x1, x2, x3, beta)):
        # When x1/x2/x3 and beta contain only {0, +-inf, nan}, both x_out and
        # normed stay strictly in {0, +-inf, nan}, so fp16/bf16/fp32 storage
        # casts are mathematically identical.
        return x1_dtype

    raise ValueError(
        "Cannot uniquely recover original float16/bfloat16 storage dtype from promoted "
        "float32 inputs without metadata (ambiguous constant, power-of-two, or non-finite "
        "values). Pass original_input_dtypes/original_tensor_dtypes or run with "
        "--golden-mode Enable / --golden-mode XPU."
    )


def _to_fp32(arr):
    """numpy array (incl ml_dtypes.bfloat16) -> float32 numpy array."""
    return arr.astype(np.float32)


def _np_to_torch_fp32(arr):
    """numpy array (incl ml_dtypes.bfloat16) -> torch.float32 tensor."""
    import torch

    return torch.from_numpy(_to_fp32(arr))


_CHUNK_THRESHOLD = 200_000_000


def _rms_norm_fp32(x, gamma, epsilon):
    """Use one fp32 rstd for both normalization and the optional output."""
    import torch

    variance = torch.sum(x * x, dim=-1, keepdim=True) * (1.0 / x.shape[-1])
    # Add epsilon in fp32 first. Only rsqrt is promoted: promoting the addition
    # or affine operations would change the reference's intermediate rounding.
    denominator = variance + float(epsilon)
    rstd = torch.rsqrt(denominator.to(torch.float64)).to(torch.float32)
    return (x * rstd) * gamma, rstd


def _golden_chunked(
    x1,
    x2,
    gamma,
    beta=None,
    x3=None,
    epsilon=1e-6,
    scale_alg=0,
    round_mode="rint",
    dst_type=40,
    output_rstd=False,
    storage_dtype=None,
):
    """Chunked golden — identical math to the full path, processed per batch-slice.

    Flattens batch dims to (total_batch, norm_dim), processes rows in chunks of
    ~80M elements, pre-allocates full output arrays from the first chunk's
    output shapes, then fills them.  Peak memory ≈ inputs + outputs + one
    chunk of fp32 intermediates (~2 GiB) instead of ~8× full-size intermediates.
    """
    in_dtype = np.dtype(storage_dtype) if storage_dtype is not None else x1.dtype
    norm_dim = x1.shape[-1]
    batch_shape = x1.shape[:-1]
    total_batch = int(np.prod(batch_shape)) if batch_shape else 1

    # Target ~80M elements per chunk → ~2 GiB peak fp32 intermediates (8 tensors).
    chunk_rows = max(1, 80_000_000 // norm_dim)

    # Flatten to 2D for uniform slicing.  ascontiguousarray ensures the reshape
    # is a view (no copy) for C-contiguous arrays; for non-contiguous it copies
    # once, which is acceptable.
    x1_2d = np.ascontiguousarray(x1).reshape(total_batch, norm_dim)
    x2_2d = np.ascontiguousarray(x2).reshape(total_batch, norm_dim)
    x3_2d = (
        np.ascontiguousarray(x3).reshape(total_batch, norm_dim)
        if x3 is not None
        else None
    )

    dst_type_str = DATA_TYPE_INT_TO_STR[dst_type]
    gamma_t = _np_to_torch_fp32(gamma)  # 1D, small — full copy is negligible
    beta_t = _np_to_torch_fp32(beta) if beta is not None else None

    def _process_slice(start, end):
        """Compute golden for rows [start, end).  Returns (x_out, mxscale, y, rstd)."""
        x1_t = _np_to_torch_fp32(x1_2d[start:end])
        x2_t = _np_to_torch_fp32(x2_2d[start:end])
        if x3_2d is not None:
            x3_t = _np_to_torch_fp32(x3_2d[start:end])
            x = (x3_t + x1_t) + x2_t
            del x3_t
        else:
            x = x1_t + x2_t
        x_out_c = x.numpy().astype(in_dtype)

        normed, rstd = _rms_norm_fp32(x, gamma_t, epsilon)
        if beta_t is not None:
            normed = normed + beta_t
        normed_f = _to_fp32(normed.numpy().astype(in_dtype))

        scale_c, ele_c = _mx_quantize(
            normed_f,
            mx_ele_dtype=dst_type_str,
            axis=-1,
            block_size=32,
            round_mode=round_mode,
            scale_alg=scale_alg,
        )
        rstd_c = rstd.numpy().astype(np.float32) if output_rstd else None

        del x1_t, x2_t, x, normed, normed_f, rstd
        return x_out_c, scale_c, ele_c, rstd_c

    # First chunk: determine output element-shapes, then pre-allocate full arrays.
    first_end = min(chunk_rows, total_batch)
    x_out_0, mx_0, y_0, rstd_0 = _process_slice(0, first_end)

    y_full = np.empty((total_batch,) + y_0.shape[1:], dtype=y_0.dtype)
    x_full = np.empty((total_batch, norm_dim), dtype=in_dtype)
    mx_full = np.empty((total_batch,) + mx_0.shape[1:], dtype=mx_0.dtype)
    rstd_full = (
        np.empty(
            (total_batch,) + (rstd_0.shape[1:] if rstd_0 is not None else (1,)),
            dtype=np.float32,
        )
        if output_rstd
        else None
    )

    y_full[:first_end] = y_0
    x_full[:first_end] = x_out_0
    mx_full[:first_end] = mx_0
    if rstd_full is not None:
        rstd_full[:first_end] = rstd_0
    del x_out_0, mx_0, y_0, rstd_0

    for start in range(first_end, total_batch, chunk_rows):
        end = min(start + chunk_rows, total_batch)
        x_out_c, mx_c, y_c, rstd_c = _process_slice(start, end)
        y_full[start:end] = y_c
        x_full[start:end] = x_out_c
        mx_full[start:end] = mx_c
        if rstd_full is not None:
            rstd_full[start:end] = rstd_c
        del x_out_c, mx_c, y_c, rstd_c

    y_out = y_full.reshape(batch_shape + y_full.shape[1:])
    x_out = x_full.reshape(x1.shape)
    mx_out = mx_full.reshape(batch_shape + mx_full.shape[1:])
    rstd_out = (
        rstd_full.reshape(batch_shape + rstd_full.shape[1:])
        if rstd_full is not None
        else None
    )
    return y_out, x_out, mx_out, rstd_out


def add_rms_norm_dynamic_mx_quant_golden(
    x1,
    x2,
    gamma,
    beta=None,
    x3=None,
    epsilon=1e-6,
    scale_alg=0,
    round_mode="rint",
    dst_type=40,
    output_rstd=False,
    **kwargs,
):
    """Golden for add_rms_norm_dynamic_mx_quant.

    Args follow the op def order: inputs (x1, x2, gamma, beta, x3) then attrs
    (epsilon, scale_alg, round_mode, dst_type, output_rstd).
    All input tensors are numpy.ndarray; optional inputs beta/x3 are None when
    absent.  **kwargs carries TTK context (dtypes/shapes/formats, soc version,
    testcase_name, ...).

    Returns:
        (y, x, mxscale, rstd) matching the op def output order.  rstd is None
        when output_rstd is False (TTK skips None outputs).
    """
    x_out_hint = kwargs.pop("_x_out", None)
    x_out_slot = kwargs.pop("_x_out_slot", None)
    x1, x2, gamma, beta, x3 = (_to_numpy(t) for t in (x1, x2, gamma, beta, x3))
    in_dtype = _storage_dtype(
        x1, x2, gamma, beta, x3, kwargs, x_out=x_out_hint, x_out_slot=x_out_slot
    )
    norm_dim = x1.shape[-1]

    # Empty batches have empty outputs; an empty reduction axis has NaN rstd.
    # Skip reductions over empty arrays while preserving all output shapes.
    if x1.size == 0:
        scale_shape = x1.shape[:-1] + ((norm_dim + 63) // 64, 2)
        return (
            np.empty(x1.shape, dtype=_numpy_mx_dtype(DATA_TYPE_INT_TO_STR[dst_type])),
            np.empty(x1.shape, dtype=in_dtype),
            np.empty(scale_shape, dtype=_numpy_mx_dtype("float8_e8m0")),
            np.full(x1.shape[:-1] + (1,), np.nan, dtype=np.float32)
            if output_rstd
            else None,
        )

    # Large shapes: use chunked path to avoid OOM (see _golden_chunked).
    if x1.size > _CHUNK_THRESHOLD:
        return _golden_chunked(
            x1,
            x2,
            gamma,
            beta=beta,
            x3=x3,
            epsilon=epsilon,
            scale_alg=scale_alg,
            round_mode=round_mode,
            dst_type=dst_type,
            output_rstd=output_rstd,
            storage_dtype=in_dtype,
        )

    x1_t = _np_to_torch_fp32(x1)
    x2_t = _np_to_torch_fp32(x2)
    gamma_t = _np_to_torch_fp32(gamma)

    if x3 is not None:
        x = (_np_to_torch_fp32(x3) + x1_t) + x2_t
    else:
        x = x1_t + x2_t

    x_out = x.numpy().astype(in_dtype)

    normed, rstd = _rms_norm_fp32(x, gamma_t, epsilon)
    if beta is not None:
        normed = normed + _np_to_torch_fp32(beta)

    # Simulate kernel's fp32→T_X cast before MxQuant: CalculateY computes normed in
    # fp32 registers, then StoreTensorForDtypeTOut<T_X> casts to fp16/bf16 (T_X) for
    # MxQuant input. The golden must match this path — quantizing from fp16, not fp32.
    normed_f = _to_fp32(normed.numpy().astype(in_dtype))

    dst_type_str = DATA_TYPE_INT_TO_STR[dst_type]
    scale_array, ele_array = _mx_quantize(
        normed_f,
        mx_ele_dtype=dst_type_str,
        axis=-1,
        block_size=32,
        round_mode=round_mode,
        scale_alg=scale_alg,
    )

    rstd_out = rstd.numpy().astype(np.float32) if output_rstd else None

    return ele_array, x_out, scale_array, rstd_out


def aclnn_add_rms_norm_dynamic_mx_quant_golden(
    x1,
    x2,
    gamma,
    beta,
    epsilon,
    scale_alg,
    round_mode,
    dst_type,
    output_rstd,
    y_out=None,
    x_out=None,
    mxscale_out=None,
    rstd_out=None,
    **kwargs,
):
    """V1 header order, including output slots passed by the ACLNN param plan."""
    return add_rms_norm_dynamic_mx_quant_golden(
        x1,
        x2,
        gamma,
        beta,
        None,
        epsilon,
        scale_alg,
        round_mode,
        dst_type,
        output_rstd,
        _x_out=x_out,
        _x_out_slot=5,
        **kwargs,
    )


def aclnn_add_rms_norm_dynamic_mx_quant_v2_golden(
    x1,
    x2,
    gamma,
    beta,
    x3_optional,
    epsilon,
    scale_alg,
    round_mode,
    dst_type,
    output_rstd,
    y_out=None,
    x_out=None,
    mxscale_out=None,
    rstd_out=None,
    **kwargs,
):
    """V2 has an explicit optional x3 slot; no case-name or arg-count inference."""
    return add_rms_norm_dynamic_mx_quant_golden(
        x1,
        x2,
        gamma,
        beta,
        x3_optional,
        epsilon,
        scale_alg,
        round_mode,
        dst_type,
        output_rstd,
        _x_out=x_out,
        _x_out_slot=6,
        **kwargs,
    )


_TOLERANCE = {
    # Preserve the current TTK defaults; do not override numeric thresholds.
    "float16": {"standard": "mix_tolerance"},
    "bfloat16": {"standard": "mix_tolerance"},
    "float32": {"standard": "mix_tolerance"},
    "float8_e4m3fn": {"standard": "mix_tolerance"},
    "float8_e5m2": {"standard": "mix_tolerance"},
    "float4_e2m1": {"standard": "binary_equal"},
    "float4_e1m2": {"standard": "binary_equal"},
    "float8_e8m0": {"standard": "binary_equal"},
}


def _torch_device_reference(
    x1,
    x2,
    gamma,
    beta,
    x3,
    epsilon,
    scale_alg,
    round_mode,
    dst_type,
    output_rstd,
    storage_dtype=None,
):
    """Device-side PyTorch reference; only encoded results are copied to host.

    Eager operations retain separate multiplication and addition. Rows are
    processed in bounded padded-block chunks to avoid OOM on tall-skinny shapes.
    The reference uses its own representable-value lookup, not the primary
    golden's MX helpers.
    """
    import en_dtypes
    import ml_dtypes
    import torch

    device = x1.device
    if storage_dtype is None:
        storage_dtype = _array_dtype(x1)
    if storage_dtype.name == "float16":
        torch_storage = torch.float16
        host_storage = np.dtype(np.float16)
    elif storage_dtype.name == "bfloat16":
        torch_storage = torch.bfloat16
        host_storage = np.dtype(ml_dtypes.bfloat16)
    else:
        torch_storage = x1.dtype
        host_storage = _array_dtype(x1)

    round_mode = "rint" if round_mode is None else round_mode
    element_type = {
        35: ml_dtypes.float8_e5m2,
        36: ml_dtypes.float8_e4m3fn,
        40: en_dtypes.float4_e2m1,
        41: en_dtypes.float4_e1m2,
    }[dst_type]
    x_shape = tuple(x1.shape)
    columns = x_shape[-1]
    rows = x1.numel() // columns if columns else int(np.prod(x_shape[:-1]))
    scale_shape = x_shape[:-1] + ((columns + 63) // 64, 2)

    def host(value):
        value = value.detach().cpu()
        if value.dtype == torch.bfloat16:
            return value.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
        return value.numpy()

    if x1.numel() == 0:
        return (
            np.empty(x_shape, dtype=element_type),
            np.empty(x_shape, dtype=host_storage),
            np.empty(scale_shape, dtype=en_dtypes.float8_e8m0),
            np.full(x_shape[:-1] + (1,), np.nan, dtype=np.float32)
            if output_rstd
            else None,
        )

    block_count = (columns + 31) // 32
    padded_cols = block_count * 32
    scale_cols = 2 * ((block_count + 1) // 2)
    emax = {35: 15, 36: 8, 40: 2, 41: 0}[dst_type]
    max_value = {35: 57344.0, 36: 448.0, 40: 6.0, 41: 1.75}[dst_type]

    sign_bit = 3 if dst_type in (40, 41) else 7
    raw_table = np.arange(1 << sign_bit, dtype=np.uint8)
    values = raw_table.view(element_type).astype(np.float32)
    finite = np.isfinite(values)
    codes = torch.from_numpy(raw_table[finite].astype(np.int64)).to(device)
    table = torch.from_numpy(values[finite]).to(device)
    if round_mode not in ("floor", "rint", "round"):
        raise ValueError(f"Unsupported round_mode: {round_mode}")

    gamma_f = (
        gamma.to(device=device, dtype=torch.float32)
        if isinstance(gamma, torch.Tensor)
        else torch.as_tensor(np.asarray(gamma), dtype=torch.float32, device=device)
    )
    beta_f = None
    if beta is not None:
        beta_f = (
            beta.to(device=device, dtype=torch.float32)
            if isinstance(beta, torch.Tensor)
            else torch.as_tensor(np.asarray(beta), dtype=torch.float32, device=device)
        )

    x1_2d = x1.reshape(rows, columns)
    x2_2d = x2.reshape(rows, columns)
    x3_2d = None if x3 is None else x3.reshape(rows, columns)

    y_out = np.empty((rows, columns), dtype=element_type)
    x_out = np.empty((rows, columns), dtype=host_storage)
    scale_out = np.empty((rows, scale_cols), dtype=en_dtypes.float8_e8m0)
    rstd_out = np.empty((rows, 1), dtype=np.float32) if output_rstd else None

    chunk_rows = max(1, _DEVICE_CHUNK_PADDED_ELEMENTS // padded_cols)
    pad_right = padded_cols - columns
    for start in range(0, rows, chunk_rows):
        end = min(start + chunk_rows, rows)
        c_rows = end - start
        summed = x1_2d[start:end].to(device=device, dtype=torch.float32)
        if x3_2d is not None:
            summed = x3_2d[start:end].to(device=device, dtype=torch.float32) + summed
        summed = summed + x2_2d[start:end].to(device=device, dtype=torch.float32)

        variance = torch.mean(summed * summed, dim=-1, keepdim=True)
        denominator = variance + float(epsilon)
        reciprocal = torch.reciprocal(torch.sqrt(denominator.double())).float()
        normalized = (summed * reciprocal) * gamma_f
        if beta_f is not None:
            normalized = normalized + beta_f
        normalized = normalized.to(torch_storage).float()

        blocked = (
            torch.nn.functional.pad(normalized, (0, pad_right))
            if pad_right
            else normalized
        ).reshape(c_rows, block_count, 32)
        maximum = torch.amax(torch.abs(blocked), dim=-1)
        if scale_alg == 1 and dst_type in (35, 36):
            fraction, exponent = torch.frexp(maximum / max_value)
            exponent = exponent - (fraction == 0.5).to(exponent.dtype)
        else:
            _, exponent = torch.frexp(maximum)
            exponent = exponent - 1 - emax
        exponent = torch.where(maximum == 0, -127, exponent).clamp(-127, 127)
        invalid = ~torch.isfinite(maximum)
        scale = torch.ldexp(torch.ones_like(maximum), exponent)
        scaled = blocked / scale.unsqueeze(-1)
        scaled = torch.where(invalid.unsqueeze(-1), 0.0, scaled)

        magnitude = torch.abs(scaled).clamp(0, max_value)
        upper = torch.searchsorted(table, magnitude.contiguous()).clamp_max(
            len(table) - 1
        )
        lower = (upper - 1).clamp_min(0)
        lower = torch.where(table[upper] == magnitude, upper, lower)
        if round_mode == "floor":
            chosen = torch.where(torch.signbit(scaled), upper, lower)
        else:
            low_distance = magnitude - table[lower]
            high_distance = table[upper] - magnitude
            if round_mode == "rint":
                use_upper = (high_distance < low_distance) | (
                    (high_distance == low_distance) & ((codes[upper] & 1) == 0)
                )
            else:
                use_upper = high_distance <= low_distance
            chosen = torch.where(use_upper, upper, lower)
        encoded = codes[chosen] | (torch.signbit(scaled).to(torch.int64) << sign_bit)
        y_chunk = host(encoded.to(torch.uint8)).view(element_type)
        y_out[start:end] = y_chunk.reshape(c_rows, padded_cols)[:, :columns]
        x_out[start:end] = host(summed.to(torch_storage))

        scale_bytes = torch.where(invalid, 255, exponent + 127).to(torch.uint8)
        if block_count % 2:
            scale_bytes = torch.nn.functional.pad(scale_bytes, (0, 1))
        scale_out[start:end] = host(scale_bytes).view(en_dtypes.float8_e8m0)
        if rstd_out is not None:
            rstd_out[start:end] = host(reciprocal)

    return (
        y_out.reshape(x_shape),
        x_out.reshape(x_shape),
        scale_out.reshape(scale_shape),
        rstd_out.reshape(x_shape[:-1] + (1,)) if rstd_out is not None else None,
    )


def _independent_reference(
    x1,
    x2,
    gamma,
    beta=None,
    x3=None,
    epsilon=1e-6,
    scale_alg=0,
    round_mode="rint",
    dst_type=40,
    output_rstd=False,
    metadata=None,
    x_out_slot=None,
):
    """Independent reduction + representable-value lookup reference.

    This path does not call the primary golden or any of its MX helpers.
    E8M0 bytes are constructed from mathematical exponents, and element
    rounding searches the target format's finite positive value table.
    Device tensors are computed on their device; CPU callers retain NumPy.
    """
    recovered_dtype = _storage_dtype(
        x1, x2, gamma, beta, x3, metadata, x_out_slot=x_out_slot
    )
    if hasattr(x1, "device") and getattr(x1.device, "type", "cpu") != "cpu":
        return _torch_device_reference(
            x1,
            x2,
            gamma,
            beta,
            x3,
            epsilon,
            scale_alg,
            round_mode,
            dst_type,
            output_rstd,
            storage_dtype=recovered_dtype,
        )
    import en_dtypes
    import ml_dtypes

    def host(value):
        if value is None:
            return None
        if hasattr(value, "detach"):
            value = value.detach().cpu()
            if str(value.dtype) == "torch.bfloat16":
                import torch

                return value.view(torch.uint16).numpy().view(ml_dtypes.bfloat16)
            return value.numpy()
        return np.asarray(value)

    round_mode = "rint" if round_mode is None else round_mode
    a, b, g, bias, extra = map(host, (x1, x2, gamma, beta, x3))
    storage = recovered_dtype
    element_type = {
        35: ml_dtypes.float8_e5m2,
        36: ml_dtypes.float8_e4m3fn,
        40: en_dtypes.float4_e2m1,
        41: en_dtypes.float4_e1m2,
    }[dst_type]
    columns = a.shape[-1]
    rows = int(np.prod(a.shape[:-1], dtype=np.int64))
    if a.size == 0:
        return (
            np.empty(a.shape, dtype=element_type),
            np.empty(a.shape, dtype=storage),
            np.empty(
                a.shape[:-1] + ((columns + 63) // 64, 2), dtype=en_dtypes.float8_e8m0
            ),
            np.full(a.shape[:-1] + (1,), np.nan, np.float32) if output_rstd else None,
        )
    summed = a.astype(np.float32)
    if extra is not None:
        summed = extra.astype(np.float32) + summed
    summed = summed + b.astype(np.float32)
    variance = np.mean(np.square(summed), axis=-1, keepdims=True, dtype=np.float32)
    denominator = variance + np.float32(epsilon)
    reciprocal = np.reciprocal(np.sqrt(denominator.astype(np.float64))).astype(
        np.float32
    )
    normalized = (summed * reciprocal) * g.astype(np.float32)
    if bias is not None:
        normalized = normalized + bias.astype(np.float32)
    normalized = normalized.astype(storage).astype(np.float32)

    block_count = (columns + 31) // 32
    blocked = np.pad(
        normalized.reshape(rows, columns), ((0, 0), (0, block_count * 32 - columns))
    )
    blocked = blocked.reshape(rows, block_count, 32)
    maximum = np.max(np.abs(blocked), axis=-1)
    emax = {35: 15, 36: 8, 40: 2, 41: 0}[dst_type]
    max_value = {35: 57344.0, 36: 448.0, 40: 6.0, 41: 1.75}[dst_type]
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if scale_alg == 1 and dst_type in (35, 36):
            ratio = maximum / np.float32(max_value)
            fraction, exponent = np.frexp(ratio)
            exponent = exponent - (fraction == np.float32(0.5))
        else:
            _, exponent = np.frexp(maximum)
            exponent = exponent - 1 - emax
        exponent = np.where(maximum == 0, -127, exponent)
        exponent = np.clip(exponent, -127, 127).astype(np.int32)
        invalid = ~np.isfinite(maximum)
        scale = np.ldexp(np.ones_like(maximum, dtype=np.float32), exponent)
        scaled = blocked / scale[..., None]
    scaled = np.where(invalid[..., None], 0, scaled)

    sign_bit = 3 if dst_type in (40, 41) else 7
    raw_table = np.arange(1 << sign_bit, dtype=np.uint8)
    value_table = raw_table.view(element_type).astype(np.float32)
    finite = np.isfinite(value_table)
    raw_table, value_table = raw_table[finite], value_table[finite]
    magnitude = np.clip(np.abs(scaled), 0, max_value)
    upper = np.searchsorted(value_table, magnitude, side="left")
    upper = np.minimum(upper, len(value_table) - 1)
    lower = np.maximum(upper - 1, 0)
    exact = value_table[upper] == magnitude
    lower = np.where(exact, upper, lower)
    if round_mode == "floor":
        chosen = np.where(np.signbit(scaled), upper, lower)
    else:
        low_distance = magnitude - value_table[lower]
        high_distance = value_table[upper] - magnitude
        if round_mode == "rint":
            use_upper = (high_distance < low_distance) | (
                (high_distance == low_distance) & ((raw_table[upper] & 1) == 0)
            )
        elif round_mode == "round":
            use_upper = high_distance <= low_distance
        else:
            raise ValueError(f"Unsupported round_mode: {round_mode}")
        chosen = np.where(use_upper, upper, lower)
    encoded = raw_table[chosen] | (np.signbit(scaled).astype(np.uint8) << sign_bit)
    quantized = (
        encoded.view(element_type)
        .reshape(rows, block_count * 32)[:, :columns]
        .reshape(a.shape)
    )
    scale_bytes = np.where(invalid, 255, exponent + 127).astype(np.uint8)
    if block_count % 2:
        scale_bytes = np.pad(scale_bytes, ((0, 0), (0, 1)))
    scales = scale_bytes.view(en_dtypes.float8_e8m0).reshape(
        a.shape[:-1] + ((block_count + 1) // 2, 2)
    )
    return (
        quantized,
        summed.astype(storage),
        scales,
        reciprocal if output_rstd else None,
    )


class IndependentMxReference:
    def __call__(
        self,
        x1,
        x2,
        gamma,
        beta=None,
        x3=None,
        epsilon=1e-6,
        scale_alg=0,
        round_mode="rint",
        dst_type=40,
        output_rstd=False,
        **kwargs,
    ):
        return _independent_reference(
            x1,
            x2,
            gamma,
            beta,
            x3,
            epsilon,
            scale_alg,
            round_mode,
            dst_type,
            output_rstd,
            metadata=kwargs,
        )


class IndependentMxReferenceV1:
    def __call__(
        self,
        x1,
        x2,
        gamma,
        beta=None,
        epsilon=1e-6,
        scaleAlg=0,
        roundMode="rint",
        dstType=40,
        outputRstd=False,
        **kwargs,
    ):
        return _independent_reference(
            x1,
            x2,
            gamma,
            beta,
            None,
            epsilon,
            scaleAlg,
            roundMode,
            dstType,
            outputRstd,
            metadata=kwargs,
            x_out_slot=5,
        )


class IndependentMxReferenceV2:
    def __call__(
        self,
        x1,
        x2,
        gamma,
        beta=None,
        x3Optional=None,
        epsilon=1e-6,
        scaleAlg=0,
        roundMode="rint",
        dstType=40,
        outputRstd=False,
        **kwargs,
    ):
        return _independent_reference(
            x1,
            x2,
            gamma,
            beta,
            x3Optional,
            epsilon,
            scaleAlg,
            roundMode,
            dstType,
            outputRstd,
            metadata=kwargs,
            x_out_slot=6,
        )


class AddRmsNormDynamicMxQuantTestSpec:
    golden = staticmethod(add_rms_norm_dynamic_mx_quant_golden)
    third_party = {"torch": IndependentMxReference}
    tolerance = _TOLERANCE


class AclnnAddRmsNormDynamicMxQuantTestSpec:
    golden = staticmethod(aclnn_add_rms_norm_dynamic_mx_quant_golden)
    third_party = {"torch": IndependentMxReferenceV1}
    tolerance = _TOLERANCE


class AclnnAddRmsNormDynamicMxQuantV2TestSpec:
    golden = staticmethod(aclnn_add_rms_norm_dynamic_mx_quant_v2_golden)
    third_party = {"torch": IndependentMxReferenceV2}
    tolerance = _TOLERANCE


class AddRmsNormDynamicMxQuantE2ESpec:
    golden = staticmethod(add_rms_norm_dynamic_mx_quant_golden)
    third_party = {"torch": IndependentMxReference}
    # Retain the previously declared E2E tolerances for ordinary floats.
    tolerance = {
        **_TOLERANCE,
        "float16": {
            "standard": "stat_rel_err",
            "mere": 0.0,
            "mare": 0.0,
            "threshold": 0.001,
        },
        "bfloat16": {
            "standard": "stat_rel_err",
            "mere": 0.0,
            "mare": 0.0,
            "threshold": 0.001,
        },
        "float32": {
            "standard": "stat_rel_err",
            "mere": 0.0,
            "mare": 0.0,
            "threshold": 0.0001,
        },
    }

    @staticmethod
    def pre_compare(y, x, mxscale, rstd, g_y, g_x, g_mxscale, g_rstd):
        # torch has no native FP4 tensor. The extension exposes packed bytes,
        # low nibble first; reinterpret them as the declared semantic dtype.
        if y is not None and g_y is not None and y.dtype == np.uint8:
            if g_y.dtype.name in ("float4_e2m1", "float4_e1m2"):
                nibbles = np.empty(y.size * 2, dtype=np.uint8)
                raw = np.ascontiguousarray(y).reshape(-1)
                nibbles[0::2] = raw & 15
                nibbles[1::2] = raw >> 4
                y = nibbles.view(g_y.dtype).reshape(g_y.shape)
        # The graph converter exposes E8M0 bytes through a uint8 tensor.
        if mxscale is not None and g_mxscale is not None and mxscale.dtype == np.uint8:
            if g_mxscale.dtype.name == "float8_e8m0":
                mxscale = mxscale.view(g_mxscale.dtype).reshape(g_mxscale.shape)
        return [y, x, mxscale, rstd, g_y, g_x, g_mxscale, g_rstd]
