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

import copy
import re

import numpy as np

__golden__ = {
    "kernel": {"dynamic_dual_level_mx_quant": "dynamic_dual_level_mx_quant_golden"},
    "aclnn": {
        "aclnnDynamicDualLevelMxQuant": "aclnn_dynamic_dual_level_mx_quant_golden",
        "aclnnDynamicDualLevelMxQuantV2": "aclnn_dynamic_dual_level_mx_quant_v2_golden",
    },
    "e2e": {
        "cann_ops_nn.dynamic_dual_level_mx_quant": "dynamic_dual_level_mx_quant_e2e_golden",
        "torch.ops.cann_ops_nn.dynamic_dual_level_mx_quant": "dynamic_dual_level_mx_quant_e2e_golden",
    },
}


__input__ = {
    "kernel": {"dynamic_dual_level_mx_quant": "dynamic_dual_level_mx_quant_input"},
    "aclnn": {
        "aclnnDynamicDualLevelMxQuant": "dynamic_dual_level_mx_quant_meta_input",
        "aclnnDynamicDualLevelMxQuantV2": "dynamic_dual_level_mx_quant_meta_input",
    },
    "e2e": {
        "cann_ops_nn.dynamic_dual_level_mx_quant": "dynamic_dual_level_mx_quant_meta_input",
        "torch.ops.cann_ops_nn.dynamic_dual_level_mx_quant": "dynamic_dual_level_mx_quant_meta_input",
    },
}

__spec__ = {
    "dynamic_dual_level_mx_quant": "DynamicDualLevelMxQuantKernelSpec",
    "aclnnDynamicDualLevelMxQuant": "DynamicDualLevelMxQuantAclnnSpec",
    "aclnnDynamicDualLevelMxQuantV2": "DynamicDualLevelMxQuantAclnnV2Spec",
    "cann_ops_nn.dynamic_dual_level_mx_quant": "DynamicDualLevelMxQuantE2ESpec",
    "torch.ops.cann_ops_nn.dynamic_dual_level_mx_quant": "DynamicDualLevelMxQuantE2ESpec",
}

DATA_TYPE_INT_TO_STR = {
    0: "float32",
    1: "float16",
    2: "int8",
    3: "int32",
    4: "uint8",
    6: "int16",
    7: "uint16",
    8: "uint32",
    9: "int64",
    10: "uint64",
    11: "double",
    12: "bool",
    16: "complex64",
    17: "complex128",
    18: "qint8",
    19: "qint16",
    20: "qint32",
    21: "quint8",
    22: "quint16",
    23: "resource",
    25: "dual",
    26: "variant",
    27: "bfloat16",
    29: "int4",
    30: "uint1",
    31: "int2",
    32: "uint2",
    33: "complex32",
    34: "hifloat8",
    35: "float8_e5m2",
    36: "float8_e4m3fn",
    37: "float8_e8m0",
    40: "float4_e2m1",
    41: "float4_e1m2",
    42: "hifloat4",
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


def _numpy_bfloat16():
    try:
        from ml_dtypes import bfloat16

        return bfloat16
    except ImportError:
        from en_dtypes import bfloat16

        return bfloat16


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
    # Undo tile reshaping
    fp_array = fp_array.reshape(padded_shape)
    # Undo padding
    if tuple(padded_shape) != tuple(orig_shape):
        slices = [slice(0, x) for x in orig_shape]
        fp_array = fp_array[tuple(slices)]
    # Remove extra dimension
    fp_array = np.squeeze(fp_array, axis=axis + 1)
    return fp_array


def _mx_calculate_share_exp(fp_array, scale_axis, mx_ele_dtype):
    """OCP Microscaling Formats (Mx) Specification."""
    FP32_EXPONENT_BIAS = 127
    FP32_MIN_NORMAL = 2 ** (-FP32_EXPONENT_BIAS + 1)
    max_norm = _get_dtype_range(mx_ele_dtype)[1]
    ele_emax = int(np.log2(max_norm))
    fp_abs_max = np.max(np.abs(fp_array), axis=scale_axis, keepdims=True)
    res = (
        np.floor(
            np.log2(fp_abs_max.astype(np.float32) + FP32_MIN_NORMAL * (fp_abs_max == 0))
        )
        - ele_emax
    )
    res[fp_abs_max == 0] = -float("inf")
    return res


def _mx_calculate_share_exp_nv(fp_array, scale_axis, mx_ele_dtype):
    """Ceil rounding algorithm (scale_alg=1)."""
    max_norm = _get_dtype_range(mx_ele_dtype)[1]
    fp_abs_max = np.max(np.abs(fp_array), axis=scale_axis, keepdims=True).astype(
        np.float32
    )
    s_fp32 = fp_abs_max / np.float32(max_norm)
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


def _mx_calculate_share_exp_custom(fp_abs_max, max_value):
    """DynamicDtypeRange custom max value (scale_alg=2, dst_type_max not in {0,6,7})."""
    amax = np.asarray(fp_abs_max, dtype=np.float32)
    s_fp32 = amax / np.float32(max_value)
    binary_ints = np.array(s_fp32.view(np.uint32))
    exponent_mask = np.uint32(0x7F800000)
    mantissa_mask = np.uint32(0x007FFFFF)
    exponents = ((binary_ints & exponent_mask) >> 23).astype(np.int32)
    mantissas = binary_ints & mantissa_mask
    condition = (exponents > 0) & (exponents < 254) & (mantissas > 0)
    exponents = np.where(condition, exponents + 1, exponents).astype(np.int32)
    res = (exponents.astype(np.float32) - np.float32(127.0)).astype(np.float32)
    res[amax == 0] = np.float32(-127.0)
    res[~np.isfinite(amax)] = np.nan
    return res


def _mx_calculate_share_exp_dynamic_default(fp_abs_max, max_value):
    """DynamicDtypeRange default path (scale_alg=2, dst_type_max in {0,6,7}).

    The kernel uses BF16 absolute value plus addValueBit carry:
      6/0 -> 0x3F, 7 -> 0x1F.
    This is equivalent to ceil_pow2(amax_bf16 / max_value) on BF16 values.
    For FP16 input the kernel converts temp to BF16 with RINT before taking max.
    """
    bfloat16 = _numpy_bfloat16()
    amax_f32 = np.asarray(fp_abs_max, dtype=np.float32)
    amax_bf16 = np.asarray(fp_abs_max, dtype=bfloat16)
    # Recover the exact BF16 bit pattern.
    bits = (np.asarray(amax_bf16, dtype=np.float32).view(np.uint32) >> 16).astype(
        np.uint32
    )
    exp_field = bits & np.uint32(0x7F80)
    add_value = np.uint32(0x3F if float(max_value) == 6.0 else 0x1F)
    added = (bits + add_value) & np.uint32(0xFFFF)
    added_exp = added & np.uint32(0x7F80)
    invalid = exp_field < np.uint32(0x0100)
    added_exp = np.where(invalid, np.uint32(0x0100), added_exp).astype(np.uint32)
    shared = (added_exp - np.uint32(0x0100)).astype(np.uint32)
    byte = (shared >> np.uint32(7)).astype(np.float32)
    res = (byte - np.float32(127.0)).astype(np.float32)
    res[amax_f32 == 0] = np.float32(-127.0)
    res[~np.isfinite(amax_f32)] = np.nan
    return res


def _mx_round_mantissa(fp_array, round_mode):
    if round_mode in ("rint", "even"):  # tie to even(c language rint)
        fp_array = np.rint(fp_array)
    elif round_mode in ("round", "nearest"):  # tie away from zero(c language round).
        sign = np.signbit(fp_array)
        rounded_abs = np.floor(np.abs(fp_array) + np.array([0.5], dtype=fp_array.dtype))
        fp_array = np.where(sign, -rounded_abs, rounded_abs)
    elif round_mode == "floor":  # round to minus infinity(c language floor)
        fp_array = np.floor(fp_array)
    elif round_mode == "ceil":  # round to positive infinity(c language ceil)
        fp_array = np.ceil(fp_array)
    elif round_mode == "trunc":  # round to zero(c language truncation)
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

    # The FP16 kernel promotes the input before scaling for FP4 floor. Keep
    # tiny negative products in FP32 until the FP4 conversion rounds them.
    if mx_dtype in ("float4_e2m1", "float4_e1m2") and round_mode == "floor":
        compute_dtype = np.float32 if fp_array.dtype == np.float16 else fp_array.dtype
        reciprocal = np.asarray(2 ** (-share_exp), dtype=compute_dtype)
        ret = np.multiply(fp_array.astype(compute_dtype), reciprocal)
    else:
        ret = fp_array / (2**share_exp)
    ret_abs = np.abs(ret.astype(np.float32))
    # FP32 log2 can round a value just below 2**n up to n (e.g. nextafter(8, 0)).
    # frexp gives the exact binary exponent for finite nonzero values.
    _, binary_exp = np.frexp(ret_abs)
    private_exp = np.where(
        ret_abs == 0, np.where(ret == 0, 0.0, -np.inf), binary_exp - 1
    )
    private_exp = np.where(np.isinf(ret_abs), np.inf, private_exp)
    private_exp = np.where(np.isnan(ret_abs), np.nan, private_exp).astype(
        fp_array.dtype, copy=False
    )
    # The minimum representable exponent
    min_exp = 0 if "float4_e1m2" in mx_dtype else -(2 ** (exp_bits - 1)) + 2
    private_exp = private_exp.clip(min=min_exp)
    # Scale up so appropriate number of bits are in the integer portion of the number
    ret = ret / (2**private_exp) * (2**mantissa_bits)
    ret = _mx_round_mantissa(ret, round_mode)
    # Undo scaling
    ret = ret / (2**mantissa_bits) * (2**private_exp)
    # Set values > max_norm to Inf if desired, else clamp them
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
    dst_type_max=0.0,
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
    if scale_alg not in (0, 1, 2):
        raise NotImplementedError(f"Not support scale_alg={scale_alg}!")

    axis = len(fp_array.shape) + axis if axis < 0 else axis
    # padding & reshape to block_size
    fp_array, orig_shape, padded_shape = _mx_reshape_to_blocks(
        fp_array, axis, block_size
    )

    # get mx scale exponents
    if scale_alg == 0:
        share_exp = _mx_calculate_share_exp(
            fp_array, scale_axis=axis + 1, mx_ele_dtype=mx_ele_dtype
        )
    elif scale_alg == 1:
        share_exp = _mx_calculate_share_exp_nv(
            fp_array, scale_axis=axis + 1, mx_ele_dtype=mx_ele_dtype
        )
    else:
        dst_type_max = float(np.float32(dst_type_max))
        max_value = 6.0 if dst_type_max == 0.0 else dst_type_max
        if dst_type_max in (0.0, 6.0, 7.0):
            amax = np.max(np.abs(fp_array), axis=axis + 1, keepdims=True)
            share_exp = _mx_calculate_share_exp_dynamic_default(amax, max_value)
        else:
            amax = np.max(np.abs(fp_array), axis=axis + 1, keepdims=True)
            share_exp = _mx_calculate_share_exp_custom(amax, max_value)

    scale_emax = 2 ** (8 - 1) - 1  # 8 for E8M0
    share_exp[share_exp > scale_emax] = float("NaN")
    share_exp[share_exp < -scale_emax] = -scale_emax

    # quantize mx element
    ele_array = _mx_quantize_to_element_format(
        fp_array, share_exp, mx_ele_dtype, round_mode
    )
    # undo reshape
    ele_array = _mx_undo_reshape_to_blocks(ele_array, axis, orig_shape, padded_shape)
    share_exp = np.squeeze(share_exp, axis=axis + 1)
    # convert to fp8_e8m0 & fp4/fp8 dtype
    ele_dtype_np = _numpy_mx_dtype(mx_ele_dtype)
    # share_exp is always float32
    scale_array = 2**share_exp
    if ele_array.dtype.name == "bfloat16":
        ele_array = ele_array.astype("float32", copy=False)

    # NPU will cast NaN (with or without sign) to positive ZERO (sign is dropped)
    ele_array = np.nan_to_num(ele_array, nan=0.0, copy=False)
    ele_array = ele_array.astype(ele_dtype_np, copy=False)
    # Cube only supports even scales. need to pad zero.
    scale_array_pad = _pad_to_even(scale_array, axis=axis)

    result_shape = copy.deepcopy(list(scale_array_pad.shape))
    result_shape.append(2)

    result_shape[axis] = scale_array_pad.shape[axis] // 2
    # when axis is -1, do not need interleave
    if axis != (len(fp_array.shape) - 1):
        scale_array_pad = _interleave(scale_array_pad, axis=axis)
    scale_array_pad = scale_array_pad.reshape(result_shape)

    scale_array = scale_array_pad.astype(_numpy_mx_dtype("float8_e8m0"), copy=False)

    return scale_array, ele_array


class _OriginalDtypeArray(np.ndarray):
    """Keep the DUT input dtype when TTK promotes the golden input to FP32."""

    def __array_finalize__(self, source):
        self.original_dtype = getattr(source, "original_dtype", None)


_DTYPE_REGISTRY_ATTR = "_DYNAMIC_DUAL_LEVEL_MX_QUANT_ORIG_DTYPES"


def _dtype_registry():
    import builtins

    registry = getattr(builtins, _DTYPE_REGISTRY_ATTR, None)
    if registry is None:
        registry = {}
        setattr(builtins, _DTYPE_REGISTRY_ATTR, registry)
    return registry


def _value_dtype(value):
    if value is None:
        return None
    if hasattr(value, "dtype"):
        return str(value.dtype).replace("torch.", "")
    return str(np.asarray(value).dtype)


def _record_original_dtypes(x, smooth_scale, kwargs):
    registry = _dtype_registry()
    testcase_name = kwargs.get("testcase_name")
    if testcase_name:
        registry[testcase_name] = (
            _value_dtype(x),
            _value_dtype(smooth_scale),
        )
    else:
        dtypes = kwargs.get("tensor_dtypes")
        if dtypes and not isinstance(dtypes, str):
            registry.setdefault(
                "__last__",
                (
                    str(dtypes[0]) if len(dtypes) > 0 else None,
                    str(dtypes[1]) if len(dtypes) > 1 else None,
                ),
            )


def dynamic_dual_level_mx_quant_meta_input(x, smooth_scale=None, *extra, **kwargs):
    """Record original dtype for TTK Promote; return None for in-place no-op."""
    _record_original_dtypes(x, smooth_scale, kwargs)
    return None


def dynamic_dual_level_mx_quant_input(x, smooth_scale=None, *extra, **kwargs):
    """Attach the input dtype before TTK's mixed-precision golden promotion."""
    _record_original_dtypes(x, smooth_scale, kwargs)
    tagged = np.asarray(x).view(_OriginalDtypeArray)
    tagged.original_dtype = tagged.dtype
    return [tagged, smooth_scale]


def _saved_dtype(value_name):
    if not value_name:
        return None
    name = str(value_name).lower()
    if "bfloat16" in name or name in ("bf16",):
        return _numpy_bfloat16()
    if "float16" in name or name in ("fp16", "half"):
        return np.float16
    return None


def _resolve_promoted_dtype(kwargs, index):
    registry = _dtype_registry()
    saved = registry.get(kwargs.get("testcase_name"))
    if saved is None:
        saved = registry.get("__last__")
    if saved is not None and index < len(saved) and saved[index]:
        resolved = _saved_dtype(saved[index])
        if resolved is not None:
            return resolved
    return None


def _dual_level_level0(x, smooth_scale, level0_block_size):
    x_dtype = x.dtype
    if smooth_scale is not None:
        smooth_scale = np.asarray(smooth_scale, dtype=x_dtype)
        x_eff = (x * smooth_scale).astype(x_dtype, copy=False)
    else:
        x_eff = x

    n = x_eff.shape[-1]
    pad = (-n) % level0_block_size
    if pad:
        x_pad = np.pad(
            x_eff,
            [(0, 0)] * (x_eff.ndim - 1) + [(0, pad)],
            mode="constant",
            constant_values=0,
        )
    else:
        x_pad = x_eff

    num_blocks = x_pad.shape[-1] // level0_block_size
    blocks = x_pad.reshape(x_pad.shape[:-1] + (num_blocks, level0_block_size))

    abs_blocks = np.abs(blocks).astype(np.float32)
    # inf/nan do not participate in level0 max.
    finite_abs = np.where(np.isfinite(abs_blocks), abs_blocks, np.float32(0))
    max_abs = np.max(finite_abs, axis=-1).astype(x_dtype)
    # level0_scale = max / FP4_E2M1_MAX(6), computed in FP32.
    level0_scale = (max_abs.astype(np.float32) * np.float32(1.0 / 6.0)).astype(
        np.float32
    )
    # The kernel forces FP32 subnormal level0_scale to zero.
    level0_scale = np.where(
        level0_scale < np.float32(2.0**-126), np.float32(0.0), level0_scale
    ).astype(np.float32)

    with np.errstate(divide="ignore", invalid="ignore"):
        temp = blocks.astype(np.float32) / level0_scale[..., None]
    # Kernel forces zero input to zero output to avoid 0/0, keeping the original
    # zero value (including -0.0) instead of normalizing it to +0.0.
    temp = np.where(blocks == 0, blocks.astype(np.float32, copy=False), temp)
    temp = temp.astype(x_dtype, copy=False).reshape(x_pad.shape)
    if pad:
        temp = temp[..., :n]
    return temp, level0_scale


def dynamic_dual_level_mx_quant_golden(
    x,
    smooth_scale=None,
    *,
    round_mode="rint",
    level0_block_size=512,
    level1_block_size=32,
    scale_alg=0,
    dst_type_max=0.0,
    **kwargs,
):
    """
    Golden function for dynamic_dual_level_mx_quant.

    Args:
        x: numpy ndarray, dtype float16/bfloat16.
        smooth_scale: optional numpy ndarray, same dtype as x, shape [N].
        round_mode: "rint", "round", "floor".
        level0_block_size: only supports 512.
        level1_block_size: only supports 32.
        scale_alg: 0=OCP, 1=ceil, 2=DynamicDtypeRange.
        dst_type_max: Amax(DType) for scale_alg=2, 0 means 6.
    """
    if int(level0_block_size) != 512:
        raise ValueError("level0_block_size only supports 512")
    if int(level1_block_size) != 32:
        raise ValueError("level1_block_size only supports 32")

    round_mode = round_mode or "rint"
    scale_alg = 0 if scale_alg is None else int(scale_alg)
    dst_type_max = 0.0 if dst_type_max is None else float(dst_type_max)

    # Mixed comparison promotes x to FP32. Restore the dtype that the kernel
    # uses when writing its level0 temporary before running level1 quantization.
    original_dtype = getattr(x, "original_dtype", None)
    x = np.asarray(x)
    if original_dtype is None and x.dtype == np.float32:
        original_dtype = _resolve_promoted_dtype(kwargs, 0)
    if original_dtype is not None:
        x = x.astype(original_dtype, copy=False)
        if smooth_scale is not None:
            smooth_dtype = _resolve_promoted_dtype(kwargs, 1) or original_dtype
            smooth_scale = np.asarray(smooth_scale).astype(smooth_dtype, copy=False)
    temp, level0_scale = _dual_level_level0(x, smooth_scale, int(level0_block_size))
    level1_scale, y = _mx_quantize(
        temp,
        mx_ele_dtype="float4_e2m1",
        axis=-1,
        block_size=int(level1_block_size),
        round_mode=round_mode,
        scale_alg=scale_alg,
        dst_type_max=dst_type_max,
    )
    return y, level0_scale, level1_scale


def _to_numpy(value):
    """Convert torch.Tensor (ACLNN/E2E path) to numpy without losing BF16."""
    if value is None:
        return None
    if hasattr(value, "detach"):
        import torch

        tensor = value.detach().cpu()
        if tensor.dtype == torch.bfloat16:
            return tensor.to(torch.float32).numpy().astype(_numpy_bfloat16())
        return tensor.numpy()
    return np.asarray(value)


def _restore_promoted_input(array, kwargs, index):
    """Restore FP16/BF16 source dtype when TTK mixed comparison promoted to FP32."""
    if array is None:
        return None
    if array.dtype != np.float32:
        return array
    input_dtypes = kwargs.get("input_dtypes")
    if input_dtypes is None:
        input_dtypes = kwargs.get("tensor_dtypes")
    if input_dtypes is None:
        return array
    dtype_name = None
    if isinstance(input_dtypes, (tuple, list)):
        if len(input_dtypes) > index:
            dtype_name = str(input_dtypes[index]).lower()
    else:
        if index == 0:
            dtype_name = str(input_dtypes).lower()
    if dtype_name in ("float16", "fp16", "torch.float16", "half"):
        return array.astype(np.float16)
    if dtype_name in ("bfloat16", "bf16", "torch.bfloat16"):
        return array.astype(_numpy_bfloat16())
    return array


def _pack_fp4_to_uint8(ele):
    """Pack logical FP4 elements into the device-side uint8 representation."""
    if not isinstance(ele, np.ndarray) or "float4" not in str(ele.dtype):
        return ele
    if ele.shape[-1] % 2:
        raise ValueError("FP4 output requires the last dim of x to be even")
    raw = ele.view(np.uint8) & 0x0F
    pairs = raw.reshape(raw.shape[:-1] + (-1, 2))
    packed = (
        pairs[..., 0].astype(np.uint16) | (pairs[..., 1].astype(np.uint16) << 4)
    ).astype(np.uint8)
    return packed


def aclnn_dynamic_dual_level_mx_quant_golden(
    x,
    smoothScaleOptional=None,
    roundModeOptional="rint",
    level0BlockSize=512,
    level1BlockSize=32,
    yOut=None,
    level0ScaleOut=None,
    level1ScaleOut=None,
    **kwargs,
):
    """Golden for aclnnDynamicDualLevelMxQuant (GetWorkspaceSize minus workspace)."""
    x_np = _restore_promoted_input(_to_numpy(x), kwargs, 0)
    smooth_np = _restore_promoted_input(_to_numpy(smoothScaleOptional), kwargs, 1)
    return dynamic_dual_level_mx_quant_golden(
        x_np,
        smooth_np,
        round_mode=roundModeOptional if roundModeOptional else "rint",
        level0_block_size=int(level0BlockSize),
        level1_block_size=int(level1BlockSize),
        scale_alg=0,
        dst_type_max=0.0,
        **kwargs,
    )


def aclnn_dynamic_dual_level_mx_quant_v2_golden(
    x,
    smoothScaleOptional=None,
    roundModeOptional="rint",
    level0BlockSize=512,
    level1BlockSize=32,
    scaleAlg=0,
    dstTypeMax=0.0,
    yOut=None,
    level0ScaleOut=None,
    level1ScaleOut=None,
    **kwargs,
):
    """Golden for aclnnDynamicDualLevelMxQuantV2 (GetWorkspaceSize minus workspace)."""
    x_np = _restore_promoted_input(_to_numpy(x), kwargs, 0)
    smooth_np = _restore_promoted_input(_to_numpy(smoothScaleOptional), kwargs, 1)
    return dynamic_dual_level_mx_quant_golden(
        x_np,
        smooth_np,
        round_mode=roundModeOptional if roundModeOptional else "rint",
        level0_block_size=int(level0BlockSize),
        level1_block_size=int(level1BlockSize),
        scale_alg=int(scaleAlg) if scaleAlg is not None else 0,
        dst_type_max=float(dstTypeMax) if dstTypeMax is not None else 0.0,
        **kwargs,
    )


def dynamic_dual_level_mx_quant_e2e_golden(
    x,
    smooth_scale=None,
    *,
    round_mode="rint",
    level0_block_size=512,
    level1_block_size=32,
    scale_alg=0,
    dst_type_max=0.0,
    **kwargs,
):
    """E2E golden for cann_ops_nn.dynamic_dual_level_mx_quant (torch extension)."""
    x_np = _restore_promoted_input(_to_numpy(x), kwargs, 0)
    smooth_np = _restore_promoted_input(_to_numpy(smooth_scale), kwargs, 1)
    y, level0_scale, level1_scale = dynamic_dual_level_mx_quant_golden(
        x_np,
        smooth_np,
        round_mode=round_mode or "rint",
        level0_block_size=int(level0_block_size),
        level1_block_size=int(level1_block_size),
        scale_alg=0 if scale_alg is None else int(scale_alg),
        dst_type_max=0.0 if dst_type_max is None else float(dst_type_max),
        **kwargs,
    )
    return [
        np.ascontiguousarray(y),
        np.ascontiguousarray(level0_scale),
        np.ascontiguousarray(level1_scale),
    ]


class DynamicDualLevelMxQuantKernelSpec:
    """Kernel / GEIR path (numpy inputs)."""

    def golden(
        x,
        smooth_scale=None,
        *,
        round_mode="rint",
        level0_block_size=512,
        level1_block_size=32,
        scale_alg=0,
        dst_type_max=0.0,
        **kwargs,
    ):
        return dynamic_dual_level_mx_quant_golden(
            x,
            smooth_scale,
            round_mode=round_mode,
            level0_block_size=level0_block_size,
            level1_block_size=level1_block_size,
            scale_alg=scale_alg,
            dst_type_max=dst_type_max,
            **kwargs,
        )


class DynamicDualLevelMxQuantAclnnSpec:
    """aclnnDynamicDualLevelMxQuant V1 path."""

    def golden(
        x,
        smoothScaleOptional=None,
        roundModeOptional="rint",
        level0BlockSize=512,
        level1BlockSize=32,
        yOut=None,
        level0ScaleOut=None,
        level1ScaleOut=None,
        **kwargs,
    ):
        return aclnn_dynamic_dual_level_mx_quant_golden(
            x,
            smoothScaleOptional,
            roundModeOptional,
            level0BlockSize,
            level1BlockSize,
            yOut,
            level0ScaleOut,
            level1ScaleOut,
            **kwargs,
        )


class DynamicDualLevelMxQuantAclnnV2Spec:
    """aclnnDynamicDualLevelMxQuantV2 path."""

    def golden(
        x,
        smoothScaleOptional=None,
        roundModeOptional="rint",
        level0BlockSize=512,
        level1BlockSize=32,
        scaleAlg=0,
        dstTypeMax=0.0,
        yOut=None,
        level0ScaleOut=None,
        level1ScaleOut=None,
        **kwargs,
    ):
        return aclnn_dynamic_dual_level_mx_quant_v2_golden(
            x,
            smoothScaleOptional,
            roundModeOptional,
            level0BlockSize,
            level1BlockSize,
            scaleAlg,
            dstTypeMax,
            yOut,
            level0ScaleOut,
            level1ScaleOut,
            **kwargs,
        )


class DynamicDualLevelMxQuantE2ESpec:
    """E2E path via cann_ops_nn / torch.ops.cann_ops_nn (torch.Tensor inputs)."""

    def golden(
        x,
        smooth_scale=None,
        *,
        round_mode="rint",
        level0_block_size=512,
        level1_block_size=32,
        scale_alg=0,
        dst_type_max=0.0,
        **kwargs,
    ):
        return dynamic_dual_level_mx_quant_e2e_golden(
            x,
            smooth_scale,
            round_mode=round_mode,
            level0_block_size=level0_block_size,
            level1_block_size=level1_block_size,
            scale_alg=scale_alg,
            dst_type_max=dst_type_max,
            **kwargs,
        )
