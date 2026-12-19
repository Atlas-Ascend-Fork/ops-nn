# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Self-contained references for the Ascend 950 RmsNormDynamicMxQuant interfaces.

Adapted from MyTestCase/Rms_norm_dynamicMXQuant/golden/current and golden/ttk.
The MX rounding logic follows golden/historical_0825/golden.py.
No TTK, torch_npu, or top-level torch module is imported here.

The native/ACLNN CPU references preserve FP32 normalization intermediates and
the cast back to the original x dtype before MX quantization. Gamma and beta
keep their own input precision. The independent Torch third_party reference
(TorchIndependentReference) runs end-to-end on CUDA/XPU devices in FP32 natural
precision (with a CPU FP64 fallback) using a separate table-search MX encoder.

Supports both --golden-mode Enable and Promote (triggered automatically by
--compare cross_check). Under Promote mode, original x storage dtype is
recovered from kwargs metadata when supplied, or inferred from exact FP16/BF16
representability without raising ValueError.
"""

import numpy as np
from en_dtypes import float4_e1m2, float4_e2m1, float8_e8m0
from ml_dtypes import bfloat16, float8_e4m3fn, float8_e5m2

__spec__ = {
    "rms_norm_dynamic_mx_quant": "RmsNormDynamicMxQuantTestSpec",
    "aclnnRmsNormDynamicMxQuant": "AclnnRmsNormDynamicMxQuantTestSpec",
}

_FORMATS = {
    35: (float8_e5m2, 15, 2, -14, 57344.0),
    36: (float8_e4m3fn, 8, 3, -6, 448.0),
    40: (float4_e2m1, 2, 1, 0, 6.0),
    41: (float4_e1m2, 0, 2, 0, 1.75),
}
_TORCH_FORMATS = {
    35: (float8_e5m2, 2, 15, 15, 57344.0, 123, 128),
    36: (float8_e4m3fn, 3, 7, 8, 448.0, 126, 128),
    40: (float4_e2m1, 1, 1, 2, 6.0, 7, 8),
    41: (float4_e1m2, 2, 1, 0, 1.75, 7, 8),
}
_BLOCK_SIZE = 32
# Bound temporary FP32/FP64 storage; result arrays still have their full size.
_CHUNK_ELEMENTS = 1 << 20
_DTYPE_PROBE_LIMIT = 65536
_UNSET = object()


def _to_numpy(value):
    if value is None or isinstance(value, np.ndarray):
        return value
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if str(value.dtype) == "torch.bfloat16":
            import torch

            # Preserve the original BF16 storage without allocating a full
            # FP32 temporary (the unchanged large cases contain billions of
            # elements). NumPy and Torch use the same 16-bit BF16 encoding.
            return value.view(torch.int16).numpy().view(bfloat16)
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
            # Slice leading dimensions first so large strided tensors are never
            # copied in full just to probe dtype representability.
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


def _storage_dtype(x, gamma, beta, metadata):
    """Recover original x storage dtype (fp16/bf16) even under TTK Promote mode.

    Accepts NumPy arrays or PyTorch tensors (CPU or device) without copying
    full device tensors back to host.
    """
    x_dtype = _array_dtype(x)
    if x_dtype.name in ("float16", "bfloat16"):
        return x_dtype
    if metadata:
        for key in ("original_input_dtypes", "original_tensor_dtypes", "tensor_dtypes"):
            dtypes = metadata.get(key)
            if dtypes:
                first = dtypes.get("x") if isinstance(dtypes, dict) else dtypes[0]
                if isinstance(first, (list, tuple)) and first:
                    first = first[0]
                if first is not None:
                    recovered = _dtype_from_name(first)
                    if recovered.name in ("float16", "bfloat16"):
                        return recovered
    if x_dtype != np.float32:
        raise ValueError(
            f"Unsupported x storage dtype: {x_dtype}; expected float16 or bfloat16."
        )
    if _tensor_size(x) == 0:
        return x_dtype

    # Upstream TTK Promote lifts fp16/bf16 -> fp32 without injecting original_*_dtypes.
    # Evaluate x independently first; gamma/beta may legitimately be native float32
    # and must never veto x's 16-bit representability.
    x_sample = _probe_fp32_sample(x)
    x_bf16, x_has_finite = _exact_16bit_match(x_sample, bfloat16)
    x_fp16, _ = (
        _exact_16bit_match(x_sample, np.float16) if x_has_finite else (False, False)
    )
    if x_has_finite:
        if x_bf16 and not x_fp16:
            return np.dtype(bfloat16)
        if x_fp16 and not x_bf16:
            return np.dtype(np.float16)
        if not x_bf16 and not x_fp16:
            raise ValueError(
                "Promoted float32 x is not representable in float16 or bfloat16; "
                "pass original_input_dtypes/original_tensor_dtypes or use --golden-mode Enable."
            )

    evidence_samples = [x_sample] if x_has_finite else []
    for arr in (gamma, beta):
        if arr is None or _array_dtype(arr) != np.float32 or _tensor_size(arr) == 0:
            continue
        sample = _probe_fp32_sample(arr)
        s_bf16, has_finite = _exact_16bit_match(sample, bfloat16)
        if not has_finite:
            continue
        s_fp16, _ = _exact_16bit_match(sample, np.float16)
        if not s_bf16 and not s_fp16:
            # Native float32 gamma/beta is valid; ignore instead of poisoning x.
            continue
        if s_bf16 and not s_fp16:
            return np.dtype(bfloat16)
        if s_fp16 and not s_bf16:
            return np.dtype(np.float16)
        evidence_samples.append(sample)

    if evidence_samples and (
        _distinct_bf16_low_mantissa_count(evidence_samples)
        >= _MIN_DISTINCT_BF16_LOW_MANTISSA
    ):
        return np.dtype(bfloat16)

    if not any(_has_finite_nonzero(arr) for arr in (x, beta)):
        # When x and beta contain only {0, +-inf, nan}, normalized output stays
        # strictly in {0, +-inf, nan}, so fp16/bf16/fp32 storage casts are
        # mathematically identical.
        return x_dtype

    raise ValueError(
        "Cannot uniquely recover original float16/bfloat16 storage dtype from promoted "
        "float32 x without metadata (ambiguous constant, power-of-two, or non-finite "
        "values). Pass original_input_dtypes/original_tensor_dtypes or run with "
        "--golden-mode Enable / --golden-mode XPU."
    )


def _round_mantissa(value, mode):
    if mode == "rint":
        return np.rint(value)
    if mode == "floor":
        return np.floor(value)
    if mode == "round":
        return np.copysign(np.floor(np.abs(value) + np.float32(0.5)), value)
    raise ValueError(f"Unsupported round_mode: {mode!r}")


def _power_of_two(exponent):
    # MX exponents are integers. ldexp gives exact binary scaling; FP32 exp2
    # can return 2**127 + 1 ULP and move an FP4 half-way value across its tie.
    finite = np.isfinite(exponent)
    shifts = np.where(finite, exponent, 0).astype(np.int32)
    powers = np.ldexp(np.ones_like(exponent, dtype=np.float32), shifts)
    return np.where(finite, powers, np.float32(np.nan))


def _mx_quantize(value, dst_type, scale_alg, round_mode):
    """Quantize rows; return semantic element and E8M0 arrays, not uint8 values.

    The minimum E8M0 scale is 2**-127. Unused scale bytes are padded with zero.
    """
    dtype, emax, mantissa_bits, min_exp, max_value = _FORMATS[int(dst_type)]
    shape = value.shape
    length = shape[-1]
    block_count = (length + _BLOCK_SIZE - 1) // _BLOCK_SIZE
    scale_shape = shape[:-1] + ((block_count + 1) // 2, 2)
    if value.size == 0:
        return np.empty(shape, dtype=dtype), np.empty(scale_shape, dtype=float8_e8m0)

    source = value.astype(np.float32)
    # Both FP16 and BF16 source subnormals survive widening before scaling.
    # The shared-scale multiply can make them representable FP8 values.
    if length % _BLOCK_SIZE:
        pad = [(0, 0)] * source.ndim
        pad[-1] = (0, block_count * _BLOCK_SIZE - length)
        source = np.pad(source, pad)
    blocks = source.reshape(shape[:-1] + (block_count, _BLOCK_SIZE))
    maximum = np.max(np.abs(blocks), axis=-1, keepdims=True)
    use_ocp = int(scale_alg) == 0 or int(dst_type) in (40, 41)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        if use_ocp:
            exponent = np.floor(np.log2(maximum)) - np.float32(emax)
        else:
            # Round the FP32 scale's exponent upwards, matching scale_alg=1.
            raw = np.ascontiguousarray(maximum / np.float32(max_value)).view(np.uint32)
            biased = ((raw >> 23) & 255).astype(np.int16)
            mantissa = raw & np.uint32(0x007FFFFF)
            increment = ((biased > 0) & (biased < 254) & (mantissa > 0)) | (
                (biased == 0) & (mantissa > (1 << 22))
            )
            exponent = (biased + increment.astype(np.int16) - 127).astype(np.float32)
            exponent = np.where(maximum == 0, -np.inf, exponent)

        exponent = np.where(exponent > 127, np.nan, np.maximum(exponent, -127))
        scaled = blocks / _power_of_two(exponent)
        private_exp = np.maximum(
            np.floor(np.log2(np.abs(scaled) + (scaled == 0))), min_exp
        )
        unit = _power_of_two(private_exp - np.float32(mantissa_bits))
        rounded = _round_mantissa(scaled / unit, round_mode) * unit
        rounded = np.clip(rounded, -max_value, max_value)
        # The public boundary contract specifies positive zero for NaN data.
        rounded = np.where(np.isnan(rounded), np.float32(0), rounded)
        elements = rounded.reshape(shape[:-1] + (block_count * _BLOCK_SIZE,))[
            ..., :length
        ]
        elements = elements.astype(dtype)

        codes = np.where(np.isfinite(exponent), exponent + 127, 255)
        scale_bytes = np.zeros(
            shape[:-1] + (2 * ((block_count + 1) // 2),), dtype=np.uint8
        )
        scale_bytes[..., :block_count] = codes[..., 0].astype(np.uint8)
        scales = scale_bytes.reshape(scale_shape).view(float8_e8m0)
    return elements, scales


def _reference(
    x,
    gamma,
    beta,
    epsilon,
    scale_alg,
    round_mode,
    dst_type,
    output_rstd,
    metadata=None,
):
    x = _to_numpy(x)
    gamma = _to_numpy(gamma)
    beta = _to_numpy(beta)
    storage_dtype = _storage_dtype(x, gamma, beta, metadata)
    length = x.shape[-1]
    dtype = _FORMATS[int(dst_type)][0]
    scale_shape = x.shape[:-1] + (((length + 63) // 64), 2)
    y = np.empty(x.shape, dtype=dtype)
    scales = np.empty(scale_shape, dtype=float8_e8m0)
    # Return y, mxscale, rstd in interface order. None excludes the disabled
    # rstd placeholder from comparison; an enabled empty reduction yields NaN.
    rstd = np.empty(x.shape[:-1] + (1,), dtype=np.float32) if output_rstd else None
    if length == 0:
        if rstd is not None:
            rstd.fill(np.nan)
        return y, scales, rstd
    if x.size == 0:
        return y, scales, rstd

    rows = x.size // length
    x_rows = x.reshape(rows, length)
    y_rows = y.reshape(rows, length)
    scale_rows = scales.reshape(rows, -1)
    rstd_rows = rstd.reshape(rows, 1) if rstd is not None else None
    rows_per_chunk = max(1, _CHUNK_ELEMENTS // length)
    # None only permits generation of a reference for the explicit NULL API
    # rejection case. It does not change the product's roundMode validation.
    effective_round_mode = "rint" if round_mode is None else round_mode

    gamma_f = gamma.astype(np.float32)
    beta_f = beta.astype(np.float32) if beta is not None else None

    for start in range(0, rows, rows_per_chunk):
        stop = min(rows, start + rows_per_chunk)
        values = x_rows[start:stop].astype(np.float32)
        with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
            variance = np.mean(
                values * values, axis=-1, keepdims=True, dtype=np.float32
            )
            inv_np = np.reciprocal(np.sqrt(variance + np.float32(epsilon)))
            normalized_np = (values * inv_np) * gamma_f
            if beta_f is not None:
                normalized_np = normalized_np + beta_f
            normalized_np = normalized_np.astype(storage_dtype)
        quantized, mxscale = _mx_quantize(
            normalized_np, dst_type, scale_alg, effective_round_mode
        )
        y_rows[start:stop] = quantized
        scale_rows[start:stop] = mxscale.reshape(stop - start, -1)
        if rstd_rows is not None:
            rstd_rows[start:stop] = inv_np
    return y, scales, rstd


def _torch_mx_quantize_device(value, dst_type, scale_alg, round_mode):
    """Device-side FP32 PyTorch MX quantizer; returns uint8 tensors on value.device."""
    import torch

    _, mantissa_bits, bias, emax, max_value, max_code, sign_code = _TORCH_FORMATS[
        int(dst_type)
    ]
    device = value.device
    shape = tuple(value.shape)
    length = shape[-1]
    blocks = (length + 31) // 32
    scale_shape = shape[:-1] + ((blocks + 1) // 2, 2)
    if value.numel() == 0:
        return (
            torch.empty(shape, dtype=torch.uint8, device=device),
            torch.empty(scale_shape, dtype=torch.uint8, device=device),
        )

    source = value.to(torch.float32)
    if length % 32:
        source = torch.nn.functional.pad(source, (0, blocks * 32 - length))
    source = source.reshape(shape[:-1] + (blocks, 32))
    maximum = source.abs().amax(dim=-1, keepdim=True)
    ocp = int(scale_alg) == 0 or int(dst_type) in (40, 41)
    if ocp:
        _, exp_int = torch.frexp(maximum)
        raw_exp = exp_int.to(torch.int32) - 1 - emax
        is_zero = maximum == 0
    else:
        factor = maximum / float(max_value)
        mantissa, exp_int = torch.frexp(factor)
        raw_exp = exp_int.to(torch.int32) - (mantissa == 0.5).to(torch.int32)
        is_zero = factor == 0

    invalid = maximum.isinf() | maximum.isnan() | (~is_zero & (raw_exp > 127))
    safe_exp = torch.where(is_zero | invalid, torch.full_like(raw_exp, -127), raw_exp)
    safe_exp = safe_exp.clamp(min=-127, max=127)

    # Exact power-of-two scaling via ldexp avoids FP32 exp2 ULP drift and keeps
    # minimum E8M0 code 0 (2^-127) exact without subnormal intermediate flush.
    scaled = torch.ldexp(source, -safe_exp)
    scaled = torch.where(invalid, torch.full_like(scaled, float("nan")), scaled)

    codes = torch.arange(max_code + 1, dtype=torch.int64, device=device)
    code_exp = codes >> mantissa_bits
    code_mant = codes & ((1 << mantissa_bits) - 1)
    # All finite positive FP8/FP4 levels and their midpoints are exact in FP32.
    levels = torch.where(
        code_exp == 0,
        code_mant.to(torch.float32) * float(2.0 ** (1 - bias - mantissa_bits)),
        (1.0 + code_mant.to(torch.float32) / float(1 << mantissa_bits))
        * torch.ldexp(
            torch.ones_like(code_exp, dtype=torch.float32),
            (code_exp - bias).to(torch.int32),
        ),
    )
    magnitude = scaled.abs().contiguous()
    if round_mode in ("rint", "round"):
        midpoints = (levels[:-1] + levels[1:]) * 0.5
        indices = torch.bucketize(magnitude, midpoints, right=(round_mode == "round"))
        if round_mode == "rint":
            safe = indices.clamp(max=midpoints.numel() - 1)
            ties = (indices < midpoints.numel()) & (magnitude == midpoints[safe])
            indices = indices + (ties & ((indices & 1) != 0)).to(torch.int64)
    elif round_mode == "floor":
        lower = (torch.bucketize(magnitude, levels, right=True) - 1).clamp(0, max_code)
        upper = torch.bucketize(magnitude, levels, right=False).clamp(0, max_code)
        indices = torch.where(torch.signbit(scaled), upper, lower)
    else:
        raise ValueError(f"Unsupported round mode: {round_mode}")

    raw = indices.to(torch.uint8) | (torch.signbit(scaled).to(torch.uint8) * sign_code)
    raw = torch.where(scaled.isnan(), torch.zeros_like(raw), raw)
    raw = raw.reshape(shape[:-1] + (blocks * 32,))[..., :length].contiguous()

    scale_codes = (
        torch.where(invalid, torch.full_like(safe_exp, 255), safe_exp + 127)
        .to(torch.uint8)
        .squeeze(-1)
    )
    scales = torch.zeros(
        shape[:-1] + (2 * ((blocks + 1) // 2),), dtype=torch.uint8, device=device
    )
    scales[..., :blocks] = scale_codes
    return raw, scales.reshape(scale_shape)


def torch_mx_quantize(value, dst_type, scale_alg, round_mode):
    """Independent Torch table-search MX encoder (device FP32 or CPU FP64)."""
    import torch

    dtype, mantissa_bits, bias, emax, max_value, max_code, sign_code = _TORCH_FORMATS[
        int(dst_type)
    ]
    if isinstance(value, torch.Tensor) and value.device.type != "cpu":
        raw, scales = _torch_mx_quantize_device(value, dst_type, scale_alg, round_mode)
        return (
            raw.detach().cpu().numpy().view(dtype),
            scales.detach().cpu().numpy().view(float8_e8m0),
        )
    shape = value.shape
    length = shape[-1]
    blocks = (length + 31) // 32
    scale_shape = shape[:-1] + ((blocks + 1) // 2, 2)
    if value.size == 0:
        return np.empty(shape, dtype=dtype), np.empty(scale_shape, dtype=float8_e8m0)
    source = torch.from_numpy(value.astype(np.float64))
    # Preserve source subnormals through widening and shared scaling.
    if length % 32:
        source = torch.nn.functional.pad(source, (0, blocks * 32 - length))
    source = source.reshape(shape[:-1] + (blocks, 32))
    maximum = source.abs().amax(dim=-1, keepdim=True)
    ocp = int(scale_alg) == 0 or int(dst_type) in (40, 41)
    if ocp:
        mantissa, exponent = torch.frexp(maximum)
        exponent = exponent.to(torch.float64) - 1 - emax
        exponent = torch.where(maximum == 0, -torch.inf, exponent)
    else:
        # The scale is defined in FP32; frexp determines its ceil-log2
        # independently of the NumPy encoder's bit-field implementation.
        factor = maximum.to(torch.float32) / max_value
        mantissa, exponent = torch.frexp(factor)
        exponent = exponent.to(torch.float64) - (mantissa == 0.5).to(torch.float64)
        exponent = torch.where(factor == 0, -torch.inf, exponent)
    exponent = torch.maximum(exponent, torch.tensor(-127.0, dtype=torch.float64))
    exponent = torch.where(
        (maximum.isinf() | maximum.isnan() | (exponent > 127)), torch.nan, exponent
    )
    scaled = source / torch.exp2(exponent)
    codes = torch.arange(max_code + 1, dtype=torch.int64)
    raw_exp = codes >> mantissa_bits
    raw_mantissa = codes & ((1 << mantissa_bits) - 1)
    levels = torch.where(
        raw_exp == 0,
        raw_mantissa.to(torch.float64) * (2.0 ** (1 - bias - mantissa_bits)),
        (1 + raw_mantissa.to(torch.float64) / (1 << mantissa_bits))
        * torch.exp2(raw_exp.to(torch.float64) - bias),
    )
    magnitude = scaled.abs().contiguous()
    if round_mode in ("rint", "round"):
        midpoints = (levels[:-1] + levels[1:]) * 0.5
        indices = torch.bucketize(magnitude, midpoints, right=round_mode == "round")
        if round_mode == "rint":
            safe = indices.clamp(max=midpoints.numel() - 1)
            ties = (indices < midpoints.numel()) & (magnitude == midpoints[safe])
            indices = indices + (ties & ((indices & 1) != 0)).to(torch.int64)
    elif round_mode == "floor":
        lower = (torch.bucketize(magnitude, levels, right=True) - 1).clamp(0, max_code)
        upper = torch.bucketize(magnitude, levels, right=False).clamp(0, max_code)
        indices = torch.where(torch.signbit(scaled), upper, lower)
    else:
        raise ValueError(f"Unsupported round mode: {round_mode}")
    raw = indices.to(torch.uint8) | (torch.signbit(scaled).to(torch.uint8) * sign_code)
    raw = torch.where(scaled.isnan(), torch.zeros_like(raw), raw)
    y = (
        raw.reshape(shape[:-1] + (blocks * 32,))[..., :length]
        .contiguous()
        .numpy()
        .view(dtype)
    )
    scale_codes = (
        torch.where(exponent.isfinite(), exponent + 127, 255)
        .to(torch.uint8)
        .squeeze(-1)
    )
    scales = torch.zeros(shape[:-1] + (2 * ((blocks + 1) // 2),), dtype=torch.uint8)
    scales[..., :blocks] = scale_codes
    return y, scales.reshape(scale_shape).numpy().view(float8_e8m0)


class TorchIndependentReference:
    """Device-native FP32 (CUDA) or CPU FP64 Torch RMS/affine + table MX encoder."""

    def _run_on_device(
        self,
        x,
        gamma,
        beta,
        epsilon,
        scale_alg,
        round_mode,
        dst_type,
        output_rstd,
        storage_dtype=None,
    ):
        import torch

        device = x.device
        if storage_dtype is None:
            storage_dtype = x.dtype
        elem_dtype = _TORCH_FORMATS[int(dst_type)][0]
        shape = tuple(x.shape)
        n = shape[-1]
        scale_shape = shape[:-1] + ((n + 63) // 64, 2)
        y = np.empty(shape, dtype=elem_dtype)
        scales = np.empty(scale_shape, dtype=float8_e8m0)
        rstd = np.empty(shape[:-1] + (1,), dtype=np.float32) if output_rstd else None
        if n == 0:
            if rstd is not None:
                rstd.fill(np.nan)
            return y, scales, rstd
        if x.numel() == 0:
            return y, scales, rstd

        effective_round_mode = "rint" if round_mode is None else round_mode
        x_rows = x.reshape(-1, n)
        gt = (
            gamma.to(device=device, dtype=torch.float32)
            if isinstance(gamma, torch.Tensor)
            else torch.as_tensor(np.asarray(gamma), dtype=torch.float32, device=device)
        )
        bt = None
        if beta is not None:
            bt = (
                beta.to(device=device, dtype=torch.float32)
                if isinstance(beta, torch.Tensor)
                else torch.as_tensor(
                    np.asarray(beta), dtype=torch.float32, device=device
                )
            )
        y_rows = y.reshape(-1, n)
        s_rows = scales.reshape(-1, 2 * ((n + 63) // 64))
        r_rows = None if rstd is None else rstd.reshape(-1, 1)
        step = max(1, (1 << 20) // n)
        for begin in range(0, x_rows.shape[0], step):
            stop = min(begin + step, x_rows.shape[0])
            values = x_rows[begin:stop].to(torch.float32)
            inv = torch.rsqrt(
                torch.mean(values * values, dim=-1, keepdim=True) + float(epsilon)
            )
            norm = (values * inv) * gt
            if bt is not None:
                norm = norm + bt
            normalized = norm.to(storage_dtype).to(torch.float32)
            raw_dev, scales_dev = _torch_mx_quantize_device(
                normalized, dst_type, scale_alg, effective_round_mode
            )
            y_rows[begin:stop] = raw_dev.detach().cpu().numpy().view(elem_dtype)
            s_rows[begin:stop] = (
                scales_dev.detach()
                .cpu()
                .numpy()
                .view(float8_e8m0)
                .reshape(stop - begin, -1)
            )
            if r_rows is not None:
                r_rows[begin:stop] = inv.detach().cpu().numpy().astype(np.float32)
        return y, scales, rstd

    def __call__(
        self,
        x,
        gamma,
        beta=None,
        *,
        epsilon=1e-6,
        scale_alg=0,
        round_mode="rint",
        dst_type=40,
        output_rstd=False,
        scaleAlg=_UNSET,
        roundMode=_UNSET,
        dstType=_UNSET,
        outputRstd=_UNSET,
        **kwargs,
    ):
        import torch

        if scaleAlg is not _UNSET:
            scale_alg = scaleAlg
        if roundMode is not _UNSET:
            round_mode = roundMode
        if dstType is not _UNSET:
            dst_type = dstType
        if outputRstd is not _UNSET:
            output_rstd = outputRstd

        recovered_dtype = _storage_dtype(x, gamma, beta, kwargs)
        if isinstance(x, torch.Tensor) and x.device.type != "cpu":
            if recovered_dtype.name == "float16":
                torch_storage_dtype = torch.float16
            elif recovered_dtype.name == "bfloat16":
                torch_storage_dtype = torch.bfloat16
            else:
                torch_storage_dtype = torch.float32
            return self._run_on_device(
                x,
                gamma,
                beta,
                epsilon,
                scale_alg,
                round_mode,
                dst_type,
                output_rstd,
                storage_dtype=torch_storage_dtype,
            )

        storage_dtype = (
            recovered_dtype
            if recovered_dtype.name in ("float16", "bfloat16")
            else np.dtype(np.float32)
        )

        def tensor64(value):
            if isinstance(value, torch.Tensor):
                return value.detach().cpu().to(torch.float64)
            return torch.from_numpy(np.asarray(value).astype(np.float64))

        shape = tuple(x.shape)
        n = shape[-1]
        y = np.empty(shape, _TORCH_FORMATS[int(dst_type)][0])
        scales = np.empty(shape[:-1] + ((n + 63) // 64, 2), float8_e8m0)
        rstd = np.empty(shape[:-1] + (1,), np.float32) if output_rstd else None
        if n == 0:
            if rstd is not None:
                rstd.fill(np.nan)
            return y, scales, rstd
        if y.size == 0:
            return y, scales, rstd
        x_rows = (
            x.detach().cpu().reshape(-1, n)
            if isinstance(x, torch.Tensor)
            else np.asarray(x).reshape(-1, n)
        )
        gt = tensor64(gamma)
        bt = None if beta is None else tensor64(beta)
        y_rows, s_rows = y.reshape(-1, n), scales.reshape(-1, 2 * ((n + 63) // 64))
        r_rows = None if rstd is None else rstd.reshape(-1, 1)
        step = max(1, (1 << 20) // n)
        for begin in range(0, x_rows.shape[0], step):
            stop = min(begin + step, x_rows.shape[0])
            values = tensor64(x_rows[begin:stop])
            inv = torch.rsqrt(
                torch.mean(values * values, dim=-1, keepdim=True) + float(epsilon)
            )
            norm = (values * inv) * gt
            if bt is not None:
                norm = norm + bt
            # This is a storage cast, not a shared normalization or encoder.
            normalized = norm.numpy().astype(storage_dtype)
            yy, ss = torch_mx_quantize(
                normalized, dst_type, scale_alg, round_mode or "rint"
            )
            y_rows[begin:stop] = yy
            s_rows[begin:stop] = ss.reshape(stop - begin, -1)
            if r_rows is not None:
                r_rows[begin:stop] = inv.numpy().astype(np.float32)
        return y, scales, rstd


def rms_norm_dynamic_mx_quant_golden(
    x,
    gamma,
    beta=None,
    epsilon=1e-6,
    scale_alg=0,
    round_mode="rint",
    dst_type=40,
    output_rstd=False,
    **kwargs,
):
    return _reference(
        x,
        gamma,
        beta,
        epsilon,
        scale_alg,
        round_mode,
        dst_type,
        output_rstd,
        metadata=kwargs,
    )


def aclnn_rms_norm_dynamic_mx_quant_golden(
    x,
    gamma,
    beta,
    epsilon,
    scale_alg,
    round_mode,
    dst_type,
    output_rstd,
    y_out=None,
    mxscale_out=None,
    rstd_out=None,
    **kwargs,
):
    # Positional order follows GetWorkspaceSize, with pure output tensors skipped
    # by TTK. Names use TTK's snake_case attribute convention.
    return _reference(
        x,
        gamma,
        beta,
        epsilon,
        scale_alg,
        round_mode,
        dst_type,
        output_rstd,
        metadata=kwargs,
    )


class RmsNormDynamicMxQuantTestSpec:
    golden = staticmethod(rms_norm_dynamic_mx_quant_golden)
    third_party = {"torch": TorchIndependentReference}
    # Keep stat_rel_err on Kernel and ACLNN until upstream cann/ops-test-kit#626
    # stops overwriting input slot 0 dtype metadata in Promote mode (unlike
    # AddRmsNormDynamicMxQuant, this op has no un-promoted x_out pure output, so
    # constant/power-of-two cases hit intentional _storage_dtype fail-fast).
    tolerance = {
        "float4_e2m1": {"standard": "binary_equal"},
        "float4_e1m2": {"standard": "binary_equal"},
        "float8_e8m0": {"standard": "binary_equal"},
        "float8_e4m3fn": {"standard": "stat_rel_err"},
        "float8_e5m2": {"standard": "stat_rel_err"},
        "float32": {"standard": "stat_rel_err"},
    }


class AclnnRmsNormDynamicMxQuantTestSpec(RmsNormDynamicMxQuantTestSpec):
    golden = staticmethod(aclnn_rms_norm_dynamic_mx_quant_golden)
