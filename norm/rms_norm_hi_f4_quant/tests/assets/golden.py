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
"""Self-contained references for Ascend 960 RmsNormHiF4Quant interfaces.

No TTK, torch_npu, or top-level torch module is imported here.

The native/ACLNN CPU reference follows the Ascend 960 kernel path:
1. RMSNorm in FP32 (preserving FP64 on regular rows under TTK Promote mode while
   falling back to FP32 overflow/underflow boundary semantics per row).
2. Store cast of normalized y back to the original x storage dtype (FP16/BF16),
   followed by HiF4 3-level hierarchical block quantization (Block=64, Sub=8,
   Micro=4) in BF16 with E6M2 SAT+RINT scale encoding and S1P2 (float4_e1m2)
   output.
3. Follows the operator contract requiring the reduction dimension to be a
   multiple of 64 (or 0 for reduce-empty, filling rstd with QuietNaN).
"""

import numpy as np

__golden__ = {
    "kernel": {"rms_norm_hi_f4_quant": "rms_norm_hi_f4_quant_golden"},
    "aclnn": {"aclnnRmsNormHiF4Quant": "aclnn_rms_norm_hi_f4_quant_golden"},
    "e2e": {
        "cann_ops_nn.rms_norm_hi_f4_quant": "torch_rms_norm_hi_f4_quant_golden",
        "torch.ops.cann_ops_nn.rms_norm_hi_f4_quant": "torch_rms_norm_hi_f4_quant_golden",
    },
}

__spec__ = {
    "rms_norm_hi_f4_quant": "RmsNormHiF4QuantTestSpec",
    "aclnnRmsNormHiF4Quant": "AclnnRmsNormHiF4QuantTestSpec",
    "cann_ops_nn.rms_norm_hi_f4_quant": "TorchRmsNormHiF4QuantTestSpec",
    "torch.ops.cann_ops_nn.rms_norm_hi_f4_quant": "TorchRmsNormHiF4QuantTestSpec",
}

HIF4_BLOCK_SIZE = 64
E6M2_REC_CONST = np.float32(146 / 1024)  # BF16(1/7) = 0x3E12
E6M2_MIN_VAL = np.float32(2.0**-48)
E6M2_OVERFLOW_BOUND = np.float32(1.625 * (2.0**15))
SCALE_ALG_THRESHOLDS = {
    0: (np.float32(4.0), np.float32(2.0)),  # mse_first
    1: (np.float32(3.75), np.float32(1.875)),  # unbiased
}


def _get_bfloat16():
    try:
        from ml_dtypes import bfloat16 as _bf16

        return _bf16
    except ImportError:
        return None


def _get_float4_e1m2():
    try:
        from en_dtypes import float4_e1m2 as _f4

        return _f4
    except ImportError:
        return None


def _bf16_dtype():
    bf16 = _get_bfloat16()
    return np.dtype(bf16) if bf16 is not None else np.dtype(np.float32)


def _encode_s1p2(f32_arr):
    """Encode BF16-rounded FP32 values to S1P2 (float4_e1m2); bit-exact fallback without en_dtypes."""
    f4 = _get_float4_e1m2()
    if f4 is not None:
        return f32_arr.astype(f4)
    arr = np.ascontiguousarray(f32_arr, dtype=np.float32)
    sign = ((arr.view(np.uint32) >> np.uint32(28)) & np.uint32(0x8)).astype(np.uint8)
    abs_v = np.abs(arr)
    q = np.rint(np.minimum(abs_v, np.float32(1.75)) * np.float32(4.0))
    mag = np.where(np.isnan(abs_v), np.uint8(0), q.astype(np.uint8))
    return sign | mag


def _to_numpy(value):
    if value is None or isinstance(value, np.ndarray):
        return value
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if str(value.dtype) == "torch.bfloat16":
            import torch

            bf16 = _get_bfloat16()
            if bf16 is not None:
                return value.view(torch.int16).numpy().view(bf16)
            return value.to(torch.float32).numpy()
        return value.numpy()
    return np.asarray(value)


def _dtype_from_name(name):
    bf16 = _get_bfloat16()
    if isinstance(name, np.dtype):
        return name
    if bf16 is not None and name is bf16:
        return np.dtype(bf16)
    if name is np.float16:
        return np.dtype(np.float16)
    if isinstance(name, type):
        return np.dtype(name)
    text = str(name).strip().removeprefix("torch.").lower()
    if text in ("bfloat16", "bf16"):
        return _bf16_dtype()
    if text in ("float16", "fp16", "half"):
        return np.dtype(np.float16)
    return np.dtype(text)


def _resolve_storage_dtype(x_np, metadata=None):
    bf16 = _get_bfloat16()
    storage_set = (
        (np.dtype(np.float16), np.dtype(bf16))
        if bf16 is not None
        else (np.dtype(np.float16),)
    )
    if x_np.dtype in storage_set:
        return x_np.dtype
    if isinstance(metadata, dict):
        sources = [metadata]
        nested = metadata.get("metadata")
        if isinstance(nested, dict):
            sources.append(nested)
        for src in sources:
            dtypes = src.get("input_dtypes")
            if dtypes and len(dtypes) >= 1 and dtypes[0] is not None:
                cand = _dtype_from_name(dtypes[0])
                if cand in storage_set:
                    return cand
    return _bf16_dtype()


def _round_bf16(values):
    bf16 = _get_bfloat16()
    if bf16 is not None:
        return values.astype(bf16).astype(np.float32)
    import torch

    return (
        torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))
        .to(torch.bfloat16)
        .to(torch.float32)
        .numpy()
    )


def _cast_storage(values, storage_dtype):
    """Cast to storage dtype; when ml_dtypes is absent, round BF16 via torch."""
    if storage_dtype == np.dtype(np.float16):
        return values.astype(np.float16)
    bf16 = _get_bfloat16()
    if bf16 is not None:
        return values.astype(bf16)
    return _round_bf16(values)


def _pack_e1m2_nibbles(y_e1m2):
    """Pack two logical float4_e1m2 elements per byte (low nibble first)."""
    bits = y_e1m2.view(np.uint8)
    packed = (bits[..., 0::2] & np.uint8(0x0F)) | (
        (bits[..., 1::2] & np.uint8(0x0F)) << np.uint8(4)
    )
    return packed.astype(np.uint8)


def _quantize_hif4(normalized, scale_alg):
    """Quantize normalized values (already in x storage dtype) to HiF4.

    Returns:
        y_e1m2: ndarray of float4_e1m2 with shape == normalized.shape
        scale_f32: ndarray of float32 (raw 4-byte HIFLOAT4_SCALE payload) with
            shape == normalized.shape[:-1] + (last // 64, 1)
    """
    scale_alg = int(scale_alg)
    if scale_alg not in SCALE_ALG_THRESHOLDS:
        raise ValueError(
            f"scale_alg must be 0 (mse_first) or 1 (unbiased), got {scale_alg}"
        )
    eb_threshold, ec_threshold = SCALE_ALG_THRESHOLDS[scale_alg]

    shape = normalized.shape
    last = shape[-1]
    if last % HIF4_BLOCK_SIZE != 0:
        raise ValueError(
            f"Last dimension must be a multiple of {HIF4_BLOCK_SIZE} for HiF4 output, got {last}"
        )
    lead = shape[:-1]
    n_blocks = last // HIF4_BLOCK_SIZE
    if last == 0 or normalized.size == 0:
        f4 = _get_float4_e1m2()
        return (
            np.empty(shape, dtype=f4 if f4 is not None else np.uint8),
            np.empty(lead + (n_blocks, 1), dtype=np.float32),
        )

    rows = int(np.prod(lead)) if lead else 1
    data_2d = normalized.reshape(rows, last)

    with np.errstate(all="ignore"):
        # Kernel casts FP16 -> BF16 (CAST_RINT) before HiF4 block quantization.
        groups = _round_bf16(data_2d).reshape(-1, 16, 4)
        max4 = np.max(np.abs(groups), axis=-1)
        max8 = max4.reshape(-1, 8, 2).max(axis=-1)

        # Ea uses BF16(1/7) = 0x3E12, followed by E6M2 SAT + CAST_RINT.
        sf = _round_bf16(max8.max(axis=-1, keepdims=True) * E6M2_REC_CONST)
        # E6M2 has no zero; SAT maps zero/underflow to 0x00 (2^-48) while preserving NaN.
        sf = np.maximum(sf, E6M2_MIN_VAL)
        valid = np.isfinite(sf) & (sf < E6M2_OVERFLOW_BOUND)
        safe_sf = np.where(valid, sf, np.float32(1.0))
        fraction, exponent = np.frexp(safe_sf)
        significand = np.rint(fraction * 8.0)
        ea = ((exponent - 1 + 48) * 4 + significand - 4).astype(np.uint8)
        ea[~valid] = np.uint8(0xFF)

        inv = _round_bf16(1.0 / np.ldexp(significand, exponent - 3))
        inv[~valid] = np.nan

        eb = _round_bf16(max8 * inv) >= eb_threshold
        coeff8 = np.repeat(np.where(eb, np.float32(0.5), np.float32(1.0)), 2, axis=1)
        ec = _round_bf16(_round_bf16(max4 * inv) * coeff8) >= ec_threshold
        coeff4 = np.where(ec, np.float32(0.5), np.float32(1.0))

        # Match kernel ComputeTmpScale + ComputeOut BF16 multiply order.
        tmp_scale = _round_bf16(_round_bf16(coeff4 * coeff8) * inv)
        y_valid = _encode_s1p2(_round_bf16(groups * tmp_scale[..., None])).reshape(
            shape
        )
    packed_scale = np.concatenate(
        (
            ea,
            np.packbits(eb, axis=1, bitorder="little"),
            np.packbits(ec, axis=1, bitorder="little"),
        ),
        axis=1,
    )
    scale_f32 = packed_scale.view(np.float32).reshape(lead + (n_blocks, 1))
    return y_valid, scale_f32


def _rms_norm_f32_boundary(x_np, gamma_np, beta_np, epsilon, storage_dtype):
    """Compute RMSNorm preserving FP64 in Promote mode with FP32 boundary fallback."""
    eps_f32 = np.float32(epsilon)
    shape = x_np.shape
    lead = shape[:-1]
    last = shape[-1]

    if last == 0:
        rstd = np.full(lead + (1,), np.nan, dtype=np.float32)
        return np.empty(shape, dtype=storage_dtype), rstd
    if x_np.size == 0:
        return (
            np.empty(shape, dtype=storage_dtype),
            np.empty(lead + (1,), dtype=np.float32),
        )

    promote = (
        x_np.dtype == np.float64
        or gamma_np.dtype == np.float64
        or (beta_np is not None and beta_np.dtype == np.float64)
    )

    with np.errstate(all="ignore"):
        x_f32 = x_np.astype(np.float32)
        g_f32 = gamma_np.astype(np.float32)
        b_f32 = None if beta_np is None else beta_np.astype(np.float32)

        var_f32 = np.mean(x_f32 * x_f32, axis=-1, keepdims=True, dtype=np.float32)
        denom_f32 = np.float32(var_f32 + eps_f32)
        denom_f32 = np.maximum(denom_f32, np.float32(0.0))
        rstd_f32 = np.where(
            np.isposinf(denom_f32),
            np.float32(0.0),
            np.where(
                denom_f32 == np.float32(0.0),
                np.float32(np.inf),
                np.float32(1.0) / np.sqrt(denom_f32),
            ),
        ).astype(np.float32)
        y_f32 = (x_f32 * rstd_f32) * g_f32
        if b_f32 is not None:
            y_f32 = y_f32 + b_f32

        if promote:
            x_f64 = x_np.astype(np.float64)
            g_f64 = gamma_np.astype(np.float64)
            b_f64 = None if beta_np is None else beta_np.astype(np.float64)
            denom_f64 = np.mean(x_f64 * x_f64, axis=-1, keepdims=True) + float(eps_f32)
            rstd_f64 = 1.0 / np.sqrt(denom_f64)
            y_f64 = (x_f64 * rstd_f64) * g_f64
            if b_f64 is not None:
                y_f64 = y_f64 + b_f64

            row_has_x_inf = np.isinf(x_f32).any(axis=-1, keepdims=True)
            boundary = (
                np.isinf(denom_f32) | (denom_f32 == np.float32(0.0)) | row_has_x_inf
            )
            rstd = np.where(boundary, rstd_f32.astype(np.float64), rstd_f64)
            y_calc = np.where(boundary, y_f32.astype(np.float64), y_f64)
            y_stored = _cast_storage(y_calc, storage_dtype)
        else:
            rstd = rstd_f32
            y_stored = _cast_storage(y_f32, storage_dtype)

    return y_stored, rstd


def _format_y_output(y_e1m2, y_out=None, pack_y=False):
    if pack_y:
        return _pack_e1m2_nibbles(y_e1m2)
    if y_out is not None:
        y_out_np = _to_numpy(y_out)
        if y_out_np.shape[-1] * 2 == y_e1m2.shape[-1]:
            packed = _pack_e1m2_nibbles(y_e1m2)
            if y_out_np.dtype.itemsize == 1:
                return packed.view(y_out_np.dtype)
            return packed
    return y_e1m2


def _reference(
    x,
    gamma,
    beta=None,
    epsilon=1e-6,
    output_rstd=False,
    scale_alg=0,
    y_out=None,
    rstd_out=None,
    metadata=None,
    pack_y=False,
    zero_rstd_when_disabled=False,
):
    x_np = _to_numpy(x)
    gamma_np = _to_numpy(gamma)
    beta_np = _to_numpy(beta)
    storage_dtype = _resolve_storage_dtype(x_np, metadata)

    y_norm, rstd = _rms_norm_f32_boundary(
        x_np, gamma_np, beta_np, epsilon, storage_dtype
    )
    y_e1m2, scale_f32 = _quantize_hif4(y_norm, scale_alg)
    y_res = _format_y_output(y_e1m2, y_out=y_out, pack_y=pack_y)
    if not output_rstd:
        rstd_res = (
            np.zeros(rstd.shape, dtype=np.float32)
            if (rstd_out is not None or zero_rstd_when_disabled)
            else None
        )
    else:
        rstd_res = rstd
    return y_res, scale_f32, rstd_res


def rms_norm_hi_f4_quant_golden(
    x,
    gamma,
    beta=None,
    epsilon=1e-6,
    output_rstd=False,
    scale_alg=0,
    **kwargs,
):
    return _reference(
        x,
        gamma,
        beta=beta,
        epsilon=epsilon,
        output_rstd=output_rstd,
        scale_alg=scale_alg,
        metadata=kwargs,
    )


def aclnn_rms_norm_hi_f4_quant_golden(
    x,
    gamma,
    beta,
    epsilon,
    output_rstd,
    scale_alg,
    y_out=None,
    scale_out=None,
    rstd_out=None,
    **kwargs,
):
    del scale_out
    return _reference(
        x,
        gamma,
        beta=beta,
        epsilon=epsilon,
        output_rstd=output_rstd,
        scale_alg=scale_alg,
        y_out=y_out,
        rstd_out=rstd_out,
        metadata=kwargs,
    )


def torch_rms_norm_hi_f4_quant_golden(
    x,
    gamma,
    *,
    beta_optional=None,
    epsilon=1e-6,
    output_rstd=False,
    scale_alg=0,
    **kwargs,
):
    """E2E golden for cann_ops_nn.rms_norm_hi_f4_quant (packed uint8 y, non-None rstd)."""
    import torch

    y_np, scale_np, rstd_np = _reference(
        x,
        gamma,
        beta=beta_optional,
        epsilon=epsilon,
        output_rstd=output_rstd,
        scale_alg=scale_alg,
        metadata=kwargs,
        pack_y=True,
        zero_rstd_when_disabled=True,
    )
    return (
        torch.from_numpy(np.ascontiguousarray(y_np)),
        torch.from_numpy(np.ascontiguousarray(scale_np)),
        torch.from_numpy(np.ascontiguousarray(rstd_np)),
    )


class RmsNormHiF4QuantXpuRef:
    """Independent Torch-based reference for cross_check verification."""

    def _run(
        self,
        x,
        gamma,
        beta=None,
        epsilon=1e-6,
        output_rstd=False,
        scale_alg=0,
        y_out=None,
        rstd_out=None,
        pack_y=False,
        zero_rstd_when_disabled=False,
        as_torch=False,
        metadata=None,
    ):
        import torch

        def _as_torch_f32(val, device):
            if isinstance(val, torch.Tensor):
                return val.detach().to(device=device, dtype=torch.float32)
            return torch.from_numpy(_to_numpy(val).astype(np.float32)).to(device)

        x_dev = x.device if isinstance(x, torch.Tensor) else torch.device("cpu")
        x_np = _to_numpy(x)
        storage_dtype = _resolve_storage_dtype(x_np, metadata)
        shape = tuple(x_np.shape)
        last = shape[-1]
        if last % HIF4_BLOCK_SIZE != 0:
            raise ValueError(
                f"Last dimension must be a multiple of {HIF4_BLOCK_SIZE} for HiF4 output, got {last}"
            )
        lead = shape[:-1]
        n_blocks = last // HIF4_BLOCK_SIZE
        f4 = _get_float4_e1m2()
        y_empty_dt = f4 if f4 is not None else np.uint8

        if last == 0:
            y_res = _format_y_output(
                np.empty(shape, dtype=y_empty_dt), y_out=y_out, pack_y=pack_y
            )
            scale_res = np.empty(lead + (n_blocks, 1), dtype=np.float32)
            if output_rstd:
                rstd_res = np.full(lead + (1,), np.nan, dtype=np.float32)
            else:
                rstd_res = (
                    np.zeros(lead + (1,), dtype=np.float32)
                    if (rstd_out is not None or zero_rstd_when_disabled)
                    else None
                )
        elif x_np.size == 0:
            y_res = _format_y_output(
                np.empty(shape, dtype=y_empty_dt), y_out=y_out, pack_y=pack_y
            )
            scale_res = np.empty(lead + (n_blocks, 1), dtype=np.float32)
            rstd_res = (
                np.empty(lead + (1,), dtype=np.float32)
                if (output_rstd or rstd_out is not None or zero_rstd_when_disabled)
                else None
            )
        else:
            eps_f32 = float(np.float32(epsilon))
            x_t = _as_torch_f32(x, x_dev)
            g_t = _as_torch_f32(gamma, x_dev)
            var_t = (x_t * x_t).mean(dim=-1, keepdim=True)
            denom_t = torch.clamp(var_t + eps_f32, min=0.0)
            rstd_t = torch.where(
                torch.isposinf(denom_t),
                torch.zeros_like(denom_t),
                torch.where(
                    denom_t == 0.0,
                    torch.full_like(denom_t, float("inf")),
                    torch.rsqrt(denom_t),
                ),
            )
            y_t = (x_t * rstd_t) * g_t
            if beta is not None:
                y_t = y_t + _as_torch_f32(beta, x_dev)

            y_stored = _cast_storage(y_t.cpu().numpy(), storage_dtype)
            y_e1m2, scale_res = _quantize_hif4(y_stored, scale_alg)
            y_res = _format_y_output(y_e1m2, y_out=y_out, pack_y=pack_y)
            if not output_rstd:
                rstd_res = (
                    np.zeros(lead + (1,), dtype=np.float32)
                    if (rstd_out is not None or zero_rstd_when_disabled)
                    else None
                )
            else:
                rstd_res = rstd_t.cpu().numpy().astype(np.float32)

        if as_torch:
            return (
                torch.from_numpy(np.ascontiguousarray(y_res)),
                torch.from_numpy(np.ascontiguousarray(scale_res)),
                torch.from_numpy(np.ascontiguousarray(rstd_res)),
            )
        return y_res, scale_res, rstd_res

    def __call__(
        self,
        x,
        gamma,
        beta=None,
        epsilon=1e-6,
        output_rstd=False,
        scale_alg=0,
        y_out=None,
        scale_out=None,
        rstd_out=None,
        **kwargs,
    ):
        del scale_out
        return self._run(
            x,
            gamma,
            beta=beta,
            epsilon=epsilon,
            output_rstd=output_rstd,
            scale_alg=scale_alg,
            y_out=y_out,
            rstd_out=rstd_out,
            metadata=kwargs,
        )


class AclnnRmsNormHiF4QuantXpuRef(RmsNormHiF4QuantXpuRef):
    """ACLNN XPU reference matching aclnnRmsNormHiF4QuantGetWorkspaceSize camelCase params."""

    def __call__(
        self,
        x,
        gamma,
        beta=None,
        epsilon=1e-6,
        outputRstd=False,
        scaleAlg=0,
        yOut=None,
        scaleOut=None,
        rstdOut=None,
        **kwargs,
    ):
        del scaleOut
        return self._run(
            x,
            gamma,
            beta=beta,
            epsilon=epsilon,
            output_rstd=outputRstd,
            scale_alg=scaleAlg,
            y_out=yOut,
            rstd_out=rstdOut,
            metadata=kwargs,
        )


class TorchRmsNormHiF4QuantXpuRef(RmsNormHiF4QuantXpuRef):
    """E2E XPU reference matching cann_ops_nn.rms_norm_hi_f4_quant schema."""

    def __call__(
        self,
        x,
        gamma,
        *,
        beta_optional=None,
        epsilon=1e-6,
        output_rstd=False,
        scale_alg=0,
        **kwargs,
    ):
        return self._run(
            x,
            gamma,
            beta=beta_optional,
            epsilon=epsilon,
            output_rstd=output_rstd,
            scale_alg=scale_alg,
            pack_y=True,
            zero_rstd_when_disabled=True,
            as_torch=True,
            metadata=kwargs,
        )


class RmsNormHiF4QuantTestSpec:
    golden = staticmethod(rms_norm_hi_f4_quant_golden)
    third_party = {"torch": RmsNormHiF4QuantXpuRef}
    tolerance = {
        "hifloat4": {"standard": "binary_equal"},
        "float4_e1m2": {"standard": "binary_equal"},
        "hifloat4_scale": {"standard": "binary_equal"},
        "float32": {"standard": "stat_rel_err"},
    }


class AclnnRmsNormHiF4QuantTestSpec(RmsNormHiF4QuantTestSpec):
    golden = staticmethod(aclnn_rms_norm_hi_f4_quant_golden)
    third_party = {"torch": AclnnRmsNormHiF4QuantXpuRef}


class TorchRmsNormHiF4QuantTestSpec(RmsNormHiF4QuantTestSpec):
    golden = staticmethod(torch_rms_norm_hi_f4_quant_golden)
    third_party = {"torch": TorchRmsNormHiF4QuantXpuRef}
    tolerance = {
        "uint8": {"standard": "binary_equal"},
        "float32": {"standard": "stat_rel_err"},
    }
