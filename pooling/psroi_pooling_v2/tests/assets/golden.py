#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Golden and independent Torch references for ``psroi_pooling_v2``.

Fully vectorized: zero Python for-loops in the computation path.
Window means are computed via per-plane 2D inclusive prefix sums (cumsum)
plus four-point advanced indexing, matching the standard approach used by
ROIAlign / GridSampler2D / ROIAlignGrad goldens.
"""

import math
import os
from collections.abc import Callable

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import numpy as np
import torch


__spec__ = {
    "psroi_pooling_v2": "PsroiPoolingV2TestSpec",
    "PSROIPoolingV2": "PsroiPoolingV2TestSpec",
}


def _fma_f32(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Simulate the device FFMA boundary arithmetic (single f32 rounding).

    bisheng compiles the kernel's ``(rintf(y2)+1)*scale - start`` and
    ``start + k*bin`` boundary chains into FFMA.fp32 with one rounding
    (confirmed on the device; ``-ffp-contract=off`` is inert in ``-x cce``
    mode), while torch CPU/GPU evaluates them op-by-op with two roundings.
    The extra rounding flips floor/ceil when the exact boundary sits within
    half an ulp of an integer (seen on the integer-boundary probe cases).
    f32*f32 is exact in f64, so one f64 add plus one f32 cast reproduces the
    device FFMA bit-for-bit; the double-rounding hazard requires the exact
    value within ~2^-53 relative of an f32 midpoint, far below this operator's
    coordinate resolution.
    """
    return (a.to(torch.float64) * b.to(torch.float64) + c.to(torch.float64)).to(
        torch.float32
    )


def _kernel_bound(
    value: torch.Tensor,
    upper: int,
    round_op: Callable[[torch.Tensor], torch.Tensor],
) -> torch.Tensor:
    """Apply the Kernel's float32 clamp-before-conversion boundary rule."""
    upper_float = torch.as_tensor(upper, dtype=torch.float32, device=value.device)
    positive = value > 0.0
    at_or_above_upper = value >= upper_float
    safe_value = torch.where(positive & ~at_or_above_upper, value, 0.0)
    converted = round_op(safe_value).to(torch.long).clamp_max(upper)
    return torch.where(
        positive,
        torch.where(at_or_above_upper, torch.full_like(converted, upper), converted),
        torch.zeros_like(converted),
    )


_CUMSUM_UNROLL_THRESHOLD = 16


def _cumsum_along(t: torch.Tensor, *, dim: int, size: int) -> None:
    """Inclusive cumsum along ``dim`` of a 3D tensor (in place).

    CUDA cumsum over tens of millions of tiny rows (scan length 2–10) is
    pathologically slow. Unrolling into slice adds costs (size-2) vectorized
    passes over the full plane and is dozens of times faster for small sizes;
    large scans keep the native cumsum.
    Mathematically identical to cumsum_ (same add order).
    """
    if size > _CUMSUM_UNROLL_THRESHOLD:
        t.cumsum_(dim=dim)
        return
    if dim == 2:
        for k in range(2, size):
            t[:, :, k] += t[:, :, k - 1]
    elif dim == 1:
        for k in range(2, size):
            t[:, k, :] += t[:, k - 1, :]
    else:
        t.cumsum_(dim=dim)


def _build_plane_prefix(x: torch.Tensor) -> torch.Tensor:
    """Build per-plane 2D inclusive prefix sums with zero borders (vectorized).

    Args:
        x: [N, C, H, W] float tensor (any float dtype).
    Returns:
        [N*C, H+1, W+1] float64 prefix with prefix[p, h, w] = sum(x[p, :h, :w]).
    """
    n, c, h, w = x.shape
    prefix = torch.zeros(n * c, h + 1, w + 1, dtype=torch.float64, device=x.device)
    prefix[:, 1:, 1:] = x.to(torch.float64).reshape(n * c, h, w)
    _cumsum_along(prefix, dim=2, size=w + 1)
    _cumsum_along(prefix, dim=1, size=h + 1)
    return prefix


_OUTPUT_CHUNK = 32_000_000


def _output_index_decomposition(
    output_ids: torch.Tensor, channels: int, group_size: int
):
    """Decompose flat output ids into roi/channel/bin indices (vectorized).

    Shared by the finite and non-finite reference paths: element ``i`` maps
    to roi slot ``i // channels``, then the in-block channel id decomposes
    into a (ph, pw) bin position.
    """
    roi_slots = torch.div(output_ids, channels, rounding_mode="floor")
    channel_ids = output_ids - roi_slots * channels
    bin_ids = channel_ids % (group_size * group_size)
    ph = torch.div(bin_ids, group_size, rounding_mode="floor")
    pw = bin_ids - ph * group_size
    return roi_slots, channel_ids, ph, pw


def _vectorized_window_means(
    prefix: torch.Tensor,
    batch_ids: torch.Tensor,
    hstart: torch.Tensor,
    hend: torch.Tensor,
    wstart: torch.Tensor,
    wend: torch.Tensor,
    *,
    channels: int,
    group_size: int,
    height: int,
    width: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute all window means via 4-point prefix lookup (chunked).

    Args:
        prefix: [N*C, H+1, W+1] float64 prefix sums.
        batch_ids: [N, R] long tensor of source batch indices.
        hstart/hend/wstart/wend: [N, R, G] long tensors of bin window bounds.
        channels / group_size / height / width: operator dimensions.
    Returns:
        (means, window_sum, area): each [N*R*OD*G*G]; means/window_sum are
        float64, area is int64.

    The index decomposition and 4-point gathers run in chunks of
    _OUTPUT_CHUNK so peak memory stays bounded on huge-output cases
    (without chunking, more than ten full-size int64 index tensors would
    coexist at once). Per-element arithmetic is unchanged — bit-exact
    with the unchunked formulation.
    """
    n = batch_ids.shape[0]
    roi_count = batch_ids.shape[1]
    group_area = group_size * group_size
    output_dim = channels // group_area
    total_outputs = n * roi_count * output_dim * group_area
    if total_outputs == 0:
        empty = torch.zeros(0, dtype=torch.float64, device=prefix.device)
        return empty, empty.clone(), empty.to(torch.int64)

    flat_batch = batch_ids.reshape(-1)
    flat_hs = hstart.reshape(n * roi_count, group_size)
    flat_he = hend.reshape(n * roi_count, group_size)
    flat_ws = wstart.reshape(n * roi_count, group_size)
    flat_we = wend.reshape(n * roi_count, group_size)

    means = torch.empty(total_outputs, dtype=torch.float64, device=prefix.device)
    window_sum = torch.empty(total_outputs, dtype=torch.float64, device=prefix.device)
    area_out = torch.empty(total_outputs, dtype=torch.int64, device=prefix.device)

    for lo in range(0, total_outputs, _OUTPUT_CHUNK):
        hi = min(lo + _OUTPUT_CHUNK, total_outputs)
        output_ids = torch.arange(lo, hi, device=prefix.device)
        roi_slots, channel_ids, ph, pw = _output_index_decomposition(
            output_ids, channels, group_size
        )
        source_batch = flat_batch.index_select(0, roi_slots)

        hs = flat_hs[roi_slots, ph]
        he = flat_he[roi_slots, ph]
        ws = flat_ws[roi_slots, pw]
        we = flat_we[roi_slots, pw]
        area = (he - hs) * (we - ws)

        # 4-point prefix lookup (fully vectorized advanced indexing)
        plane_ids = source_batch * channels + channel_ids
        chunk_sum = (
            prefix[plane_ids, he, we]
            - prefix[plane_ids, hs, we]
            - prefix[plane_ids, he, ws]
            + prefix[plane_ids, hs, ws]
        )

        valid = area > 0
        means[lo:hi] = torch.where(
            valid,
            chunk_sum / area.clamp_min(1).to(torch.float64),
            torch.zeros((), dtype=torch.float64, device=prefix.device),
        )
        window_sum[lo:hi] = chunk_sum
        area_out[lo:hi] = area
    return means, window_sum, area_out


def _apply_nonfinite_semantics(
    x: torch.Tensor,
    prefix: torch.Tensor,
    batch_ids: torch.Tensor,
    hstart: torch.Tensor,
    hend: torch.Tensor,
    wstart: torch.Tensor,
    wend: torch.Tensor,
    *,
    channels: int,
    group_size: int,
    height: int,
    width: int,
) -> torch.Tensor:
    """Handle NaN/Inf window semantics via vectorized mask-based prefix sums.

    For non-finite inputs, builds separate NaN/Inf-count prefix sums so the
    window classification (result is NaN / +Inf / -Inf) is done via the same
    4-point lookup, then combines with the zero-masked finite sum.
    """
    n = batch_ids.shape[0]
    roi_count = batch_ids.shape[1]
    group_area = group_size * group_size
    output_dim = channels // group_area
    total_outputs = n * roi_count * output_dim * group_area
    if total_outputs == 0:
        return torch.zeros(0, dtype=torch.float64, device=x.device)

    # Count prefixes hold integers in [0, H*W]. fp32 represents them exactly
    # while H*W < 2**24, halving prefix memory (four fp64 count prefixes plus
    # their fp64 mask copies are held at once, which can exceed device memory
    # on large inputs).
    # p_finite stays fp64 for value-sum fidelity.
    count_dtype = torch.float32 if height * width < (1 << 24) else torch.float64

    plane_count = n * channels
    # Finite-sum prefix (NaN/Inf positions contribute 0). Built directly from
    # x (fp16/fp32, no fp64 copy) — copy_ converts dtype in-kernel, exactly.
    p_finite = torch.zeros(
        plane_count, height + 1, width + 1, dtype=torch.float64, device=x.device
    )
    p_finite[:, 1:, 1:] = torch.where(
        torch.isfinite(x), x, torch.zeros((), dtype=x.dtype, device=x.device)
    ).reshape(plane_count, height, width)
    _cumsum_along(p_finite, dim=2, size=width + 1)
    _cumsum_along(p_finite, dim=1, size=height + 1)

    # NaN-count prefix
    p_nan = torch.zeros(
        plane_count, height + 1, width + 1, dtype=count_dtype, device=x.device
    )
    p_nan[:, 1:, 1:] = torch.isnan(x).reshape(plane_count, height, width)
    _cumsum_along(p_nan, dim=2, size=width + 1)
    _cumsum_along(p_nan, dim=1, size=height + 1)

    # +Inf-count prefix
    p_pinf = torch.zeros(
        plane_count, height + 1, width + 1, dtype=count_dtype, device=x.device
    )
    p_pinf[:, 1:, 1:] = torch.isposinf(x).reshape(plane_count, height, width)
    _cumsum_along(p_pinf, dim=2, size=width + 1)
    _cumsum_along(p_pinf, dim=1, size=height + 1)

    # -Inf-count prefix
    p_ninf = torch.zeros(
        plane_count, height + 1, width + 1, dtype=count_dtype, device=x.device
    )
    p_ninf[:, 1:, 1:] = torch.isneginf(x).reshape(plane_count, height, width)
    _cumsum_along(p_ninf, dim=2, size=width + 1)
    _cumsum_along(p_ninf, dim=1, size=height + 1)

    # Decompose output indices and classify windows (chunked — same
    # memory-bound rationale as _vectorized_window_means)
    flat_batch = batch_ids.reshape(-1)
    flat_hs = hstart.reshape(n * roi_count, group_size)
    flat_he = hend.reshape(n * roi_count, group_size)
    flat_ws = wstart.reshape(n * roi_count, group_size)
    flat_we = wend.reshape(n * roi_count, group_size)

    means = torch.empty(total_outputs, dtype=torch.float64, device=x.device)
    for lo in range(0, total_outputs, _OUTPUT_CHUNK):
        hi = min(lo + _OUTPUT_CHUNK, total_outputs)
        output_ids = torch.arange(lo, hi, device=x.device)
        roi_slots, channel_ids, ph, pw = _output_index_decomposition(
            output_ids, channels, group_size
        )
        source_batch = flat_batch.index_select(0, roi_slots)

        hs = flat_hs[roi_slots, ph]
        he = flat_he[roi_slots, ph]
        ws = flat_ws[roi_slots, pw]
        we = flat_we[roi_slots, pw]
        area = (he - hs) * (we - ws)
        valid = area > 0

        plane_ids = source_batch * channels + channel_ids

        def _lookup(p):
            return (
                p[plane_ids, he, we]
                - p[plane_ids, hs, we]
                - p[plane_ids, he, ws]
                + p[plane_ids, hs, ws]
            )

        finite_sum = _lookup(p_finite)
        nan_count = _lookup(p_nan)
        pinf_count = _lookup(p_pinf)
        ninf_count = _lookup(p_ninf)

        chunk_means = torch.where(
            valid,
            finite_sum / area.clamp_min(1).to(torch.float64),
            torch.zeros((), dtype=torch.float64, device=x.device),
        )
        # NaN dominates; then +Inf/-Inf conflict → NaN; then single Inf propagates
        has_nan = (nan_count > 0) & valid
        has_conflict = (pinf_count > 0) & (ninf_count > 0) & valid
        has_pinf_only = (pinf_count > 0) & (ninf_count == 0) & (nan_count == 0) & valid
        has_ninf_only = (ninf_count > 0) & (pinf_count == 0) & (nan_count == 0) & valid

        chunk_means = torch.where(
            has_nan | has_conflict,
            torch.full_like(chunk_means, float("nan")),
            chunk_means,
        )
        chunk_means = torch.where(
            has_pinf_only, torch.full_like(chunk_means, float("inf")), chunk_means
        )
        chunk_means = torch.where(
            has_ninf_only, torch.full_like(chunk_means, -float("inf")), chunk_means
        )
        means[lo:hi] = chunk_means
    return means


def _psroi_pooling_v2_torch_core(
    x: torch.Tensor,
    rois: torch.Tensor,
    spatial_scale: float,
    output_dim: int,
    group_size: int,
) -> torch.Tensor:
    """Compute the NumPy-facing Golden with fully vectorized Torch operations.

    Zero Python for-loops: window means use per-plane 2D inclusive prefix
    sums (cumsum) plus four-point advanced indexing, matching the standard
    approach used by ROIAlign / GridSampler2D goldens.
    """
    n, _, h, w = x.shape
    r_count = rois.shape[2]
    if n == 0 or r_count == 0:
        return x.new_zeros((n * r_count, output_dim, group_size, group_size))

    normalized_rois = rois.to(torch.float32)
    rounded_batch_ids = torch.round(normalized_rois[:, 0, :])
    valid_rois = (
        torch.all(torch.isfinite(normalized_rois), dim=1)
        & torch.all(normalized_rois[:, 1:5, :] >= 0, dim=1)
        & (rounded_batch_ids >= 0)
        & (rounded_batch_ids < n)
    )
    safe_rois = torch.where(
        valid_rois.unsqueeze(1), normalized_rois, torch.zeros_like(normalized_rois)
    )
    rounded = torch.round(safe_rois)
    batch_ids = rounded[:, 0, :].to(torch.long)
    scale = torch.as_tensor(spatial_scale, dtype=torch.float32, device=rois.device)
    roi_start_w = rounded[:, 1, :] * scale
    roi_start_h = rounded[:, 2, :] * scale
    minimum_extent = torch.as_tensor(0.1, dtype=torch.float32, device=x.device)
    # end*scale - start 在设备上被编译成单次舍入的 FFMA；
    # torch 逐算子两次舍入，整数边界附近会翻转 floor/ceil，故按设备
    # FFMA 舍入纪律模拟。start 乘法保持原样（设备为独立 FMUL，已逐位一致）。
    width_delta = _fma_f32(rounded[:, 3, :] + 1.0, scale, -roi_start_w)
    height_delta = _fma_f32(rounded[:, 4, :] + 1.0, scale, -roi_start_h)
    roi_w = torch.where(width_delta > minimum_extent, width_delta, minimum_extent)
    roi_h = torch.where(height_delta > minimum_extent, height_delta, minimum_extent)
    bin_w = roi_w / group_size
    bin_h = roi_h / group_size

    grid = torch.arange(group_size, dtype=torch.float32, device=x.device)
    # 4 个 bin 边界同样被编译成 FFMA，同步模拟
    hstart = _kernel_bound(
        _fma_f32(grid, bin_h.unsqueeze(-1), roi_start_h.unsqueeze(-1)), h, torch.floor
    )
    hend = _kernel_bound(
        _fma_f32(grid + 1.0, bin_h.unsqueeze(-1), roi_start_h.unsqueeze(-1)),
        h,
        torch.ceil,
    )
    wstart = _kernel_bound(
        _fma_f32(grid, bin_w.unsqueeze(-1), roi_start_w.unsqueeze(-1)), w, torch.floor
    )
    wend = _kernel_bound(
        _fma_f32(grid + 1.0, bin_w.unsqueeze(-1), roi_start_w.unsqueeze(-1)),
        w,
        torch.ceil,
    )

    channels = x.shape[1]
    if bool(torch.isfinite(x).all()):
        prefix = _build_plane_prefix(x)
        output, _, _ = _vectorized_window_means(
            prefix,
            batch_ids,
            hstart,
            hend,
            wstart,
            wend,
            channels=channels,
            group_size=group_size,
            height=h,
            width=w,
        )
    else:
        output = _apply_nonfinite_semantics(
            x,
            None,
            batch_ids,
            hstart,
            hend,
            wstart,
            wend,
            channels=channels,
            group_size=group_size,
            height=h,
            width=w,
        )

    output = output.reshape(n, r_count, output_dim, group_size, group_size)
    output = torch.where(
        valid_rois.reshape(n, r_count, 1, 1, 1),
        output,
        torch.zeros((), dtype=output.dtype, device=x.device),
    )
    return output.reshape(n * r_count, output_dim, group_size, group_size).to(x.dtype)


def psroi_pooling_v2_golden(
    x,
    rois,
    *,
    spatial_scale,
    output_dim,
    group_size,
    **kwargs,
):
    """Golden function for psroi_pooling_v2.

    Parameters follow the PSROIPoolingV2 REG_OP definition in SE section 6.2,
    without the output tensor. All Tensor inputs are ``numpy.ndarray``.

    Args:
        x: Position-sensitive feature map with shape ``[N, C, H, W]``.
        rois: RoI tensor with shape ``[N, 5, R]``.
        spatial_scale: Positive finite coordinate scale.
        output_dim: Positive output channel count.
        group_size: Position-sensitive group size in ``[1, 127]``.
        **kwargs: TTK metadata. ``golden_mode="Promote"`` also permits float64.

    Returns:
        A one-element list containing the NumPy output array with shape
        ``[N * R, output_dim, group_size, group_size]``.
    """
    golden_mode = kwargs.get("golden_mode")
    del kwargs
    x = np.asarray(x)
    rois = np.asarray(rois)

    supported = (np.dtype(np.float16), np.dtype(np.float32))
    # TTK promotes float32 to float64 for the high-precision Golden only.
    if golden_mode == "Promote":
        supported += (np.dtype(np.float64),)
    if x.dtype not in supported or rois.dtype != x.dtype:
        raise TypeError(
            "x/rois must have the same float16 or float32 dtype "
            "(float64 is allowed only in Promote mode)"
        )
    if x.ndim != 4:
        raise ValueError("x must be a rank-4 ND tensor [N,C,H,W]")
    if rois.ndim != 3 or rois.shape[1] != 5:
        raise ValueError("rois must have shape [N,5,R]")

    n, c, h, w = x.shape
    if rois.shape[0] != n:
        raise ValueError("rois.shape[0] must equal x.shape[0]")
    if h <= 0 or w <= 0:
        raise ValueError("H and W must be greater than zero")
    if not math.isfinite(spatial_scale) or spatial_scale <= 0:
        raise ValueError("spatial_scale must be positive and finite")
    if int(output_dim) != output_dim or output_dim <= 0:
        raise ValueError("output_dim must be a positive integer")
    if int(group_size) != group_size or not 1 <= group_size < 128:
        raise ValueError("group_size must be an integer in [1, 127]")

    output_dim = int(output_dim)
    group_size = int(group_size)
    expected_c = output_dim * group_size * group_size
    if c != expected_c:
        raise ValueError("C must equal output_dim*group_size^2")
    torch_x = torch.from_numpy(np.ascontiguousarray(x))
    torch_rois = torch.from_numpy(np.ascontiguousarray(rois))
    output = _psroi_pooling_v2_torch_core(
        torch_x,
        torch_rois,
        float(spatial_scale),
        output_dim,
        group_size,
    )
    return [output.numpy()]


# ---------------------------------------------------------------------------
# Independent device-side Torch reference (third-party / GPU provider).
# Also fully vectorized — zero Python for-loops.
# ---------------------------------------------------------------------------


def _reference_clamp_floor(value: torch.Tensor, upper: int) -> torch.Tensor:
    """Clamp then floor a reference boundary without reusing Golden helpers."""
    positive = value > 0.0
    at_upper = value >= float(upper)
    converted = torch.floor(
        torch.where(positive & ~at_upper, value, torch.zeros_like(value))
    ).to(torch.long)
    converted = torch.clamp(converted, max=upper)
    return torch.where(
        positive,
        torch.where(at_upper, torch.full_like(converted, upper), converted),
        torch.zeros_like(converted),
    )


def _reference_clamp_ceil(value: torch.Tensor, upper: int) -> torch.Tensor:
    """Clamp then ceil a reference boundary without reusing Golden helpers."""
    positive = value > 0.0
    at_upper = value >= float(upper)
    converted = torch.ceil(
        torch.where(positive & ~at_upper, value, torch.zeros_like(value))
    ).to(torch.long)
    converted = torch.clamp(converted, max=upper)
    return torch.where(
        positive,
        torch.where(at_upper, torch.full_like(converted, upper), converted),
        torch.zeros_like(converted),
    )


def _reference_roi_bins(
    rois: torch.Tensor,
    *,
    batch_size: int,
    height: int,
    width: int,
    spatial_scale: float,
    group_size: int,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    """Validate RoIs and calculate the independent reference bin boundaries."""
    rois_f32 = rois.to(torch.float32)
    rounded = torch.round(rois_f32)
    batch_ids = rounded[:, 0, :].to(torch.long)
    valid_rois = (
        torch.all(torch.isfinite(rois_f32), dim=1)
        & torch.all(rois_f32[:, 1:5, :] >= 0, dim=1)
        & (batch_ids >= 0)
        & (batch_ids < batch_size)
    )
    safe_rois = torch.where(
        valid_rois.unsqueeze(1), rois_f32, torch.zeros_like(rois_f32)
    )
    rounded = torch.round(safe_rois)
    batch_ids = rounded[:, 0, :].to(torch.long)
    scale = torch.as_tensor(spatial_scale, dtype=torch.float32, device=rois.device)
    start_w = rounded[:, 1, :] * scale
    start_h = rounded[:, 2, :] * scale
    minimum_extent = torch.as_tensor(0.1, dtype=torch.float32, device=rois.device)
    # 与 _psroi_pooling_v2_torch_core 同步：按设备 FFMA 单次舍入模拟，理由与
    # 注释同上。
    roi_w = torch.maximum(
        _fma_f32(rounded[:, 3, :] + 1.0, scale, -start_w), minimum_extent
    )
    roi_h = torch.maximum(
        _fma_f32(rounded[:, 4, :] + 1.0, scale, -start_h), minimum_extent
    )
    grid = torch.arange(group_size, dtype=torch.float32, device=rois.device)
    h_start = _reference_clamp_floor(
        _fma_f32(grid, (roi_h / group_size).unsqueeze(-1), start_h.unsqueeze(-1)),
        height,
    )
    h_end = _reference_clamp_ceil(
        _fma_f32(grid + 1.0, (roi_h / group_size).unsqueeze(-1), start_h.unsqueeze(-1)),
        height,
    )
    w_start = _reference_clamp_floor(
        _fma_f32(grid, (roi_w / group_size).unsqueeze(-1), start_w.unsqueeze(-1)), width
    )
    w_end = _reference_clamp_ceil(
        _fma_f32(grid + 1.0, (roi_w / group_size).unsqueeze(-1), start_w.unsqueeze(-1)),
        width,
    )
    return valid_rois, batch_ids, h_start, h_end, w_start, w_end


def _torch_device_reference_core(
    x: torch.Tensor,
    rois: torch.Tensor,
    spatial_scale: float,
    output_dim: int,
    group_size: int,
) -> torch.Tensor:
    """Independent Torch reference — fully vectorized, zero Python loops.

    Window means are computed via per-plane 2D inclusive prefix sums plus
    four-point advanced indexing, then terminal-rounded to float32 to match
    the NPU's reduction semantics.
    """
    n, channels, height, width = x.shape
    roi_count = rois.shape[2]
    total_outputs = n * roi_count * channels
    if total_outputs == 0:
        return x.new_zeros((n * roi_count, output_dim, group_size, group_size))
    valid_rois, batch_ids, h_start, h_end, w_start, w_end = _reference_roi_bins(
        rois,
        batch_size=n,
        height=height,
        width=width,
        spatial_scale=spatial_scale,
        group_size=group_size,
    )

    # Safety check: |x|max * max_area < f32max (scaled-branch precondition)
    all_area = (h_end - h_start) * (w_end - w_start)
    area_max = max(int(all_area.max().item()), 1)
    max_abs = float(x.abs().max().item()) if x.numel() else 0.0
    prefix_safe = bool(torch.isfinite(x).all()) and max_abs * area_max < float(
        np.finfo(np.float32).max
    )

    if prefix_safe:
        prefix = _build_plane_prefix(x)
        _, window_sum, area = _vectorized_window_means(
            prefix,
            batch_ids,
            h_start,
            h_end,
            w_start,
            w_end,
            channels=channels,
            group_size=group_size,
            height=height,
            width=width,
        )
        # f32 终段：sums32/area32（与旧版 _reference_prefix_reduce 逐位一致）
        sums32 = window_sum.to(torch.float32)
        area32 = area.to(torch.float32).clamp_min(1.0)
        means32 = sums32 / area32
        result = torch.where(
            area > 0,
            means32,
            torch.zeros((), dtype=torch.float32, device=x.device),
        )
    else:
        # Non-finite or scaled-overflow: apply non-finite semantics
        result = _apply_nonfinite_semantics(
            x,
            None,
            batch_ids,
            h_start,
            h_end,
            w_start,
            w_end,
            channels=channels,
            group_size=group_size,
            height=height,
            width=width,
        ).to(torch.float32)

    # Apply ROI validity mask (per roi-slot row broadcast — avoids a
    # full-size int64 arange on huge-output cases)
    flat_valid = valid_rois.reshape(-1)
    result = result.reshape(-1, channels)
    result = torch.where(
        flat_valid.unsqueeze(-1),
        result,
        torch.zeros((), dtype=result.dtype, device=x.device),
    )
    return result.reshape(n * roi_count, output_dim, group_size, group_size).to(x.dtype)


class PsroiPoolingV2TestSpec:
    """Kernel/GEIR TestSpec for psroi_pooling_v2."""

    class TorchDeviceReferenceImpl:
        """Independent device reference matching the NPU reduction semantics."""

        def __init__(
            self,
            *,
            spatial_scale,
            output_dim,
            group_size,
            **kwargs,
        ):
            del kwargs
            self.spatial_scale = float(spatial_scale)
            self.output_dim = int(output_dim)
            self.group_size = int(group_size)

        def __call__(self, x, rois, **kwargs):
            """Run an independent Torch implementation on the provider device."""
            del kwargs
            return [
                _torch_device_reference_core(
                    x,
                    rois,
                    self.spatial_scale,
                    self.output_dim,
                    self.group_size,
                )
            ]

    golden = staticmethod(psroi_pooling_v2_golden)

    third_party = {
        "torch": TorchDeviceReferenceImpl,
    }

    tolerance = {
        "float16": {"standard": "cross_check", "level": "L0"},
        "float32": {"standard": "cross_check", "level": "L0"},
    }
