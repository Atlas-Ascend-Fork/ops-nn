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

"""CPU golden and Torch comparator for Centralization kernel and GEIR validation."""

import math
from functools import lru_cache

import numpy as np


def _normalized_axes(axes, rank):
    if rank < 1:
        raise ValueError(f"x rank must be positive, got {rank}")
    if axes is None:
        return (rank - 1,)
    if not isinstance(axes, (list, tuple, np.ndarray)) or np.ndim(axes) != 1:
        raise TypeError("axes must be a one-dimensional sequence of integers")
    normalized = set()
    for axis in axes:
        if isinstance(axis, (bool, np.bool_)) or not isinstance(
            axis, (int, np.integer)
        ):
            raise TypeError(f"axes must contain integers, got {axis!r}")
        axis = int(axis)
        if not -rank <= axis < rank:
            raise ValueError(f"axis {axis} is outside [-{rank}, {rank})")
        normalized.add(axis % rank)
    return tuple(sorted(normalized))


def _two_sum(a, b):
    """Return the FP32 sum and the rounding error of a finite addition."""
    total = a + b
    b_part = total - a
    return total, (a - (total - b_part)) + (b - b_part)


def _sum_pairs(high, low=None):
    import torch
    import torch.nn.functional as functional

    while high.shape[1] > 1:
        if high.shape[1] % 2:
            high = functional.pad(high, (0, 1))
            if low is not None:
                low = functional.pad(low, (0, 1))
        high, error = _two_sum(high[:, ::2], high[:, 1::2])
        if low is not None:
            error = error + (low[:, ::2] + low[:, 1::2])
        low = error
    if low is None:
        low = torch.zeros_like(high)
    return _two_sum(high, low)


def _extract_component(terms):
    import torch

    errors = []
    while terms.shape[1] > 1:
        pairs = terms.shape[1] // 2
        total, error = _two_sum(terms[:, : 2 * pairs : 2], terms[:, 1 : 2 * pairs : 2])
        errors.append(error)
        terms = torch.cat((total, terms[:, -1:]), 1) if terms.shape[1] % 2 else total
    return terms, errors


def _distill_sum(values):
    """Retain the individual FP32 errors when cancellation exhausts a sum pair."""
    import torch

    high = torch.zeros_like(values[:, :1])
    low = torch.zeros_like(high)
    # Each sweep extracts another FP32 component. Sixteen sweeps span the
    # exponent range of finite FP32 inputs, including the subnormal range.
    for _ in range(16):
        terms, errors = _extract_component(values)
        high, error = _two_sum(high, terms)
        low, leftover = _two_sum(low, error)
        high, low = _two_sum(high, low)
        values = torch.cat([leftover, *errors], dim=1)
        if not bool(
            (
                values.abs().amax(dim=1, keepdim=True)
                > low.abs() * (2**-25 / values.shape[1])
            ).any()
        ):
            break
    return high, low


def _expanded_mean(rows, tile, transform, selected):
    """Recover the remainder of sum - width * mean directly from FP32 components."""
    import torch

    parts = []
    for block in rows.split(tile, 1):
        values = transform(block.float())[selected]
        for _ in range(16):
            high, errors = _extract_component(values)
            parts.append(high)
            if not errors:
                break
            values = torch.cat(errors, dim=1)
            if not bool(values.any()):
                break

    high, low = _distill_sum(torch.cat(parts, dim=1))
    width = rows.shape[1]
    mean, _, count = _quotient_remainder(high, low, width)
    # Every term in the binary expansion of width * mean is exact. Cancel
    # these terms before rounding the small residual of a large mean.
    for bit in range(width.bit_length()):
        if width & (1 << bit):
            parts.append(mean * -(2**bit))
    high, low = _distill_sum(torch.cat(parts, dim=1))
    correction, remainder, _ = _quotient_remainder(high, low, width)
    return _two_sum(mean, correction + remainder / count)


def _mean_parts(rows, tile, transform):
    import torch

    partial_hi, partial_lo = [], []
    smallest, largest = None, None
    for part in rows.split(tile, 1):
        values = transform(part.float())
        magnitude = values.abs()
        upper = magnitude.amax(dim=1, keepdim=True)
        lower = torch.where(magnitude == 0, float("inf"), magnitude).amin(
            dim=1, keepdim=True
        )
        smallest = lower if smallest is None else torch.minimum(smallest, lower)
        largest = upper if largest is None else torch.maximum(largest, upper)
        high, low = _sum_pairs(values)
        partial_hi.append(high)
        partial_lo.append(low)
    high, low = partial_hi[0], partial_lo[0]
    if len(partial_hi) > 1:
        high, low = _sum_pairs(torch.cat(partial_hi, 1), torch.cat(partial_lo, 1))

    width = rows.shape[1]
    mean, remainder, count = _quotient_remainder(high, low, width)
    mean, correction = _two_sum(mean, remainder / count)
    # A sum pair may lose a third component when either the total cancels
    # or the operands span more significant bits than its low word can retain.
    recover = (
        torch.isfinite(largest)
        & ((high.abs() < largest * 2**-22) | (smallest < largest * 2**-23))
    ).flatten()
    if bool(recover.any()):
        mean[recover], correction[recover] = _expanded_mean(
            rows, tile, transform, recover
        )
    return mean, correction


def _quotient_remainder(high, low, width):
    import torch

    count = torch.full_like(high, width)
    mean = high / count
    # Split each factor into at most 12 significand bits. The products are
    # exact in FP32 even on devices that do not fuse multiply and add.
    upper = (mean.contiguous().view(torch.int32) & -4096).view(torch.float32)
    lower = mean - upper
    if width <= 4096:
        remainder = ((high - upper * count) - lower * count) + low
    else:
        major = (count.view(torch.int32) & -4096).view(torch.float32)
        minor = count - major
        product = mean * count
        error = ((upper * major - product) + upper * minor) + lower * major
        remainder = ((high - product) - (error + lower * minor)) + low
    count_low = width - int(np.float32(width))
    return mean, remainder - mean * count_low, count


def _subtract_mean(x, high, low):
    import torch

    value, error = _two_sum(x, -high)
    return torch.where(torch.isfinite(value), value + (error - low), value)


def _torch_center_rows(rows, output):
    import torch

    width = rows.shape[1]
    tile = max(1, (1 << 20) // len(rows))
    lower, upper = torch.aminmax(rows, dim=1, keepdim=True)
    limit = float(2 ** (126 - (width - 1).bit_length()))
    peak = torch.maximum(lower.abs(), upper.abs())
    depth = (width - 1).bit_length()
    if depth <= 10:
        # For nearby normal values, split at a power-of-two grid so each sum
        # fits exactly in 24 significand bits, in any reduction order.
        smallest = torch.minimum(lower.abs(), upper.abs()).float()
        bounded = ((lower > 0) | (upper < 0)) & (smallest > 2**-60) & (peak < 2**60)
        if bool((bounded & (smallest >= peak.float() * 2 ** (2 * depth - 22))).all()):
            values = rows.float()
            _, exponent = torch.frexp(peak.float())
            grid = torch.ldexp(torch.ones_like(smallest), exponent + depth - 23)
            high = (values / grid).round() * grid
            low = (values - high).sum(dim=1, keepdim=True)
            high = high.sum(dim=1, keepdim=True)
            high, low = _two_sum(high, low)
            mean, remainder, count = _quotient_remainder(high, low, width)
            delta, error = _two_sum(values, -mean)
            centered = delta + (error - remainder / count)
            # Near the mean, the centered numerator also fits exactly on the
            # input grid. Divide it once to avoid double rounding at zero.
            delta = delta * width
            output.copy_(
                torch.where(
                    delta.abs() <= smallest / 2, (delta - remainder) / count, centered
                )
            )
            return
    if rows.numel() > 1 << 20 and len(rows) > 1:
        block = max(1, (1 << 20) // width)
        for start in range(0, len(rows), block):
            _torch_center_rows(
                rows[start : start + block], output[start : start + block]
            )
        return

    large = peak > limit
    # The extra exponent range lets partial sums survive overflow and preserves
    # a fractional subnormal mean until the final subtraction is rounded.
    restore = float(2 ** ((width - 1).bit_length() + 1))
    lift = torch.full_like(peak, 2.0**55, dtype=torch.float32)
    extreme = rows.dtype == torch.float32 and bool(large.any())
    if extreme:
        factor = torch.where(large | (peak < 1), lift, 1.0)

        def large_part(x):
            return torch.where(large & (x.abs() >= 1), x / restore, 0.0)

        def small_part(x):
            return torch.where(large & (x.abs() >= 1), 0.0, x) * factor

        large_hi, large_lo = _mean_parts(rows, tile, large_part)
        high, low = _mean_parts(rows, tile, small_part)
    else:
        # Scaling tiny rows up is exact and keeps their mean above the
        # subnormal range during division, even for odd reduction widths.
        factor = torch.where(peak < 1.0, lift, 1.0)
        high, low = _mean_parts(rows, tile, lambda x: x * factor)
    nonfinite = ~(torch.isfinite(lower) & torch.isfinite(upper))
    for start in range(0, width, tile):
        x = rows[:, start : start + tile].to(torch.float32)
        if extreme:
            centered = torch.where(
                x.abs() >= 1,
                _subtract_mean(x / restore, large_hi, large_lo) * restore,
                _subtract_mean(x, large_hi * restore, large_lo * restore),
            )
            result = torch.where(
                centered.abs() < 2**60,
                _subtract_mean(centered * factor, high, low) / factor,
                _subtract_mean(centered, high / factor, low / factor),
            )
        else:
            result = _subtract_mean(x * factor, high, low) / factor
        output[:, start : start + tile] = torch.where(
            nonfinite, x - (lower.float() + upper.float()), result
        )


@lru_cache(maxsize=1)
def _optional_grid_kernel():
    try:
        import triton
    except ModuleNotFoundError as exc:
        if exc.name == "triton":
            return None
        raise
    import triton.language as tl

    @triton.jit
    def two_sum(a, b):
        total = a + b
        part = total - a
        return total, (a - (total - part)) + (b - part)

    @triton.jit
    def _grid_fused(
        src,
        dst,
        rejected,
        groups,
        INPUT_GROUP_STRIDE: tl.constexpr,
        INPUT_REDUCE_STRIDE: tl.constexpr,
        OUTPUT_GROUP_STRIDE: tl.constexpr,
        OUTPUT_REDUCE_STRIDE: tl.constexpr,
        WIDTH: tl.constexpr,
        REDUCE_BLOCK: tl.constexpr,
        GROUP_BLOCK: tl.constexpr,
        DEPTH: tl.constexpr,
    ):
        row = tl.arange(0, REDUCE_BLOCK).to(tl.int64)[:, None]
        col = tl.program_id(0).to(tl.int64) * GROUP_BLOCK + tl.arange(0, GROUP_BLOCK)
        valid = (row < WIDTH) & (col[None, :] < groups)
        x = tl.load(
            src + row * INPUT_REDUCE_STRIDE + col[None, :] * INPUT_GROUP_STRIDE,
            valid,
            other=0.0,
        )
        lower = tl.min(tl.where(row < WIDTH, x, float("inf")), 0)
        upper = tl.max(tl.where(row < WIDTH, x, -float("inf")), 0)
        smallest = tl.minimum(tl.abs(lower), tl.abs(upper))
        peak = tl.maximum(tl.abs(lower), tl.abs(upper))
        supported = (
            ((lower > 0.0) | (upper < 0.0)) & (smallest > 2.0**-60) & (peak < 2.0**60)
        )
        supported = supported & (smallest >= peak * (2.0 ** (2 * DEPTH - 22)))
        magnitude_bits = x.to(tl.int32, bitcast=True) & 0x7FFFFFFF
        supported = supported & (tl.max(magnitude_bits, 0) < 0x7F800000)
        if tl.max(((~supported) & (col < groups)).to(tl.int32), 0) != 0:
            tl.atomic_or(rejected, 1)

        # Both components are integer multiples of a power of two, with at most
        # 24 significant bits in each group sum. Their reduction order is immaterial.
        exponent = ((peak.to(tl.int32, bitcast=True) >> 23) & 255) + DEPTH - 22
        grid = (exponent << 23).to(tl.float32, bitcast=True)
        inv_grid = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
        ticks = tl.inline_asm_elementwise(
            "cvt.rni.f32.f32 $0, $1;",
            "=f,f",
            [x * inv_grid[None, :]],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        upper_part = ticks * grid[None, :]
        hi, lo = two_sum(tl.sum(upper_part, 0), tl.sum(x - upper_part, 0))
        mean = tl.div_rn(hi, WIDTH * 1.0)
        rem = tl.fma(-mean, WIDTH * 1.0, hi) + lo
        delta, error = two_sum(x, -mean[None, :])
        center = delta + (error - tl.div_rn(rem, WIDTH * 1.0)[None, :])
        # Close to the mean, the centered numerator is exact on the input grid.
        num = delta * WIDTH
        y = tl.where(
            tl.abs(num) <= smallest[None, :] * 0.5,
            tl.div_rn(num - rem[None, :], WIDTH * 1.0),
            center,
        )
        tl.store(
            dst + row * OUTPUT_REDUCE_STRIDE + col[None, :] * OUTPUT_GROUP_STRIDE,
            y,
            valid,
        )

    return triton, _grid_fused


def _try_fused_grid(rows, output):
    import torch

    groups, width = rows.shape
    if (
        not rows.is_cuda
        or torch.version.cuda is None
        or rows.dtype != torch.float32
        or not 2 <= width <= 256
        or rows.stride(0) != 1
        or groups < 32
    ):
        return False
    if torch.cuda.get_device_capability(rows.device)[0] < 8:
        return False
    optional = _optional_grid_kernel()
    if optional is None:
        return False
    triton, kernel = optional
    cols = 64
    with torch.cuda.device(rows.device):
        rejected = torch.zeros((), dtype=torch.int32, device=rows.device)
        kernel[(triton.cdiv(groups, cols),)](
            rows,
            output,
            rejected,
            groups,
            *rows.stride(),
            *output.stride(),
            width,
            triton.next_power_of_2(width),
            cols,
            (width - 1).bit_length(),
            enable_fp_fusion=False,
            num_warps=4,
        )
        return not bool(rejected.item())


def _centralize(x, axes):
    import torch

    if x.dtype not in (torch.float16, torch.float32):
        raise TypeError(f"Centralization expects FP16 or FP32 input, got {x.dtype}")
    axes = _normalized_axes(axes, x.dim())
    width = math.prod(x.shape[i] for i in axes)
    if x.numel() == 0 or width == 1:
        return x - x
    kept = tuple(i for i in range(x.ndim) if i not in axes)
    order = kept + axes
    grouped = x.permute(order)
    try:
        rows = grouped.view(-1, width)
        result = torch.empty_like(rows)
    except RuntimeError:
        # Reuse the mandatory contiguous copy as the output for interleaved axes.
        rows = grouped.contiguous().view(-1, width)
        result = rows
    if not _try_fused_grid(rows, result):
        # Larger batches amortize device synchronization for short FP32 reductions.
        budget = (
            1 << 23
            if x.is_cuda and x.dtype == torch.float32 and 32 <= width <= 1024
            else 1 << 20
        )
        block = max(1, budget // width)
        for start in range(0, len(rows), block):
            _torch_center_rows(
                rows[start : start + block], result[start : start + block]
            )
    return result.reshape(grouped.shape).permute(
        tuple(order.index(i) for i in range(x.ndim))
    )


def _attr(kwargs, name, default):
    value = kwargs.get(name)
    if value is None and isinstance(kwargs.get("attributes"), dict):
        value = kwargs["attributes"].get(name)
    return default if value is None else value


def _center_wide_range(group):
    if not np.isfinite(group).all():
        return np.subtract(group, group.mean(dtype=np.float64), dtype=np.float64)

    # Finite binary floats are integer multiples of the smallest subnormal.
    # Work in those units so even a tiny remainder in width*x - sum survives.
    info = np.finfo(group.dtype)
    fractional_bits = info.nmant - info.minexp

    def units(value):
        numerator, denominator = float(value).as_integer_ratio()
        return numerator << (fractional_bits - (denominator.bit_length() - 1))

    width = len(group)
    total = sum(map(units, group))
    divisor = width << fractional_bits
    return np.fromiter(
        ((width * units(value) - total) / divisor for value in group),
        dtype=group.dtype,
        count=width,
    )


def _center_rows(rows):
    width = rows.shape[1]
    centered = np.empty_like(rows)
    # Bound temporaries for batches of short reductions. A single long row
    # uses the accurately summed fallback without allocating a scaled copy.
    batch_size = max(1, (1 << 17) // width)
    for start in range(0, len(rows), batch_size):
        block = rows[start : start + batch_size]
        out = centered[start : start + batch_size]
        exact = np.zeros(len(block), dtype=bool)
        if len(block) > 1:
            wide = block.astype(np.float64, copy=False)
            exponent = np.frexp(np.max(np.abs(wide), axis=1, keepdims=True))[1]
            shift = 52 - (width - 1).bit_length() - exponent
            scaled = np.ldexp(wide, shift)
            # On this common binary grid, both width*x and the sum fit in
            # 52 bits. Their difference fits in 53, so only division rounds.
            exact = np.all(
                np.isfinite(scaled)
                & (scaled == np.rint(scaled))
                & ((scaled != 0) | (wide == 0)),
                axis=1,
            )
            integers = scaled[exact]
            numerator = width * integers - integers.sum(axis=1, keepdims=True)
            out[exact] = np.ldexp(numerator / width, -shift[exact])
        for i in np.flatnonzero(~exact):
            out[i] = _center_wide_range(block[i])
    return centered


def centralization_golden(x, **kwargs):
    value = np.asarray(x)
    axes = _normalized_axes(_attr(kwargs, "axes", [-1]), value.ndim)
    native_types = (np.dtype("float16"), np.dtype("float32"))
    declared = kwargs.get("input_dtypes")
    if declared is not None:
        declared = np.asarray(declared).item()
    # Kernel/GEIR can also promote the dtype metadata together with the array.
    promoted = kwargs.get("golden_mode") == "Promote" and value.dtype == np.float64
    if promoted:
        valid = declared in (None, np.dtype("float32"), np.dtype("float64"))
    else:
        valid = value.dtype in native_types and (
            declared is None or declared in native_types
        )
    if not valid:
        raise TypeError(
            f"unsupported Centralization input dtype {value.dtype} (declared {declared})"
        )

    if value.size == 0:
        return [np.empty_like(value)]
    with np.errstate(invalid="ignore", over="ignore", under="ignore"):
        if all(value.shape[axis] == 1 for axis in axes):
            return [np.subtract(value, value)]
        kept = tuple(i for i in range(value.ndim) if i not in axes)
        order = kept + axes
        groups = value.transpose(order)
        width = math.prod(value.shape[i] for i in axes)
        result = _center_rows(groups.reshape(-1, width)).reshape(groups.shape)
        return [result.transpose(np.argsort(order))]


class _CentralizationCompose:
    """Independent PyTorch implementation used by the remote GPU comparator."""

    def __init__(self, *, axes=(-1,), **_):
        self.axes = axes

    def __call__(self, x, **_):
        return [_centralize(x, self.axes)]


class CentralizationSpec:
    @staticmethod
    def golden(x, **kwargs):
        return centralization_golden(x, **kwargs)

    third_party = {"torch": _CentralizationCompose}
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"},
    }


class CentralizationTfSpec:
    @staticmethod
    def golden(x, axes, **kwargs):
        if not isinstance(axes, (list, tuple, np.ndarray)) or np.ndim(axes) != 1:
            raise TypeError("axes must be a one-dimensional sequence of integers")
        # TTK can pass a TF list(int) attribute as a tuple of integral floats.
        axes = [
            int(axis)
            if isinstance(axis, (float, np.floating)) and axis.is_integer()
            else axis
            for axis in axes
        ]
        return centralization_golden(x, axes=axes, **kwargs)


__spec__ = {
    "centralization": "CentralizationSpec",
    "npu_device.npu_device.gen_npu_ops.Centralization": "CentralizationTfSpec",
}
__golden__ = {"kernel": {"centralization": "centralization_golden"}}
