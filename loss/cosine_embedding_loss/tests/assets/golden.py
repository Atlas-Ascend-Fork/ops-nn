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

"""Torch CPU golden for CosineEmbeddingLoss."""

import math

import numpy as np
import torch

__spec__ = {
    "cosine_embedding_loss": "CosineEmbeddingLossKernelSpec",
}

__golden__ = {"kernel": {"cosine_embedding_loss": "__golden_cosine_embedding_loss"}}

EPS = 1.0e-12

_KERNEL_TOLERANCE = {
    "float32": {"standard": "cross_check", "level": "L1"},
}


def _resolve(kwargs, margin, reduction):
    attrs = kwargs.get("attrs")
    if isinstance(attrs, dict):
        margin = attrs.get("margin", margin)
        reduction = attrs.get("reduction", reduction)
    return float(margin), str(reduction)


def _torch_dtype(dtype):
    if isinstance(dtype, torch.dtype):
        return dtype
    name = str(dtype)
    return {
        "float16": torch.float16,
        "float32": torch.float32,
        "float64": torch.float64,
        "bfloat16": torch.bfloat16,
        "int32": torch.int32,
        "int64": torch.int64,
    }.get(name, torch.float32)


def _output_dtype(kwargs, index, default):
    output_dtypes = kwargs.get("output_dtypes") or []
    if index >= len(output_dtypes):
        return default
    dtype = output_dtypes[index]
    if isinstance(dtype, (list, tuple)):
        dtype = dtype[0]
    return _torch_dtype(dtype) if dtype is not None else default


def cosine_embedding_loss_golden(
    x1, x2, target, margin=0.0, reduction="mean", **kwargs
):
    margin, reduction = _resolve(kwargs, margin, reduction)
    # GE stores the Float attribute at FP32 precision before any FP64 computation.
    margin = float(np.float32(margin))
    a = torch.as_tensor(np.asarray(x1))
    b = torch.as_tensor(np.asarray(x2))
    t = torch.as_tensor(np.asarray(target))
    compute_dtype = torch.promote_types(torch.float32, a.dtype)
    out_dtype = _output_dtype(kwargs, 0, compute_dtype)
    compute_dtype = torch.promote_types(compute_dtype, out_dtype)
    if a.dtype == torch.int32 and b.dtype == torch.int32:
        # TTK does not promote integer inputs. Keep the CPU oracle independent of FP32 kernels.
        compute_dtype = torch.float64
    chunked = _maybe_chunked_loss(a, b, t, margin, reduction, compute_dtype, out_dtype)
    if chunked is not None:
        return chunked.numpy()

    a, b = torch.broadcast_tensors(a, b)
    a = a.to(compute_dtype)
    b = b.to(compute_dtype)

    dot = torch.sum(a * b, dim=1)
    s1 = torch.sum(a * a, dim=1)
    s2 = torch.sum(b * b, dim=1)
    eps = torch.tensor(EPS, dtype=compute_dtype)
    denom = torch.sqrt(s1 + eps) * torch.sqrt(s2 + eps)
    cos = dot / denom

    cos, t = torch.broadcast_tensors(cos, t)
    pos = torch.tensor(1.0, dtype=compute_dtype) - cos
    neg = torch.maximum(
        torch.tensor(0.0, dtype=compute_dtype),
        cos - torch.tensor(margin, dtype=compute_dtype),
    )
    loss = torch.where(
        t == 1.0, pos, torch.where(t == -1.0, neg, torch.zeros_like(pos))
    )

    if reduction == "none":
        return loss.to(out_dtype).numpy()
    if reduction == "sum":
        return torch.sum(loss).reshape(1).to(out_dtype).numpy()
    denom_n = loss.numel() if loss.numel() > 0 else 1
    return (torch.sum(loss) / denom_n).reshape(1).to(out_dtype).numpy()


def __golden_cosine_embedding_loss(x1, x2, target, **kwargs):
    return [cosine_embedding_loss_golden(x1, x2, target, **kwargs)]


_cosine_embedding_loss_spec_golden = __golden_cosine_embedding_loss


# Bound the number of elements in each broadcast intermediate, including the feature axis.
_CHUNK_THRESHOLD = 4_000_000
_GPU_MAX_FEATURE_TILE = 64_000_000
_GPU_REDUCTION_TILE_TRIGGER = 4096


def _gpu_reduction_tile_budget(device, feature):
    free_bytes, _ = torch.cuda.mem_get_info(device)
    # Budget 16 bytes per feature element for casts, products, and loss
    # intermediates. Use at most a quarter of the available device memory.
    feature_budget = min(_GPU_MAX_FEATURE_TILE, free_bytes // 64)
    return max(_CHUNK_THRESHOLD, feature_budget) // feature


def _loss_tiles(shape, budget):
    steps = []
    for extent in reversed(shape):
        step = max(1, min(extent, budget))
        steps.append(step)
        budget = max(1, budget // step)
    steps.reverse()
    counts = tuple((n + s - 1) // s for n, s in zip(shape, steps))
    for coords in np.ndindex(counts):
        yield tuple(slice(i * s, (i + 1) * s) for i, s in zip(coords, steps))


def _broadcast_slice(tensor, index):
    # Missing leading dimensions and singleton axes are broadcast, not sliced.
    index = index[len(index) - tensor.ndim :]
    return tensor[
        tuple(slice(None) if n == 1 else s for n, s in zip(tensor.shape, index))
    ]


def _block_cosine(a, b, dtype):
    # The feature axis is last. Merge its partial sums before taking the norms.
    feature = a.shape[-1]
    for start in range(0, max(1, feature), _CHUNK_THRESHOLD):
        stop = start + _CHUNK_THRESHOLD
        x = a[..., start:stop].to(dtype)
        y = b[..., start:stop].to(dtype)
        dot = (x * y).sum(-1)
        s1 = (x * x).sum(-1)
        s2 = (y * y).sum(-1)
        if start == 0:
            total_dot, total_s1, total_s2 = dot, s1, s2
        else:
            total_dot += dot
            total_s1 += s1
            total_s2 += s2
    return total_dot / ((total_s1 + EPS).sqrt() * (total_s2 + EPS).sqrt())


def _merge_partial(partials, subtotal):
    # Binary-tree accumulation keeps the reference dtype and O(log(tiles)) scalars.
    for level, previous in enumerate(partials):
        if previous is None:
            partials[level] = subtotal
            return
        subtotal = previous + subtotal
        partials[level] = None
    partials.append(subtotal)


def _zero_negative_reduction(
    x1, x2, target, feature, margin, reduction, compute_dtype, out_dtype
):
    if reduction not in ("mean", "sum") or feature <= 0:
        return None
    if not math.isfinite(margin) or margin < 0:
        return None

    limits = torch.finfo(compute_dtype)
    if margin > limits.max or not (x1.device == x2.device == target.device):
        return None
    inputs = (x1, x2, target)
    supported = (
        torch.float16,
        torch.bfloat16,
        torch.float32,
        torch.float64,
        torch.int32,
        torch.int64,
    )
    if any(tensor.numel() == 0 or tensor.dtype not in supported for tensor in inputs):
        return None

    target_min, target_max = (value.item() for value in torch.aminmax(target))
    if target_min != -1 or target_max != -1:
        return None
    a_min, a_max = (value.item() for value in torch.aminmax(x1))
    b_min, b_max = (value.item() for value in torch.aminmax(x2))
    bounds = (a_min, a_max, b_min, b_max)
    if not all(math.isfinite(value) for value in bounds):
        return None
    if not ((a_min >= 0 and b_max <= 0) or (a_max <= 0 and b_min >= 0)):
        return None

    # Keep dot, squared norms, and the product of norms finite in the compute
    # dtype, with headroom for rounding during accumulation and normalization.
    max_abs = math.sqrt((limits.max / 16) / feature)
    if max(abs(value) for value in bounds) > max_abs:
        return None

    return torch.zeros((1,), dtype=out_dtype, device=x1.device)


def _independent_label_reduction(
    a, b, target, margin, reduction, dtype, out_dtype, tile_budget
):
    # Each native cosine pairs with every label exactly once when their varying
    # axes are disjoint. Test this against the physical input shapes, from the right.
    cosine_shape = a.shape[:-1]
    if any(
        c != 1 and t != 1
        for c, t in zip(reversed(cosine_shape), reversed(target.shape))
    ):
        return None

    counts = torch.zeros(2, dtype=torch.int64, device=target.device)
    for index in _loss_tiles(target.shape, _CHUNK_THRESHOLD):
        labels = target[index]
        counts[0] += torch.count_nonzero(labels == 1)
        counts[1] += torch.count_nonzero(labels == -1)
    positive, negative = counts.tolist()
    total = torch.zeros((), dtype=dtype, device=a.device)
    if positive or negative:
        partials = []
        for index in _loss_tiles(cosine_shape, tile_budget):
            vectors = index + (slice(None),)
            cosine = _block_cosine(a[vectors], b[vectors], dtype)
            # Skip absent labels just as torch.where would. Multiplying a NaN
            # contribution by zero would incorrectly poison an unselected branch.
            subtotal = (1 - cosine).sum() * positive if positive else None
            if negative:
                neg = (cosine - margin).clamp_min(0).sum() * negative
                subtotal = neg if subtotal is None else subtotal + neg
            _merge_partial(partials, subtotal)
        for part in reversed(partials):
            if part is not None:
                total += part
    if reduction == "mean":
        total /= math.prod(cosine_shape) * target.numel()
    return total.to(out_dtype).reshape(1)


def _gpu_reduction_plan(cosine_shape, target_shape, loss_size, feature, reduction):
    """Choose a GPU reduction schedule based on the broadcast work and layout."""
    if reduction not in ("mean", "sum"):
        return None
    cosine_size = math.prod(cosine_shape)
    tile_budget = max(1, _CHUNK_THRESHOLD // max(1, feature))
    if loss_size <= tile_budget * _GPU_REDUCTION_TILE_TRIGGER:
        return None

    # Buffer compact native cosine values when the labels replicate them extensively.
    if (
        0 < cosine_size <= _CHUNK_THRESHOLD
        and feature <= _CHUNK_THRESHOLD
        and loss_size >= 256 * cosine_size
    ):
        return "cache_cosine"

    # Large, independent label axes can be reduced by counting the label populations.
    if cosine_size >= 2**29 and loss_size > cosine_size and 2 <= feature <= 32:
        overlap = any(
            c != 1 and t != 1
            for c, t in zip(reversed(cosine_shape), reversed(target_shape))
        )
        if not overlap:
            return "count_labels"

    # Increase tile size for narrow feature reductions with per-position labels.
    # Keep the reference schedule for a single label broadcast across the result.
    if (
        reduction == "sum"
        and loss_size == cosine_size
        and math.prod(target_shape) > 1
        and 8 <= feature <= 32
        and feature % 8 == 0
    ):
        return "larger_tiles"
    return None


def _shared_feature_negative_mean(x1, x2, margin, dtype):
    """Evaluate a negative-label mean from native x1 rows and compact x2 coefficients."""
    shared, width = x1.shape
    outer, feature, inner, _, _ = x2.shape
    compact = x2[..., 0].to(dtype)
    coeff = compact.sum(dim=1) / (compact.square().sum(dim=1) + EPS).sqrt()
    coeff = coeff.permute(2, 0, 1).reshape(shared, outer * inner).sort(dim=1).values
    prefix = torch.cat((coeff.new_zeros((shared, 1)), coeff.cumsum(dim=1)), dim=1)
    # All coefficients are negative. A normalized x1 value below the first threshold
    # activates every hinge, and one above the second activates none.
    limits = torch.stack((margin / coeff[:, 0], margin / coeff[:, -1]), dim=1).tolist()
    partials = []
    coefficient_count = outer * inner
    for values, sorted_coeff, sums, (all_active, all_inactive) in zip(
        x1, coeff, prefix, limits
    ):
        for tile in values.split(_CHUNK_THRESHOLD):
            native = tile.to(dtype)
            rms = native.square().mul_(feature).add_(EPS).sqrt_()
            normalized = native / rms
            full = normalized <= all_active
            subtotal = torch.where(
                full, normalized * sums[-1] - coefficient_count * margin, 0.0
            ).sum()
            # Use a prefix-sum lookup only for values between the thresholds.
            boundary = normalized[
                (normalized > all_active) & (normalized < all_inactive)
            ]
            if boundary.numel():
                first = torch.searchsorted(sorted_coeff, margin / boundary, right=True)
                active_coeff_sum = sums[-1] - sums[first]
                loss = (
                    boundary * active_coeff_sum
                    - (coefficient_count - first).to(dtype) * margin
                )
                subtotal += loss.clamp_min_(0.0).sum()
            _merge_partial(partials, subtotal)
    total = x1.new_zeros((), dtype=dtype)
    for part in reversed(partials):
        if part is not None:
            total += part
    return (total / (shared * width * coefficient_count)).reshape(1)


def _try_shared_feature_negative_mean(x1, x2, target, margin, out_dtype):
    if (
        x1.dtype != torch.float32
        or x2.dtype != torch.float32
        or target.dtype != torch.float16
        or x1.ndim != 2
        or x2.ndim != 5
        or target.numel() != 1
        or x1.shape[1] < (1 << 23)
        or not x1.is_contiguous()
        or not x2.is_contiguous()
        or x2.shape[-2] != x1.shape[0]
        or x2.shape[-1] != 1
        or not (2 <= x2.shape[1] <= 8 and 16 <= x2.shape[0] * x2.shape[2] <= 64)
        or not (-1.0 <= margin < 0.0)
        or target.item() != -1.0
    ):
        return None
    x1_min, x1_max = torch.aminmax(x1)
    x2_min, x2_max = torch.aminmax(x2)
    a_min, a_max, b_min, b_max = torch.stack((x1_min, x1_max, x2_min, x2_max)).tolist()
    # Bound squares and products and preserve exceptional-value behavior in the original path.
    if not (-1e6 <= a_min <= a_max <= 1e6 and -1e6 <= b_min <= b_max <= -1e-6):
        return None
    return _shared_feature_negative_mean(x1, x2, margin, torch.float32).to(out_dtype)


def _maybe_chunked_loss(
    x1,
    x2,
    target,
    margin,
    reduction,
    compute_dtype,
    out_dtype,
    *,
    enable_gpu_reduction=False,
):
    a, b = torch.broadcast_tensors(x1, x2)
    if a.ndim < 2:
        raise ValueError("broadcast rank of x1 and x2 must be at least 2")
    loss_shape = torch.broadcast_shapes(a.shape[:1] + a.shape[2:], target.shape)
    size = math.prod(loss_shape)
    if max(a.numel(), size) <= _CHUNK_THRESHOLD:
        return None

    zero = _zero_negative_reduction(
        x1, x2, target, a.shape[1], margin, reduction, compute_dtype, out_dtype
    )
    if zero is not None:
        return zero

    if enable_gpu_reduction and reduction == "mean" and size >= (1 << 33):
        factored = _try_shared_feature_negative_mean(x1, x2, target, margin, out_dtype)
        if factored is not None:
            return factored

    a, b = a.movedim(1, -1), b.movedim(1, -1)
    feature = a.shape[-1]
    if reduction == "none":
        out = torch.empty(loss_shape, dtype=out_dtype, device=a.device)
    else:
        partials = []
    tile_budget = max(1, _CHUNK_THRESHOLD // max(1, feature))
    cosine = None
    cosine_shape = a.shape[:-1]
    plan = (
        _gpu_reduction_plan(cosine_shape, target.shape, size, feature, reduction)
        if enable_gpu_reduction
        else None
    )
    if plan == "count_labels":
        independent = _independent_label_reduction(
            a, b, target, margin, reduction, compute_dtype, out_dtype, tile_budget
        )
        if independent is not None:
            return independent
    elif plan == "cache_cosine":
        cosine = torch.empty(cosine_shape, dtype=compute_dtype, device=a.device)
        for index in _loss_tiles(cosine_shape, tile_budget):
            vectors = index + (slice(None),)
            cosine[index] = _block_cosine(a[vectors], b[vectors], compute_dtype)
        tile_budget = _CHUNK_THRESHOLD
    elif plan == "larger_tiles":
        tile_budget = _gpu_reduction_tile_budget(a.device, feature)
    for index in _loss_tiles(loss_shape, tile_budget):
        if cosine is None:
            vectors = index + (slice(None),)
            cos = _block_cosine(
                _broadcast_slice(a, vectors),
                _broadcast_slice(b, vectors),
                compute_dtype,
            )
        else:
            cos = _broadcast_slice(cosine, index)
        t = _broadcast_slice(target, index)
        loss = torch.where(
            t == 1, 1 - cos, torch.where(t == -1, (cos - margin).clamp_min(0), 0.0)
        )
        if reduction == "none":
            out[index] = loss
        else:
            subtotal = loss.sum()
            # One check after selecting labels avoids scanning a huge all-NaN aggregate.
            if not partials and torch.isnan(subtotal).item():
                return subtotal.to(out_dtype).reshape(1)
            _merge_partial(partials, subtotal)
    if reduction == "none":
        return out
    out = torch.zeros((), dtype=compute_dtype, device=a.device)
    for part in reversed(partials):
        if part is not None:
            out += part
    if reduction != "sum":
        out /= max(1, size)
    return out.to(out_dtype).reshape(1)


class _CosineEmbeddingLossCompose:
    """Third-party reference executed on the remote GPU server."""

    def __init__(self, margin=0.0, reduction="mean", **kwargs):
        self.margin, self.reduction = _resolve(kwargs, margin, reduction)

    def __call__(self, x1, x2, target, **kwargs):
        chunked = _maybe_chunked_loss(
            x1,
            x2,
            target,
            self.margin,
            self.reduction,
            torch.float32,
            torch.float32,
            enable_gpu_reduction=x1.is_cuda and x2.is_cuda and target.is_cuda,
        )
        if chunked is not None:
            return [chunked]
        x1 = x1.to(torch.float32)
        x2 = x2.to(torch.float32)
        target = target.to(torch.float32)
        x1, x2 = torch.broadcast_tensors(x1, x2)
        dot = torch.sum(x1 * x2, dim=1, dtype=torch.float32)
        s1 = torch.sum(x1 * x1, dim=1, dtype=torch.float32)
        s2 = torch.sum(x2 * x2, dim=1, dtype=torch.float32)
        denom = torch.sqrt(s1 + EPS) * torch.sqrt(s2 + EPS)
        cos = dot / denom
        cos, target = torch.broadcast_tensors(cos, target)
        pos = 1.0 - cos
        neg = torch.maximum(
            torch.zeros((), dtype=torch.float32, device=cos.device),
            cos - self.margin,
        )
        loss = torch.where(
            target == 1.0,
            pos,
            torch.where(target == -1.0, neg, torch.zeros_like(pos)),
        )
        if self.reduction == "none":
            return [loss.to(torch.float32)]
        if self.reduction == "sum":
            return [torch.sum(loss, dtype=torch.float32).reshape(1)]
        denom_n = loss.numel() if loss.numel() > 0 else 1
        return [(torch.sum(loss, dtype=torch.float32) / denom_n).reshape(1)]


class CosineEmbeddingLossKernelSpec:
    golden = _cosine_embedding_loss_spec_golden
    third_party = {"torch": _CosineEmbeddingLossCompose}
    tolerance = _KERNEL_TOLERANCE


# 【不存在】aclnn 通路: CMakeLists.txt 使用 ACLNNTYPE aclnn_exclude.
# 【不存在】e2e 通路: 未发现 torch_npu eager/aten 绑定到 CosineEmbeddingLoss.
