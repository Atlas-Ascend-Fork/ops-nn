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

import numpy as np

# repeats_distribution controls how repeats is fitted to the output axis size:
# - unset or "uniform": allocate output axis size as evenly as possible.
# - "random": use TTK-generated random repeats as weights, then deterministically
#   scale them so their sum and the configured repeats range are both satisfied.
# TTK CSV examples (attributes column):
#   kernel: {'axis': 0, 'repeats': [1], 'repeats_distribution': 'uniform'}
#   aclnn:  {'dim': 0, 'outputSize': 6, 'repeats_distribution': 'random'}
# Omit repeats_distribution to use uniform by default.
__input__ = {
    "kernel": {"repeat_interleave": "repeat_interleave_input"},
    "aclnn": {
        # The Int variants take repeats as a scalar attribute, not a tensor.
        "aclnnRepeatInterleaveWithDim": "aclnn_repeat_interleave_input",
        "aclnnRepeatInterleave": "aclnn_repeat_interleave_input",
        "aclnnRepeatInterleaveTensor": "aclnn_repeat_interleave_tensor_input",
    },
}


def _fit(values, target, mode, bounds):
    low, high = bounds
    size = values.size
    if size == 0:
        if target:
            raise ValueError(
                f"cannot fit sum(repeats)={target} into an empty repeats tensor"
            )
        return values
    low = max(low, 0)
    if low > high or not size * low <= target <= size * high:
        raise ValueError(
            f"cannot fit sum(repeats)={target} into {size} values in [{low}, {high}]"
        )

    if mode in (None, "uniform"):
        base, remainder = divmod(target - size * low, size)
        result = np.full(size, low + base, dtype=np.int64)
        result[:remainder] += 1
        return result

    if target == values.sum() and np.all((values >= low) & (values <= high)):
        return values

    weights = np.maximum(values, 0)
    if int(weights.sum()) == 0:
        weights = np.ones(size, dtype=np.int64)

    result = low + (target - size * low) * weights // weights.sum()
    result = np.minimum(result, high)
    offset = target - int(result.sum())
    while offset:
        room = high - result if offset > 0 else result - low
        index = np.flatnonzero(room)
        if index.size == 0:
            raise ValueError(
                f"cannot fit sum(repeats)={target} into {size} values in [{low}, {high}]"
            )
        if abs(offset) < index.size:
            index = index[: abs(offset)]
            step = np.ones(index.size, dtype=np.int64)
        else:
            step = np.minimum(room[index], abs(offset) // index.size)
        result[index] += int(np.sign(offset)) * step
        offset -= int(np.sign(offset) * step.sum())
    return result


def _get_bounds(kwargs, target, input_index=1):
    ranges = kwargs.get("input_ranges") or ()
    bounds = ranges[input_index] if len(ranges) > input_index else None
    if not isinstance(bounds, (tuple, list)) or len(bounds) < 2:
        return 0, target
    low, high = bounds[:2]
    return (0 if low is None else int(low)), (target if high is None else int(high))


def _set_values(tensor, values):
    if hasattr(tensor, "copy_"):
        import torch

        tensor.copy_(torch.as_tensor(values, dtype=tensor.dtype, device=tensor.device))
    else:
        tensor[...] = np.asarray(values, dtype=tensor.dtype)


def repeat_interleave_input(x, repeats, *, axis=1000, **kwargs):
    """Make repeats sum to output[axis] within input_ranges[1]."""
    axis = int(np.asarray(axis).reshape(-1)[0])
    flatten = axis == 1000
    axis = 0 if flatten else axis % x.ndim

    shapes = kwargs.get("output_ori_shapes") or kwargs.get("output_shapes")
    target = int(shapes[0][axis]) if shapes and shapes[0] is not None else None

    values = np.asarray(repeats).reshape(-1).astype(np.int64)
    if target is not None and values.size == 1:
        axis_size = int(x.size) if flatten else int(x.shape[axis])
        if target % axis_size:
            raise ValueError(
                f"output axis size {target} is not divisible by input axis size {axis_size}"
            )
        repeat = target // axis_size
        values = _fit(
            values,
            repeat,
            kwargs.get("repeats_distribution"),
            _get_bounds(kwargs, repeat),
        )
    elif target is not None:
        values = _fit(
            values,
            target,
            kwargs.get("repeats_distribution"),
            _get_bounds(kwargs, target),
        )

    return [x, values.reshape(repeats.shape).astype(repeats.dtype)]


def aclnn_repeat_interleave_input(*args, **kwargs):
    """Adjust aclnn repeats in place to sum to outputSize within input_ranges[1]."""
    if len(args) == 5:
        x, repeats, dim, output_size, _ = args
        dim = int(dim)
        axis_size = int(x.shape[dim])
    elif len(args) == 4:
        x, repeats, output_size, _ = args
        axis_size = int(x.numel()) if hasattr(x, "numel") else int(x.size)
    else:
        return

    if not hasattr(repeats, "copy_") and not isinstance(repeats, np.ndarray):
        return

    target = int(output_size)
    if hasattr(repeats, "detach"):
        values = repeats.detach().cpu().numpy().reshape(-1).astype(np.int64)
    else:
        values = repeats.reshape(-1).astype(np.int64)

    if values.size == 1:
        if target % axis_size:
            raise ValueError(
                f"outputSize {target} is not divisible by axis size {axis_size}"
            )
        repeat = target // axis_size
        values = _fit(
            values,
            repeat,
            kwargs.get("repeats_distribution"),
            _get_bounds(kwargs, repeat),
        )
    else:
        values = _fit(
            values,
            target,
            kwargs.get("repeats_distribution"),
            _get_bounds(kwargs, target),
        )

    _set_values(repeats, values.reshape(repeats.shape))


def aclnn_repeat_interleave_tensor_input(*args, **kwargs):
    """Adjust repeats-only aclnn input in place so it sums to outputSize."""
    if len(args) < 2:
        return

    repeats, output_size = args[0], args[1]
    if not hasattr(repeats, "copy_") and not isinstance(repeats, np.ndarray):
        return

    target = int(output_size)
    if hasattr(repeats, "detach"):
        values = repeats.detach().cpu().numpy().reshape(-1).astype(np.int64)
    else:
        values = repeats.reshape(-1).astype(np.int64)

    values = _fit(
        values,
        target,
        kwargs.get("repeats_distribution"),
        _get_bounds(kwargs, target, 0),
    )
    _set_values(repeats, values.reshape(repeats.shape))
