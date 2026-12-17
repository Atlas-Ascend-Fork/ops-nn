#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""IndexPutV2 CPU and third-party references for ops-test-kit.

Use native PyTorch write order. Conflicting replacements can differ across
devices even when each device is repeatable. TTK owns comparison and profiling.
The active TTK route selects the spec for shared graph names. Kernel retains the
backend's current mode. Other routes use the effective CLI and case level.
For torch.index_put_, pass this same file to both --plugin and --signature.
"""

# Legacy Kernel plugins register a single ndarray result by literal name.
__golden__ = {
    "kernel": {
        "index_put_v2": "index_put_v2_golden",
    },
}

from contextlib import contextmanager
from functools import wraps
from numbers import Integral

import numpy as np
import torch


# TTK's --signature reader scans Python literals for dispatcher schemas.
TORCH_INDEX_PUT_SCHEMA = (
    "torch.index_put_(Tensor(a!) self, Tensor?[] indices, Tensor values, "
    "bool accumulate=False) -> Tensor(a!)"
)
_MISSING = object()


def _tensor(value):
    if isinstance(value, torch.Tensor):
        return value
    array = np.asarray(value)
    if array.dtype.name == "bfloat16":
        return torch.from_numpy(array.view(np.int16)).view(torch.bfloat16)
    return torch.from_numpy(array)


def _checked_level(level):
    if (
        isinstance(level, bool)
        or not isinstance(level, Integral)
        or level not in (0, 1, 2, 3)
    ):
        raise ValueError("deterministic_level must be an integer from 0 through 3")
    return int(level)


def _put_selected_axes(x, indices, values, accumulate):
    """Apply the axis selection supplied by the ACLNN or graph contract."""
    if len(indices) > x.ndim:
        raise IndexError("more indices than input dimensions")
    indices = list(indices)
    while indices and indices[-1] is None:
        indices.pop()
    if all(index is not None for index in indices):
        return x.clone().index_put_(tuple(indices), values, accumulate=accumulate)

    active_axes, tensors = [], []
    axis = 0
    for index in indices:
        if index is None:
            axis += 1
        elif index.dtype in (torch.bool, torch.uint8):
            end = axis + index.ndim
            if index.ndim == 0 or tuple(index.shape) != tuple(x.shape[axis:end]):
                raise IndexError(
                    "mask must match the indexed axes when combined with skipped axes"
                )
            active_axes.extend(range(axis, end))
            tensors.extend(index.nonzero(as_tuple=True))
            axis = end
        else:
            active_axes.append(axis)
            tensors.append(index)
            axis += 1
    if axis > x.ndim:
        raise IndexError("more indexed axes than input dimensions")
    remaining = [dim for dim in range(x.ndim) if dim not in active_axes]
    order = active_axes + remaining
    # A contiguous advanced group appears after the leading basic dimensions.
    # In the permuted view, the same group is at the front.
    prefix = active_axes[0]
    if prefix and active_axes[-1] - prefix + 1 == len(active_axes) and values.ndim:
        advanced = torch.broadcast_shapes(*(idx.shape for idx in tensors))
        suffix = active_axes[-1] + 1
        target = (*x.shape[:prefix], *advanced, *x.shape[suffix:])
        values = values.broadcast_to(target).movedim(
            tuple(range(prefix, prefix + len(advanced))), tuple(range(len(advanced)))
        )
    result = x.clone()
    result.permute(order).index_put_(tuple(tensors), values, accumulate=accumulate)
    return result


@contextmanager
def _deterministic_mode(level):
    previous = torch.get_deterministic_debug_mode()
    requested = 2 if _checked_level(level) else 0
    if previous == requested:
        yield
        return
    torch.set_deterministic_debug_mode(requested)
    try:
        yield
    finally:
        torch.set_deterministic_debug_mode(previous)


def aclnn_reference(
    self_ref=_MISSING,
    indices=_MISSING,
    values=_MISSING,
    accumulate=False,
    unsafe=False,
    *,
    deterministic_level=None,
    **kwargs,
):
    # TTK can supply the ACLNN header's parameter name through its keyword pool.
    if "selfRef" in kwargs:
        if self_ref is not _MISSING:
            raise TypeError("self_ref and selfRef refer to the same argument")
        self_ref = kwargs.pop("selfRef")
    if self_ref is _MISSING or indices is _MISSING or values is _MISSING:
        raise TypeError("aclnn_reference requires self_ref, indices and values")
    if (
        self_ref.ndim > 8
        or len(indices) > self_ref.ndim
        or any(i is None for i in indices)
    ):
        raise ValueError("ACLNN expects up to eight axes and tensor indices")
    # ACLNN uses zero-length placeholders for skipped axes.
    axes = [i if i.numel() else None for i in indices]
    if any(
        i is not None and i.dtype not in (torch.int32, torch.int64, torch.bool)
        for i in axes
    ):
        raise TypeError("ACLNN indices must be int32, int64 or bool")
    with _deterministic_mode(deterministic_level):
        return [_put_selected_axes(self_ref, axes, values, accumulate)]


def torch_reference(
    self,
    indices,
    values,
    accumulate=False,
    unsafe=False,
    *,
    deterministic_level=None,
    **kwargs,
):
    with _deterministic_mode(deterministic_level):
        return [
            torch.index_put_(
                self.clone(), tuple(indices), values, accumulate=accumulate
            )
        ]


def _graph_reference(
    x, value, indexed_sizes, indices, accumulate, level=None, *, sorted_path=True
):
    x, value = _tensor(x), _tensor(value)
    if x.dtype != value.dtype:
        raise TypeError("x and value must have the same dtype")
    if accumulate and x.dtype in (torch.int8, torch.uint8):
        raise ValueError("IndexPutV2 does not support INT8/UINT8 with accumulate=true")

    mask = _tensor(indexed_sizes).reshape(-1).tolist()
    if (
        len(mask) > x.ndim
        or any(flag not in (0, 1) for flag in mask)
        or sum(mask) != len(indices)
    ):
        raise ValueError("indexed_sizes must select one input axis per index tensor")

    tensors = [_tensor(index) for index in indices]
    index_shape = tensors[0].shape
    if any(index.shape != index_shape for index in tensors[1:]):
        raise ValueError("indices must be expanded to a common shape")

    selected = [axis for axis, flag in enumerate(mask) if flag]
    remaining = [size for axis, size in enumerate(x.shape) if axis not in selected]
    # Separated advanced indices move the index dimensions to the front.
    start = selected[0] if selected[-1] - selected[0] + 1 == len(selected) else 0
    target = (*remaining[:start], *index_shape, *remaining[start:])
    if tuple(value.shape) != target:
        raise ValueError(f"value must be expanded to the indexed shape {target}")

    source = iter(tensors)
    axes = [next(source) if selected_axis else None for selected_axis in mask]
    if level is None:
        return _put_selected_axes(x, axes, value, accumulate)
    with _deterministic_mode(level):
        # The sorted GEIR path accumulates duplicate updates in FP32 and
        # rounds once when writing each destination back to x.
        if (
            level == 1
            and sorted_path
            and accumulate
            and x.dtype in (torch.float16, torch.bfloat16)
        ):
            result = _put_selected_axes(x.float(), axes, value.float(), True)
            return result.to(x.dtype)
        return _put_selected_axes(x, axes, value, accumulate)


def kernel_reference(
    x, value, indexed_sizes, indexed_strides, indices, accumulate=False, **kwargs
):
    return [_graph_reference(x, value, indexed_sizes, indices, accumulate)]


def geir_reference(
    x,
    value,
    indexed_sizes,
    indexed_strides,
    indices,
    accumulate=False,
    *,
    deterministic_level=None,
    golden_use_sort=True,
    **kwargs,
):
    level = _checked_level(deterministic_level)
    # TTK uses one reference per case and does not pass the active graph mode.
    # Use golden_use_sort=False for cases targeting the IndexPutV3 fallback.
    return [
        _graph_reference(
            x,
            value,
            indexed_sizes,
            indices,
            accumulate,
            level,
            sorted_path=golden_use_sort,
        )
    ]


def _array(result, source):
    result = result.detach().cpu()
    if result.dtype == torch.bfloat16:
        if isinstance(source, np.ndarray) and source.dtype.name == "bfloat16":
            return result.contiguous().view(torch.int16).numpy().view(source.dtype)
        return result.float().numpy()
    return result.numpy()


def kernel_golden(
    x, value, indexed_sizes, indexed_strides, indices, accumulate=False, **kwargs
):
    (result,) = kernel_reference(
        x, value, indexed_sizes, indexed_strides, indices, accumulate, **kwargs
    )
    return [_array(result, x)]


def index_put_v2_golden(
    x, value, indexed_sizes, indexed_strides, indices, *, accumulate=False, **kwargs
):
    (result,) = kernel_golden(
        x,
        value,
        indexed_sizes,
        indexed_strides,
        indices,
        accumulate=accumulate,
        **kwargs,
    )
    return result


def geir_golden(
    x,
    value,
    indexed_sizes,
    indexed_strides,
    indices,
    accumulate=False,
    *,
    deterministic_level=None,
    golden_use_sort=True,
    **kwargs,
):
    (result,) = geir_reference(
        x,
        value,
        indexed_sizes,
        indexed_strides,
        indices,
        accumulate,
        deterministic_level=deterministic_level,
        golden_use_sort=golden_use_sort,
    )
    return [_array(result, x)]


# CPU tensors (already promoted when requested) and XPU tensors are supplied
# by TTK. index_put_ writes only to the private output across profiling runs.
class AclnnTorch:
    __call__ = staticmethod(aclnn_reference)


class EagerTorch:
    __call__ = staticmethod(torch_reference)


class KernelTorch:
    __call__ = staticmethod(kernel_reference)


class GeirTorch:
    __call__ = staticmethod(geir_reference)


class AclnnIndexPutImplTestSpec:
    golden = staticmethod(aclnn_reference)
    third_party = {"torch": AclnnTorch}
    tolerance = {
        dtype: {"standard": "binary_equal"}
        for dtype in ("bool", "uint8", "int8", "int16", "int32", "int64")
    }
    tolerance.update(
        {
            dtype: {"standard": "cross_check"}
            for dtype in ("float16", "bfloat16", "float32")
        }
    )


class TorchIndexPutTestSpec(AclnnIndexPutImplTestSpec):
    golden = staticmethod(torch_reference)
    third_party = {"torch": EagerTorch}


class KernelIndexPutV2TestSpec(AclnnIndexPutImplTestSpec):
    golden = staticmethod(kernel_golden)
    third_party = {"torch": KernelTorch}


class GeirIndexPutV2TestSpec(AclnnIndexPutImplTestSpec):
    golden = staticmethod(geir_golden)
    third_party = {"torch": GeirTorch}


def _with_cli_level(reference, cli_level, *, geir):
    @wraps(reference)
    def run(*args, deterministic_level=None, **kwargs):
        # ACLNN/E2E let a case select a batch level only when CLI level is zero.
        # GEIR instead builds the graph from its CLI level alone.
        level = cli_level
        batch_level = kwargs.get("batch_deterministic_level")
        if not geir and cli_level == 0 and batch_level is not None:
            level = _checked_level(batch_level)
        if (
            deterministic_level is not None
            and _checked_level(deterministic_level) != level
        ):
            raise ValueError(
                f"case deterministic_level={deterministic_level} disagrees with effective level {level}"
            )
        return reference(*args, deterministic_level=level, **kwargs)

    return run


def _level_spec(base, cli_level):
    # TTK sends the selected class name and the unchanged source to the XPU
    # service. Give each batch configuration an importable name on both hosts.
    geir = base is GeirIndexPutV2TestSpec
    name = f"{base.__name__}DL{cli_level}"
    torch_call = _with_cli_level(
        base.third_party["torch"].__call__, cli_level, geir=geir
    )
    provider = type(f"{name}Torch", (), {"__call__": staticmethod(torch_call)})
    return type(
        name,
        (base,),
        {
            "golden": staticmethod(_with_cli_level(base.golden, cli_level, geir=geir)),
            "third_party": {"torch": provider},
        },
    )


# The remote loader looks these up without a local TTK runner or CLI.
for _base, _levels in (
    (AclnnIndexPutImplTestSpec, range(4)),
    (TorchIndexPutTestSpec, range(4)),
    (GeirIndexPutV2TestSpec, range(2)),
):
    for _level in _levels:
        _spec = _level_spec(_base, _level)
        globals()[_spec.__name__] = _spec


def _spec_names(*operators):
    """Match TTK's snake_to_pascal(op_name) + TestSpec discovery convention."""
    return {
        "".join(part.capitalize() for part in op.split("_")) + "TestSpec"
        for op in operators
    }


_ACLNN_SPECS = _spec_names("aclnnIndexPutImpl")
_GRAPH_SPECS = _spec_names("IndexPutV2", "index_put_v2", "index_put_v2_apt")
_EAGER_SPECS = _spec_names(
    "torch.index_put",
    "torch.index_put_",
    "torch.Tensor.index_put",
    "torch.Tensor.index_put_",
    "torch._index_put_impl_",
    "torch.ops.aten.index_put",
    "torch.ops.aten.index_put_",
    "torch.ops.aten._index_put_impl_",
)


def __getattr__(name):
    """Resolve the requested TestSpec using the active local TTK route."""
    if name not in _ACLNN_SPECS | _GRAPH_SPECS | _EAGER_SPECS:
        raise AttributeError(name)
    from ttk.switches import SWITCHES

    switches = SWITCHES.active()
    mode = switches.test_mode
    if name in _GRAPH_SPECS and mode in ("op", "kernel"):
        return KernelIndexPutV2TestSpec
    level = _checked_level(switches.deterministic_level)
    if name in _GRAPH_SPECS and mode == "geir":
        if level not in (0, 1):
            raise ValueError("GEIR supports --dl=0 or --dl=1 for IndexPutV2")
        base = GeirIndexPutV2TestSpec
    elif name in _ACLNN_SPECS and mode == "aclnn":
        base = AclnnIndexPutImplTestSpec
    elif name in _EAGER_SPECS and mode == "framework-api":
        base = TorchIndexPutTestSpec
    else:
        raise ValueError(f"{name} is incompatible with TTK route {mode!r}")
    return globals()[f"{base.__name__}DL{level}"]
