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

import inspect

import numpy as np

__spec__ = {
    "scatter_non_aliasing_add": "ScatterNonAliasingAddKernelSpec",
    "tf.raw_ops.ScatterNdNonAliasingAdd": "TfScatterNdNonAliasingAddSpec",
}


def _import_tensorflow():
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError(
            "tensorflow is not installed; _numpy_scatter_add is the CPU reference"
        ) from exc
    return tf


def _scatter_nd_non_aliasing_add(input, indices, updates, bad_indices_policy=""):
    """Call both the TF 2.6 and newer raw-op signatures."""
    tf = _import_tensorflow()
    kwargs = {
        "input": input,
        "indices": indices,
        "updates": updates,
    }
    if (
        "bad_indices_policy"
        in inspect.signature(tf.raw_ops.ScatterNdNonAliasingAdd).parameters
    ):
        kwargs["bad_indices_policy"] = bad_indices_policy
    return tf.raw_ops.ScatterNdNonAliasingAdd(**kwargs)


def _to_numpy(value):
    return value.numpy() if hasattr(value, "numpy") else np.asarray(value)


def _shape_of(value):
    if hasattr(value, "shape"):
        return tuple(int(d) for d in value.shape)
    return tuple(int(d) for d in np.shape(value))


def _size_of(shape):
    size = 1
    for dim in shape:
        size *= dim
    return size


def _reshape_rank1_indices(input_tensor, indices, updates):
    tf = _import_tensorflow()
    if indices.shape.rank == 1:
        index_depth = int(indices.shape[-1])
        tail_shape = tuple(int(d) for d in input_tensor.shape[index_depth:])
        updates_shape = tuple(int(d) for d in updates.shape)
        if tail_shape:
            if updates_shape != tail_shape:
                raise ValueError(
                    f"updates shape {updates_shape} does not match expected "
                    f"{tail_shape} for rank-1 indices"
                )
        elif updates_shape not in ((), (1,)):
            raise ValueError(
                f"updates shape {updates_shape} does not match scalar slice "
                "for rank-1 indices"
            )
        indices = tf.reshape(indices, (1, index_depth))
        updates = tf.reshape(
            updates,
            (1,) + tail_shape,
        )
    return indices, updates


def _needs_numpy_scatter(x_shape, indices_shape, updates_shape):
    if len(updates_shape) == 0:
        return True
    if indices_shape[-1] > 5:
        return True
    index_depth = indices_shape[-1]
    limit = int(np.iinfo(np.int32).max)
    if x_shape and x_shape[0] > limit:
        return True
    slice_size = _size_of(x_shape[index_depth:])
    return (
        slice_size > limit
        or _size_of(indices_shape) > limit
        or _size_of(updates_shape) > limit
    )


def _use_chunked_tf(x_shape, indices_shape):
    if indices_shape[-1] > 5:
        return False
    limit = int(np.iinfo(np.int32).max)
    if x_shape and x_shape[0] > limit:
        return False
    index_depth = indices_shape[-1]
    if _size_of(x_shape[index_depth:]) <= limit:
        return False
    return _size_of(x_shape[:index_depth]) <= limit


def _tf_chunked_scatter_add(input_tensor, indices, updates):
    tf = _import_tensorflow()
    x_shape = _shape_of(input_tensor)
    indices_shape = _shape_of(indices)
    index_depth = indices_shape[-1]
    num_slices = _size_of(x_shape[:index_depth])
    slice_size = _size_of(x_shape[index_depth:])
    num_updates = _size_of(indices_shape[:-1])
    x_2d = tf.reshape(input_tensor, (num_slices, slice_size))
    updates_2d = tf.reshape(updates, (num_updates, slice_size))
    indices_i64 = tf.cast(tf.reshape(indices, (num_updates, index_depth)), tf.int64)
    rows = tf.zeros((num_updates,), dtype=tf.int64)
    for dim in range(index_depth):
        stride = _size_of(x_shape[dim + 1 : index_depth])
        rows = rows + indices_i64[:, dim] * stride
    rows = tf.reshape(rows, (num_updates, 1))
    chunk = 1 << 27
    outputs = []
    for start in range(0, slice_size, chunk):
        width = min(chunk, slice_size - start)
        outputs.append(
            tf.raw_ops.ScatterNdNonAliasingAdd(
                input=x_2d[:, start : start + width],
                indices=rows,
                updates=updates_2d[:, start : start + width],
            )
        )
    if len(outputs) == 1:
        y_2d = outputs[0]
    else:
        y_2d = tf.concat(outputs, axis=1)
    return tf.reshape(y_2d, x_shape)


def _numpy_scatter_add(x, indices, updates):
    y = np.array(x, copy=True)
    idx = np.asarray(indices)
    upd = np.asarray(updates)
    if y.size == 0 or idx.size == 0 or upd.size == 0:
        return y
    index_depth = idx.shape[-1]
    tail = y.shape[index_depth:]
    if idx.ndim == 1:
        if tail:
            if upd.shape != tail:
                raise ValueError(
                    f"updates shape {upd.shape} does not match expected "
                    f"{tail} for rank-1 indices"
                )
        elif upd.shape not in ((), (1,)):
            raise ValueError(
                f"updates shape {upd.shape} does not match scalar slice "
                "for rank-1 indices"
            )
        idx = idx.reshape(1, index_depth)
    else:
        expected = idx.shape[:-1] + tail
        if upd.shape != expected:
            raise ValueError(
                f"updates shape {upd.shape} does not match expected {expected}"
            )
        idx = idx.reshape(-1, index_depth)
    upd = upd.reshape((idx.shape[0],) + tail)
    for i in range(idx.shape[0]):
        y[tuple(int(v) for v in idx[i])] += upd[i]
    return y


class ScatterNonAliasingAddKernelSpec:
    @staticmethod
    def golden(x, indices, updates, **kwargs):
        x_shape = _shape_of(x)
        indices_shape = _shape_of(indices)
        updates_shape = _shape_of(updates)
        if (
            _size_of(x_shape) == 0
            or _size_of(indices_shape) == 0
            or _size_of(updates_shape) == 0
        ):
            return np.array(_to_numpy(x), copy=True)
        if _needs_numpy_scatter(x_shape, indices_shape, updates_shape):
            return _numpy_scatter_add(
                _to_numpy(x), _to_numpy(indices), _to_numpy(updates)
            )
        tf = _import_tensorflow()
        x = tf.convert_to_tensor(x)
        indices = tf.convert_to_tensor(indices)
        updates = tf.convert_to_tensor(updates)
        indices, updates = _reshape_rank1_indices(x, indices, updates)
        out = tf.raw_ops.ScatterNdNonAliasingAdd(
            input=x,
            indices=indices,
            updates=updates,
        )
        out = out.numpy()
        return out

    class ThirdPartyImpl:
        """TensorFlow GPU golden。"""

        def __init__(self, x, indices, updates, **kwargs):
            x_shape = _shape_of(x)
            indices_shape = _shape_of(indices)
            updates_shape = _shape_of(updates)
            empty = (
                _size_of(x_shape) == 0
                or _size_of(indices_shape) == 0
                or _size_of(updates_shape) == 0
            )
            needs_numpy = _needs_numpy_scatter(x_shape, indices_shape, updates_shape)
            if not empty and needs_numpy and _use_chunked_tf(x_shape, indices_shape):
                self._mode = "chunked_tf"
            elif empty or needs_numpy:
                self._mode = "numpy"
            else:
                self._mode = "tf"
            if self._mode == "numpy":
                self.x = _to_numpy(x)
                self.indices = _to_numpy(indices)
                self.updates = _to_numpy(updates)
            else:
                tf = _import_tensorflow()
                self.x = tf.convert_to_tensor(x)
                self.indices = tf.convert_to_tensor(indices)
                self.updates = tf.convert_to_tensor(updates)
                self.indices, self.updates = _reshape_rank1_indices(
                    self.x,
                    self.indices,
                    self.updates,
                )

        def __call__(self):
            tf = _import_tensorflow()
            if self._mode == "numpy":
                return tf.convert_to_tensor(
                    _numpy_scatter_add(self.x, self.indices, self.updates)
                )
            if self._mode == "chunked_tf":
                return _tf_chunked_scatter_add(self.x, self.indices, self.updates)
            out = tf.raw_ops.ScatterNdNonAliasingAdd(
                input=self.x,
                indices=self.indices,
                updates=self.updates,
            )
            return out

    third_party = {"tf": ThirdPartyImpl}

    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
        "int32": {"standard": "binary_equal", "level": "L1"},
    }


class TfScatterNdNonAliasingAddSpec:
    """ScatterNdNonAliasingAdd 的 TensorFlow E2E 测试规范。"""

    @staticmethod
    def golden(
        input,
        indices,
        updates,
        bad_indices_policy="",
        name=None,
        **kwargs,
    ):
        del name, kwargs
        input_shape = _shape_of(input)
        indices_shape = _shape_of(indices)
        updates_shape = _shape_of(updates)
        if (
            _size_of(input_shape) == 0
            or _size_of(indices_shape) == 0
            or _size_of(updates_shape) == 0
        ):
            return [np.array(_to_numpy(input), copy=True)]
        if _needs_numpy_scatter(input_shape, indices_shape, updates_shape):
            return [
                _numpy_scatter_add(
                    _to_numpy(input),
                    _to_numpy(indices),
                    _to_numpy(updates),
                )
            ]
        tf = _import_tensorflow()
        input = tf.convert_to_tensor(input)
        indices = tf.convert_to_tensor(indices)
        updates = tf.convert_to_tensor(updates)
        indices, updates = _reshape_rank1_indices(input, indices, updates)
        out = _scatter_nd_non_aliasing_add(
            input,
            indices,
            updates,
            bad_indices_policy,
        )
        return [out]

    class ThirdPartyImpl:
        """TensorFlow GPU 标杆。"""

        def __init__(
            self,
            input,
            indices,
            updates,
            bad_indices_policy="",
            name=None,
            device=None,
            **kwargs,
        ):
            del name, kwargs
            input_shape = _shape_of(input)
            indices_shape = _shape_of(indices)
            updates_shape = _shape_of(updates)
            empty = (
                _size_of(input_shape) == 0
                or _size_of(indices_shape) == 0
                or _size_of(updates_shape) == 0
            )
            needs_numpy = _needs_numpy_scatter(
                input_shape,
                indices_shape,
                updates_shape,
            )
            if (
                not empty
                and needs_numpy
                and _use_chunked_tf(input_shape, indices_shape)
            ):
                self._mode = "chunked_tf"
            elif empty or needs_numpy:
                self._mode = "numpy"
            else:
                self._mode = "tf"
            if self._mode == "numpy":
                self.input = _to_numpy(input)
                self.indices = _to_numpy(indices)
                self.updates = _to_numpy(updates)
            else:
                tf = _import_tensorflow()
                with tf.device(device or "/GPU:0"):
                    self.input = tf.convert_to_tensor(input)
                    self.indices = tf.convert_to_tensor(indices)
                    self.updates = tf.convert_to_tensor(updates)
                    self.indices, self.updates = _reshape_rank1_indices(
                        self.input,
                        self.indices,
                        self.updates,
                    )
            self.bad_indices_policy = bad_indices_policy

        def __call__(self):
            tf = _import_tensorflow()
            if self._mode == "numpy":
                return [
                    tf.convert_to_tensor(
                        _numpy_scatter_add(self.input, self.indices, self.updates)
                    )
                ]
            if self._mode == "chunked_tf":
                return [
                    _tf_chunked_scatter_add(
                        self.input,
                        self.indices,
                        self.updates,
                    )
                ]
            return [
                _scatter_nd_non_aliasing_add(
                    self.input,
                    self.indices,
                    self.updates,
                    self.bad_indices_policy,
                )
            ]

    third_party = {
        "tf": ThirdPartyImpl,
    }

    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
        "int32": {"standard": "binary_equal", "level": "L1"},
    }
