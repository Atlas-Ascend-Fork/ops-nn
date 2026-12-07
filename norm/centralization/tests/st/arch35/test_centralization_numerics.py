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

"""On-device regression tests for compensated means and independent reduction groups."""

import importlib
import multiprocessing
import unittest
from concurrent.futures import ProcessPoolExecutor

import numpy as np


def _check_precompiled(check):
    import npu_device
    import tensorflow as tf

    npu_device.global_options().jit_compile = "false"
    npu_device.open().as_default()
    op = importlib.import_module("npu_device.npu_device").gen_npu_ops.Centralization

    @tf.function(autograph=False)
    def centralize(x, axes):
        return op(x=x, axes=list(axes))

    check(centralize)


def _run_precompiled(check):
    # Configure the precompiled operator before the TF adapter opens the device.
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as worker:
        worker.submit(_check_precompiled, check).result()


class TestCentralizationHighRank(unittest.TestCase):
    @staticmethod
    def _check_overflow_residual(centralize):
        axes = (0, 2, 4, 6, 8)
        group = np.zeros(32, dtype=np.float32)
        peak = 2.0**127
        middle = 2.0**101
        group[[0, 16, 17, 18, 19, 20, 21]] = [
            peak,
            peak,
            middle,
            2.0**76,
            -middle,
            -peak,
            -peak,
        ]
        # Repeat the same group along the four kept axes.
        x = np.broadcast_to(group.reshape((2, 1) * 4 + (2,)), (2,) * 9).copy()
        # The two large pairs and the middle pair cancel. The exact mean is 2**76 / 32.
        expected = (x.astype(np.float64) - 2.0**71).astype(np.float32)
        actual = centralize(x, axes).numpy()
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))

    def test_high_rank_overflow_preserves_residual(self):
        _run_precompiled(self._check_overflow_residual)


class TestCentralizationLongRow(unittest.TestCase):
    @staticmethod
    def _check_low_mean_bits(centralize):
        limit = np.finfo(np.float32).max
        expected = np.zeros((1, 65537), dtype=np.float32)
        for value in (-limit, limit):
            x = np.full_like(expected, value)
            np.testing.assert_array_equal(centralize(x, (-1,)).numpy(), expected)

        x = np.full_like(expected, -limit)
        x[0, 0] = np.nextafter(-limit, 0, dtype=np.float32)
        # One increment raises the mean by step / width. Center the increments to retain that shift.
        step = float(x[0, 0]) - float(x[0, 1])
        expected.fill(-step / x.size)
        expected[0, 0] = step * (1.0 - 1.0 / x.size)
        np.testing.assert_array_equal(centralize(x, (-1,)).numpy(), expected)

        base = 2.0**120
        middle = 2.0**90
        tiny = 2.0**60
        x = np.full((1, 65538), base, dtype=np.float32)
        for block, offset in ((0, middle), (1, -middle), (48, tiny), (64, tiny)):
            start = 1024 * block
            x[0, start : start + 2] = (2 * base, offset)
        # Each pair replaces two copies of base. The middle offsets cancel, leaving two tiny increments.
        shift = 2 * tiny / x.size
        expected = ((x.astype(np.float64) - base) - shift).astype(np.float32)
        np.testing.assert_array_equal(centralize(x, (-1,)).numpy(), expected)

    @staticmethod
    def _check_scaled_mean_underflow(centralize):
        # A single ULP raises the mean by step / width. In the scaled reduction, this
        # low part rounds to a subnormal at width 8193 and to zero at width 16384.
        for width, base in ((8193, 2.0**-88), (16384, 2.0**-101)):
            x = np.full((1, width), base, dtype=np.float32)
            x[0, 0] = np.nextafter(x[0, 0], np.float32(np.inf))
            step = float(x[0, 0]) - base
            expected = np.full_like(x, -step / width)
            expected[0, 0] = step * (1.0 - 1.0 / width)
            for sign in (1.0, -1.0):
                np.testing.assert_array_equal(
                    centralize(x * sign, (-1,)).numpy(), expected * sign
                )

    def test_long_rows_preserve_subnormal_scaled_mean(self):
        _run_precompiled(self._check_scaled_mean_underflow)

    @staticmethod
    def _check_cross_block_cancellation(centralize):
        split = 1 << 20
        x = np.zeros((1, split + 4), dtype=np.float32)
        x[0, :3] = [2.0**90, 2.0**44, 1.0]
        x[0, split : split + 2] = [-(2.0**90), -(2.0**44)]
        # The two pairs cancel exactly, leaving one unit in the sum of the entire row.
        expected = (x.astype(np.float64) - 1.0 / x.size).astype(np.float32)
        np.testing.assert_array_equal(centralize(x, (-1,)).numpy(), expected)

    def test_long_row_cancellation_across_blocks(self):
        _run_precompiled(self._check_cross_block_cancellation)

    def test_long_rows_preserve_low_mean_bits(self):
        _run_precompiled(self._check_low_mean_bits)


class TestCentralizationColumnMean(unittest.TestCase):
    @staticmethod
    def _check_finite_column_cancellation(centralize):
        x = np.zeros((125, 256), dtype=np.float32)
        terms = np.array([2.0**90, 2.0**44, 1.0, -(2.0**90), -(2.0**44)])
        x[: len(terms)] = terms[:, None]
        # The two large pairs cancel, leaving the unit that was added to the compensation.
        expected = (x.astype(np.float64) - 1.0 / len(x)).astype(np.float32)
        np.testing.assert_array_equal(centralize(x, (0,)).numpy(), expected)

    def test_finite_column_cancellation(self):
        _run_precompiled(self._check_finite_column_cancellation)

    @staticmethod
    def _check_column_remainder_midpoint(centralize):
        x = np.zeros((16, 256), dtype=np.float32)
        limit = np.finfo(np.float32).max
        x[:7] = np.array([limit, limit, -limit, -limit, 2.0, 14.0, 2.0**-21])[:, None]
        x[7, ::2], x[7, 1::2] = 2.0**-50, -(2.0**-50)
        # The exact mean is 1 + 2**-25, plus or minus 2**-54. At the FP32
        # midpoints, select the indicated side in FP64 before casting to FP32.
        wide = x.astype(np.float64) - (1.0 + 2.0**-25)
        wide[:, ::2] = np.nextafter(wide[:, ::2], -np.inf)
        wide[:, 1::2] = np.nextafter(wide[:, 1::2], np.inf)
        np.testing.assert_array_equal(
            centralize(x, (0,)).numpy(), wide.astype(np.float32)
        )

    def test_column_remainder_midpoint(self):
        _run_precompiled(self._check_column_remainder_midpoint)

    @staticmethod
    def _check_column_overflow_midpoint(centralize):
        x = np.zeros((16, 256), dtype=np.float32)
        limit = np.finfo(np.float32).max
        x[:7] = np.array([limit, limit, -limit, -limit, limit, -limit, -(2.0**107)])[
            :, None
        ]
        # The second half reaches the same sum without overflowing an intermediate sum.
        x[:6, 128:] = np.array([limit, -limit, limit, -limit, limit, -limit])[:, None]
        x[7] = np.resize([2.0**55, -(2.0**55), 0.0], x.shape[1])
        negative = np.arange(x.shape[1]) % 6 >= 3
        # Before reflection, the mean is -2**103 plus or minus 2**51, or exactly -2**103.
        wide = x.astype(np.float64) + 2.0**103
        above = x[7] > 0
        below = x[7] < 0
        wide[:, above] = np.nextafter(wide[:, above], -np.inf)
        wide[:, below] = np.nextafter(wide[:, below], np.inf)
        x[:, negative] *= -1.0
        wide[:, negative] *= -1.0
        with np.errstate(over="ignore"):
            expected = wide.astype(np.float32)
        np.testing.assert_array_equal(centralize(x, (0,)).numpy(), expected)

    def test_column_overflow_midpoint(self):
        _run_precompiled(self._check_column_overflow_midpoint)

    @staticmethod
    def _check_column_quotient_remainder(centralize):
        x = np.zeros((125, 256), dtype=np.float32)
        value, high = np.array([0x47243142, 0x4AA05189], dtype=np.uint32).view(
            np.float32
        )
        lows = np.array([0x3DF9F49F, 0x3DF9F4A0, 0x3DF9F4A1], dtype=np.uint32).view(
            np.float32
        )
        x[:3] = np.array([value, -value, high])[:, None]
        x[3] = np.resize(lows, x.shape[1])
        x[:, 1::2] *= -1.0
        # The first two terms cancel. FP64 retains every bit of the remaining sum.
        mean = (x[2].astype(np.float64) + x[3]) / len(x)
        expected = (x.astype(np.float64) - mean).astype(np.float32)
        np.testing.assert_array_equal(centralize(x, (0,)).numpy(), expected)

    def test_column_quotient_remainder(self):
        _run_precompiled(self._check_column_quotient_remainder)

    @staticmethod
    def _check_partitioned_columns(centralize):
        for shape, axes in (((2, 149, 2, 71, 33), (1, 3)), ((139, 2, 87, 16), (0, 2))):
            keep = tuple(i for i in range(len(shape)) if i not in axes)
            order = axes + keep
            permuted = tuple(shape[i] for i in order)
            rows = int(np.prod(permuted[: len(axes)]))
            groups = int(np.prod(permuted[len(axes) :]))
            columns = np.zeros((rows, 4), dtype=np.float32)
            # Distribute both cancelling pairs across partitions; the exact sum is +/-1.
            section = rows // 5
            positions = [0, section, 2 * section, 3 * section, rows - 1]
            columns[positions, 0] = [2.0**90, 2.0**44, 1.0, -(2.0**90), -(2.0**44)]
            columns[:, 1] = -columns[:, 0]
            limit = np.finfo(np.float32).max
            terms = [limit, limit, -limit, -limit, 2.0, rows - 2, rows * 2.0**-25]
            columns[:7, 2:] = np.array(terms)[:, None]
            columns[7, 2:] = [rows * 2.0**-54, -rows * 2.0**-54]

            wide = columns.astype(np.float64)
            wide[:, :2] -= np.array([1.0, -1.0]) / rows
            # The last two means lie on opposite sides of the same FP32 midpoint for x=2.
            wide[:, 2:] -= 1.0 + 2.0**-25
            wide[:, 2] = np.nextafter(wide[:, 2], -np.inf)
            wide[:, 3] = np.nextafter(wide[:, 3], np.inf)
            ids = np.arange(groups) % 4
            inverse = np.argsort(order)
            x = np.ascontiguousarray(
                columns[:, ids].reshape(permuted).transpose(inverse)
            )
            expected = (
                wide.astype(np.float32)[:, ids].reshape(permuted).transpose(inverse)
            )
            np.testing.assert_array_equal(centralize(x, axes).numpy(), expected)

    def test_partitioned_columns(self):
        _run_precompiled(self._check_partitioned_columns)

    @staticmethod
    def _check_near_mean(centralize):
        base = -(0.5 + 2.0**-23)
        x = np.full((125, 256), base, dtype=np.float32)
        x[3] = 2 * base
        x[4, ::2] = 2.0**-26
        x[4, 1::2] = -(2.0**-19)
        # This remainder exposes one ULP of error in multiplication by a rounded reciprocal.
        x[4, 2::4] = -1803 * 2.0**-29
        # Opposite shifts preserve the sum and put the low-part subtraction near a midpoint.
        x[0, 1::2] -= 2.0**-24
        x[1, 1::2] += 2.0**-24
        # Rows 3 and 4 replace two copies of base, so the exact mean is base + x[4] / 125.
        expected = (
            (x.astype(np.float64) - base) - x[4].astype(np.float64) / len(x)
        ).astype(np.float32)
        for sign in (1.0, -1.0):
            actual = centralize(x * sign, (0,)).numpy()
            np.testing.assert_array_equal(actual, expected * sign)
            # Keep two independent groups between the reduction axes.
            shape = (5, 2, 25, 256)
            values = np.broadcast_to((x * sign).reshape(5, 1, 25, 256), shape).copy()
            target = np.broadcast_to((expected * sign).reshape(5, 1, 25, 256), shape)
            np.testing.assert_array_equal(centralize(values, (0, 2)).numpy(), target)

        for width in (7, 31):
            values = np.full((64, width, 8), base, dtype=np.float32)
            values[:, 3, :] = 2 * base
            values[:, 4, :] = 2.0**-26
            target = ((values.astype(np.float64) - base) - 2.0**-26 / width).astype(
                np.float32
            )
            np.testing.assert_array_equal(centralize(values, (1,)).numpy(), target)

        rng = np.random.default_rng(20261204)
        values = rng.uniform(-1.0, -0.01, (64, 31, 8)).astype(np.float32)
        values[:, 0, :] = values[:, 1:, :].astype(np.float64).mean(axis=1)
        wide = values.astype(np.float64)
        # On this input grid both the product and sum are exact in FP64.
        target = ((31 * wide - wide.sum(axis=1, keepdims=True)) / 31).astype(np.float32)
        np.testing.assert_array_equal(centralize(values, (1,)).numpy(), target)

        limit = np.finfo(np.float32).max
        values = np.zeros((125, 256), dtype=np.float32)
        values[:, ::4] = limit
        values[:, 1::4] = -limit
        values[:2, 2::4] = limit
        values[2:4, 2::4] = -limit
        values[4, 2::4] = 1
        target = np.zeros_like(values)
        # The four large terms cancel exactly before division.
        target[:, 2::4] = values[:, 2::4].astype(np.float64) - 1.0 / len(values)
        np.testing.assert_array_equal(centralize(values, (0,)).numpy(), target)

        for dtype in (np.float16, np.float32):
            values = np.full((125, 256), base, dtype=dtype)
            values[0, :4] = [np.nan, np.inf, -np.inf, np.inf]
            values[1, 3] = -np.inf
            with np.errstate(invalid="ignore"):
                wide = values.astype(np.float64)
                target = (wide - wide.mean(axis=0)).astype(dtype)
            np.testing.assert_array_equal(centralize(values, (0,)).numpy(), target)

    def test_column_mean_cancellation_and_rounding(self):
        _run_precompiled(self._check_near_mean)


class TestCentralizationNumerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import npu_device
        import tensorflow as tf

        cls.device = npu_device.open().as_default()
        op = importlib.import_module("npu_device.npu_device").gen_npu_ops.Centralization

        @tf.function(autograph=False)
        def centralize(x, axis):
            return op(x=x, axes=list(axis) if isinstance(axis, tuple) else [axis])

        cls.centralize = staticmethod(centralize)

    def assert_centered(self, x, axis):
        wide = x.astype(np.float64)
        with np.errstate(invalid="ignore", over="ignore"):
            expected = (wide - wide.mean(axis=axis, keepdims=True)).astype(x.dtype)
        np.testing.assert_array_equal(self.centralize(x, axis).numpy(), expected)

    def test_packed_rows_with_partial_tail(self):
        for dtype in (np.float16, np.float32):
            for width in (1, 2, 3, 5, 15, 20, 64):
                with self.subTest(dtype=dtype, width=width):
                    values = np.arange(2053 * width, dtype=np.int32) % 173 - 86
                    x = values.astype(dtype).reshape(-1, width)
                    x[[0, 63, -1], 0] = [np.inf, np.nan, -np.inf]
                    if dtype == np.float32:
                        x[1] = 2.0**-120
                    self.assert_centered(x, 1)

    def test_short_reduction_between_kept_axes(self):
        layouts = ((2, 4), (3, 3), (4, 5), (6, 12))
        for dtype in (np.float16, np.float32):
            extra = ((5, 8), (7, 4), (8, 5)) if dtype == np.float16 else ()
            for width, inner in layouts + extra:
                with self.subTest(dtype=dtype, width=width, inner=inner):
                    x = (
                        np.arange(2053 * width * inner, dtype=np.int32) % 173 - 86
                    ).astype(dtype)
                    x = x.reshape(-1, width, inner)
                    x[0, 0, 0] = np.inf
                    x[-1, :, -1] = np.finfo(dtype).max
                    self.assert_centered(x, 1)

    def test_partial_tiles_and_split_reductions(self):
        layouts = (
            ((97, 1, 70), (2,)),
            ((512, 618), (1,)),
            ((19, 23, 32), (0, 1)),
            ((10001, 108), (0,)),
            ((513, 6, 343), (0, 2)),
            ((2, 4, 128, 120), (0, 3)),
            ((1, 1310721), (1,)),
        )
        for dtype in (np.float16, np.float32):
            for shape, axes in layouts:
                with self.subTest(dtype=dtype, shape=shape, axes=axes):
                    values = np.arange(np.prod(shape), dtype=np.int32) % 173 - 86
                    self.assert_centered(values.astype(dtype).reshape(shape), axes)

    def test_plane_overflow_within_and_between_partials(self):
        x = np.zeros((10001, 108), dtype=np.float32)
        peak = np.float32(2.0**127)
        # A 1001-row split puts the two positive values in the same partial.
        x[1000:1004, 0] = [-peak, peak, peak, -peak]
        # Here each partial is finite and overflow occurs only during the merge.
        x[[0, 1001, 2002, 3003], 1] = [peak, peak, -peak, -peak]
        x[:, 2] = -x[:, 1]
        x[:, 3] = np.float32(2.0**-120)
        self.assert_centered(x, (0,))

    def test_segmented_suffix_cancels_before_overflow(self):
        x = np.zeros((7, 6, 2, 7, 4, 3, 8, 2), dtype=np.float32)
        peak = np.float32(np.finfo(np.float32).max * 0.75)
        # The second segment sums to zero. Flattening both segments would add peak to peak first.
        x[0, 0, 0, 0, 0, 0, 0, 0] = peak
        x[0, 0, 0, 0, 1, 0, 0] = [peak, -peak]
        self.assert_centered(x, (1, 4, 7))

    def test_parallel_suffix_segments(self):
        for dtype in (np.float16, np.float32):
            for outer, suffix in ((97, 160), (151, 159)):
                with self.subTest(dtype=dtype, outer=outer, suffix=suffix):
                    # Each group spans several cores. Exercise both offset-table and computed offsets.
                    rows = np.arange(outer, dtype=dtype)[:, None] - outer // 2
                    x = np.empty((outer, 2, suffix), dtype=dtype)
                    x[:, 0, :] = rows + 32
                    x[:, 1, :] = -rows - 16
                    self.assert_centered(x, (0, 2))
                    x[-1, 0, -1] = np.inf
                    self.assert_centered(x, (0, 2))

    def test_strided_suffix_partial_rows_and_kept_coordinates(self):
        layouts = (
            ((513, 3, 17), (0, 2)),
            ((2, 1201, 2, 3, 2, 3), (1, 3, 5)),
            ((3, 2, 3001, 3, 3), (0, 2, 4)),
            ((3, 3, 8201), (0, 2)),
            ((2, 149, 2, 71, 2), (1, 3)),
            ((8201, 3), (0,)),
            ((2, 8201, 3, 2), (1, 3)),
            ((2, 149, 2, 71, 33), (1, 3)),
        )
        for dtype in (np.float16, np.float32):
            for shape, axes in layouts:
                with self.subTest(dtype=dtype, shape=shape):
                    values = np.arange(np.prod(shape), dtype=np.int32)
                    x = ((values * 13 % 181) - 90).astype(dtype).reshape(shape)
                    self.assert_centered(x, axes)
                    x.flat[0] = np.inf
                    x.flat[-1] = np.nan
                    self.assert_centered(x, axes)

    def test_strided_suffix_sum_at_float_limit(self):
        shape = (513, 3, 17)
        x = np.zeros(shape, dtype=np.float32)
        peak = np.finfo(x.dtype).max
        x[:, 0, :] = peak
        x[:, 1, :] = -peak
        x[0, 2, :4] = [peak, peak, -peak, -peak]
        self.assert_centered(x, (0, 2))

        # A later chunk overflows before cancellation with the first chunk.
        peak = np.float32(peak * 0.75)
        for columns in (2, 33):
            with self.subTest(columns=columns):
                x = np.zeros((2, 149, 2, 71, columns), dtype=np.float32)
                x[0, 0, 0, 0, 0] = -peak
                x[0, 10, 0, :3, 0] = [peak, peak, -peak]
                x[0, :, 0, :, 1] = np.float32(2.0**-105)
                self.assert_centered(x, (1, 3))

    def test_repeating_physical_groups(self):
        for dtype in (np.float16, np.float32):
            for shape in ((16388, 2, 2, 4), (16386, 2, 4)):
                with self.subTest(dtype=dtype, shape=shape):
                    x = np.broadcast_to(
                        np.arange(np.prod(shape[1:])).reshape(shape[1:]), shape
                    ).astype(dtype)
                    x[1::2] += 8
                    self.assert_centered(x, (0, 2))
                    x.reshape(-1)[-1] = np.inf
                    self.assert_centered(x, (0, 2))

    def test_finite_mean_at_float_limit(self):
        for sign in (-1, 1):
            with self.subTest(sign=sign):
                value = sign * float.fromhex("0x1.fffffep+126")
                self.assert_centered(np.full((1, 2), value, dtype=np.float32), 1)

    def test_short_rows_with_overflowing_sums(self):
        limit = np.finfo(np.float32).max
        for width in (2, 3, 4, 5, 6, 64):
            with self.subTest(width=width):
                x = np.tile(np.arange(width, dtype=np.float32), (129, 1))
                x[0] = limit
                x[63] = -limit
                x[64, 0] = np.inf
                x[65, 0] = np.nan
                x[-1] = limit
                if width >= 4:
                    x[1] = 0
                    x[1, :4] = [limit, limit, -limit, -limit]
                    if width > 4:
                        x[1, -1] = 1.0
                        x[3] = x[1]
                        x[3, -1] = 2.0**-120
                        if width == 64:
                            x[4:6] = x[1]
                            x[4:6, -1] = [2.0**-121, 2.0**-126]
                    x[2, :3] = [limit, limit, -np.inf]
                self.assert_centered(x, 1)

    def test_nonfinite_mean_in_fast_vector_path(self):
        for value in (np.inf, -np.inf):
            with self.subTest(value=value):
                x = np.zeros((1, 129), dtype=np.float16)
                x[0, 0] = value
                self.assert_centered(x, 1)

    def test_columns_reduce_independently(self):
        for width in (2, 3, 4):
            for value in (np.inf, np.nan):
                with self.subTest(width=width, value=value):
                    x = np.tile(np.arange(1, width + 1, dtype=np.float32), (32768, 1))
                    x[0, 0] = value
                    self.assert_centered(x, 0)

    def test_wide_packed_rows(self):
        shape = (2305, 195)
        x = (np.arange(np.prod(shape), dtype=np.int32) % 173 - 86).astype(np.float32)
        x = x.reshape(shape)
        x[0] = np.finfo(x.dtype).max
        x[63, 0] = np.inf
        x[-1, -1] = np.nan
        self.assert_centered(x, 1)


if __name__ == "__main__":
    unittest.main()
