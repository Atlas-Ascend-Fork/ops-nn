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

"""Regression tests for the Centralization CPU golden and Torch comparator."""

import runpy
import sys
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

import numpy as np
import torch


PLUGIN = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "assets" / "golden.py")
)
golden = PLUGIN["CentralizationSpec"].golden
TF_API = "npu_device.npu_device.gen_npu_ops.Centralization"


class TestCentralizationGolden(unittest.TestCase):
    def test_axes_contract(self):
        x = np.arange(6, dtype=np.float32).reshape(2, 3)
        for axes in ([-3], [-4], [2], [0, -3]):
            with self.subTest(axes=axes), self.assertRaises(ValueError):
                golden(x, axes=axes)
        for axes in ([True], [0.5], "", np.empty((0, 2), dtype=int)):
            with self.subTest(axes=axes), self.assertRaises(TypeError):
                golden(x, axes=axes)
        expected = np.array([[-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
        np.testing.assert_array_equal(golden(x)[0], expected)
        np.testing.assert_array_equal(golden(x, axes=[-1, np.int32(1)])[0], expected)
        np.testing.assert_array_equal(golden(x, axes=[-2])[0], [[-1.5] * 3, [1.5] * 3])

    def test_empty_axes_and_default_axis(self):
        x = torch.tensor([1.0, 3.0, 5.0], dtype=torch.float32)
        compose = PLUGIN["CentralizationSpec"].third_party["torch"]
        for attrs, expected in (({}, x - 3.0), ({"axes": []}, torch.zeros_like(x))):
            with self.subTest(attrs=attrs):
                np.testing.assert_array_equal(
                    golden(x.numpy(), **attrs)[0], expected.numpy()
                )
                torch.testing.assert_close(
                    compose(**attrs)(x)[0], expected, rtol=0, atol=0
                )

    def test_high_rank_axes(self):
        for rank in (9, 26):
            with self.subTest(rank=rank):
                shape = (2, 3) + (1,) * (rank - 3) + (4,)
                x = np.arange(24, dtype=np.float32).reshape(shape)
                axes = [1, rank - 1, -1]
                expected = x - x.mean(axis=(1, -1), keepdims=True)
                np.testing.assert_array_equal(golden(x, axes=axes)[0], expected)
                compose = PLUGIN["CentralizationSpec"].third_party["torch"](axes=axes)
                (actual,) = compose(torch.from_numpy(x))
                np.testing.assert_array_equal(actual.numpy(), expected)
                with self.assertRaises(ValueError):
                    golden(x, axes=[rank])

    def test_tf_e2e_axes(self):
        tf_golden = PLUGIN[PLUGIN["__spec__"][TF_API]].golden
        x = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        expected = x - x.mean(axis=0, keepdims=True)
        np.testing.assert_array_equal(tf_golden(x, (-3.0,))[0], expected)
        np.testing.assert_array_equal(tf_golden(x, axes=[])[0], np.zeros_like(x))
        promoted = tf_golden(x.astype(np.float64), axes=[0], golden_mode="Promote")[0]
        self.assertEqual(promoted.dtype, np.float64)
        np.testing.assert_array_equal(promoted, expected)

    def test_tf_e2e_requires_integer_axes(self):
        tf_golden = PLUGIN[PLUGIN["__spec__"][TF_API]].golden
        x = np.arange(3, dtype=np.float32)
        with self.assertRaises(TypeError):
            tf_golden(x)
        for axes in (None, -1, [True], [-0.5], [np.nan], [np.inf]):
            with self.subTest(axes=axes), self.assertRaises(TypeError):
                tf_golden(x, axes)
        with self.assertRaises(ValueError):
            tf_golden(x, (-2.0,))

    def test_input_domain_and_promote(self):
        with self.assertRaises(ValueError):
            golden(np.zeros((), dtype=np.float32))
        for dtype in (np.int32, np.bool_, np.float64):
            with self.subTest(dtype=dtype), self.assertRaises(TypeError):
                golden(np.ones(3, dtype=dtype))
        x = np.array([1, 2, 3], dtype=np.float64)
        result = golden(x, golden_mode="Promote", input_dtypes=("float32",))[0]
        self.assertEqual(result.dtype, x.dtype)
        np.testing.assert_array_equal(result, [-1, 0, 1])
        np.testing.assert_array_equal(
            golden(x, golden_mode="Promote", input_dtypes=(("float64",),))[0], result
        )
        with self.assertRaises(TypeError):
            golden(
                x.astype(np.float32), golden_mode="Promote", input_dtypes=("bfloat16",)
            )

    def test_cancellation_in_sum_and_centering(self):
        large = 2**100
        # Exact means are 1/3 and large + 1/3, respectively.
        rows = np.array(
            [[large, 1, -large], [large, 2 * large, 1], [1, 2, 3]], dtype=np.float32
        )
        expected = np.array(
            [[large, 2 / 3, -large], [-1 / 3, large, -large], [-1, 0, 1]],
            dtype=np.float32,
        )
        np.testing.assert_array_equal(golden(rows)[0], expected)
        np.testing.assert_array_equal(golden(rows[:, ::-1])[0], expected[:, ::-1])
        for x, y in zip(rows, expected):
            np.testing.assert_array_equal(golden(x)[0], y)

    def test_promoted_values_match_exact_rational_reference(self):
        rows = np.array(
            [[2**100, 2**46], [1.0, -(2**-54)], [3.0, -7.0]], dtype=np.float64
        )
        expected = []
        for row in rows:
            values = [Fraction.from_float(float(value)) for value in row]
            mean = sum(values) / len(values)
            expected.append([float(value - mean) for value in values])
        actual = golden(rows, golden_mode="Promote", input_dtypes=("float64",))[0]
        np.testing.assert_array_equal(actual, expected)

    def test_nonadjacent_axes_and_nonfinite_values(self):
        x = np.arange(24, dtype=np.float16).reshape(2, 3, 4)
        expected = (
            x.astype(np.float64) - x.mean(axis=(0, 2), keepdims=True, dtype=np.float64)
        ).astype(x.dtype)
        y = golden(x, attributes={"axes": [-1, 0]})[0]
        self.assertEqual(y.dtype, x.dtype)
        np.testing.assert_array_equal(y, expected)
        x = np.array([[np.inf, 1], [-np.inf, 1], [np.inf, -np.inf], [1, np.nan]])
        result = golden(x.astype(np.float32))[0]
        np.testing.assert_array_equal(
            result,
            [[np.nan, -np.inf], [np.nan, np.inf], [np.nan, np.nan], [np.nan, np.nan]],
        )
        np.testing.assert_array_equal(
            golden(x.astype(np.float32), axes=[])[0],
            np.where(np.isfinite(x), 0, np.nan),
        )

    def test_third_party_centers_in_fp32(self):
        compose = PLUGIN["CentralizationSpec"].third_party["torch"](axes=[-1])
        for dtype, values, expected in (
            (torch.float16, [2048, 2050], [-1, 1]),
            (torch.float32, [2**24, 2**24 + 2], [-1, 1]),
        ):
            with self.subTest(dtype=dtype):
                x = torch.tensor(values, dtype=dtype)
                (actual,) = compose(x)
                torch.testing.assert_close(
                    actual, torch.tensor(expected, dtype=dtype), rtol=0, atol=0
                )

    def test_third_party_preserves_small_residuals(self):
        compose = PLUGIN["CentralizationSpec"].third_party["torch"](axes=[0])
        large = 2**100
        maximum = torch.finfo(torch.float32).max
        x = torch.tensor(
            [[large, 1, -large], [large, 2 * large, 1], [maximum] * 3],
            dtype=torch.float32,
        ).T
        expected = torch.tensor(
            [[large, 2 / 3, -large], [-1 / 3, large, -large], [0] * 3],
            dtype=torch.float32,
        ).T
        (actual,) = compose(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        # Both input values are exactly representable. The mean lies between them.
        above = np.nextafter(np.float32(-0.5), np.float32(0))
        x = torch.tensor([-0.5] * 60 + [above] * 65)
        step = 2**-25
        expected = torch.tensor([-65 * step / 125] * 60 + [60 * step / 125] * 65)
        (actual,) = compose(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_third_party_cancellation_across_exponents(self):
        compose = PLUGIN["CentralizationSpec"].third_party["torch"](axes=[-1])
        x = torch.tensor([1, 2**-95, -1, 2**-45, -(2**-45)], dtype=torch.float32)
        (actual,) = compose(x)
        expected = x.clone()
        expected[1] = (4 / 5) * 2**-95
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_third_party_cancellation_at_large_mean(self):
        compose = PLUGIN["CentralizationSpec"].third_party["torch"](axes=[-1])
        a, b, c = 2.0**80, 2.0**54, 2.0**29
        row = torch.tensor([-b, b, c, 0, -c, 1, 7 * a, a], dtype=torch.float32)
        # The exact sum is 8*a + 1, even though it is large and well away from zero.
        expected = torch.tensor([-a, -a, -a, -a, -a, -a, 6 * a, -1 / 8])
        (actual,) = compose(row)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        # The product width*anchor itself has more than 24 significant bits.
        anchor = np.nextafter(np.float32(a), np.float32(np.inf))
        x = torch.full((125,), float(anchor))
        x[:10] = torch.tensor([2 * float(anchor)] * 5 + [b, -b, c, -c, 1])
        (actual,) = compose(x)
        torch.testing.assert_close(
            actual[10:], torch.full_like(x[10:], -1 / 125), rtol=0, atol=0
        )

    def test_third_party_uses_fp32_with_another_default_dtype(self):
        compose = PLUGIN["CentralizationSpec"].third_party["torch"](axes=[0])
        x = torch.tensor([2.0**100, 1, -(2.0**100)], dtype=torch.float32)
        expected = torch.tensor([2.0**100, 2 / 3, -(2.0**100)], dtype=torch.float32)
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float64)
            (actual,) = compose(x)
        finally:
            torch.set_default_dtype(previous)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_third_party_cancellation_across_tiles(self):
        compose = PLUGIN["CentralizationSpec"].third_party["torch"](axes=[0])
        tile = 1 << 20
        width = tile + 4
        x = torch.zeros(width, dtype=torch.float32)
        x[:3] = torch.tensor([2.0**90, 2.0**44, 1])
        x[tile : tile + 2] = torch.tensor([-(2.0**90), -(2.0**44)])
        # The five nonzero operands sum to exactly one.
        expected = torch.full_like(x, -1 / width)
        expected[:3] = torch.tensor([2.0**90, 2.0**44, 1 - 1 / width])
        expected[tile : tile + 2] = x[tile : tile + 2]
        (actual,) = compose(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_third_party_batched_rounding(self):
        compose = PLUGIN["CentralizationSpec"].third_party["torch"](axes=[1])
        step = 2**-23
        x = np.ones((32, 125), dtype=np.float32)
        expected = np.empty_like(x)
        for count in range(len(x)):
            x[count, :count] += step
            expected[count, :count] = step * (125 - count) / 125
            expected[count, count:] = -step * count / 125
        (actual,) = compose(torch.from_numpy(x))
        torch.testing.assert_close(actual, torch.from_numpy(expected), rtol=0, atol=0)

    def test_third_party_nonadjacent_axes_preserve_input(self):
        compose = PLUGIN["CentralizationSpec"].third_party["torch"](axes=[0, 2])
        x = torch.arange(120, dtype=torch.float16).reshape(2, 3, 5, 4)
        original = x.clone()
        (actual,) = compose(x)
        expected = (x.double() - x.double().mean(dim=(0, 2), keepdim=True)).half()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertTrue(torch.equal(x, original))

    def test_third_party_extremes_and_nonfinite_values(self):
        compose = PLUGIN["CentralizationSpec"].third_party["torch"](axes=[1])
        maximum = torch.finfo(torch.float32).max
        tiny = 2**-149
        x = torch.tensor(
            [
                [maximum, -maximum, 2 * tiny, 2 * tiny],
                [tiny, tiny, 2 * tiny, 2 * tiny],
                [np.inf, 1, 1, 1],
                [np.inf, -np.inf, 1, 1],
                [1, np.nan, 1, 1],
            ],
            dtype=torch.float32,
        )
        expected = torch.tensor(
            [
                [maximum, -maximum, tiny, tiny],
                [0, 0, 0, 0],
                [np.nan, -np.inf, -np.inf, -np.inf],
                [np.nan] * 4,
                [np.nan] * 4,
            ],
            dtype=torch.float32,
        )
        (actual,) = compose(x)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0, equal_nan=True)

    def test_optional_runtime_is_lazy(self):
        original = __import__

        def guard(name, *args, **kwargs):
            if name in ("torch", "triton"):
                self.fail(f"Loading the CPU golden imported {name}")
            return original(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=guard):
            plugin = runpy.run_path(
                str(Path(__file__).resolve().parents[1] / "assets" / "golden.py")
            )
        load = plugin["_optional_grid_kernel"]
        with mock.patch.dict(sys.modules, {"triton": None}):
            self.assertIsNone(load())
        load.cache_clear()

        def broken_runtime(name, *args, **kwargs):
            if name == "triton":
                raise ModuleNotFoundError(
                    "missing Triton dependency", name="triton.runtime"
                )
            return original(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=broken_runtime):
            with self.assertRaises(ModuleNotFoundError):
                load()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA device required")
    def test_cuda_fused_and_fallback_agree_with_reference(self):
        if torch.version.cuda is None or torch.cuda.get_device_capability()[0] < 8:
            self.skipTest(
                "The fused path requires an NVIDIA GPU with compute capability 8.0 or newer"
            )
        if PLUGIN["_optional_grid_kernel"]() is None:
            self.skipTest("Optional Triton runtime unavailable")

        compose = PLUGIN["CentralizationSpec"].third_party["torch"](axes=[0])
        for width in (3, 31, 125, 256):
            with self.subTest(width=width):
                x = (
                    1.0
                    + torch.arange(width * 67, device="cuda", dtype=torch.float32)
                    .reshape(width, 67)
                    .remainder(19)
                    * 2**-23
                )
                original = x.clone()
                output = torch.empty_like(x)
                self.assertTrue(PLUGIN["_try_fused_grid"](x.T, output.T))
                expected = (
                    (width * x.double() - x.double().sum(dim=0)) / width
                ).float()
                torch.testing.assert_close(output, expected, rtol=0, atol=0)
                (actual,) = compose(x)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertTrue(torch.equal(x, original))

        for value in (0.0, -1.0, float("inf"), float("nan")):
            with self.subTest(value=value):
                x = torch.ones((31, 67), dtype=torch.float32, device="cuda")
                x[0, 0] = value
                original = x.clone()
                self.assertFalse(PLUGIN["_try_fused_grid"](x.T, torch.empty_like(x).T))
                (actual,) = compose(x)
                expected = (x.double() - x.double().mean(dim=0)).float()
                torch.testing.assert_close(
                    actual, expected, equal_nan=True, rtol=0, atol=0
                )
                torch.testing.assert_close(x, original, equal_nan=True, rtol=0, atol=0)

    def test_empty_dimensions(self):
        x = np.empty((2, 0, 3), dtype=np.float16)
        for axes in ([0], [1], []):
            with self.subTest(axes=axes):
                y = golden(x, axes=axes)[0]
                self.assertEqual(y.shape, x.shape)
                self.assertEqual(y.dtype, x.dtype)
        with self.assertRaises(ValueError):
            golden(x, axes=[-4])
