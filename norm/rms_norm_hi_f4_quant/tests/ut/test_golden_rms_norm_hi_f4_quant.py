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
"""CPU golden & precision-script regressions for RmsNormHiF4Quant."""

import importlib.util
import os
from pathlib import Path
import sys
import types
import unittest

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import numpy as np
from en_dtypes import float4_e1m2
from ml_dtypes import bfloat16

OP_ROOT = Path(__file__).resolve().parents[2]


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GOLDEN = _load_module(
    "rms_norm_hi_f4_quant_golden", OP_ROOT / "tests" / "assets" / "golden.py"
)


class RmsNormHiF4QuantGoldenTest(unittest.TestCase):
    def test_scale_alg_thresholds_flip_eb_ec(self):
        # Construct values hitting the exact threshold gap and exact >= boundary:
        # 3.75 <= v/Ea < 4.0 (Eb) and 1.875 <= v/Ea < 2.0 (Ec).
        row = np.zeros((1, 64), dtype=bfloat16)
        row[0, 0] = bfloat16(7.0)  # Ea = 1.0 -> inv = 1.0
        row[0, 8] = bfloat16(3.875)  # Eb=0 for alg=0 (4.0), Eb=1 for alg=1 (3.75)
        row[0, 16] = bfloat16(1.9375)  # Ec=0 for alg=0 (2.0), Ec=1 for alg=1 (1.875)
        row[0, 24] = bfloat16(4.0)  # exact Eb boundary for alg=0 (>= 4.0 -> 1)
        row[0, 32] = bfloat16(2.0)  # exact Ec boundary for alg=0 (>= 2.0 -> 1)
        _, s0 = GOLDEN._quantize_hif4(row, scale_alg=0)
        _, s1 = GOLDEN._quantize_hif4(row, scale_alg=1)
        b0 = s0.view(np.uint8).reshape(4)
        b1 = s1.view(np.uint8).reshape(4)
        self.assertEqual(int(b0[0]), int(b1[0]))  # same Ea
        self.assertEqual(int(b0[1]) & (1 << 1), 0)
        self.assertNotEqual(int(b1[1]) & (1 << 1), 0)
        self.assertNotEqual(int(b0[1]) & (1 << 3), 0)  # >= 4.0 sets Eb bit 3
        self.assertEqual(int(b0[2]) & (1 << 4), 0)
        self.assertNotEqual(int(b1[2]) & (1 << 4), 0)
        self.assertNotEqual(int(b0[3]) & (1 << 0), 0)  # >= 2.0 sets Ec bit 8

    def test_e6m2_underflow_and_overflow_bounds(self):
        zeros = np.zeros((1, 64), dtype=bfloat16)
        y_z, s_z = GOLDEN._quantize_hif4(zeros, scale_alg=0)
        self.assertEqual(int(s_z.view(np.uint8).reshape(4)[0]), 0x00)
        np.testing.assert_array_equal(y_z.view(np.uint8), 0)

        # Max valid E6M2 is 1.5 * 2^15 = 49152; sf >= 1.625 * 2^15 or non-finite maps to 0xFF.
        huge = np.full((1, 64), 1.0e10, dtype=bfloat16)
        _, s_h = GOLDEN._quantize_hif4(huge, scale_alg=0)
        self.assertEqual(int(s_h.view(np.uint8).reshape(4)[0]), 0xFF)

        nan_row = np.full((1, 64), np.nan, dtype=bfloat16)
        _, s_n = GOLDEN._quantize_hif4(nan_row, scale_alg=0)
        self.assertEqual(int(s_n.view(np.uint8).reshape(4)[0]), 0xFF)

    def test_resolve_storage_dtype_promote_defaults_to_bf16_and_reads_nested_metadata(
        self,
    ):
        # Values representable in fp16 must NOT be misclassified as fp16 under Promote mode.
        x64 = np.full((2, 64), 1.5, dtype=np.float64)
        self.assertEqual(GOLDEN._resolve_storage_dtype(x64), np.dtype(bfloat16))
        self.assertEqual(
            GOLDEN._resolve_storage_dtype(x64, {"input_dtypes": ("float16",)}),
            np.dtype(np.float16),
        )
        self.assertEqual(
            GOLDEN._resolve_storage_dtype(
                x64, {"metadata": {"input_dtypes": ("float16",)}}
            ),
            np.dtype(np.float16),
        )

    def test_multiple_of_64_last_dim_and_rejects_non_64_multiple(self):
        rng = np.random.default_rng(42)
        for last in (64, 128, 192):
            with self.subTest(last=last):
                x = rng.standard_normal((3, last)).astype(np.float16)
                gamma = (0.5 + rng.standard_normal((last,)) * 0.2).astype(np.float32)
                beta = (rng.standard_normal((last,)) * 0.1).astype(np.float32)
                y, scale, rstd = GOLDEN.rms_norm_hi_f4_quant_golden(
                    x, gamma, beta=beta, epsilon=1e-6, output_rstd=True, scale_alg=0
                )
                expected_blocks = last // 64
                self.assertEqual(y.shape, (3, last))
                self.assertEqual(y.dtype, np.dtype(float4_e1m2))
                self.assertEqual(scale.shape, (3, expected_blocks, 1))
                self.assertEqual(rstd.shape, (3, 1))
                self.assertTrue(np.all(np.isfinite(rstd)))

                # Packed output contract via aclnn entry.
                y_out = np.empty((3, last // 2), dtype=np.uint8)
                y_p, scale_p, rstd_p = GOLDEN.aclnn_rms_norm_hi_f4_quant_golden(
                    x,
                    gamma,
                    beta,
                    1e-6,
                    False,
                    0,
                    y_out=y_out,
                    rstd_out=np.empty((3, 1), dtype=np.float32),
                )
                self.assertEqual(y_p.shape, (3, last // 2))
                self.assertEqual(y_p.dtype, np.uint8)
                np.testing.assert_array_equal(
                    scale_p.view(np.uint8), scale.view(np.uint8)
                )
                np.testing.assert_array_equal(rstd_p, 0.0)

        for bad_last in (48, 66):
            with self.assertRaises(ValueError):
                GOLDEN.rms_norm_hi_f4_quant_golden(
                    np.ones((2, bad_last), dtype=bfloat16),
                    np.ones((bad_last,), dtype=bfloat16),
                )

    def test_reduce_empty_and_zero_rows(self):
        # Reduce-empty (last == 0): rstd must be QuietNaN when output_rstd=True.
        x = np.empty((4, 0), dtype=np.float16)
        gamma = np.empty((0,), dtype=np.float16)
        y, scale, rstd = GOLDEN.rms_norm_hi_f4_quant_golden(
            x, gamma, output_rstd=True, scale_alg=0
        )
        self.assertEqual(y.shape, (4, 0))
        self.assertEqual(scale.shape, (4, 0, 1))
        self.assertEqual(rstd.shape, (4, 1))
        self.assertTrue(np.all(np.isnan(rstd)))

        # Zero outer rows.
        x0 = np.empty((0, 64), dtype=bfloat16)
        g0 = np.ones((64,), dtype=bfloat16)
        y0, s0, r0 = GOLDEN.rms_norm_hi_f4_quant_golden(
            x0, g0, output_rstd=True, scale_alg=1
        )
        self.assertEqual(y0.shape, (0, 64))
        self.assertEqual(s0.shape, (0, 1, 1))
        self.assertEqual(r0.shape, (0, 1))

    def test_promote_fp64_preserves_f32_boundary_semantics(self):
        # Row 0: normal; Row 1: FP32 square-mean overflow -> rstd=0;
        # Row 2: FP32 denom underflow (eps=0) -> rstd=+Inf.
        x64 = np.zeros((3, 64), dtype=np.float64)
        x64[0] = 2.0
        x64[1] = 1.0e20
        x64[2] = 1.0e-25
        gamma64 = np.ones((64,), dtype=np.float64)
        _, _, rstd = GOLDEN.rms_norm_hi_f4_quant_golden(
            x64,
            gamma64,
            epsilon=0.0,
            output_rstd=True,
            scale_alg=0,
            input_dtypes=("bfloat16", "bfloat16"),
        )
        self.assertAlmostEqual(float(rstd[0, 0]), 0.5, places=5)
        self.assertEqual(float(rstd[1, 0]), 0.0)
        self.assertTrue(np.isposinf(rstd[2, 0]))

    def test_xpu_ref_matches_golden(self):
        rng = np.random.default_rng(7)
        x = rng.standard_normal((2, 3, 128)).astype(np.float16)
        gamma = (0.8 + rng.standard_normal((128,)) * 0.1).astype(np.float32)
        beta = (rng.standard_normal((128,)) * 0.05).astype(np.float32)
        ref = GOLDEN.RmsNormHiF4QuantXpuRef()
        for scale_alg in (0, 1):
            y_g, s_g, r_g = GOLDEN.rms_norm_hi_f4_quant_golden(
                x, gamma, beta=beta, epsilon=1e-6, output_rstd=True, scale_alg=scale_alg
            )
            y_t, s_t, r_t = ref(
                x, gamma, beta=beta, epsilon=1e-6, output_rstd=True, scale_alg=scale_alg
            )
            np.testing.assert_array_equal(y_g.view(np.uint8), y_t.view(np.uint8))
            np.testing.assert_array_equal(s_g.view(np.uint8), s_t.view(np.uint8))
            np.testing.assert_allclose(r_g, r_t, rtol=1e-5, atol=1e-6)

    def test_precision_script_helpers_match_golden(self):
        fake_ext = types.ModuleType("cann_ops_nn_custom")
        prev = sys.modules.get("cann_ops_nn_custom")
        sys.modules["cann_ops_nn_custom"] = fake_ext
        try:
            prec = _load_module(
                "test_rms_norm_hi_f4_quant_precision",
                OP_ROOT
                / "torch_extension"
                / "tests"
                / "test_rms_norm_hi_f4_quant_precision.py",
            )
        finally:
            if prev is None:
                sys.modules.pop("cann_ops_nn_custom", None)
            else:
                sys.modules["cann_ops_nn_custom"] = prev
        rng = np.random.default_rng(11)
        data = rng.standard_normal((2, 128)).astype(np.float16)
        y_p, s_p = prec.quant_hif4(data, 4.0, 2.0)
        y_g, s_g = GOLDEN._quantize_hif4(data, scale_alg=0)
        np.testing.assert_array_equal(y_p.view(np.uint8), y_g.view(np.uint8))
        np.testing.assert_array_equal(s_p, s_g.view(np.uint8).reshape(-1))
        # Overflow in BF16_to_E6M2 must produce 0xFF, never 0x00.
        self.assertEqual(int(prec.float_to_e6m2_int(prec.BF16_to_E6M2(1e10))), 0xFF)


if __name__ == "__main__":
    unittest.main()
