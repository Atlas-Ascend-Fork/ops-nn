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
"""CPU golden & precision-script regressions for AddRmsNormHiF4Quant."""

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
    "add_rms_norm_hi_f4_quant_golden", OP_ROOT / "tests" / "assets" / "golden.py"
)


class AddRmsNormHiF4QuantGoldenTest(unittest.TestCase):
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
            GOLDEN._resolve_storage_dtype(
                x64, x_out=np.empty((2, 64), dtype=np.float16)
            ),
            np.dtype(np.float16),
        )
        self.assertEqual(
            GOLDEN._resolve_storage_dtype(
                x64, metadata={"input_dtypes": ("float16", "float16")}
            ),
            np.dtype(np.float16),
        )
        self.assertEqual(
            GOLDEN._resolve_storage_dtype(
                x64, metadata={"metadata": {"input_dtypes": ("float16", "float16")}}
            ),
            np.dtype(np.float16),
        )

    def test_fp32_residual_avoids_fp16_premature_overflow(self):
        # In FP16, 40000 + 40000 overflows to Inf; kernel CalculateXAdd sums in FP32
        # (80000.0) so rstd stays finite (1/80000) instead of collapsing to 0.
        x1 = np.full((1, 64), 40000.0, dtype=np.float16)
        x2 = np.full((1, 64), 40000.0, dtype=np.float16)
        gamma = np.ones((64,), dtype=np.float32)
        _, x_out, _, rstd = GOLDEN.add_rms_norm_hi_f4_quant_golden(
            x1, x2, gamma, epsilon=0.0, output_rstd=True, scale_alg=0
        )
        self.assertTrue(np.all(np.isposinf(x_out)))  # xOut is cast back to FP16
        self.assertAlmostEqual(float(rstd[0, 0]), 1.0 / 80000.0, places=9)

    def test_multiple_of_64_last_dim_and_rejects_non_64_multiple(self):
        rng = np.random.default_rng(123)
        for last in (64, 128, 192):
            with self.subTest(last=last):
                x1 = rng.standard_normal((2, last)).astype(bfloat16)
                x2 = rng.standard_normal((2, last)).astype(bfloat16)
                gamma = (0.7 + rng.standard_normal((last,)) * 0.2).astype(np.float32)
                beta = (rng.standard_normal((last,)) * 0.1).astype(np.float32)
                y, x_out, scale, rstd = GOLDEN.add_rms_norm_hi_f4_quant_golden(
                    x1,
                    x2,
                    gamma,
                    beta=beta,
                    epsilon=1e-6,
                    output_rstd=True,
                    scale_alg=1,
                )
                expected_blocks = last // 64
                self.assertEqual(y.shape, (2, last))
                self.assertEqual(y.dtype, np.dtype(float4_e1m2))
                self.assertEqual(x_out.shape, (2, last))
                self.assertEqual(x_out.dtype, np.dtype(bfloat16))
                self.assertEqual(scale.shape, (2, expected_blocks, 1))
                self.assertEqual(rstd.shape, (2, 1))
                self.assertTrue(np.all(np.isfinite(rstd)))

                # Packed output via aclnn entry.
                y_out = np.empty((2, last // 2), dtype=np.uint8)
                y_p, x_p, s_p, r_p = GOLDEN.aclnn_add_rms_norm_hi_f4_quant_golden(
                    x1,
                    x2,
                    gamma,
                    beta,
                    1e-6,
                    False,
                    1,
                    y_out=y_out,
                    x_out=np.empty((2, last), dtype=bfloat16),
                    rstd_out=np.empty((2, 1), dtype=np.float32),
                )
                self.assertEqual(y_p.shape, (2, last // 2))
                self.assertEqual(y_p.dtype, np.uint8)
                np.testing.assert_array_equal(
                    x_p.view(np.uint16), x_out.view(np.uint16)
                )
                np.testing.assert_array_equal(s_p.view(np.uint8), scale.view(np.uint8))
                np.testing.assert_array_equal(r_p, 0.0)

        for bad_last in (48, 66):
            with self.assertRaises(ValueError):
                GOLDEN.add_rms_norm_hi_f4_quant_golden(
                    np.ones((2, bad_last), dtype=bfloat16),
                    np.ones((2, bad_last), dtype=bfloat16),
                    np.ones((bad_last,), dtype=bfloat16),
                )

    def test_reduce_empty_and_zero_rows(self):
        x1 = np.empty((3, 0), dtype=np.float16)
        x2 = np.empty((3, 0), dtype=np.float16)
        gamma = np.empty((0,), dtype=np.float16)
        y, x_out, scale, rstd = GOLDEN.add_rms_norm_hi_f4_quant_golden(
            x1, x2, gamma, output_rstd=True, scale_alg=0
        )
        self.assertEqual(y.shape, (3, 0))
        self.assertEqual(x_out.shape, (3, 0))
        self.assertEqual(scale.shape, (3, 0, 1))
        self.assertEqual(rstd.shape, (3, 1))
        self.assertTrue(np.all(np.isnan(rstd)))

        x0 = np.empty((0, 64), dtype=np.float16)
        g0 = np.ones((64,), dtype=np.float16)
        y0, x_out0, s0, r0 = GOLDEN.add_rms_norm_hi_f4_quant_golden(
            x0, x0, g0, output_rstd=True, scale_alg=0
        )
        self.assertEqual(y0.shape, (0, 64))
        self.assertEqual(x_out0.shape, (0, 64))
        self.assertEqual(s0.shape, (0, 1, 1))
        self.assertEqual(r0.shape, (0, 1))

    def test_promote_fp64_preserves_f32_boundary_semantics(self):
        # Row 0: normal; Row 1: FP32 residual overflow -> rstd=0;
        # Row 2: FP32 denom underflow (eps=0) -> rstd=+Inf.
        x1 = np.zeros((3, 64), dtype=np.float64)
        x2 = np.zeros((3, 64), dtype=np.float64)
        x1[0], x2[0] = 1.0, 3.0
        x1[1], x2[1] = 2.5e38, 2.5e38
        x1[2], x2[2] = 0.5e-25, 0.5e-25
        gamma = np.ones((64,), dtype=np.float64)
        _, _, _, rstd = GOLDEN.add_rms_norm_hi_f4_quant_golden(
            x1,
            x2,
            gamma,
            epsilon=0.0,
            output_rstd=True,
            scale_alg=0,
            input_dtypes=("bfloat16", "bfloat16", "bfloat16"),
        )
        self.assertAlmostEqual(float(rstd[0, 0]), 0.25, places=5)
        self.assertEqual(float(rstd[1, 0]), 0.0)
        self.assertTrue(np.isposinf(rstd[2, 0]))

    def test_xpu_ref_matches_golden(self):
        rng = np.random.default_rng(19)
        x1 = rng.standard_normal((2, 2, 128)).astype(np.float16)
        x2 = rng.standard_normal((2, 2, 128)).astype(np.float16)
        gamma = (0.9 + rng.standard_normal((128,)) * 0.15).astype(np.float32)
        beta = (rng.standard_normal((128,)) * 0.05).astype(np.float32)
        ref = GOLDEN.AddRmsNormHiF4QuantXpuRef()
        for scale_alg in (0, 1):
            y_g, x_g, s_g, r_g = GOLDEN.add_rms_norm_hi_f4_quant_golden(
                x1,
                x2,
                gamma,
                beta=beta,
                epsilon=1e-6,
                output_rstd=True,
                scale_alg=scale_alg,
            )
            y_t, x_t, s_t, r_t = ref(
                x1,
                x2,
                gamma,
                beta=beta,
                epsilon=1e-6,
                output_rstd=True,
                scale_alg=scale_alg,
            )
            np.testing.assert_array_equal(y_g.view(np.uint8), y_t.view(np.uint8))
            np.testing.assert_array_equal(x_g.view(np.uint16), x_t.view(np.uint16))
            np.testing.assert_array_equal(s_g.view(np.uint8), s_t.view(np.uint8))
            np.testing.assert_allclose(r_g, r_t, rtol=1e-5, atol=1e-6)

    def test_precision_script_uses_fp32_sum_and_matches_golden(self):
        import torch

        fake_ext = types.ModuleType("cann_ops_nn_custom")
        prev = sys.modules.get("cann_ops_nn_custom")
        sys.modules["cann_ops_nn_custom"] = fake_ext
        try:
            prec = _load_module(
                "test_add_rms_norm_hi_f4_quant_precision",
                OP_ROOT
                / "torch_extension"
                / "tests"
                / "test_add_rms_norm_hi_f4_quant_precision.py",
            )
        finally:
            if prev is None:
                sys.modules.pop("cann_ops_nn_custom", None)
            else:
                sys.modules["cann_ops_nn_custom"] = prev
        # FP16 inputs summing to 80000 must stay finite in rms_golden (FP32 sum).
        x1 = torch.full((1, 128), 40000.0, dtype=torch.float16)
        x2 = torch.full((1, 128), 40000.0, dtype=torch.float16)
        g = torch.ones((128,), dtype=torch.float32)
        y3, rstd = prec.rms_golden(x1, x2, g, None, 0.0)
        self.assertEqual(y3.dtype, torch.float16)
        self.assertAlmostEqual(float(rstd[0, 0]), 1.0 / 80000.0, places=9)

        y_p, s_p = prec.quant_hif4(y3.numpy(), 4.0, 2.0)
        y_g, s_g = GOLDEN._quantize_hif4(y3.numpy(), scale_alg=0)
        np.testing.assert_array_equal(y_p.view(np.uint8), y_g.view(np.uint8))
        np.testing.assert_array_equal(s_p, s_g.view(np.uint8).reshape(-1))
        self.assertEqual(int(prec.float_to_e6m2_int(prec.BF16_to_E6M2(1e10))), 0xFF)


if __name__ == "__main__":
    unittest.main()
