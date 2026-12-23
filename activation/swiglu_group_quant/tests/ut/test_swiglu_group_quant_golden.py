# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import importlib.util
import unittest
from pathlib import Path

import numpy as np


spec = importlib.util.spec_from_file_location(
    "sgq_golden", Path(__file__).resolve().parents[1] / "assets" / "golden.py"
)
golden = importlib.util.module_from_spec(spec)
spec.loader.exec_module(golden)


def threshold_input(rows=2, width=256):
    values = np.zeros(64, dtype=np.float16)
    values[:40:8] = [7, 3.75, 1.875, 4, 2]
    raw = np.tile(values, (rows, width // 128))
    return np.concatenate((np.full_like(raw, 32), raw / 32), axis=-1), raw


class TestHiFloat4Golden(unittest.TestCase):
    def test_kernel_thresholds_and_default_alg(self):
        # Ea = 1. Eb and Ec encode the first subgroup in their least significant bits.
        for width in (256, 32768):
            x, raw = threshold_input(width=width)
            for alg, payload in (
                (None, [192, 9, 69, 1]),
                (0, [192, 9, 69, 1]),
                (1, [192, 11, 85, 1]),
            ):
                with self.subTest(width=width, alg=alg):
                    kwargs = {} if alg is None else {"scale_alg": alg}
                    y, scale, origin = golden.swiglu_group_quant_golden(
                        x, None, None, quant_mode=4, output_origin=True, **kwargs
                    )
                    expected = np.zeros(64, dtype=np.uint8)
                    code = 4 if alg else 7
                    expected[:40:8] = [7, code, code, 4, 4]
                    np.testing.assert_array_equal(
                        y.view(np.uint8), np.tile(expected, (2, width // 128))
                    )
                    np.testing.assert_array_equal(
                        scale.view(np.uint8), np.tile(payload, (2, width // 128, 1))
                    )
                    np.testing.assert_array_equal(origin, raw)

    def test_zero_and_subminimum_scales(self):
        # SiLU(32) rounds to 32. Keep the first group nonzero in both rows.
        x = np.zeros((2, 256), dtype=golden.resolve_numpy_dtype("bfloat16"))
        x[:, :128] = 32
        x[:, 128] = 7 / 32
        x[1, 192] = 2.0**-53
        for alg in (0, 1):
            y, scales, _ = golden.swiglu_group_quant_golden(
                x, None, None, quant_mode=4, scale_alg=alg
            )
            bits = scales.view(np.uint8).reshape(2, 2, 4)
            np.testing.assert_array_equal(bits[:, 0], [[0xC0, 1, 1, 0]] * 2)
            np.testing.assert_array_equal(bits[:, 1], 0)
            # Code 0x00 represents 2^-48. The tiny input scales to exactly 1.
            expected = np.zeros((2, 64), dtype=np.uint8)
            expected[1, 0] = 4
            np.testing.assert_array_equal(y.view(np.uint8)[:, 64:], expected)

    def test_bf16_neighbors(self):
        # Compare the BF16 predecessor, exact threshold and successor for both levels.
        for alg, eb, ec in ((0, 4, 2), (1, 3.75, 1.875)):
            values = np.zeros((1, 64), dtype=np.float32)
            values[0, :56:8] = [
                7,
                eb - 1 / 64,
                eb,
                eb + (1 / 32 if alg == 0 else 1 / 64),
                ec - 1 / 128,
                ec,
                ec + (1 / 64 if alg == 0 else 1 / 128),
            ]
            _, scale = golden._quantize_hif4(values, alg)
            # Eb bits 0, 2, 3. Ec bits 0, 2, 4, 6, 10, 12.
            np.testing.assert_array_equal(
                scale.view(np.uint8).flatten(), [0xC0, 0x0D, 0x55, 0x14]
            )

    def test_ttk_compares_scale_bytes_without_changing_fp8(self):
        x, _ = threshold_input()
        y, scale, _ = golden.swiglu_group_quant_golden(x, None, None, quant_mode=4)
        # Both FP32 views are NaNs, but their packed Ea bytes differ by one bit.
        scale.view(np.uint32).fill(0x7FC000C0)
        changed = scale.copy()
        changed.view(np.uint8)[0, 0, 0] ^= 1
        hook = golden.SwigluGroupQuantTestSpec.pre_compare
        _, actual, _, expected = hook(y, changed, y, scale)
        self.assertEqual(np.max(np.abs(actual - expected)), 1)
        fp8, fp8_scale, _ = golden.swiglu_group_quant_golden(
            x, None, None, quant_mode=0
        )
        self.assertIsNone(hook(fp8, fp8_scale, fp8, fp8_scale))

    def test_v4_packed_y_and_inactive_rows(self):
        x, raw = threshold_input()
        for groups in (np.array([1], np.int64), np.array([[42, 1]], np.int64)):
            y_out = np.full((2, 64), 0xAB, np.uint8)
            scale_out = np.full((2, 2, 1), -1, np.float32)
            origin_out = np.full_like(raw, -1)
            y, scale, origin = golden.aclnn_swiglu_group_quant_v4_golden(
                x,
                None,
                groups,
                None,
                36,
                4,
                0,
                False,
                -1.0,
                15.0,
                True,
                1.0,
                0.0,
                groups.ndim,
                1,
                y_out,
                scale_out,
                origin_out,
            )
            np.testing.assert_array_equal(y[0, :20:4], [7, 4, 4, 4, 4])
            np.testing.assert_array_equal(scale[0, 0].view(np.uint8), [192, 11, 85, 1])
            np.testing.assert_array_equal(origin[0], raw[0])
            for result, buffer in zip(
                (y, scale, origin), (y_out, scale_out, origin_out)
            ):
                np.testing.assert_array_equal(result[1], buffer[1])

    def test_weight_and_negative_high_nibble(self):
        x, _ = threshold_input()
        x[:, 129] = -7 / 32
        y, scale, origin = golden.aclnn_swiglu_group_quant_v4_golden(
            x,
            np.array([1, 2], np.float32),
            None,
            None,
            36,
            4,
            0,
            False,
            -1.0,
            15.0,
            True,
            1.0,
            0.0,
            1,
            1,
            np.zeros((2, 64), np.uint8),
            None,
            None,
        )
        np.testing.assert_array_equal(y[:, 0], [0xF7, 0xF7])
        np.testing.assert_array_equal(scale.view(np.uint8)[:, 0, 0], [0xC0, 0xC4])
        np.testing.assert_array_equal(origin[:, 1], [-7, -7])

    def test_empty_and_disabled_origin(self):
        for rows, width in ((0, 256), (2, 0)):
            y, scale, raw = golden.swiglu_group_quant_golden(
                np.empty((rows, width), np.float16),
                None,
                None,
                quant_mode=4,
                scale_alg=1,
            )
            self.assertEqual(y.shape, (rows, width // 2))
            self.assertEqual(scale.shape, (rows, width // 128, 1))
            self.assertIsNone(raw)

    def test_reject_invalid_scale_alg(self):
        x, _ = threshold_input()
        for mode in range(6):
            for alg in (-1, 1, 2):
                if mode == 4 and alg == 1:
                    continue
                with (
                    self.subTest(mode=mode, alg=alg),
                    self.assertRaisesRegex(ValueError, "scale_alg"),
                ):
                    golden.swiglu_group_quant_golden(
                        x, None, None, quant_mode=mode, scale_alg=alg
                    )


if __name__ == "__main__":
    unittest.main()
