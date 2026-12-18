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
"""Validate the torch reference locally and the registered providers on CUDA."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np
import torch


_path = Path(__file__).resolve().parents[2] / "assets" / "golden.py"
_spec = importlib.util.spec_from_file_location("max_pool_v3_golden", _path)
pool = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pool)


class TestMaxPoolV3CrossCheck(unittest.TestCase):
    def test_aclnn_numpy_input(self):
        x = np.arange(16, dtype=np.int64).reshape(1, 4, 4) + 2**60
        y = pool.aclnn_max_pool_golden(
            x, attributes={"kernelShape": [2], "strides": [2]}, use_numpy=True
        )
        self.assertIsInstance(y, np.ndarray)
        self.assertEqual(y.dtype, x.dtype)
        np.testing.assert_array_equal(y, x[:, 1::2, 1::2])

    def test_aclnn_numpy_nhwc(self):
        x = np.arange(32, dtype=np.float16).reshape(1, 4, 4, 2)[:, ::-1]
        y = pool.aclnn_max_pool_golden(
            x, kernelShape=[2], strides=[2], tensor_formats=("NHWC",)
        )
        self.assertEqual(y.dtype, x.dtype)
        np.testing.assert_array_equal(y, x[:, ::2, 1::2])

    def test_aclnn_torch_input(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            x = torch.arange(16, dtype=dtype).reshape(1, 1, 4, 4)
            y = pool.aclnn_max_pool_golden(x, kernelShape=[2], strides=[2])
            torch.testing.assert_close(y, x[:, :, 1::2, 1::2], rtol=0, atol=0)

    def test_cpu_cannot_supply_gpu_result(self):
        x = torch.ones(1, 1, 4, 4)
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            pool.MaxPoolV3KernelSpec.third_party["torch"]()(
                x, ksize=[1, 1, 2, 2], strides=[1, 1, 1, 1]
            )
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            pool.AclnnMaxPoolSpec.third_party["torch"]()(x, kernelShape=[2])

    def test_pool_geometry(self):
        x = -torch.arange(1, 31, dtype=torch.float32).reshape(1, 1, 5, 6)
        for mode, kernel, stride, pads, ceil in [
            ("CALCULATED", (3, 2), (3, 2), (1, 0, 0, 1), True),
            ("CALCULATED", (2, 2), (1, 1), (2, 0, 0, 2), False),
            ("SAME", (4, 3), (2, 2), (0,) * 4, False),
            ("VALID", (3, 2), (2**32, 1), (0,) * 4, False),
            ("VALID", (6, 2), (1, 1), (0,) * 4, False),
        ]:
            with self.subTest(mode=mode, kernel=kernel):
                expected = pool._max_pool2d(x.numpy(), kernel, stride, pads, mode, ceil)
                actual = pool._torch_pool(
                    x, kernel, stride, pads, mode, ceil, False, False
                )
                torch.testing.assert_close(
                    actual, torch.from_numpy(expected), rtol=0, atol=0
                )

    def test_integer_reductions(self):
        # Distinct integers above 2**53 would collide in a floating-point reference.
        for dtype in (torch.int64, torch.uint16, torch.int8):
            values = torch.arange(97, dtype=torch.int64)
            if dtype == torch.int64:
                values += 2**60
            x = values.to(dtype).reshape(1, 1, 97)
            args = ((1, 35), (1, 2), (0, 0, 35, 0), "CALCULATED", False)
            expected = pool._max_pool2d(x.numpy(), *args)
            actual = pool._torch_pool(x, *args, False, False)
            self.assertEqual(actual.dtype, dtype)
            self.assertTrue((actual.numpy() == expected).all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required")
    def test_cuda_providers(self):
        kernel = pool.MaxPoolV3KernelSpec.third_party["torch"]()
        aclnn = pool.AclnnMaxPoolSpec.third_party["torch"]()
        for dtype in (torch.float16, torch.float32, torch.bfloat16):
            if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                continue
            x = torch.arange(60, dtype=dtype).reshape(1, 2, 5, 6)
            attrs = dict(
                kernelShape=[3, 2], strides=[3, 2], pads=[1, 0, 0, 1], ceilMode=1
            )
            expected = pool.aclnn_max_pool_golden(x, **attrs)
            (y,) = aclnn(x.cuda(), **attrs)
            self.assertTrue(y.is_cuda)
            torch.testing.assert_close(y.cpu(), expected, rtol=0, atol=0)
            (z,) = kernel(
                x.permute(0, 2, 3, 1).cuda(),
                ksize=[1, 3, 2, 1],
                strides=[1, 3, 2, 1],
                pads=[1, 0, 0, 1],
                data_format="NHWC",
                ceil_mode=True,
            )
            self.assertTrue(z.is_cuda)
            torch.testing.assert_close(
                z.cpu().permute(0, 3, 1, 2), expected, rtol=0, atol=0
            )


if __name__ == "__main__":
    unittest.main()
