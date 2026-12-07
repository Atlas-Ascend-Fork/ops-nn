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

"""Check TensorFlow handling of explicit Centralization axes and empty output metadata."""

import unittest

import numpy as np


class TestCentralizationTfAxes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import npu_device
        import tensorflow as tf

        cls.device = npu_device.open().as_default()

        @tf.function(autograph=False)
        def centralize(x, axes):
            return npu_device.gen_npu_ops.Centralization(x=x, axes=list(axes))

        cls.centralize = staticmethod(centralize)

    def test_explicit_axes(self):
        x = np.array([[1, 3, 8], [10, 14, 24]], dtype=np.float32)
        for axes in ((), (-1,), (0,)):
            with self.subTest(axes=axes):
                expected = x - x.mean(axis=axes, keepdims=True)
                np.testing.assert_array_equal(
                    self.centralize(x, axes).numpy(), expected
                )

    def test_empty_axes_with_nonfinite_values(self):
        x = np.array([[1, np.inf, -np.inf], [np.nan, -10, 0]], dtype=np.float32)
        expected = np.array([[0, np.nan, np.nan], [np.nan, 0, 0]], dtype=np.float32)
        np.testing.assert_array_equal(self.centralize(x, ()).numpy(), expected)

    def test_empty_outputs_preserve_shape_and_dtype(self):
        for shape, axes in (
            ((0,), ()),
            ((0, 1), (-1,)),
            ((1, 0), (-2, -1)),
            ((1, 0, 1), (0, 1, 2)),
        ):
            for dtype in (np.float16, np.float32):
                with self.subTest(shape=shape, axes=axes, dtype=dtype):
                    x = np.empty(shape, dtype=dtype)
                    y = self.centralize(x, axes).numpy()
                    self.assertEqual(y.shape, x.shape)
                    self.assertEqual(y.dtype, x.dtype)


if __name__ == "__main__":
    unittest.main()
