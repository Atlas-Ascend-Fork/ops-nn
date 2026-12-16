# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import importlib.util
from pathlib import Path
import unittest

import torch

_SPEC = importlib.util.spec_from_file_location(
    "group_norm_golden", Path(__file__).parents[1] / "assets/golden.py"
)
golden = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(golden)


class GroupNormGoldenTest(unittest.TestCase):
    def test_aclnn_signature_and_all_outputs(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = torch.arange(32, dtype=dtype).reshape(2, 4, 4)
                weight = torch.tensor([0.5, 1.0, 1.5, 2.0], dtype=dtype)
                bias = torch.tensor([-1.0, 0.0, 1.0, 2.0], dtype=dtype)
                actual = golden.AclnnGroupNormTestSpec.golden(
                    x, weight, bias, 2, 4, 4, 2, 1e-4, None, None, None
                )
                expected = torch.ops.aten.native_group_norm(
                    x, weight, bias, 2, 4, 4, 2, 1e-4
                )
                third = golden.AclnnGroupNormTestSpec.third_party["torch"](
                    x, weight, bias, 2, 4, 4, 2, 1e-4, None, None, None
                )
                self.assertEqual(len(actual), 3)
                for outputs in (actual, third):
                    for out, ref in zip(outputs, expected):
                        torch.testing.assert_close(out, ref)

    def test_aclnn_optional_affine_and_empty_outputs(self):
        x = torch.arange(32, dtype=torch.float32).reshape(2, 4, 4)
        actual = golden.AclnnGroupNormTestSpec.golden(x, None, None, 2, 4, 4, 2, 1e-4)
        expected = torch.ops.aten.native_group_norm(x, None, None, 2, 4, 4, 2, 1e-4)
        for out, ref in zip(actual, expected):
            torch.testing.assert_close(out, ref)
        y, mean, rstd = golden.AclnnGroupNormTestSpec.golden(
            torch.empty(2, 0, 4), None, None, 2, 0, 4, 2, 1e-4
        )
        self.assertEqual(y.numel(), 0)
        self.assertEqual(tuple(mean.shape), (2, 2))
        self.assertTrue(torch.equal(mean, torch.zeros_like(mean)))
        self.assertTrue(torch.isnan(rstd).all())

    def test_numpy_aclnn_empty_channels(self):
        import numpy as np

        x = np.empty((2, 0, 4), dtype=np.float32)
        y, mean, rstd = golden.aclnn_group_norm_golden(x, None, None, num_groups=2)
        self.assertEqual(y.shape, x.shape)
        np.testing.assert_array_equal(mean, np.zeros((2, 2), dtype=np.float32))
        self.assertTrue(np.isnan(rstd).all())

    def test_aclnn_invalid_metadata_is_rejected(self):
        x = torch.ones((2, 4, 4))
        for n, c, hw, group in [(2, 4, 4, 0), (2, 4, 4, 3), (1, 4, 4, 2), (2, 4, 5, 2)]:
            with self.subTest(N=n, C=c, HxW=hw, group=group):
                with self.assertRaises(ValueError):
                    golden.AclnnGroupNormTestSpec.golden(
                        x, None, None, n, c, hw, group, 1e-4
                    )

    def test_large_constant_has_finite_statistics(self):
        import numpy as np

        x = np.full((1, 2), 3e38, dtype=np.float32)
        w = np.ones((2,), dtype=np.float32)
        b = np.full((2,), 0.5, dtype=np.float32)
        y, mean, variance = golden.group_norm_golden(x, w, b, num_groups=1)
        np.testing.assert_array_equal(y, [[0.5, 0.5]])
        np.testing.assert_array_equal(mean, x[:, :1])
        np.testing.assert_array_equal(variance, [[0.0]])
        tx, tw, tb = (torch.from_numpy(v) for v in (x, w, b))
        y, mean, rstd = golden.AclnnGroupNormTestSpec.golden(
            tx, tw, tb, 1, 2, 1, 1, 1e-4
        )
        torch.testing.assert_close(y, torch.full_like(tx, 0.5))
        torch.testing.assert_close(rstd, torch.tensor([[100.0]]))
        torch.testing.assert_close(
            golden.TorchGroupNormTestSpec.golden(tx, 1, tw, tb, 1e-4)[0], y
        )


if __name__ == "__main__":
    unittest.main()
