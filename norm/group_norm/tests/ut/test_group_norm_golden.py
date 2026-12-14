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


if __name__ == "__main__":
    unittest.main()
