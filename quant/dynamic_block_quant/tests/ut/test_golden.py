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

"""CPU golden regressions: python3 -m unittest discover -s <this directory>."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np


SPEC = importlib.util.spec_from_file_location(
    "dynamic_block_quant_golden", Path(__file__).parents[1] / "assets" / "golden.py"
)
GOLDEN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GOLDEN)


class DynamicBlockQuantGoldenTest(unittest.TestCase):
    def test_half_integer_quotients_use_round_to_even(self):
        x = np.zeros((1, 128), dtype=np.float16)
        x[0, :3] = [127.0, 86.5, -86.5]
        y, scale = GOLDEN.dynamic_block_quant_golden(x, min_scale=0.0, dst_type=2)
        np.testing.assert_array_equal(scale, np.ones((1, 1), dtype=np.float32))
        np.testing.assert_array_equal(y[0, :3], np.array([127, 86, -86], dtype=np.int8))
        np.testing.assert_array_equal(y[0, 3:], 0)


if __name__ == "__main__":
    unittest.main()
