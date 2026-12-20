#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


SCRIPT = Path(__file__).parent / "op_kernel" / "ge_glu_grad_v2_data" / "compare_data.py"


class TestGradientComparison(unittest.TestCase):
    def test_fp16_output(self):
        expected = np.array([1, 2], dtype=np.float16).tobytes()
        invalid = np.array([1, np.nan], dtype=np.float16).tobytes()
        cases = [
            (expected, expected, 0),
            (invalid, expected, 2),
            (expected, invalid, 2),
            (expected + b"x", expected, 2),
            (expected, expected[:-2], 2),
            (b"", b"", 2),
        ]
        with tempfile.TemporaryDirectory() as directory:
            for actual, golden, code in cases:
                with self.subTest(actual=actual, golden=golden):
                    (Path(directory) / "output_dx.bin").write_bytes(actual)
                    (Path(directory) / "output_golden.bin").write_bytes(golden)
                    result = subprocess.run(
                        [sys.executable, str(SCRIPT.resolve()), "201"],
                        cwd=directory,
                        capture_output=True,
                        check=False,
                    )
                    self.assertEqual(result.returncode, code, result.stderr)


if __name__ == "__main__":
    unittest.main()
