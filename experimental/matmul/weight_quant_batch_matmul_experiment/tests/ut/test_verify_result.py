# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np


VERIFY = Path(__file__).resolve().parents[2] / "examples/scripts/verify_result.py"
DTYPE = np.float16


class VerifyResultTest(unittest.TestCase):
    def check_result(self, output, golden):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output.tofile(root / "output.bin")
            golden.tofile(root / "golden.bin")
            return subprocess.run(
                [sys.executable, str(VERIFY), "output.bin", "golden.bin"],
                cwd=root,
                capture_output=True,
                text=True,
                timeout=30,
            )

    def test_error_after_last_printed_difference_is_counted(self):
        golden = np.ones(256, dtype=DTYPE)
        output = golden.copy()
        output[:101] += 2**-10
        output[-1] = 2
        result = self.check_result(output, golden)
        self.assertEqual(result.stdout.count("data index:"), 101, result.stdout)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)

    def test_error_against_negative_reference_is_counted(self):
        golden = np.full(256, -1, dtype=DTYPE)
        output = golden.copy()
        output[0] = -2
        result = self.check_result(output, golden)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)

    def test_small_differences_pass(self):
        golden = np.ones(256, dtype=DTYPE)
        output = golden.copy()
        output[:101] += 2**-10
        result = self.check_result(output, golden)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
