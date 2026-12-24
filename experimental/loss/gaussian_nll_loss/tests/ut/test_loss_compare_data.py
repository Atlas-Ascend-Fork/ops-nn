# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise the loss kernel comparison scripts with complete and partial floats."""

import runpy
import struct
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

LOSS = Path(__file__).resolve().parents[3]
VALUE = struct.pack("f", 1.0)
GRAD = "gaussian_nll_loss_grad"


CASES = [
    (VALUE, VALUE, 0),
    (b"", b"", 0),
    (VALUE, b"", 1),
    (b"", VALUE, 1),
    *((VALUE + bytes(n), VALUE, 1) for n in range(1, 4)),
    *((VALUE, VALUE + bytes(n), 1) for n in range(1, 4)),
]


class LossCompareTest(unittest.TestCase):
    def check_files(self, op, pair=0):
        script = (
            LOSS / op / "tests" / "ut" / "op_kernel" / f"{op}_data" / "compare_data.py"
        )
        main = runpy.run_path(str(script))["main"]
        with TemporaryDirectory() as tmp:
            paths = [Path(tmp) / f"{i}.bin" for i in range(4 if op == GRAD else 2)]
            for path in paths:
                path.write_bytes(VALUE)
            args = [
                str(script),
                *map(str, paths),
                "--rtol",
                "0.001",
                "--atol",
                "0.0001",
            ]
            if pair == 0:
                subprocess.run([sys.executable, *args], check=True, timeout=30)

            actual_path, golden_path = paths[2 * pair], paths[2 * pair + 1]
            with patch.object(sys, "argv", args):
                for actual, golden, expected in CASES:
                    with self.subTest(
                        actual_bytes=len(actual), golden_bytes=len(golden)
                    ):
                        actual_path.write_bytes(actual)
                        golden_path.write_bytes(golden)
                        self.assertEqual(main(), expected)

                # A previous stat may be stale when another writer appends data.
                actual_path.write_bytes(VALUE)
                golden_path.write_bytes(VALUE)
                old_size = actual_path.stat().st_size
                with actual_path.open("ab") as stream:
                    stream.write(b"\x00")
                with patch("os.path.getsize", return_value=old_size):
                    self.assertEqual(main(), 1)

    def test_gaussian_nll_loss(self):
        self.check_files("gaussian_nll_loss")

    def test_hinge_embedding_loss(self):
        self.check_files("hinge_embedding_loss")

    def test_grad_input(self):
        self.check_files(GRAD)

    def test_grad_var(self):
        self.check_files(GRAD, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
