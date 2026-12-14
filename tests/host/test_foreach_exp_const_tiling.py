# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Host regression checks for the two Exp branches affected by the tiling fix, using the real kernel.

Run with python3 -m unittest discover -s tests/host -p test_foreach_exp_const_tiling.py.
These tests do not replace Ascend compilation, device accuracy or performance validation.
"""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
KERNEL = ROOT / "foreach/foreach_exp/op_kernel/arch35"
FIXTURES = ROOT / "foreach/foreach_exp/tests/ut/op_kernel/arch35/host_stub"
CLANG = shutil.which("clang++")


@unittest.skipUnless(
    CLANG, "clang++ is required to distinguish the GM, UB and stack address spaces"
)
class ForeachExpConstTilingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="foreach-exp-host-ut-")
        cls.addClassCleanup(cls.temporary.cleanup)
        cls.work = Path(cls.temporary.name)
        for relative in [
            "kernel_operator.h",
            "kernel_tiling/kernel_tiling.h",
            "simt_api/asc_simt.h",
            "simt_api/math_functions.h",
            "simt_api/device_functions.h",
            "simt_api/asc_fp16.h",
            "simt_api/asc_bf16.h",
            "ascendc/host_api/tiling/template_argument.h",
        ]:
            header = cls.work / relative
            header.parent.mkdir(parents=True, exist_ok=True)
            header.write_text(
                '#pragma once\n#include "foreach_exp_host_stub.h"\n', encoding="utf-8"
            )
        cls.command = [
            CLANG,
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unused-parameter",
            # The existing endTensor expression mixes signed and unsigned integers.
            "-Wno-sign-compare",
            "-I" + str(cls.work),
            "-I" + str(KERNEL),
            "-I" + str(FIXTURES),
            str(FIXTURES / "foreach_exp_const_tiling_test.cpp"),
        ]

    def compile(self, arguments):
        result = subprocess.run(
            self.command + arguments, capture_output=True, text=True, timeout=60
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def check_syntax(self, flags):
        self.compile(flags + ["-DSYNTAX_ALL", "-fsyntax-only"])

    def check_execution(self, name, flags):
        binary = self.work / name
        self.compile(
            flags
            + [
                "-O1",
                "-g",
                "-fsanitize=address,undefined",
                "-fno-omit-frame-pointer",
                "-o",
                str(binary),
            ]
        )
        result = subprocess.run(
            [str(binary)], capture_output=True, text=True, timeout=60
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PASS: 3 affected host cases", result.stdout)

    def test_gm_all_six_dtypes_and_both_routes_compile(self):
        self.check_syntax([])

    def test_stack_all_six_dtypes_and_both_routes_compile(self):
        self.check_syntax(["-DSTACK_TILING"])

    def test_gm_tiling_copies_vf_calls_and_outputs(self):
        self.check_execution("gm", [])

    def test_stack_single_tiling_ub_ranges_vf_calls_and_outputs(self):
        self.check_execution("stack", ["-DSTACK_TILING"])


if __name__ == "__main__":
    unittest.main()
