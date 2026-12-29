# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host regressions for scripts/util/insert_kernel_src.py."""

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
INSERT_SCRIPT = REPO_ROOT / "scripts/util/insert_kernel_src.py"
PARSER_INI_SCRIPT = REPO_ROOT / "scripts/kernel/binary_script/parser_ini.py"


def _load_parser_ini():
    spec = importlib.util.spec_from_file_location("parser_ini", PARSER_INI_SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestInsertKernelSrc(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="insert-kernel-src-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_explicit_before_all_preserves_explicit_without_duplicate(self):
        ini_path = self.root / "aic-ascend910b-ops-info.ini"
        ini_path.write_text(
            "[DemoOp]\ninput0.name=x\noutput0.name=y\n", encoding="utf-8"
        )

        self._run_insert(
            "DemoOp ascend910b arch22/demo_op.cpp,DemoOp ALL default/demo_op.cpp"
        )

        lines = ini_path.read_text(encoding="utf-8").splitlines()
        kernel_src_lines = [
            line for line in lines if line.startswith("kernelSrc.value=")
        ]
        self.assertEqual(kernel_src_lines, ["kernelSrc.value=arch22/demo_op.cpp"])

        parser_ini = _load_parser_ini()
        parsed = parser_ini.parse_ini_files([str(ini_path)])
        self.assertEqual(parsed["DemoOp"]["kernelSrc"]["value"], "arch22/demo_op.cpp")

    def test_all_before_explicit_overrides_with_explicit(self):
        ini_path = self.root / "aic-ascend910b-ops-info.ini"
        ini_path.write_text(
            "[DemoOp]\ninput0.name=x\noutput0.name=y\n", encoding="utf-8"
        )

        self._run_insert(
            "DemoOp ALL default/demo_op.cpp,DemoOp ascend910b arch22/demo_op.cpp"
        )

        lines = ini_path.read_text(encoding="utf-8").splitlines()
        kernel_src_lines = [
            line for line in lines if line.startswith("kernelSrc.value=")
        ]
        self.assertEqual(kernel_src_lines, ["kernelSrc.value=arch22/demo_op.cpp"])

    def test_ignores_other_compute_unit_and_isolates_sections(self):
        ini_path = self.root / "aic-ascend910b-ops-info.ini"
        ini_path.write_text(
            "[OpA]\ninput0.name=x\n[OpB]\ninput0.name=z\n", encoding="utf-8"
        )

        self._run_insert(
            "OpA ALL default/op_a.cpp,OpA ascend950 arch35/op_a.cpp,OpB ascend910b arch22/op_b.cpp"
        )

        parser_ini = _load_parser_ini()
        parsed = parser_ini.parse_ini_files([str(ini_path)])
        self.assertEqual(parsed["OpA"]["kernelSrc"]["value"], "default/op_a.cpp")
        self.assertEqual(parsed["OpB"]["kernelSrc"]["value"], "arch22/op_b.cpp")

    def test_section_with_trailing_spaces_crlf_and_eof_without_newline(self):
        ini_path = self.root / "aic-ascend910b-ops-info.ini"
        ini_path.write_bytes(b"[OpA]  \r\ninput0.name=x\r\n[OpB]")

        self._run_insert("OpA ALL default/op_a.cpp,OpB ascend910b arch22/op_b.cpp")

        parser_ini = _load_parser_ini()
        parsed = parser_ini.parse_ini_files([str(ini_path)])
        self.assertEqual(parsed["OpA"]["kernelSrc"]["value"], "default/op_a.cpp")
        self.assertEqual(parsed["OpB"]["kernelSrc"]["value"], "arch22/op_b.cpp")

    def _run_insert(self, kernel_srcs, compute_unit="ascend910b"):
        result = subprocess.run(
            [
                sys.executable,
                str(INSERT_SCRIPT),
                kernel_srcs,
                str(self.root),
                compute_unit,
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result


if __name__ == "__main__":
    unittest.main()
