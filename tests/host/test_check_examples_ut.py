# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""UT presence checks must ignore uncollected Python helpers under tests/ut."""

import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_ROOT = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS_ROOT / "ci"))
sys.path.insert(0, str(SCRIPTS_ROOT / "util"))

import check_examples_ut  # noqa: E402


class CheckExamplesUtTests(unittest.TestCase):
    def _make_op(self, root: Path, name: str = "Probe") -> Path:
        op = root / "activation" / name
        (op / "op_host").mkdir(parents=True)
        (op / "op_api").mkdir()
        (op / "examples").mkdir()
        (op / "tests" / "ut").mkdir(parents=True)
        (op / "op_host" / f"{name}_def.cpp").write_text(
            f"OP_ADD({name})\n", encoding="utf-8"
        )
        (op / "op_api" / f"aclnn_{name.lower()}.cpp").write_text("", encoding="utf-8")
        (op / "examples" / f"test_aclnn_{name.lower()}.cpp").write_text(
            "", encoding="utf-8"
        )
        return op

    def test_python_helper_only_reports_missing_ut(self):
        with tempfile.TemporaryDirectory() as tmp:
            op = self._make_op(Path(tmp))
            (op / "tests" / "ut" / "helper.py").write_text(
                "def helper():\n    return 1\n", encoding="utf-8"
            )
            issue = check_examples_ut.check_op(str(op))
            self.assertIsNotNone(issue)
            self.assertTrue(issue.missing_ut)
            self.assertFalse(issue.missing_examples)

    def test_non_source_files_only_reports_missing_ut(self):
        with tempfile.TemporaryDirectory() as tmp:
            op = self._make_op(Path(tmp))
            (op / "tests" / "ut" / "README.md").write_text("# UT\n", encoding="utf-8")
            (op / "tests" / "ut" / "data.json").write_text("{}\n", encoding="utf-8")
            issue = check_examples_ut.check_op(str(op))
            self.assertIsNotNone(issue)
            self.assertTrue(issue.missing_ut)

    def test_cpp_ut_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            op = self._make_op(Path(tmp))
            (op / "tests" / "ut" / "op_host").mkdir()
            (op / "tests" / "ut" / "op_host" / "test_probe_tiling.cpp").write_text(
                "", encoding="utf-8"
            )
            self.assertIsNone(check_examples_ut.check_op(str(op)))


if __name__ == "__main__":
    unittest.main()
