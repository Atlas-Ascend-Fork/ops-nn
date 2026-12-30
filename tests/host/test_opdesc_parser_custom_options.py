# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host regressions for scripts/util/opdesc_parser.py custom compile options."""

import importlib.util
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/util/opdesc_parser.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("opdesc_parser", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestOpdescParserCustomOptions(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="opdesc-parser-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_unmapped_soc_falls_back_to_lowercase_without_keyerror(self):
        parser = _load_module()
        ini_path = self._write_ini("[Demo]\n")
        self._write_custom_options(
            "Demo,Ascend950,-O2\nDemo,ascend350;ascend960dt,-DFOO=1\n"
        )

        (op,) = parser.get_op_desc(
            str(ini_path), [], [], parser.OpDesc, None, str(self.root)
        )
        self.assertEqual(
            op.custom_compile_options,
            {
                "ascend950": ["-O2"],
                "ascend350": ["-DFOO=1"],
                "ascend960dt": ["-DFOO=1"],
            },
        )

    def test_multiple_all_lines_merge_without_overwriting_or_aliasing(self):
        parser = _load_module()
        ini_path = self._write_ini("[OpA]\n[OpB]\n")
        self._write_custom_options(
            "ALL,,-DCOMMON=1\n"
            "ALL,Ascend910B1,-D910B=1\n"
            "ALL,ascend950,-D950=1\n"
            "ALL,Ascend910B2,-D910B_EXTRA=2\n"
        )

        op_a, op_b = parser.get_op_desc(
            str(ini_path), [], [], parser.OpDesc, None, str(self.root)
        )
        expected = {
            parser.SOC_ALL: ["-DCOMMON=1"],
            "ascend910b": ["-D910B=1", "-D910B_EXTRA=2"],
            "ascend950": ["-D950=1"],
        }
        self.assertEqual(op_a.custom_all_compile_options, expected)
        self.assertEqual(op_b.custom_all_compile_options, expected)
        self.assertIsNot(
            op_a.custom_all_compile_options, op_b.custom_all_compile_options
        )

    def test_multiple_op_lines_accumulate_and_strip_crlf(self):
        parser = _load_module()
        ini_path = self._write_ini("[Demo]\n")
        (self.root / "custom_compile_options.ini").write_bytes(
            b"Demo,ascend950,-DA=1\r\n\r\nDemo,ascend950,-DB=2;-DC=3\r\n"
        )

        (op,) = parser.get_op_desc(
            str(ini_path), [], [], parser.OpDesc, None, str(self.root)
        )
        self.assertEqual(
            op.custom_compile_options,
            {"ascend950": ["-DA=1", "-DB=2", "-DC=3"]},
        )

    def _write_ini(self, content):
        ini_path = self.root / "aic-ops-info.ini"
        ini_path.write_text(content, encoding="utf-8")
        return ini_path

    def _write_custom_options(self, content):
        opts_path = self.root / "custom_compile_options.ini"
        opts_path.write_text(content, encoding="utf-8")
        return opts_path


if __name__ == "__main__":
    unittest.main()
