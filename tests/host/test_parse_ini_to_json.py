# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host regressions for scripts/util/parse_ini_to_json.py output truncation."""

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/util/parse_ini_to_json.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("parse_ini_to_json", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestParseIniToJson(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="parse-ini-json-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_write_json_file_truncates_previous_longer_content(self):
        module = _load_module()
        out_json = self.root / "ops_info.json"
        large_payload = {
            "OpAlpha": {"output0": {"name": "a" * 200, "paramType": "required"}},
            "OpBeta": {"output0": {"name": "b" * 200, "paramType": "required"}},
        }
        small_payload = {
            "OpAlpha": {"output0": {"name": "y", "paramType": "required"}},
        }

        module.write_json_file(large_payload, str(out_json))
        large_size = out_json.stat().st_size

        module.write_json_file(small_payload, str(out_json))
        self.assertLess(out_json.stat().st_size, large_size)
        self.assertEqual(
            json.loads(out_json.read_text(encoding="utf-8")), small_payload
        )

    def test_cli_shorter_rewrite_after_removing_optional_ini_remains_valid_json(self):
        regular = self.root / "regular.ini"
        optional = self.root / "optional.ini"
        out_json = self.root / "aic-ops-info.json"

        regular.write_text(
            "[Example]\noutput0.name=y\noutput0.paramType=required\n",
            encoding="utf-8",
        )
        optional.write_text(
            "[Other]\noutput0.name=long_output_name\noutput0.paramType=required\n",
            encoding="utf-8",
        )

        first = self._run_cli(regular, optional, out_json)
        self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
        self.assertIn("Other", json.loads(out_json.read_text(encoding="utf-8")))
        first_size = out_json.stat().st_size

        optional.unlink()
        second = self._run_cli(regular, optional, out_json)
        self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
        self.assertLess(out_json.stat().st_size, first_size)
        parsed = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(list(parsed.keys()), ["Example"])

    def _run_cli(self, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPT), *map(str, args)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )


if __name__ == "__main__":
    unittest.main()
