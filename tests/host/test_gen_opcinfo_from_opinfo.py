# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host regressions for scripts/kernel/binary_script/gen_opcinfo_from_opinfo.py."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "scripts/kernel/binary_script/gen_opcinfo_from_opinfo.py"
)


class TestGenOpcinfoFromOpinfo(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="gen-opcinfo-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_shorter_rewrite_truncates_stale_csv_tail(self):
        large_json = self._write_opinfo(
            "large.json",
            {
                "AlphaLongOp": self._dynamic_op("alpha_long_op"),
                "BetaLongOp": self._dynamic_op("beta_long_op"),
                "GammaLongOp": self._dynamic_op("gamma_long_op"),
            },
        )
        small_json = self._write_opinfo("small.json", {"Add": self._dynamic_op("add")})
        out_csv = self.root / "opcinfo.csv"

        self._run_cli(large_json, out_csv)
        large_size = out_csv.stat().st_size

        self._run_cli(small_json, out_csv)
        self.assertLess(out_csv.stat().st_size, large_size)
        self.assertEqual(
            self._read_rows(out_csv),
            [
                ["op_type", "file_name", "file_func"],
                ["Add", "dynamic/add.py", "add"],
            ],
        )

    def test_empty_dynamic_ops_rewrite_leaves_only_header(self):
        initial_json = self._write_opinfo(
            "initial.json", {"DynamicOp": self._dynamic_op("dynamic_op")}
        )
        static_only_json = self._write_opinfo(
            "static_only.json",
            {"StaticOp": {"dynamicShapeSupport": {"flag": "false"}}},
        )
        out_csv = self.root / "opcinfo.csv"

        self._run_cli(initial_json, out_csv)
        self._run_cli(static_only_json, out_csv)
        self.assertEqual(
            self._read_rows(out_csv), [["op_type", "file_name", "file_func"]]
        )

    def _dynamic_op(self, name):
        return {
            "dynamicShapeSupport": {"flag": "true"},
            "opFile": {"value": name},
            "opInterface": {"value": name},
        }

    def _write_opinfo(self, filename, payload):
        json_path = self.root / filename
        json_path.write_text(json.dumps(payload), encoding="utf-8")
        return json_path

    def _run_cli(self, *args):
        result = subprocess.run(
            [sys.executable, str(SCRIPT), *map(str, args)],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def _read_rows(self, csv_path):
        with open(csv_path, "r", encoding="utf-8", newline="") as handle:
            return list(csv.reader(handle))


if __name__ == "__main__":
    unittest.main()
