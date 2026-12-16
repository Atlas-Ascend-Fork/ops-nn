#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Verify parse_changed_files scripts fail fast when BASE_PATH or BUILD_PATH is unset."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPTS = [
    Path(__file__).resolve().parent / "parse_changed_files.py",
    Path(__file__).resolve().parent / "parse_compile_changed_files.py",
]


class ParseChangedFilesEnvTest(unittest.TestCase):
    def test_missing_or_empty_required_env_vars_exit_cleanly(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            build_dir = root / "build"
            (build_dir / "tmp").mkdir(parents=True)
            (build_dir / "tmp" / "ops_config.txt").write_text(
                "OP_CATEGORY;nn;OP_NAME;op_alpha\n",
                encoding="utf-8",
            )
            changed_list = root / "changed_files.txt"
            changed_list.write_text("", encoding="utf-8")

            for script in SCRIPTS:
                for missing_var in ("BASE_PATH", "BUILD_PATH"):
                    for mode in ("unset", "empty"):
                        env = dict(os.environ)
                        env["BASE_PATH"] = str(root)
                        env["BUILD_PATH"] = str(build_dir)
                        if mode == "unset":
                            env.pop(missing_var, None)
                        else:
                            env[missing_var] = "  "
                        run = subprocess.run(
                            [sys.executable, str(script), str(changed_list), "FALSE"],
                            env=env,
                            stdin=subprocess.DEVNULL,
                            capture_output=True,
                            text=True,
                            timeout=5,
                            check=False,
                        )
                        combined = run.stdout + run.stderr
                        self.assertEqual(run.returncode, 1, combined)
                        self.assertNotIn("Traceback", combined)
                        self.assertNotIn("TypeError", combined)
                        self.assertIn(missing_var, combined)


if __name__ == "__main__":
    unittest.main()
