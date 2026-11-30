#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Verify parse_compile_changed_files.py emits deterministic lists across PYTHONHASHSEED."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parent / "parse_compile_changed_files.py"


class ParseCompileChangedFilesOrderTest(unittest.TestCase):
    def test_deterministic_output_across_hash_seeds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            build_dir = root / "build"
            (build_dir / "tmp").mkdir(parents=True)
            ops_cfg = "\n".join(
                [
                    "OP_CATEGORY;nn;OP_NAME;op_alpha;DEPENDENCIES;op_gamma",
                    "OP_CATEGORY;nn;OP_NAME;op_beta;DEPENDENCIES;op_delta",
                    "OP_CATEGORY;nn;OP_NAME;op_gamma;DEPENDENCIES;op_epsilon",
                    "OP_CATEGORY;nn;OP_NAME;op_delta;DEPENDENCIES;op_epsilon",
                    "OP_CATEGORY;nn;OP_NAME;op_epsilon",
                ]
            )
            (build_dir / "tmp" / "ops_config.txt").write_text(
                f"{ops_cfg}\n",
                encoding="utf-8",
            )
            changed_paths = []
            for op in ("op_alpha", "op_beta", "op_gamma", "op_delta"):
                op_file = root / "nn" / op / "op_host" / "arch22" / f"{op}.cpp"
                op_file.parent.mkdir(parents=True, exist_ok=True)
                op_file.write_text("// test\n", encoding="utf-8")
                changed_paths.append(str(op_file))
            changed_list = root / "changed_files.txt"
            changed_list.write_text("\n".join(changed_paths) + "\n", encoding="utf-8")

            outputs = []
            for seed in ("0", "1", "2", "42", "123", "999"):
                env = dict(os.environ)
                env["PYTHONHASHSEED"] = seed
                env["BASE_PATH"] = str(root)
                env["BUILD_PATH"] = str(build_dir)
                run = subprocess.run(
                    [sys.executable, str(SCRIPT), str(changed_list), "FALSE"],
                    env=env,
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
                outputs.append(run.stdout.strip())

            self.assertEqual(
                len(set(outputs)), 1, f"Non-deterministic outputs: {outputs}"
            )
            expected = (
                "op_alpha;op_beta;op_delta;op_gamma:"
                "op_alpha;op_beta;op_delta;op_epsilon;op_gamma"
            )
            self.assertEqual(outputs[0].splitlines()[-1], expected)


if __name__ == "__main__":
    unittest.main()
