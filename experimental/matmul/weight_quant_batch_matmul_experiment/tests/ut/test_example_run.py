# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


RUN_SH = Path(__file__).resolve().parents[2] / "examples/run.sh"
EXECUTABLE = "execute_weight_quant_batch_matmul_experiment_op"


class ExampleRunTest(unittest.TestCase):
    def run_example(self, executable_status):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("bin", "home", "input", "output", "sdk"):
                (root / name).mkdir()
            (root / "input/input.bin").touch()
            (root / "output/output.bin").touch()
            (root / "sdk/set_env.sh").write_text(":\n", encoding="utf-8")
            shutil.copyfile(RUN_SH, root / "run.sh")
            commands = {
                "bin/cmake": "exit 0",
                "bin/make": "exit 0",
                "bin/python3": 'printf "PYTHON %s\\n" "$1"',
                "bin/msprof": "echo PROFILE_RAN",
                f"output/{EXECUTABLE}": 'echo EXAMPLE_OUTPUT\nexit "$EXAMPLE_TEST_STATUS"',
            }
            for relative_path, body in commands.items():
                path = root / relative_path
                path.write_text(f"#!/bin/bash\n{body}\n", encoding="utf-8")
                path.chmod(0o755)

            env = os.environ.copy()
            env.update(
                ASCEND_INSTALL_PATH=str(root / "sdk"),
                EXAMPLE_TEST_STATUS=str(executable_status),
                HOME=str(root / "home"),
                PATH=f"{root / 'bin'}:/usr/bin:/bin",
            )
            result = subprocess.run(
                ["bash", "run.sh"],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                timeout=30,
            )
            log = (root / "output/output_msg.txt").read_text(encoding="utf-8")
            self.assertEqual(log, "EXAMPLE_OUTPUT\n")
            return result

    def test_failure_stops_before_verification_and_profiling(self):
        result = self.run_example(7)
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("Acl executable run failed", result.stdout)
        self.assertNotIn("PYTHON scripts/verify_result.py", result.stdout)
        self.assertNotIn("PROFILE_RAN", result.stdout)

    def test_success_runs_verification_and_profiling(self):
        result = self.run_example(0)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("PYTHON scripts/verify_result.py", result.stdout)
        self.assertIn("PROFILE_RAN", result.stdout)


if __name__ == "__main__":
    unittest.main()
