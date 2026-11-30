# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
CASES = (
    (
        "experimental/matmul/weight_quant_batch_matmul_experiment/examples/run.sh",
        "execute_weight_quant_batch_matmul_experiment_op",
    ),
)


def shell_path(path):
    value = str(path).replace("\\", "/")
    if os.name == "nt" and len(value) >= 2 and value[1] == ":":
        return "/" + value[0].lower() + value[2:]
    return value


class ExampleLogCleanupTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bash = os.environ.get("CANN_TEST_BASH") or shutil.which("bash")
        if not cls.bash:
            raise unittest.SkipTest("Bash is required")

    def run_example(self, path, executable, *, outside=False):
        with tempfile.TemporaryDirectory(prefix="matmul-example-logs-") as temporary:
            root = Path(temporary).resolve()
            example = root / "example"
            (example / "output").mkdir(parents=True)
            (example / "input").mkdir()
            (example / "scripts").mkdir()
            ascend = root / "ascend"
            ascend.mkdir()
            (ascend / "set_env.sh").write_text(":\n", encoding="utf-8")
            logs = (root / "unrelated_logs").resolve()
            assert root in logs.parents
            logs.mkdir()
            sentinel = logs / "other_run.log"
            sentinel.write_text("keep", encoding="utf-8")
            caller = root / "caller"
            (caller / "input").mkdir(parents=True)
            (caller / "output").mkdir()
            caller_sentinel = caller / "input" / "other.bin"
            caller_sentinel.write_text("unrelated", encoding="utf-8")

            script = (ROOT / path).read_text(encoding="utf-8")
            # Redirect the old cleanup command to a temporary sentinel before any shell runs.
            script = script.replace("$HOME/ascend/log/*", '"$CANN_TEST_LOG_DIR"/*')
            assert "$HOME" not in script and "${HOME}" not in script
            runner = example / "run.sh"
            runner.write_text(script, encoding="utf-8", newline="\n")
            exe = example / "output" / executable
            exe.write_text("#!/bin/bash\nexit 0\n", encoding="utf-8", newline="\n")
            exe.chmod(0o755)

            shims = root / "shims.sh"
            shims.write_text(
                """rm() {
    for arg in "$@"; do
        case "$arg" in
            "$CANN_TEST_LOG_DIR"/*) printf 'shared-log-cleanup\n' >> "$CANN_TEST_CALLS" ;;
            ./input/*)
                if [ . -ef "$CANN_TEST_EXAMPLE_DIR" ]; then
                    printf 'input-cleanup\n' >> "$CANN_TEST_CALLS"
                else
                    printf 'input-cleanup-elsewhere\n' >> "$CANN_TEST_CALLS"
                fi ;;
            ./output/*)
                if [ . -ef "$CANN_TEST_EXAMPLE_DIR" ]; then
                    printf 'output-cleanup\n' >> "$CANN_TEST_CALLS"
                else
                    printf 'output-cleanup-elsewhere\n' >> "$CANN_TEST_CALLS"
                fi ;;
        esac
    done
    return 0
}
python3() { printf 'python:%s\n' "$1" >> "$CANN_TEST_CALLS"; return 0; }
cmake() { return 0; }
make() { return 0; }
msprof() { printf 'msprof\n' >> "$CANN_TEST_CALLS"; return 0; }
""",
                encoding="utf-8",
                newline="\n",
            )
            calls_file = root / "calls.log"
            env = os.environ.copy()
            env.update(
                ASCEND_INSTALL_PATH=shell_path(ascend),
                BASH_ENV=shell_path(shims),
                CANN_TEST_LOG_DIR=shell_path(logs),
                CANN_TEST_CALLS=shell_path(calls_file),
                CANN_TEST_EXAMPLE_DIR=shell_path(example),
            )
            result = subprocess.run(
                [self.bash, shell_path(runner)],
                cwd=caller if outside else example,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            calls = (
                calls_file.read_text(encoding="utf-8").splitlines()
                if calls_file.exists()
                else []
            )
            return (
                result,
                calls,
                sentinel.read_text(encoding="utf-8"),
                caller_sentinel.read_text(encoding="utf-8"),
            )

    def test_sample_does_not_clean_unrelated_logs(self):
        for path, executable in CASES:
            with self.subTest(path=path):
                result, calls, sentinel, _ = self.run_example(path, executable)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertNotIn("shared-log-cleanup", calls)
                self.assertEqual(sentinel, "keep")
                self.assertIn("python:scripts/verify_result.py", calls)
                self.assertIn("msprof", calls)

    def test_sample_still_cleans_its_input_and_output(self):
        for path, executable in CASES:
            with self.subTest(path=path):
                result, calls, _, _ = self.run_example(path, executable)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("input-cleanup", calls)
                self.assertIn("output-cleanup", calls)

    def test_external_caller_does_not_clean_its_files(self):
        for path, executable in CASES:
            with self.subTest(path=path):
                result, calls, _, caller_sentinel = self.run_example(
                    path, executable, outside=True
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertIn("input-cleanup", calls)
                self.assertIn("output-cleanup", calls)
                self.assertNotIn("input-cleanup-elsewhere", calls)
                self.assertNotIn("output-cleanup-elsewhere", calls)
                self.assertEqual(caller_sentinel, "unrelated")


if __name__ == "__main__":
    unittest.main()
