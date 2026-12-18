# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run the WeightQuant example driver with host-only tool fixtures."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


RUN_SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "experimental/matmul/weight_quant_batch_matmul_experiment/examples/run.sh"
)
EXECUTABLE = "execute_weight_quant_batch_matmul_experiment_op"
TOOL_FIXTURES = """\
check_directory() {
    if [ ! . -ef "$1" ]; then
        printf 'Expected working directory %s, got %s\\n' "$1" "$PWD" >&2
        return 1
    fi
}
python3() {
    check_directory "$EXAMPLE_DIR" || return 1
    if [ "$TOOLKIT_LOADED_FROM" != "$TOOLKIT_DIR/set_env.sh" ]; then
        printf 'Expected toolkit setup, got %s\\n' "$TOOLKIT_LOADED_FROM" >&2
        return 1
    fi
    printf '%s\\n' "$1" >> "$CALL_LOG"
}
cmake() { check_directory "$EXAMPLE_DIR/build"; }
make() { check_directory "$EXAMPLE_DIR/build"; }
msprof() {
    check_directory "$EXAMPLE_DIR/output" || return 1
    printf 'msprof\\n' >> "$CALL_LOG"
}
"""


class WeightQuantExamplePathsTest(unittest.TestCase):
    def run_example(
        self, workspace_name, toolkit_name, toolkit_var="ASCEND_INSTALL_PATH"
    ):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            example = root / workspace_name / "examples"
            toolkit = root / toolkit_name
            toolkit.mkdir()
            setup = 'TOOLKIT_LOADED_FROM="${BASH_SOURCE[0]}"\n'
            (toolkit / "set_env.sh").write_text(setup, encoding="utf-8")

            # Give the bracket patterns real alternative matches.
            (root / "workspacex" / "examples").mkdir(parents=True)
            (root / "toolkitx").mkdir()
            (root / "toolkitx" / "set_env.sh").write_text(setup, encoding="utf-8")

            stale_files = [
                example / folder / "old.bin" for folder in ("input", "output")
            ]
            for path in stale_files:
                path.parent.mkdir(parents=True)
                path.touch()
            runner = example / "run.sh"
            shutil.copyfile(RUN_SCRIPT, runner)
            executable = example / "output" / EXECUTABLE
            executable.write_text(
                "#!/bin/bash\nprintf 'example executed\\n'\n", encoding="utf-8"
            )
            executable.chmod(0o755)
            fixtures = root / "fixtures.sh"
            fixtures.write_text(TOOL_FIXTURES, encoding="utf-8")
            call_log = root / "calls.log"

            result = subprocess.run(
                ["/bin/bash", str(runner)],
                cwd=root,
                env={
                    "PATH": "/usr/bin:/bin",
                    "LC_ALL": "C",
                    "BASH_ENV": str(fixtures),
                    "EXAMPLE_DIR": str(example),
                    "TOOLKIT_DIR": str(toolkit),
                    "CALL_LOG": str(call_log),
                    toolkit_var: str(toolkit),
                },
                capture_output=True,
                text=True,
                check=False,
                timeout=15,
            )

            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            self.assertEqual(result.stderr, "")
            self.assertTrue(all(not path.exists() for path in stale_files))
            self.assertEqual(
                (example / "output" / "output_msg.txt").read_text(encoding="utf-8"),
                "example executed\n",
            )
            self.assertEqual(
                call_log.read_text(encoding="utf-8").splitlines(),
                ["scripts/gen_data.py", "scripts/verify_result.py", "msprof"],
            )

    def test_plain_paths(self):
        self.run_example("workspace", "toolkit")

    def test_workspace_with_spaces(self):
        self.run_example("workspace with spaces", "toolkit")

    def test_workspace_with_glob(self):
        self.run_example("workspace[x]", "toolkit")

    def test_toolkit_with_spaces(self):
        self.run_example("workspace", "toolkit with spaces")

    def test_toolkit_with_glob(self):
        self.run_example("workspace", "toolkit[x]", "ASCEND_HOME_PATH")
