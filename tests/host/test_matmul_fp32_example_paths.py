# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run the MatmulFp32 example's shell entry point with host-only tool stubs."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


RUN_SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "experimental/matmul/matmul_fp32/examples/run.sh"
)


class MatmulFp32ExamplePathsTest(unittest.TestCase):
    def run_example(self, workspace_name, package_name):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            workspace = root / workspace_name
            package = root / package_name
            bin_dir = root / "bin"
            build = workspace / "build"
            output = workspace / "output"
            for path in (
                workspace / "input",
                output,
                package,
                bin_dir,
                root / "examples1",
            ):
                path.mkdir(parents=True)
            for path in (workspace / "input/stale.bin", output / "stale.bin"):
                path.touch()

            script = workspace / "run.sh"
            shutil.copyfile(RUN_SCRIPT, script)
            set_env = package / "set_env.sh"
            set_env.write_text(
                'printf "step:source:%s\\n" "${BASH_SOURCE[0]}"\n', encoding="utf-8"
            )
            executable = output / "execute_matmul_fp32_op"
            tools = [bin_dir / name for name in ("python3", "cmake", "make", "msprof")]
            for path in (*tools, executable):
                path.write_text(
                    '#!/bin/bash\nprintf "step:%s:%s:%s\\n" "${0##*/}" "$PWD" "$1"\n',
                    encoding="utf-8",
                )
                path.chmod(0o700)

            result = subprocess.run(
                ["/bin/bash", str(script)],
                cwd=root,
                env={
                    "ASCEND_INSTALL_PATH": str(package),
                    "LC_ALL": "C",
                    "PATH": f"{bin_dir}:/usr/bin:/bin",
                },
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )

            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(
                [
                    line
                    for line in result.stdout.splitlines()
                    if line.startswith("step:")
                ],
                [
                    f"step:source:{set_env}",
                    f"step:python3:{workspace}:scripts/gen_data.py",
                    f"step:cmake:{build}:../src",
                    f"step:make:{build}:",
                    f"step:execute_matmul_fp32_op:{output}:",
                    f"step:python3:{workspace}:scripts/verify_result.py",
                    f"step:msprof:{output}:--output=./msprof_result",
                ],
                result.stderr,
            )

    def test_plain_paths(self):
        self.run_example("examples", "cann")

    def test_workspace_with_spaces(self):
        self.run_example("examples with spaces", "cann")

    def test_workspace_with_glob_characters(self):
        self.run_example("examples[1]", "cann")

    def test_package_with_spaces_and_glob_characters(self):
        self.run_example("examples", "cann package[1]")
