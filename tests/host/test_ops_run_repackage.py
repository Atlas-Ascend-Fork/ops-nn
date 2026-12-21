# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise the repackage CLI through the host archive extraction call."""

from pathlib import Path
import subprocess
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/ci/ops_run_repackage.sh"

# The fixture places the kernel archive exactly one level down, so ** acts
# like * under macOS Bash 3. Keep nullglob enabled on every Bash version.
BASH_ENV = """\
if (( BASH_VERSINFO[0] < 4 )); then
    shopt() {
        if [[ "$2" == globstar && "$3" == nullglob ]]; then
            builtin shopt "$1" nullglob
        else
            builtin shopt "$@"
        fi
    }
fi
"""


class TestOpsRunRepackage(unittest.TestCase):
    def check_host_extraction(
        self, workspace, package, run_dir, host_name, glob_match=None
    ):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            top = root / workspace
            work = top / package
            work.mkdir(parents=True)
            if glob_match:
                (root / glob_match).mkdir(parents=True)
            makeself = top / "open_source/makeself"
            makeself.mkdir(parents=True)
            (makeself / "fixture").touch()
            runs = top / run_dir
            (runs / "kernel").mkdir(parents=True)
            (runs / "kernel/cann-custom_operator_group.run").touch()
            host = runs / host_name
            host.write_text(
                "#!/bin/bash\n"
                '[[ "$#" == 2 && "$1" == --extract=host && "$2" == --noexec ]] || exit 2\n'
                'printf "host fixture reached\\n" > host-extraction-marker\n'
                "exit 3\n",
                encoding="utf-8",
            )
            bash_env = root / "bash_env"
            bash_env.write_text(BASH_ENV, encoding="utf-8")

            result = subprocess.run(
                [
                    "/bin/bash",
                    str(SCRIPT),
                    f"--top_dir={top}",
                    f"--pkg_path={package}",
                    f"--run_pkg_save_path={run_dir}",
                    "--pkg_name=ops-nn",
                    "--soc=test_soc",
                ],
                cwd=root,
                env={"PATH": "/usr/bin:/bin", "BASH_ENV": str(bash_env)},
                capture_output=True,
                text=True,
                timeout=15,
            )
            output = result.stdout + result.stderr
            self.assertIn("ERROR: Failed to extract host.run", output)
            self.assertEqual(result.returncode, 1, output)
            marker = work / "run_files_tmp/host-extraction-marker"
            self.assertTrue(marker.is_file(), output)
            self.assertEqual(
                marker.read_text(encoding="utf-8"), "host fixture reached\n"
            )

    def test_plain_paths(self):
        self.check_host_extraction("workspace", "package", "runs", "cann-ops-nn.run")

    def test_workspace_and_package_paths_with_spaces(self):
        self.check_host_extraction("work space", "pkg dir", "runs", "cann-ops-nn.run")

    def test_run_directory_with_spaces(self):
        self.check_host_extraction(
            "workspace", "package", "run files", "cann-ops-nn.run"
        )

    def test_host_archive_with_spaces(self):
        self.check_host_extraction(
            "workspace", "package", "runs", "cann host-ops-nn.run"
        )

    def test_paths_with_glob_characters(self):
        self.check_host_extraction(
            "workspace[1]",
            "pkg[1]",
            "runs[1]",
            "cann[1]-ops-nn.run",
            glob_match="workspace1/pkg1",
        )

    def test_missing_host_run_fails_with_clear_message(self):
        # Without a host .run the find/grep pipeline yields nothing; the
        # script must report which input is missing instead of dying on
        # the pipeline's exit status without any diagnostic.
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            top = root / "workspace"
            work = top / "package"
            work.mkdir(parents=True)
            runs = top / "runs"
            (runs / "kernel").mkdir(parents=True)
            (runs / "kernel/cann-custom_operator_group.run").touch()
            makeself = top / "open_source/makeself"
            makeself.mkdir(parents=True)
            (makeself / "fixture").touch()
            bash_env = root / "bash_env"
            bash_env.write_text(BASH_ENV, encoding="utf-8")
            cli_args = [
                f"--top_dir={top}",
                "--pkg_path=package",
                "--run_pkg_save_path=runs",
                "--pkg_name=ops-nn",
                "--soc=test_soc",
            ]
            result = subprocess.run(
                ["/bin/bash", str(SCRIPT), *cli_args],
                cwd=root,
                env={"PATH": "/usr/bin:/bin", "BASH_ENV": str(bash_env)},
                capture_output=True,
                text=True,
                timeout=15,
            )
            output = result.stdout + result.stderr
            self.assertEqual(result.returncode, 1, output)
            self.assertIn("Host run file not found", output)
