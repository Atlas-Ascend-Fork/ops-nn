# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Exercise build.sh --make_clean with a minimal host-only Makefile."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

BUILD_SCRIPT = Path(__file__).resolve().parents[2] / "build.sh"

# Isolate startup probes while leaving CLI parsing, cd, and make intact.
STARTUP_PROBES = r"""check_dependencies_silent() { return 0; }
cat() {
  if [[ "$*" == /proc/cpuinfo ]]; then
    printf 'processor : 0\n'
  else
    command cat "$@"
  fi
}
grep() {
  if [[ "$*" == '-c ^processor /proc/cpuinfo' ]]; then
    printf '1\n'
  else
    command grep "$@"
  fi
}
cmake() {
  [[ "$#" -eq 4 && "$1" == -P && "$2" == "$BASE_PATH/cmake/query.cmake" &&
     "$3" == Value && "$4" == ASCEND_ALL_COMPUTE_UNIT ]] || return 1
  printf 'ascend910b\n'
}
"""


class BuildMakeCleanTest(unittest.TestCase):
    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        self.root = Path(temp_dir.name)

    def run_make_clean(self, checkout_name, *, build_exists):
        checkout = self.root / checkout_name
        checkout.mkdir()
        script = checkout / BUILD_SCRIPT.name
        shutil.copyfile(BUILD_SCRIPT, script)
        (checkout / "install_deps.sh").write_text(STARTUP_PROBES, encoding="utf-8")

        build = checkout / "build"
        artifact = build / "artifact"
        if build_exists:
            build.mkdir()
            artifact.touch()
            (build / "Makefile").write_text(
                ".PHONY: clean\nclean:\n\trm -f artifact\n", encoding="utf-8"
            )

        result = subprocess.run(
            ["/bin/bash", str(script), "--make_clean"],
            cwd=self.root,
            env={"PATH": os.defpath, "LC_ALL": "C"},
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(result.returncode, 0, msg=result.stdout + result.stderr)
        self.assertEqual(build.is_dir(), build_exists)
        self.assertFalse(artifact.exists())

    def test_checkout_path_with_spaces(self):
        self.run_make_clean("checkout with spaces", build_exists=True)

    def test_checkout_path_without_spaces(self):
        self.run_make_clean("checkout", build_exists=True)

    def test_missing_build_directory(self):
        self.run_make_clean("checkout with spaces", build_exists=False)
