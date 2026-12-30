# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host regressions for scripts/util/generate_cpp_cov.sh."""

import os
import subprocess
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/util/generate_cpp_cov.sh"

FAKE_LCOV = """#!/bin/sh
if [ "$1" = "--version" ]; then
    echo "lcov: LCOV version ${FAKE_LCOV_VERSION:-2.1}-1"
    exit 0
fi
{
    printf 'CALL\n'
    for arg in "$@"; do
        printf 'ARG:%s\n' "$arg"
    done
    printf 'END\n'
} >> "$LCOV_LOG"
prev=""
for arg in "$@"; do
    if [ "$prev" = "-o" ]; then
        printf 'TN:\nSF:demo.cpp\nend_of_record\n' > "$arg"
    fi
    prev="$arg"
done
exit 0
"""

FAKE_GENHTML = """#!/bin/sh
exit 0
"""


def _parse_calls(log_path: Path):
    if not log_path.exists():
        return []
    calls = []
    current = None
    for line in log_path.read_text(encoding="utf-8").splitlines():
        if line == "CALL":
            current = []
        elif line == "END":
            if current is not None:
                calls.append(current)
                current = None
        elif line.startswith("ARG:") and current is not None:
            current.append(line[4:])
    return calls


@unittest.skipUnless(
    os.name == "posix" and Path("/bin/bash").is_file(),
    "POSIX /bin/bash required",
)
class TestGenerateCppCov(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="gen-cpp-cov-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.fake_bin = self.root / "bin"
        self.fake_bin.mkdir()
        for name, content in (("lcov", FAKE_LCOV), ("genhtml", FAKE_GENHTML)):
            stub = self.fake_bin / name
            stub.write_text(content, encoding="utf-8")
            stub.chmod(0o755)
        self.src_dir = self.root / "build"
        self.src_dir.mkdir()
        (self.src_dir / "sample.gcda").write_bytes(b"gcda")
        self.cov_file = self.root / "out" / "coverage.info"
        self.html_dir = self.root / "html"
        self.lcov_log = self.root / "lcov_calls.log"

    def test_unset_or_empty_ascend_home_path_exits_nonzero(self):
        for value in (None, ""):
            with self.subTest(ascend_home=value):
                if self.lcov_log.exists():
                    self.lcov_log.unlink()
                result = self._run(ascend_home=value)
                self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
                self.assertIn("ASCEND_HOME_PATH is not set", result.stderr)
                self.assertEqual(_parse_calls(self.lcov_log), [])

    def test_lcov_v2_ignore_errors_single_arg_and_expands_ascend_parent_path(self):
        result = self._run(
            ascend_home="/opt/ascend/ascend-toolkit/latest", lcov_version="2.1"
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        calls = _parse_calls(self.lcov_log)
        self.assertEqual(len(calls), 3, calls)
        expected_ignore = "empty,mismatch,unused,negative,source,inconsistent"
        expected_pattern = "/opt/ascend/ascend-toolkit/*"

        remove_1 = calls[1]
        idx_1 = remove_1.index("--ignore-errors")
        self.assertEqual(remove_1[idx_1 + 1], expected_ignore)
        self.assertNotIn("inconsistent", remove_1)
        self.assertIn(expected_pattern, remove_1)

        remove_2 = calls[2]
        self.assertIn(expected_pattern, remove_2)
        self.assertNotIn("${ASCEND_PARENT_PATH}/*", remove_2)
        idx_2 = remove_2.index("--ignore-errors")
        self.assertEqual(remove_2[idx_2 + 1], expected_ignore)
        self.assertEqual(idx_2 + 2, len(remove_2))

    def test_lcov_v1_uses_base_ignore_errors_and_expands_parent_path(self):
        result = self._run(
            ascend_home="/opt/ascend/ascend-toolkit/latest", lcov_version="1.14"
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        calls = _parse_calls(self.lcov_log)
        self.assertEqual(len(calls), 3, calls)
        remove_2 = calls[2]
        self.assertIn("/opt/ascend/ascend-toolkit/*", remove_2)
        self.assertNotIn("${ASCEND_PARENT_PATH}/*", remove_2)
        idx_2 = remove_2.index("--ignore-errors")
        self.assertEqual(remove_2[idx_2 + 1], "inconsistent")

    def _run(self, ascend_home=None, lcov_version="2.1"):
        env = {
            "PATH": f"{self.fake_bin}:/usr/bin:/bin",
            "LCOV_LOG": str(self.lcov_log),
            "FAKE_LCOV_VERSION": lcov_version,
        }
        if ascend_home is not None:
            env["ASCEND_HOME_PATH"] = ascend_home
        return subprocess.run(
            [
                "/bin/bash",
                str(SCRIPT),
                str(self.src_dir),
                str(self.cov_file),
                str(self.html_dir),
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )


if __name__ == "__main__":
    unittest.main()
