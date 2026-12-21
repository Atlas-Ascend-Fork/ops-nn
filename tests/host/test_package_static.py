# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Check the host packaging step without an Ascend toolkit installation."""

import subprocess
import tarfile
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "cann-ops-nn-static_test_linux-x86_64"
LIB = "lib64/libcann_nn_static.a"


class TestPackageStatic(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.stage = self.root / "build/static_library_files"
        self.output = self.root / "build_out"
        self.output.mkdir()
        (self.output / "cann-ops-nn_test_linux-x86_64.run").touch()
        self.archive = self.output / (PACKAGE + ".tar.gz")

    def package(self):
        # Load only package_static; sourcing build.sh would run its CLI and dependency checks.
        script = (ROOT / "build.sh").read_text(encoding="utf-8")
        start = script.index("package_static() {")
        function = script[start : script.index("\n}", start) + 2]
        return subprocess.run(
            [
                "bash",
                "-e",
                "-c",
                function + "\nBUILD_PATH=build BUILD_OUT_PATH=build_out package_static",
            ],
            cwd=self.root,
            capture_output=True,
            text=True,
            timeout=15,
        )

    def test_missing_staging_does_not_succeed(self):
        result = self.package()
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertFalse(self.archive.exists())

    def test_headers_alone_do_not_make_a_package(self):
        header = self.stage / "include/op.h"
        header.parent.mkdir(parents=True)
        header.touch()
        result = self.package()
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertFalse(self.archive.exists())
        self.assertTrue(header.exists())

    def test_empty_library_is_rejected(self):
        lib = self.stage / LIB
        lib.parent.mkdir(parents=True)
        lib.touch()
        result = self.package()
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertFalse(self.archive.exists())
        self.assertTrue(lib.exists())

    def test_existing_directory_cannot_supply_a_stale_library(self):
        old = self.root / "build" / PACKAGE / LIB
        new = self.stage / LIB
        for path, data in ((old, b"old"), (new, b"new")):
            path.parent.mkdir(parents=True)
            path.write_bytes(data)
        result = self.package()
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertFalse(self.archive.exists())
        self.assertEqual(old.read_bytes(), b"old")
        self.assertEqual(new.read_bytes(), b"new")

    def test_archive_contains_current_library_and_restores_staging(self):
        lib = self.stage / LIB
        lib.parent.mkdir(parents=True)
        lib.write_bytes(b"current")
        result = self.package()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(lib.read_bytes(), b"current")
        with tarfile.open(self.archive, "r:gz") as archive:
            self.assertEqual(
                archive.extractfile(PACKAGE + "/" + LIB).read(), b"current"
            )
