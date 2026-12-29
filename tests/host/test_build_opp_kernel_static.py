#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Unit tests for error propagation in scripts/util/build_opp_kernel_static.py."""

import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

_SCRIPT_PATH = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "util"
    / "build_opp_kernel_static.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "build_opp_kernel_static_ut", _SCRIPT_PATH
)
build_mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(build_mod)


class TestBuildOppKernelStatic(unittest.TestCase):
    def test_shell_exec_passes_shell_kwarg_and_checks_returncode(self):
        with mock.patch.object(build_mod.subprocess, "run") as mock_run:
            build_mod.shell_exec(["echo", "ok"], shell=True)
            mock_run.assert_called_once_with(
                ["echo", "ok"], shell=True, timeout=180, check=True
            )

        with self.assertRaises(subprocess.CalledProcessError):
            build_mod.shell_exec(
                [sys.executable, "-c", "import sys; sys.exit(2)"], shell=False
            )

    def test_exec_compile_propagates_compile_link_o_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            kfile = Path(tmp) / "op.o"
            kfile.write_bytes(b"bin")
            ops = {
                "add": SimpleNamespace(
                    kernel_files=[kfile], binary_config_files=[], runtime_kb_files=[]
                )
            }
            csl = build_mod.CompileOpStaticLib(ops, tmp, 0, build_mod.Const.x86)
            with (
                mock.patch.object(
                    csl,
                    "compile_link_o",
                    side_effect=subprocess.CalledProcessError(1, ["objcopy"]),
                ),
                self.assertRaises(subprocess.CalledProcessError),
            ):
                csl.exec_compile()

    def test_exec_compile_propagates_compile_ops_part_o_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            kfile = Path(tmp) / "op.o"
            kfile.write_bytes(b"bin")
            ops = {
                "add": SimpleNamespace(
                    kernel_files=[kfile], binary_config_files=[], runtime_kb_files=[]
                )
            }
            csl = build_mod.CompileOpStaticLib(ops, tmp, 0, build_mod.Const.x86)
            with (
                mock.patch.object(csl, "compile_link_o", return_value=None),
                mock.patch.object(
                    csl,
                    "compile_ops_part_o",
                    side_effect=subprocess.CalledProcessError(1, ["ld"]),
                ),
                self.assertRaises(subprocess.CalledProcessError),
            ):
                csl.exec_compile()


if __name__ == "__main__":
    unittest.main()
