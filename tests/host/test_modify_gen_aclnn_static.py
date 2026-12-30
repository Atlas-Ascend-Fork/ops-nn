# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Host regressions for scripts/util/modify_gen_aclnn_static.py."""

import importlib.util
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/util/modify_gen_aclnn_static.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("modify_gen_aclnn_static", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestModifyGenAclnnStatic(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="modify-gen-aclnn-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_shell_exec_passes_shell_kwarg_and_exits_on_failure(self):
        module = _load_module()
        with mock.patch.object(module.subprocess, "run") as mock_run:
            module.shell_exec(["echo", "ok"], shell=True)
            mock_run.assert_called_once_with(
                ["echo", "ok"], shell=True, timeout=180, check=True
            )

        with self.assertRaises(SystemExit) as ctx:
            module.shell_exec(
                [sys.executable, "-c", "import sys; sys.exit(2)"], shell=False
            )
        self.assertEqual(ctx.exception.code, 1)

    def test_modify_gen_aclnn_invokes_sed_directly_without_bash_splitting(self):
        module = _load_module()
        build_dir = self.root / "build with spaces"
        aclnn_cpp = self._write_sample_aclnn(build_dir)

        with mock.patch.object(module, "shell_exec") as mock_exec:
            module.modify_gen_aclnn(str(build_dir))

        expected_exprs = [
            "s/DemoOp_op_resource.h/op_resource_nn.h/g",
            "s/DemoOp_RESOURCES/AUTO_GEN_OP_RESOURCE(DemoOp)/g",
            r"4i\EXTERN_OP_RESOURCE(DemoOp)",
        ]
        self.assertEqual(
            mock_exec.call_args_list,
            [
                mock.call(["sed", "-i", "-e", expr, "--", str(aclnn_cpp)], shell=False)
                for expr in expected_exprs
            ],
        )

    @unittest.skipUnless(shutil.which("sed"), "requires sed in PATH")
    def test_modify_gen_aclnn_rewrites_file_in_path_with_spaces(self):
        module = _load_module()
        build_dir = self.root / "build with spaces"
        aclnn_cpp = self._write_sample_aclnn(build_dir)

        module.modify_gen_aclnn(str(build_dir))

        expected = (
            '#include "aclnn_demo.h"\n'
            '#include "op_resource_nn.h"\n'
            "\n"
            "EXTERN_OP_RESOURCE(DemoOp)\n"
            "namespace op {\n"
            "static const auto res = AUTO_GEN_OP_RESOURCE(DemoOp);\n"
            "}\n"
        )
        self.assertEqual(aclnn_cpp.read_text(encoding="utf-8"), expected)

    def _write_sample_aclnn(self, build_dir):
        aclnn_cpp = build_dir / "autogen" / "aclnn_demo.cpp"
        aclnn_cpp.parent.mkdir(parents=True, exist_ok=True)
        aclnn_cpp.write_text(
            '#include "aclnn_demo.h"\n'
            '#include "DemoOp_op_resource.h"\n'
            "\n"
            "namespace op {\n"
            "static const auto res = DemoOp_RESOURCES;\n"
            "}\n",
            encoding="utf-8",
        )
        return aclnn_cpp


if __name__ == "__main__":
    unittest.main()
