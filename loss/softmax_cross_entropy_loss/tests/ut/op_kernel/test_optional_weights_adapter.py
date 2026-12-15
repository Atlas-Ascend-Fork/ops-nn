# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU regression for the operator's generated optional-weights adapter."""

import ast
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


OP_DIR = Path(__file__).resolve().parents[3]
REPO = OP_DIR.parents[1]
ADAPTER = OP_DIR / "op_host/softmax_cross_entropy_loss_adapter.py"


class OptionalWeightsAdapterTest(unittest.TestCase):
    def test_generated_wrapper_keeps_missing_weights_and_is_idempotent(self):
        with tempfile.TemporaryDirectory(prefix="sce-weights-") as temporary:
            directory = Path(temporary)
            config = directory / "aic-ascend950-ops-info.ini"
            config.write_text(
                "[SoftmaxCrossEntropyLoss]\n"
                "input0.name=scores\ninput0.dtype=float32\ninput0.format=ND\ninput0.paramType=required\n"
                "input1.name=labels\ninput1.dtype=int64\ninput1.format=ND\ninput1.paramType=required\n"
                "input2.name=weights\ninput2.dtype=float32\ninput2.format=ND\ninput2.paramType=optional\n"
                "output0.name=loss\noutput0.dtype=float32\noutput0.format=ND\noutput0.paramType=required\n"
                "output1.name=log_prop\noutput1.dtype=float32\noutput1.format=ND\noutput1.paramType=required\n"
                "dynamicShapeSupport.flag=true\nopFile.value=softmax_cross_entropy_loss\n"
                "opInterface.value=softmax_cross_entropy_loss\n",
                encoding="utf-8",
            )
            subprocess.run(
                [
                    sys.executable,
                    "-S",
                    str(REPO / "scripts/util/ascendc_impl_build.py"),
                    "",
                    "",
                    "",
                    "",
                    str(directory),
                    str(directory),
                    "--opsinfo-dir",
                    str(directory),
                    "--pypto-ops",
                    "softmax_cross_entropy_loss",
                ],
                check=True,
                capture_output=True,
            )
            wrapper = directory / "dynamic/softmax_cross_entropy_loss.py"
            subprocess.run(
                [sys.executable, "-S", str(ADAPTER), str(wrapper)], check=True
            )
            adapted = wrapper.read_text(encoding="utf-8")
            subprocess.run(
                [sys.executable, "-S", str(ADAPTER), str(wrapper)], check=True
            )
            self.assertEqual(adapted, wrapper.read_text(encoding="utf-8"))

            functions = {
                "softmax_cross_entropy_loss",
                "_build_args",
                "get_shortsoc_compile_option",
                "_sce_preserve_weights_slot",
            }
            nodes = [
                node
                for node in ast.parse(adapted).body
                if isinstance(node, ast.FunctionDef) and node.name in functions
            ]
            for node in nodes:
                node.decorator_list = []
            metadata_path = directory / "kernel.json"
            context = SimpleNamespace(get_build_res=lambda key: str(metadata_path))
            namespace = {
                "os": __import__("os"),
                "shutil": __import__("shutil"),
                "json": json,
                "PYF_PATH": str(wrapper.parent),
                "OpInfo": SimpleNamespace,
                "get_current_build_config": lambda key: 0,
                "get_soc_spec": lambda key: "Ascend950",
                "get_dtype_fmt_options": lambda *args: [],
                "get_kernel_source": lambda *args: str(wrapper),
            }

            def compile_leaf(*args):
                metadata_path.write_text(
                    json.dumps({"kernelName": "sce", "parameters": [None] * 6})
                )

            namespace["pypto_compile_op"] = compile_leaf
            exec(
                compile(ast.Module(body=nodes, type_ignores=[]), str(wrapper), "exec"),
                namespace,
            )
            modules = {
                "asc_op_compile_base.common.context": SimpleNamespace(
                    op_context=SimpleNamespace(get_context=lambda: context)
                )
            }
            with patch.dict(sys.modules, modules):
                for weights in (None, "weights"):
                    namespace["softmax_cross_entropy_loss"](
                        "scores", "labels", weights, "loss", "log_prop"
                    )
                    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                    inputs = ["scores", "labels", weights]
                    if metadata.get("optionalInputMode") != "gen_placeholder":
                        inputs = [value for value in inputs if value is not None]
                    self.assertEqual(
                        inputs + ["loss", "log_prop", "workspace", "tiling"],
                        [
                            "scores",
                            "labels",
                            weights,
                            "loss",
                            "log_prop",
                            "workspace",
                            "tiling",
                        ],
                    )
                    self.assertEqual(metadata["parameters"], [None] * 6)
                    self.assertEqual(metadata["kernelName"], "sce")


if __name__ == "__main__":
    unittest.main()
