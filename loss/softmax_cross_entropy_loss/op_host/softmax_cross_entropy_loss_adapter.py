# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Keep SoftmaxCrossEntropyLoss's optional weights pointer in its OPC launch ABI."""

import ast
from pathlib import Path
import sys


POST_COMPILE = """


def _sce_preserve_weights_slot():
    # The kernel and ELF retain weights even when its tensor descriptor is None.
    from asc_op_compile_base.common.context import op_context

    json_path = op_context.get_context().get_build_res("json_file_path")
    if not json_path:
        return
    with open(json_path, "r+", encoding="utf-8") as json_file:
        metadata = json.load(json_file)
        metadata["optionalInputMode"] = "gen_placeholder"
        json_file.seek(0)
        json.dump(metadata, json_file, indent=2)
        json_file.truncate()
"""


def adapt_wrapper(path):
    """Add the operator-local post-compile step to the generated wrapper once."""
    source = path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    if any(
        isinstance(node, ast.FunctionDef) and node.name == "_sce_preserve_weights_slot"
        for node in tree.body
    ):
        return
    entry = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name == "softmax_cross_entropy_loss"
    )
    compile_call = next(
        node
        for node in entry.body
        if isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "pypto_compile_op"
    )
    lines = source.splitlines(keepends=True)
    lines.insert(compile_call.end_lineno, "    _sce_preserve_weights_slot()\n")
    path.write_text("".join(lines) + POST_COMPILE, encoding="utf-8")


if __name__ == "__main__":
    adapt_wrapper(Path(sys.argv[1]))
