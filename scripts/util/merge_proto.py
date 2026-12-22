#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import os
import sys
import re
import argparse
import subprocess
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ops_only"))


OP_DEF_PATTERN = re.compile(
    r"(?P<comment>[ \t]*/\*\*?(?:[^*]|\*(?!/))*?\*/[ \t]*\n\s*)?"
    r"(?P<guard>[ \t]*#\s*ifndef\s+\w+[^\n]*\n"
    r"[ \t]*#\s*define\s+\w+[^\n]*\n\s*)?"
    r"^\s*REG_OP\s*\(\s*(?P<opname>[A-Za-z_]\w*)\s*\)"
    r".*?OP_END_FACTORY_REG\s*\(\s*(?P=opname)\s*\)"
    r"(?(guard)[^\n]*\n[ \t]*#\s*endif[^\n]*)",
    re.DOTALL | re.MULTILINE,
)


def match_op_proto(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    match = OP_DEF_PATTERN.search(content)

    if match:
        op_name = match.group("opname")
        op_def = match.group(0)
        return op_name, op_def
    else:
        return None, None


# 收集op_nn_proto_extend.h中的原型定义，可能有多个，返回数组
def match_op_proto_extend(file_path, ops):
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    matches = OP_DEF_PATTERN.finditer(content)

    results = []
    for match in matches:
        op_name = match.group("opname")
        if op_name in ops:
            continue
        op_def = match.group(0)
        results.append((op_name, op_def))
    return results


def active_protos(path, compiler, flags, inputs):
    from collect_op_types import active_source
    from prepare_private_source import COMMENT_OR_LITERAL, DIRECTIVE, blank

    source = active_source(Path(path), compiler, flags, inputs)
    # Work on a masked view, then copy the spelling (including literals) from source.
    comments = {}

    def mask(match):
        if match[0].startswith("/*"):
            comments[match.end()] = match.start()
        return blank(match[0])

    masked = COMMENT_OR_LITERAL.sub(mask, source)
    code = DIRECTIVE.sub(lambda m: blank(m[0]), masked)
    # The preprocessor retains the #define of an active per-operator guard.
    guards = set(
        re.findall(
            r"(?m)^[ \t]*#\s*ifndef[ \t]+(\w+)[ \t]*\n[ \t]*#\s*define[ \t]+\1\b",
            Path(path).read_text(encoding="utf-8"),
        )
    )
    for match in re.finditer(
        r"(?m)^[ \t]*REG_OP\s*\(\s*(\w+)\s*\)(?s:.*?)\bOP_END_FACTORY_REG\s*\(\s*\1\s*\)",
        code,
    ):
        start = match.start()
        definition = source[start : match.end()]
        prefix = source[:start].rstrip()
        guard = re.search(r"(?:^|\n)[ \t]*#[ \t]*define[ \t]+(\w+)$", prefix)
        if guard and guard[1] in guards:
            definition = f"#ifndef {guard[1]}\n#define {guard[1]}\n{definition}\n#endif"
            prefix = prefix[: guard.start()].rstrip()
        if len(prefix) in comments:
            definition = f"{source[comments[len(prefix)] : len(prefix)]}\n{definition}"
        yield match[1], definition


def merge_op_proto(
    protos_path,
    output_file,
    allowed=None,
    compiler="c++",
    flags=(),
    inputs=None,
    active=False,
):
    op_defs = []
    ops = set()
    for proto_path in protos_path:
        if allowed is not None or active:
            for op_name, op_def in active_protos(proto_path, compiler, flags, inputs):
                if op_name not in ops and (allowed is None or op_name in allowed):
                    op_defs.append(op_def)
                    ops.add(op_name)
            continue
        if proto_path.endswith("_proto.h"):
            op_name, op_def = match_op_proto(proto_path)
            if op_def and op_name not in ops:
                op_defs.append(op_def)
                ops.add(op_name)
        if proto_path.endswith("_proto_extend.h"):
            results = match_op_proto_extend(proto_path, ops)
            for op_name, op_def in results:
                if op_name not in ops:
                    op_defs.append(op_def)
                    ops.add(op_name)

    # merge op_proto
    merged_content = f"""#ifndef OP_NN_PROTO_H_
#define OP_NN_PROTO_H_

#include "graph/operator_reg.h"
#include "register/op_impl_registry.h"

namespace ge{{

{os.linesep.join([f"{op_def}{os.linesep}" for op_def in op_defs])}
}}  // namespace ge

#endif // OP_NN_PROTO_H_
"""

    if (
        active
        and os.path.isfile(output_file)
        and Path(output_file).read_text(encoding="utf-8") == merged_content
    ):
        return
    with open(output_file, "w", encoding="utf-8") as f:
        f.write(merged_content)

    print(f"merged ops nn proto file: {output_file}")


def parse_args(argv):
    parser = argparse.ArgumentParser()
    parser.add_argument("protos", nargs="*")
    parser.add_argument("--output-file", nargs=1, default=None)
    parser.add_argument("--active-protos", action="store_true")
    parser.add_argument("--compiler", default="c++")
    parser.add_argument("--flag", action="append", default=[])
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--filter-ops", action="store_true")
    parser.add_argument("--allow-op", action="append", default=[])
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args(sys.argv[1:])

    protos_path = list(dict.fromkeys(args.protos))
    output_file = args.output_file[0]
    inputs = set()
    try:
        merge_op_proto(
            protos_path,
            output_file,
            set(args.allow_op) if args.filter_ops else None,
            args.compiler,
            args.flag,
            inputs,
            args.active_protos,
        )
    except subprocess.CalledProcessError as error:
        sys.exit(error.stderr or str(error))
    if args.inputs:
        args.inputs.write_text("\n".join(sorted(inputs)), encoding="utf-8")
