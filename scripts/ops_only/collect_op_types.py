# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Collect OpTypes from registration declarations."""

import argparse
import re
import subprocess
import sys
from pathlib import Path

from prepare_private_source import COMMENT_OR_LITERAL, DIRECTIVE, blank


LINE_MARKER = re.compile(r'^#\s+\d+\s+"((?:\\.|[^"\\])+)"(?:\s+[\d ]+)?$')
DECLARATION = re.compile(r"\b(?:OP_ADD|REG_OP)\s*\(\s*([A-Za-z_]\w*)\s*\)")


def active_source(path, compiler, flags, inputs):
    path = path.resolve()
    # Evaluate conditional directives but preserve registration macro calls.
    result = subprocess.run(
        [
            compiler,
            *flags,
            "-E",
            "-fdirectives-only",
            "-CC",
            "-Werror=undef",
            "-x",
            "c++",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    own_lines = []
    in_source = False
    for line in result.stdout.splitlines():
        marker = LINE_MARKER.fullmatch(line)
        if marker:
            filename = re.sub(r'\\(["\\])', r"\1", marker[1])
            in_source = filename == str(path)
            if inputs is not None and not filename.startswith("<"):
                inputs.add(filename)
        elif in_source:
            own_lines.append(line)
    return "\n".join(own_lines)


def declared_types(paths, compiler="c++", flags=(), inputs=None):
    types = set()
    for path in paths:
        source = active_source(path, compiler, flags, inputs)
        source = COMMENT_OR_LITERAL.sub(lambda m: blank(m[0]), source)
        source = DIRECTIVE.sub(lambda m: blank(m[0]), source)
        types.update(DECLARATION.findall(source))
    return sorted(types)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiler", default="c++")
    parser.add_argument("--flag", action="append", default=[])
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("paths", nargs="*", type=Path)
    args = parser.parse_args()
    inputs = set()
    try:
        types = declared_types(args.paths, args.compiler, args.flag, inputs)
        if args.inputs:
            args.inputs.write_text("\n".join(sorted(inputs)), encoding="utf-8")
        print(";".join(types))
    except subprocess.CalledProcessError as error:
        sys.exit(error.stderr or str(error))
    except OSError as error:
        sys.exit(str(error))
