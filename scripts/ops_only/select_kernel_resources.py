# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Resolve literal Kernel includes against the package's operator layout."""

import argparse
from collections import deque
from pathlib import Path
import posixpath
import sys

from prepare_private_source import COMMENT_OR_LITERAL, INCLUDE, blank, mask_comments


SOURCE_SUFFIXES = {".cpp", ".cc", ".c", ".h", ".hh", ".hpp", ".inc", ".inl", ".asc"}

# Compiler include base exposed by the generated opc wrapper, relative to the
# staging root. Keep in sync with scripts/util/ascendc_impl_build.py.
INCLUDE_BASE_DIR = "common"


def resolve_resources(roots, private, search_orders=None):
    search_orders = search_orders or {}
    files = {}
    for root in roots:
        for source in root.rglob("*"):
            if source.is_file() and source.suffix in SOURCE_SUFFIXES:
                virtual = f"{root.parent.name}/{source.relative_to(root).as_posix()}"
                if virtual in files:
                    raise ValueError(
                        f"duplicate installed Kernel source path: {virtual}"
                    )
                files[virtual] = source

    by_path = {path.resolve(): name for name, path in files.items()}
    pending = deque()
    for name in sorted(files):
        owner = name.split("/", 1)[0]
        if owner not in private:
            for order in search_orders.get(owner, [()]):
                pending.append((name, tuple(order)))
    visited = set()
    resources = set()
    while pending:
        name, order = pending.popleft()
        if (name, order) in visited:
            continue
        visited.add((name, order))
        if name.split("/", 1)[0] in private:
            resources.add(name)
        source = files[name]
        # C/C++ splices physical lines before recognizing comments and includes.
        text = source.read_text(encoding="utf-8").replace("\\\n", "")
        directives = COMMENT_OR_LITERAL.sub(lambda m: blank(m[0]), text)
        for match in INCLUDE.finditer(mask_comments(text)):
            if not directives[match.start() : match.end(1)].lstrip().startswith("#"):
                continue
            include = match[3]
            local = posixpath.normpath(posixpath.join(posixpath.dirname(name), include))
            direct = posixpath.normpath(include)
            target = local if match[2] == '"' and local in files else None
            if not target:
                for directory in order:
                    path = directory / include
                    if path.is_file():
                        target = by_path.get(path.resolve())
                        break
                else:
                    target = direct if direct in files else None
                if not target:
                    # The Ascend C compiler always adds "<staging-root>/common"
                    # to its include search path (scripts/util/ascendc_impl_build.py).
                    # Resolve against that base too, so quoted includes such as
                    # "../pool_3d_common/arch35/x.h" (which the compiler maps to
                    # "<staging-root>/pool_3d_common/arch35/x.h") get staged.
                    via_include_base = posixpath.normpath(
                        posixpath.join(INCLUDE_BASE_DIR, include)
                    )
                    if via_include_base in files:
                        target = via_include_base
                if not target and any(
                    (directory / include).is_file() for directory in order
                ):
                    continue
            if target:
                pending.append((target, order))
                continue
            if "/" not in include:
                matches = [
                    candidate
                    for candidate in files
                    if candidate.endswith("/" + include)
                ]
                if len(matches) > 1:
                    raise ValueError(
                        f"{source}: ambiguous include {include}: {', '.join(sorted(matches))}"
                    )
                if len(matches) == 1:
                    pending.append((matches[0], order))
    return [(files[name], name) for name in sorted(resources)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, action="append", default=[])
    parser.add_argument("--private", action="append", default=[])
    parser.add_argument("--search-order", action="append", default=[])
    args = parser.parse_args()
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        orders = {}
        for entry in args.search_order:
            owner, *directories = entry.split("|")
            orders.setdefault(owner, []).append(tuple(map(Path, directories)))
        for source, destination in resolve_resources(
            args.root, set(args.private), orders
        ):
            print(f"{source.as_posix()}|{destination}")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Kernel resource selection: {error}\n")


if __name__ == "__main__":
    main()
