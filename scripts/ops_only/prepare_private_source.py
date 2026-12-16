# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Prepare Host sources, keeping only the requested operators' execution registrations."""

import argparse
import os
from pathlib import Path
import re
import sys


TYPED_REGISTRATIONS = {
    "OP_ADD",
    "REG_OP",
    "IMPL_OP",
    "IMPL_OP_INFERSHAPE",
    "IMPL_OP_OPTILING",
    "IMPL_OP_OPTILING_LEGACY",
    "REGISTER_TILING_TEMPLATE",
    "REGISTER_TILING_TEMPLATE_NEW",
    "REGISTER_TILING_TEMPLATE_WITH_ARCH",
    "REGISTER_TILING_TEMPLATE_WITH_SOCVERSION",
    "REGISTER_OPS_TILING_TEMPLATE",
    "REGISTER_POOL_TILING_TEMPLATE",
    "REGISTER_OPS_POOL_TILING_TEMPLATE",
    "CONV_REGISTER_TILING_TEMPLATE",
    "MM_REGISTER_TILING_TEMPLATE",
    "REGISTER_POOL_TILING_TEMPLATE_NEW",
    "REGISTER_POOL_TILING_TEMPLATE_WITH_SOCVERSION",
    "DECLARE_STRUCT_RELATE_WITH_OP_V2",
    "REGISTER_OP_BANK_KEY_CONVERT_FUN_V2",
    "REGISTER_CUSTOM_OP",
    "REGISTER_TUNING_TILING_CLASS",
    "REGISTER_TILING_DATA_CLASS",
}
UNTYPED_REGISTRATIONS = {
    "REG_FUSION_PASS",
    "REG_DECOMPOSE_PASS",
    "REGISTER_CUSTOM_PASS",
}
REGISTRATION = re.compile(
    r"(?<![\w.>])(?P<macro>"
    + "|".join(sorted(TYPED_REGISTRATIONS | UNTYPED_REGISTRATIONS))
    + r")[ \t\r\n]*\("
)
COMMENT_OR_LITERAL = re.compile(
    r'//(?:\\\n|[^\n])*|/\*[\s\S]*?\*/|R"(?P<delimiter>[^()\s\\]{0,16})\([\s\S]*?\)(?P=delimiter)"'
    r'|"(?:\\[\s\S]|[^"\\\n])*"|(?<![0-9A-Fa-f])\'(?:\\[\s\S]|[^\'\\\n])*\''
)


DIRECTIVE = re.compile(r"(?m)^[ \t]*#[^\n]*(?:(?<=\\)\n[^\n]*)*")
DEFINE = re.compile(r"^[ \t]*#[ \t]*define[ \t]+([A-Za-z_]\w*)(?:\([^)\n]*\))?[ \t]*")
REGISTRATION_NAMES = TYPED_REGISTRATIONS | UNTYPED_REGISTRATIONS
REGISTRATION_LIKE = re.compile(
    r"\b(IMPL_OP_\w+|\w*REGISTER_\w*TILING\w*TEMPLATE\w*)\s*\("
)


def blank(text):
    return re.sub(r"[^\n]", " ", text)


def mask_comments(text):
    return COMMENT_OR_LITERAL.sub(
        lambda match: blank(match[0])
        if match[0].startswith(("//", "/*"))
        else match[0],
        text,
    )


def registration_pattern(source, inherited=None):
    # A local #define alias is resolved to the registration it wraps. Reject
    # wrappers with embedded arguments because the invocation no longer carries
    # the original OpType in a provable position.
    names = {name: name for name in REGISTRATION_NAMES}
    if inherited:
        names.update(inherited)
    masked = COMMENT_OR_LITERAL.sub(lambda match: blank(match[0]), source)
    definitions = list(DIRECTIVE.finditer(masked))
    aliases = {}
    for directive in definitions:
        declaration = DEFINE.match(directive[0])
        if declaration and declaration[1] not in REGISTRATION_NAMES:
            aliases[declaration[1]] = (
                directive[0][declaration.end() :].replace("\\\n", " ").strip()
            )
    for _ in range(len(aliases)):
        previous = len(names)
        for name, body in aliases.items():
            if name not in names and body in names:
                names[name] = names[body]
        if len(names) == previous:
            break
    for name, body in aliases.items():
        target = re.match(r"([A-Za-z_]\w*)\s*\(", body)
        if target and target[1] in names:
            raise ValueError(
                f"registration macro wrapper {name} needs explicit OpType classification"
            )
    masked = DIRECTIVE.sub(lambda match: blank(match[0]), masked)
    for candidate in REGISTRATION_LIKE.finditer(masked):
        if candidate[1] not in names:
            raise ValueError(f"unknown execution registration macro {candidate[1]}")
    if len(names) == len(REGISTRATION_NAMES):
        return REGISTRATION, names, masked
    pattern = re.compile(r"(?<![\w.>])(?P<macro>" + "|".join(sorted(names)) + r")\s*\(")
    return pattern, names, masked


UNDEF = re.compile(r"^[ \t]*#[ \t]*undef[ \t]+([A-Za-z_]\w*)")


def registration_aliases(sources):
    # Find every possible registration alias before discarding any redefinitions.
    bodies = {}
    events = {}
    for path, source in sources.items():
        masked = COMMENT_OR_LITERAL.sub(lambda m: blank(m[0]), source)
        directives = []
        depth = 0
        for directive in DIRECTIVE.finditer(masked):
            text = directive[0]
            if re.match(r"\s*#\s*if(?:n?def)?\b", text):
                depth += 1
            elif re.match(r"\s*#\s*endif\b", text):
                depth -= 1
            definition = DEFINE.match(text)
            change = definition or UNDEF.match(text)
            if change and change[1] not in REGISTRATION_NAMES:
                name = change[1]
                body = (
                    text[definition.end() :].replace("\\\n", " ").strip()
                    if definition
                    else None
                )
                bodies.setdefault(name, set()).add(body)
                directives.append((directive, name, bool(definition), depth))
        events[path] = directives

    targets = {}
    for name, values in bodies.items():
        for body in values:
            target = re.match(r"[A-Za-z_]\w*", body or "")
            if target:
                targets.setdefault(name, set()).add(target[0])

    def reachable(initial):
        names = set(initial)
        while True:
            added = {
                name
                for name, refs in targets.items()
                if name not in names and refs & names
            }
            if not added:
                return names
            names.update(added)

    relevant = reachable(REGISTRATION_NAMES) - REGISTRATION_NAMES
    changing = reachable(name for name in relevant if len(bodies[name]) > 1)
    stable = []
    changes = {}
    for path, directives in events.items():
        changes[path] = []
        for directive, name, defined, depth in directives:
            if name in changing:
                if depth:
                    raise ValueError(
                        f"{path}: conditional redefinition of registration alias {name}"
                    )
                changes[path].append((directive, name, defined))
            elif name in relevant and defined:
                stable.append(directive[0])

    if changing:
        # A header can be included more than once in different macro states.
        # Rewriting a cross-file redefinition needs a separate copy per inclusion.
        uses = re.compile(r"\b(?:" + "|".join(map(re.escape, changing)) + r")\b")
        owners = {}
        for path, source in sources.items():
            masked = COMMENT_OR_LITERAL.sub(lambda m: blank(m[0]), source)
            for name in set(uses.findall(masked)):
                if owners.setdefault(name, path) != path:
                    raise ValueError(
                        f"{path}: cross-file redefinition of registration alias {name} ({owners[name]})"
                    )
    return registration_pattern("\n".join(stable))[1], changes


def remove_registrations(source, allowed, inherited=None, changes=None):
    if changes is None:
        inherited, per_source = registration_aliases({"<source>": source})
        changes = per_source["<source>"]
    if not changes:
        return filter_registrations(source, allowed, inherited)

    # Each invocation sees the binding in effect at its position in this source.
    parts = []
    current = {}
    names = inherited
    start = 0
    for directive, name, defined in changes:
        parts.append(
            filter_registrations(source[start : directive.start()], allowed, names)
        )
        parts.append(source[directive.start() : directive.end()])
        if defined:
            current[name] = directive[0]
        else:
            current.pop(name, None)
        names = registration_pattern("\n".join(current.values()), inherited)[1]
        start = directive.end()
    parts.append(filter_registrations(source[start:], allowed, names))
    return "".join(parts)


def filter_registrations(source, allowed, inherited=None):
    pattern, names, masked = registration_pattern(source, inherited)
    uncommented = mask_comments(source)
    spans = []
    for match in pattern.finditer(masked):
        if spans and match.start() < spans[-1][1]:
            continue
        depth, end = 1, match.end()
        while depth and end < len(masked):
            depth += (masked[end] == "(") - (masked[end] == ")")
            end += 1
        if depth:
            raise ValueError(f"Unterminated {match['macro']} registration")
        macro = names[match["macro"]]
        argument = (
            uncommented[match.end() : end - 1].split(",", 1)[0].strip().strip('"')
        )
        keep = macro in TYPED_REGISTRATIONS and (
            argument in allowed
            or (
                macro == "REGISTER_TILING_DATA_CLASS"
                and re.sub(r"_\d+$", "", argument) in allowed
            )
        )
        after = end
        while True:
            chain = re.match(r"\s*\.\s*\w+(?:\s*<[^;()]*>)?\s*\(", masked[after:])
            if not chain:
                break
            depth, after = 1, after + chain.end()
            while depth and after < len(masked):
                depth += (masked[after] == "(") - (masked[after] == ")")
                after += 1
            if depth:
                raise ValueError(f"Unterminated {match['macro']} registration chain")
        semicolon = re.match(r"\s*;", masked[after:])
        if semicolon:
            after += semicolon.end()
        if macro == "REG_OP" and not re.search(
            r"\.\s*OP_END_FACTORY_REG\s*\(\s*" + re.escape(argument) + r"\s*\)",
            masked[end:after],
        ):
            raise ValueError(
                f"REG_OP({argument}) is missing a matching OP_END_FACTORY_REG"
            )
        if not keep:
            spans.append((match.start(), after))
    for start, end in reversed(spans):
        source = (
            source[:start] + re.sub(r"[^\n]", " ", source[start:end]) + source[end:]
        )
    return source


INCLUDE = re.compile(r'(?m)^([ \t]*#[ \t]*include[ \t]*)(["<])([^">\r\n]+)[">]')


def write_source(destination, source):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists() or destination.read_text(encoding="utf-8") != source:
        destination.write_text(source, encoding="utf-8")


def prepare_source(
    original,
    output,
    root,
    mirror,
    include_dirs,
    scope,
    allowed,
    categories,
    originals=None,
    contents=None,
):
    visited = {}
    sources = {}
    edges = {}

    def scan(path):
        if path in sources:
            return
        if contents is None:
            source = path.read_text(encoding="utf-8")
        else:
            if path not in contents:
                contents[path] = path.read_text(encoding="utf-8")
            source = contents[path]
        sources[path] = source
        edges[path] = []
        masked = COMMENT_OR_LITERAL.sub(lambda m: blank(m[0]), source)
        for match in INCLUDE.finditer(source):
            if (
                not masked[match.start() : match.start() + len(match[1])]
                .lstrip()
                .startswith("#")
            ):
                continue
            directories = (
                [path.parent, *include_dirs] if match[2] == '"' else include_dirs
            )
            for directory in directories:
                candidate = directory / match[3]
                if not candidate.is_file():
                    continue
                candidate = candidate.resolve()
                if (
                    root in candidate.parents
                    and candidate.relative_to(root).parts[0] in categories
                ):
                    edges[path].append((match, candidate))
                    scan(candidate)
                break

    scan(original)
    aliases, changes = registration_aliases(sources)

    if originals is not None and scope == "public":
        if all(
            path == original
            or remove_registrations(text, allowed, aliases, changes[path]) == text
            for path, text in sources.items()
        ):
            originals.append(original.relative_to(root).as_posix())
            return sources.keys()

    # Header aliases are interpreted in the context of the including translation unit.
    header_root = mirror / ".tu" / original.relative_to(root)

    def render(path, destination, source_scope):
        if path in visited:
            return visited[path]
        visited[path] = destination
        source = sources[path]
        if source_scope != "public":
            # Keep registrations for the requested public OpTypes wherever they
            # are physically authored, including dependency directories. This
            # mirrors the "common" and included-header behaviour; registrations
            # for dependency-owned OpTypes are still stripped by allowed.
            source = remove_registrations(
                source,
                allowed,
                aliases,
                changes[path],
            )

        # Removing a registration preserves character offsets, including newlines.
        for match, candidate in reversed(edges[path]):
            copy = render(
                candidate, header_root / candidate.relative_to(root), "header"
            )
            relative = Path(os.path.relpath(copy, destination.parent)).as_posix()
            source = (
                source[: match.start()]
                + f'{match[1]}"{relative}"'
                + source[match.end() :]
            )
        write_source(destination, source)
        return destination

    render(original, output, scope)
    return visited.keys()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--batch", type=Path)
    parser.add_argument("--allow-op", action="append", default=[])
    parser.add_argument("--root", type=Path)
    parser.add_argument("--mirror", type=Path)
    parser.add_argument("--category", action="append", default=[])
    parser.add_argument("--include-dir", action="append", type=Path, default=[])
    parser.add_argument(
        "--scope", choices=("public", "dependency", "common"), default="common"
    )
    args = parser.parse_args()
    try:
        if args.batch:
            root, mirror = args.root.resolve(), args.mirror.resolve()
            inputs, originals, contents = set(), [], {}
            for row in args.batch.read_text(encoding="utf-8").splitlines():
                scope, relative = row.split("|", 1)
                original, copy = root / relative, mirror / relative
                visited = prepare_source(
                    original,
                    copy,
                    root,
                    mirror,
                    args.include_dir,
                    scope,
                    set(args.allow_op),
                    set(args.category),
                    originals,
                    contents,
                )
                inputs.update(visited)
            write_source(Path(str(args.batch) + ".originals"), "\n".join(originals))
            for path in sorted(inputs):
                print(path.as_posix())
            return
        if not args.source or not args.output:
            parser.error("source and output are required outside batch mode")
        if args.source.resolve() == args.output.resolve():
            raise ValueError("output must be separate from the original source")
        if args.root is None:
            output = remove_registrations(
                args.source.read_text(encoding="utf-8"), set(args.allow_op)
            )
            write_source(args.output, output)
        else:
            visited = prepare_source(
                args.source.resolve(),
                args.output.resolve(),
                args.root.resolve(),
                args.mirror.resolve(),
                args.include_dir,
                args.scope,
                set(args.allow_op),
                set(args.category),
            )
            for path in visited:
                print(path.as_posix())
    except (OSError, ValueError) as error:
        parser.exit(1, f"{args.source}: {error}\n")


if __name__ == "__main__":
    main()
