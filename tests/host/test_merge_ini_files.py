# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise the operator INI merger through its build-facing CLI."""

import subprocess
import sys
from pathlib import Path

import pytest


MERGE_SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "scripts/kernel/binary_script/merge_ini_files.py"
)


def run_merge(output, *inputs):
    return subprocess.run(
        [
            sys.executable,
            str(MERGE_SCRIPT),
            *map(str, inputs),
            "--output-file",
            str(output),
        ],
        capture_output=True,
        check=False,
    )


@pytest.mark.parametrize("invalid_content", [b"input0.name=x\n", b"[Op]\nkey=\xff\n"])
def test_rejects_invalid_input_without_publishing_partial_merge(
    tmp_path, invalid_content
):
    regular = tmp_path / "regular.ini"
    regular.write_text("[Regular]\ninput0.name=x\n", encoding="utf-8")
    invalid = tmp_path / "invalid.ini"
    invalid.write_bytes(invalid_content)
    output = tmp_path / "merged.ini"
    original = "[Previous]\ninput0.name=x\n"
    output.write_text(original, encoding="utf-8")

    result = run_merge(output, regular, invalid)

    assert result.returncode != 0
    assert b"invalid.ini" in result.stderr
    assert output.read_text(encoding="utf-8") == original


def test_skips_missing_optional_file_and_keeps_first_section(tmp_path):
    regular = tmp_path / "regular.ini"
    regular.write_text("[Op]\ninput0.name=first\n", encoding="utf-8")
    inner = tmp_path / "inner.ini"
    inner.write_text("[Op]\ninput0.name=second\n", encoding="utf-8")
    output = tmp_path / "merged.ini"

    result = run_merge(output, regular, tmp_path / "missing.ini", inner)

    assert result.returncode == 0
    assert output.read_text(encoding="utf-8") == "[Op]\ninput0.name=first\n\n"


def test_unwritable_output_exits_nonzero(tmp_path):
    regular = tmp_path / "regular.ini"
    regular.write_text("[Op]\ninput0.name=x\n", encoding="utf-8")
    output = tmp_path / "missing_dir" / "merged.ini"

    result = run_merge(output, regular)

    assert result.returncode != 0
    assert not (tmp_path / "missing_dir").exists()


def test_directory_output_exits_nonzero_and_leaves_no_temp(tmp_path):
    regular = tmp_path / "regular.ini"
    regular.write_text("[Op]\ninput0.name=x\n", encoding="utf-8")
    output = tmp_path / "merged.ini"
    output.mkdir()
    sentinel = output / "inner.txt"
    sentinel.write_text("keep", encoding="utf-8")

    result = run_merge(output, regular)

    assert result.returncode != 0
    assert sentinel.read_text(encoding="utf-8") == "keep"
    assert not (tmp_path / "merged.ini.tmp").exists()
