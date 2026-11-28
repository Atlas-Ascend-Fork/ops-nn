#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025-2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import os
import re
import sys

import numpy as np
import tensorflow as tf


SHAPE_GROUP_PATTERN = r"\{\s*[0-9]+(?:\s*,\s*[0-9]+)*\s*\}"
SHAPE_LIST_PATTERNS = (
    re.compile(rf"\s*{SHAPE_GROUP_PATTERN}(?:\s*,\s*{SHAPE_GROUP_PATTERN})*\s*"),
    re.compile(
        rf"\s*\{{\s*{SHAPE_GROUP_PATTERN}(?:\s*,\s*{SHAPE_GROUP_PATTERN})*\s*\}}\s*"
    ),
)
GENERATED_BIN_PATTERN = re.compile(
    r"(?:float32|float16|int32|bfloat16_t)_(?:input|golden|output)_t_foreach_mul\d+\.bin"
)


def parse_str_to_shape_list(shape_str):
    if not any(pattern.fullmatch(shape_str) for pattern in SHAPE_LIST_PATTERNS):
        raise ValueError(f"Invalid shape: {shape_str}")

    shape_str_arr = re.findall(r"\{([^{}]+)\}", shape_str)
    return [[int(dim.strip()) for dim in shape.split(",")] for shape in shape_str_arr]


def clean_generated_files():
    for file_name in os.listdir("."):
        if GENERATED_BIN_PATTERN.fullmatch(file_name):
            os.remove(file_name)


def gen_data_and_golden(shape_str, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "int32": np.int32,
        "bfloat16_t": tf.bfloat16.as_numpy_dtype,
    }
    np_type = d_type_dict[d_type]
    shape_list = parse_str_to_shape_list(shape_str)
    if not shape_list:
        raise ValueError("At least one shape is required")

    clean_generated_files()
    for index, shape in enumerate(shape_list):
        tmp_input = (np.random.rand(*shape) * 2 - 1).astype(np_type)
        tmp_golden = tmp_input * 3

        tmp_input.astype(np_type).tofile(f"{d_type}_input_t_foreach_mul{index}.bin")
        tmp_golden.astype(np_type).tofile(f"{d_type}_golden_t_foreach_mul{index}.bin")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Param num must be 4.")
        sys.exit(1)
    try:
        gen_data_and_golden(sys.argv[1], sys.argv[3])
    except (KeyError, ValueError) as error:
        print(f"Invalid input: {error}", file=sys.stderr)
        sys.exit(1)
