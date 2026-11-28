# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

#!/usr/bin/python3
import ast
import sys
import os
import math
import numpy as np
import random

try:
    # ml_dtypes 与 torch 可同进程共存；本机 torch+tf 同进程导入会段错误
    import ml_dtypes

    bf16 = ml_dtypes.bfloat16
except ImportError:
    import tensorflow as tf

    bf16 = tf.bfloat16.as_numpy_dtype
np.random.seed(5)


def gen_input_data(dtype, shape, shape_step, input_range):
    d_type_dict = {"f32": np.float32, "f16": np.float16, "bf16": bf16}
    dtype = d_type_dict.get(dtype)
    grad = np.random.uniform(input_range[0], input_range[1], shape).astype(dtype)
    var = np.random.uniform(input_range[0], input_range[1], shape).astype(dtype)
    m = np.random.uniform(input_range[0], input_range[1], shape).astype(dtype)
    v = np.abs(np.random.uniform(input_range[0], input_range[1], shape)).astype(dtype)
    s = np.random.uniform(input_range[0], input_range[1], shape).astype(dtype)
    step = (np.ones(shape_step) * random.randint(1, 1000)).astype(np.int64)
    return grad, var, m, v, s, step


def gen_golden_data_simple(dtype, shape, shape_step, input_range):
    grad, var, m, v, s, step = gen_input_data(dtype, shape, shape_step, input_range)
    grad.tofile("grad.bin")
    var.tofile("var.bin")
    m.tofile("m.bin")
    v.tofile("v.bin")
    s.tofile("s.bin")
    step.tofile("step.bin")


def parse_int_sequence(value, name):
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError) as exc:
        raise ValueError(
            f"{name} must be a list or tuple of positive integers"
        ) from exc
    if not isinstance(parsed, (list, tuple)) or not parsed:
        raise ValueError(f"{name} must be a non-empty list or tuple")
    if any(type(item) is not int or item <= 0 for item in parsed):
        raise ValueError(f"{name} must contain only positive integers")
    return list(parsed)


def parse_input_range(value):
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError) as exc:
        raise ValueError("input_range must contain two finite numbers") from exc
    if not isinstance(parsed, (list, tuple)) or len(parsed) != 2:
        raise ValueError("input_range must contain two finite numbers")
    if any(
        type(item) not in (int, float) or not math.isfinite(item) for item in parsed
    ):
        raise ValueError("input_range must contain two finite numbers")
    if parsed[0] >= parsed[1]:
        raise ValueError("input_range lower bound must be less than upper bound")
    return list(parsed)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise ValueError(
            "Usage: gen_data.py <dtype> <shape> <step_shape> <input_range>"
        )
    dtype = sys.argv[1]
    if dtype not in {"f32", "f16", "bf16"}:
        raise ValueError(f"Unsupported dtype: {dtype}")
    shape = parse_int_sequence(sys.argv[2], "shape")
    shape_step = parse_int_sequence(sys.argv[3], "step_shape")
    input_range = parse_input_range(sys.argv[4])
    os.system("rm -rf *.bin")
    gen_golden_data_simple(dtype, shape, shape_step, input_range)
