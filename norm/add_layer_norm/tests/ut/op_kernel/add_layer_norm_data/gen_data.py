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
import sys
import numpy as np


def parse_str_to_shape_list(shape_str):
    shape_str = shape_str.strip("(").strip(")")
    shape_list = [int(x) for x in shape_str.split(",")]
    return np.array(shape_list), shape_list


def add_layer_norm(
    input_x1,
    input_x2,
    input_gamma,
    input_beta,
    input_bias,
    epsilon=1e-05,
    output_x=True,
):
    x1 = input_x1.astype(np.float32)
    x2 = input_x2.astype(np.float32)
    gamma = input_gamma.astype(np.float32)
    beta = input_beta.astype(np.float32)
    if input_bias is None:
        x = x1 + x2
    else:
        bias = input_bias.astype(np.float32)
        x = x1 + x2 + bias
    reduce_axis = -1
    input_mean = np.mean(x, reduce_axis, keepdims=True)
    input_var = np.mean(np.power((x - input_mean), 2), reduce_axis, keepdims=True)
    input_rstd = 1.0 / np.sqrt(input_var + epsilon)
    y = np.subtract(x, input_mean) * input_rstd
    y = y * gamma + beta
    if input_x1.dtype != input_x2.dtype:
        out_dtype = np.float32
    else:
        out_dtype = input_x1.dtype
    if output_x:
        return y.astype(out_dtype), input_mean, input_rstd, x.astype(out_dtype)
    else:
        return y.astype(out_dtype), input_mean, input_rstd


def gen_data_and_golden(
    input_x_shape_str, input_gamma_shape_str, d_type="float32", bias_mode="elementwise"
):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
    }
    if d_type == "bfloat16_t":
        import tensorflow as tf

        d_type_dict[d_type] = tf.bfloat16.as_numpy_dtype
    np_type = d_type_dict[d_type]
    input_x_shape, _ = parse_str_to_shape_list(input_x_shape_str)
    input_gamma_shape, _ = parse_str_to_shape_list(input_gamma_shape_str)

    rng = np.random.default_rng(42)

    # Binary fractions keep both FP32 addition orders exact in these bias-mode tests.
    def addend(shape):
        return (rng.integers(-64, 65, size=shape) / 64).astype(np_type)

    tmp_input_x1 = addend(input_x_shape)
    tmp_input_x2 = addend(input_x_shape)
    bias_shapes = {
        "none": None,
        "elementwise": input_x_shape,
        "broadcast": input_gamma_shape,
    }
    bias_shape = bias_shapes[bias_mode]
    tmp_input_bias = None if bias_shape is None else addend(bias_shape)
    tmp_input_gamma = rng.uniform(0.25, 0.75, input_gamma_shape).astype(np_type)
    tmp_input_beta = rng.uniform(3, 4, input_gamma_shape).astype(np_type)

    y_golden, mean_golden, rstd_golden, x_golden = add_layer_norm(
        tmp_input_x1, tmp_input_x2, tmp_input_gamma, tmp_input_beta, tmp_input_bias
    )
    tmp_y_golden = np.array(y_golden).astype(np_type)
    tmp_mean_golden = np.array(mean_golden).astype(np.float32)
    tmp_rstd_golden = np.array(rstd_golden).astype(np.float32)
    tmp_x_golden = np.array(x_golden).astype(np_type)

    # input
    tmp_input_x1.astype(np_type).tofile(f"{d_type}_input_x1.bin")
    tmp_input_x2.astype(np_type).tofile(f"{d_type}_input_x2.bin")
    if tmp_input_bias is not None:
        tmp_input_bias.astype(np_type).tofile(f"{d_type}_input_bias.bin")
    tmp_input_gamma.astype(np_type).tofile(f"{d_type}_input_gamma.bin")
    tmp_input_beta.astype(np_type).tofile(f"{d_type}_input_beta.bin")
    # golden out
    tmp_y_golden.astype(np_type).tofile(f"{d_type}_golden_y.bin")
    tmp_mean_golden.astype(np.float32).tofile(f"{d_type}_golden_mean.bin")
    tmp_rstd_golden.astype(np.float32).tofile(f"{d_type}_golden_rstd.bin")
    tmp_x_golden.astype(np_type).tofile(f"{d_type}_golden_x.bin")


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        print(
            "Usage: gen_data.py x_shape gamma_shape dtype [none|elementwise|broadcast]"
        )
        exit(1)
    gen_data_and_golden(*sys.argv[1:])
