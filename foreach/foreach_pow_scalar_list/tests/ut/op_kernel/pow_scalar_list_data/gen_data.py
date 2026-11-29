#!/usr/bin/python3
# -*- coding: utf-8 -*-
#
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ======================================================================================================================
import sys
import os
import glob
import numpy as np
import re


def parse_str_to_shape_list(shape_str):
    shape_list = []
    shape_str_arr = re.findall(r"\{([0-9 ,]+)\}", shape_str)
    for shape_str in shape_str_arr:
        single_shape = [int(x) for x in shape_str.split(",")]
        shape_list.append(single_shape)
    return shape_list


def gen_data_and_golden(shape_str, expected_count, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "int32": np.int32,
    }
    if d_type == "bfloat16_t":
        import tensorflow as tf

        d_type_dict[d_type] = tf.bfloat16.as_numpy_dtype
    np_type = d_type_dict[d_type]
    shape_list = parse_str_to_shape_list(shape_str)
    if expected_count <= 0 or len(shape_list) != expected_count:
        raise ValueError("Shape count must match the positive tensor count.")
    for index, shape in enumerate(shape_list):
        if d_type == "int32":
            candidates = np.array([-8, -4, -2, -1, 0, 1, 2, 4, 8], dtype=np.int32)
            tmp_input = np.random.choice(candidates, size=shape)
            if tmp_input.size >= 2:
                tmp_input.flat[0] = -2
                tmp_input.flat[1] = 2
        else:
            tmp_input = (np.random.rand(*shape) * 2 - 1).astype(np_type)
        tmp_golden = np.power(tmp_input, index)

        tmp_input.astype(np_type).tofile(f"{d_type}_input_t_foreach_pow{index}.bin")
        tmp_golden.astype(np_type).tofile(f"{d_type}_golden_t_foreach_pow{index}.bin")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Param num must be 4.")
        exit(1)
    # 清理bin文件
    for filename in glob.glob("*.bin"):
        os.remove(filename)
    gen_data_and_golden(sys.argv[1], int(sys.argv[2]), sys.argv[3])
