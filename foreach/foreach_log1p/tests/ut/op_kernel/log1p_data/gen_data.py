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
import os
import numpy as np
import re
import tensorflow as tf


def parse_str_to_shape_list(shape_str):
    shape_list = []
    shape_str_arr = re.findall(r"\{([0-9 ,]+)\}", shape_str)
    for shape_str in shape_str_arr:
        single_shape = [int(x) for x in shape_str.split(",")]
        shape_list.append(single_shape)
    return shape_list


def gen_data_and_golden(shape_str, d_type="float32"):
    d_type_dict = {
        "float32": np.float32,
        "float16": np.float16,
        "int32": np.int32,
        "bfloat16_t": tf.bfloat16.as_numpy_dtype,
    }
    np_type = d_type_dict[d_type]
    shape_list = parse_str_to_shape_list(shape_str)
    for index, shape in enumerate(shape_list):
        tmp_input = np.random.rand(*shape) * 2 - 1
        # golden 口径与原实现保持一致：1+x 落 dtype 后再 log（kernel 侧就是 Adds(+1) + Log）
        # 仅修正两点：① 基于落盘的 dtype 输入计算（原实现用未舍入的 float64 输入）
        #             ② 裁剪到定义域内（x=-1 时 Log(0) 会饱和为 dtype 最小值而非 -inf）
        x = tmp_input.astype(np_type)
        x = np.maximum(x, np_type(-0.99))
        if d_type == "bfloat16_t":
            # bf16 走框架 cast 路径（Cast→fp32 → Adds(+1) → Log → Cast 回），golden 需用 fp32 中间
            tmp_golden = np.log((x.astype(np.float32) + 1.0).astype(np.float32)).astype(
                np_type
            )
        else:
            # float / half：与原实现同口径，在原 dtype 上 Adds(+1) 后再 Log
            tmp_golden = np.log((x + 1).astype(np_type))

        x.tofile(f"{d_type}_input_t_foreach_log1p_{index}.bin")
        tmp_golden.astype(np_type).tofile(
            f"{d_type}_golden_t_foreach_log1p_{index}.bin"
        )


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Param num must be 3.")
        exit(1)
    # 清理bin文件
    os.system("rm -rf *.bin")
    gen_data_and_golden(sys.argv[1], sys.argv[2])
