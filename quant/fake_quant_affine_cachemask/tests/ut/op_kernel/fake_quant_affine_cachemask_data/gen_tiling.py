#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import struct
import sys


def gen_tiling(total_length, dtype_str, head_num, core_num):
    size_fp16 = 2
    size_fp32 = 4
    block_size = 32
    select_mode_ge_zero_tmp_ub = 8192
    ub_size_platform = 196608
    bytes_per_data = {
        "float32": 36,
        "float": 36,
        "float16": 26,
    }
    bpd = bytes_per_data[dtype_str]
    elem_size = size_fp16 if dtype_str == "float16" else size_fp32

    quant_min = -200
    quant_max = 200

    if core_num > head_num:
        loop_num = 1
        remain_num = 0
    else:
        loop_num, remain_num = divmod(head_num, core_num)
    calc_length = total_length // head_num

    align_num = block_size // elem_size
    data_per_repeat = 256 // elem_size
    tile_length = (
        ((ub_size_platform - select_mode_ge_zero_tmp_ub) // bpd) // data_per_repeat
    ) * data_per_repeat
    total_length_aligned = ((calc_length + align_num - 1) // align_num) * align_num
    variables_array = [
        quant_min,
        quant_max,
        loop_num,
        remain_num,
        calc_length,
        head_num,
        data_per_repeat,
        total_length_aligned,
        tile_length,
    ]
    print("tiling_data:", variables_array)
    return variables_array


def main():
    params_list = gen_tiling(
        int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    )
    packed = struct.pack("<qqQI4xQQI4xQI4x", *params_list)
    with open("tiling.bin", "wb") as tiling_file:
        tiling_file.write(packed)


if __name__ == "__main__":
    main()
