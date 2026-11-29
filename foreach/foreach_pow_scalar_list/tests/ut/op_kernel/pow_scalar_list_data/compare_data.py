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
import numpy as np
import glob
import os

curr_dir = os.path.dirname(os.path.realpath(__file__))


def compare_data(golden_file_lists, output_file_lists, d_type):
    if not golden_file_lists or len(golden_file_lists) != len(output_file_lists):
        print("FAILED! Missing golden or output files.")
        return False
    np_dtype = np.float32
    if d_type == "float16":
        np_dtype = np.float16
        precision = 1 / 1000
    elif d_type == "float32":
        precision = 1 / 10000
    elif d_type == "int32":
        np_dtype = np.int32
        precision = 1 / 10000
    else:
        precision = 1 / 1000

    data_same = True
    for gold, out in zip(golden_file_lists, output_file_lists):
        if os.path.basename(out) != os.path.basename(gold).replace(
            "_golden_", "_output_"
        ):
            print(f"FAILED! File pair mismatch: {gold}, {out}")
            return False
        gold_size = os.path.getsize(gold)
        out_size = os.path.getsize(out)
        if (
            gold_size == 0
            or gold_size != out_size
            or gold_size % np.dtype(np_dtype).itemsize != 0
        ):
            print(
                f"FAILED! Invalid file sizes: {gold} ({gold_size}), {out} ({out_size})"
            )
            return False
        tmp_out = np.fromfile(out, np_dtype)
        tmp_gold = np.fromfile(gold, np_dtype)
        if d_type == "int32":
            diff_res = tmp_out == tmp_gold
        else:
            diff_res = np.isclose(tmp_out, tmp_gold, precision, 0, True)
        diff_idx = np.where(~diff_res)[0]
        if len(diff_idx) == 0:
            print("PASSED!")
        else:
            print("FAILED!")
            for idx in diff_idx[:5]:
                print(f"index: {idx}, output: {tmp_out[idx]}, golden: {tmp_gold[idx]}")
            data_same = False
    return data_same


def get_file_lists(dtype):
    golden_file_lists = sorted(
        glob.glob(os.path.join(curr_dir, f"{dtype}_golden_t_foreach_pow*.bin"))
    )
    output_file_lists = sorted(
        glob.glob(os.path.join(curr_dir, f"{dtype}_output_t_foreach_pow*.bin"))
    )
    return golden_file_lists, output_file_lists


def process(d_type, expected_count):
    golden_file_lists, output_file_lists = get_file_lists(d_type)
    expected_golden = {
        os.path.join(curr_dir, f"{d_type}_golden_t_foreach_pow{index}.bin")
        for index in range(expected_count)
    }
    expected_output = {
        os.path.join(curr_dir, f"{d_type}_output_t_foreach_pow{index}.bin")
        for index in range(expected_count)
    }
    if (
        expected_count <= 0
        or set(golden_file_lists) != expected_golden
        or set(output_file_lists) != expected_output
    ):
        print("FAILED! Golden and output files must match the expected tensor indices.")
        return False
    return compare_data(golden_file_lists, output_file_lists, d_type)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: compare_data.py dtype tensor_count")
        sys.exit(1)
    sys.exit(0 if process(sys.argv[1], int(sys.argv[2])) else 1)
