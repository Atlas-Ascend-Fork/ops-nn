#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import sys
import numpy as np
import glob
import os

curr_dir = os.path.dirname(os.path.realpath(__file__))


def compare_data(golden_file_lists, output_file_lists):
    np_dtype = np.float32
    precision = 1 / 100

    if not golden_file_lists:
        print("FAILED! No *golden_scale*.bin file found.")
        return False
    if not output_file_lists:
        print("FAILED! No *output_scale*.bin file found.")
        return False
    if len(golden_file_lists) != len(output_file_lists):
        print(
            f"FAILED! File count mismatch: golden={len(golden_file_lists)}, "
            f"output={len(output_file_lists)}"
        )
        return False

    data_same = True
    for gold, out in zip(golden_file_lists, output_file_lists):
        itemsize = np.dtype(np_dtype).itemsize
        gold_size = os.path.getsize(gold)
        out_size = os.path.getsize(out)
        if gold_size != out_size:
            print(f"FAILED! File size mismatch: output={out_size}, golden={gold_size}")
            data_same = False
            continue
        if gold_size == 0 or gold_size % itemsize != 0:
            print(
                f"FAILED! Invalid file size: output={out_size}, golden={gold_size}, itemsize={itemsize}"
            )
            data_same = False
            continue
        tmp_out = np.fromfile(out, np_dtype)
        tmp_gold = np.fromfile(gold, np_dtype)
        if tmp_out.size == 0 or tmp_gold.size == 0:
            print(f"FAILED! Empty data file: output={out}, golden={gold}")
            data_same = False
            continue
        if tmp_out.size != tmp_gold.size:
            print(
                f"FAILED! Data size mismatch: output={tmp_out.size}, golden={tmp_gold.size}"
            )
            data_same = False
            continue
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


def get_file_lists():
    golden_file_lists = sorted(glob.glob(curr_dir + "/*golden_scale*.bin"))
    output_file_lists = sorted(glob.glob(curr_dir + "/*output_scale*.bin"))
    return golden_file_lists, output_file_lists


def process():
    golden_file_lists, output_file_lists = get_file_lists()
    return compare_data(golden_file_lists, output_file_lists)


if __name__ == "__main__":
    sys.exit(0 if process() else 1)
