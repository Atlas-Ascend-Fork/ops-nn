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

import sys
import numpy as np
import glob
import os

curr_dir = os.path.dirname(os.path.realpath(__file__))


def load_bf16_as_fp32(path):
    u16 = np.fromfile(path, np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def compare_data(golden_file_lists, output_file_lists, d_type):
    if not golden_file_lists or len(golden_file_lists) != len(output_file_lists):
        print(
            f"FAILED! golden/output file count mismatch: "
            f"golden={len(golden_file_lists)}, output={len(output_file_lists)}"
        )
        return False

    is_bf16 = d_type in ("bfloat16", "bfloat16_t")
    np_dtype = np.float32
    if d_type == "float16":
        np_dtype = np.float16
        precision = 1 / 1000
    elif d_type == "float32":
        precision = 1 / 10000
    elif d_type == "int32":
        np_dtype = np.int32
        precision = 1 / 10000
    elif is_bf16:
        precision = 1 / 100
    else:
        precision = 1 / 10

    data_same = True
    for gold, out in zip(golden_file_lists, output_file_lists):
        if is_bf16:
            tmp_out = load_bf16_as_fp32(out)
            tmp_gold = load_bf16_as_fp32(gold)
        else:
            tmp_out = np.fromfile(out, np_dtype)
            tmp_gold = np.fromfile(gold, np_dtype)

        if tmp_out.size == 0 or tmp_gold.size == 0:
            print(f"FAILED! empty file: golden={tmp_gold.size}, output={tmp_out.size}")
            data_same = False
            continue
        if tmp_out.size != tmp_gold.size:
            print(
                f"FAILED! element count mismatch: "
                f"golden={tmp_gold.size}, output={tmp_out.size}"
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


def get_file_lists(dtype):
    golden_file_lists = sorted(
        glob.glob(os.path.join(curr_dir, f"{dtype}_golden*.bin"))
    )
    output_file_lists = sorted(
        glob.glob(os.path.join(curr_dir, f"{dtype}_output*.bin"))
    )
    return golden_file_lists, output_file_lists


def process(d_type):
    golden_file_lists, output_file_lists = get_file_lists(d_type)
    return compare_data(golden_file_lists, output_file_lists, d_type)


if __name__ == "__main__":
    sys.exit(0 if process(sys.argv[1]) else 1)
