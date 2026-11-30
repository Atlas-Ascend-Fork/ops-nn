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
import os
import sys

import numpy as np


curr_dir = os.path.dirname(os.path.realpath(__file__))
PRECISION = {"float16": 1 / 100, "float32": 1 / 10000, "bfloat16_t": 1 / 100}
STORAGE_DTYPE = {"float16": np.float16, "float32": np.float32, "bfloat16_t": np.uint16}
OUTPUTS = ("mean", "rstd", "x", "y")


def read_data(path, d_type):
    np_dtype = STORAGE_DTYPE[d_type]
    if os.path.getsize(path) % np.dtype(np_dtype).itemsize:
        raise ValueError(f"incomplete {d_type} element in {path}")
    data = np.fromfile(path, np_dtype)
    if d_type == "bfloat16_t":
        data = (data.astype(np.uint32) << 16).view(np.float32)
    return data


def compare_data(d_type):
    data_same = True
    for name in OUTPUTS:
        gold = os.path.join(curr_dir, f"{d_type}_golden_{name}.bin")
        out = os.path.join(curr_dir, f"{d_type}_output_{name}.bin")
        file_dtype = "float32" if name in ("mean", "rstd") else d_type
        try:
            tmp_gold = read_data(gold, file_dtype)
            tmp_out = read_data(out, file_dtype)
        except (OSError, ValueError) as exc:
            print(f"FAILED: {name}: {exc}")
            data_same = False
            continue
        if tmp_gold.size == 0 or tmp_out.shape != tmp_gold.shape:
            print(f"FAILED: {name} sizes must match and be nonzero")
            data_same = False
            continue
        diff_res = np.isclose(
            tmp_out, tmp_gold, rtol=PRECISION[d_type], atol=0, equal_nan=True
        )
        diff_idx = np.flatnonzero(~diff_res)
        if len(diff_idx) == 0:
            print(f"PASSED: {name}")
        else:
            print(f"FAILED: {name}")
            for idx in diff_idx[:5]:
                print(f"index: {idx}, output: {tmp_out[idx]}, golden: {tmp_gold[idx]}")
            data_same = False
    return data_same


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in PRECISION:
        print("Usage: compare_data.py {float16|float32|bfloat16_t}")
        sys.exit(1)
    sys.exit(0 if compare_data(sys.argv[1]) else 1)
