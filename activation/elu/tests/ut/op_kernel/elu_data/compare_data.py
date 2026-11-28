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
from pathlib import Path
import sys

import numpy as np

ELU_DATA_DIR = Path(__file__).resolve().parent


def _resolve_elu_tolerance(dtype_name):
    if dtype_name == "float16":
        return np.float16, 0.01
    if dtype_name == "float32":
        return np.float32, 0.0001
    return np.float32, 0.01


def compare_data(golden_file_lists, output_file_lists, d_type):
    gold_total = len(golden_file_lists)
    if gold_total == 0 or gold_total != len(output_file_lists):
        print(
            f"FAILED! elu bin count invalid: {gold_total} vs {len(output_file_lists)}"
        )
        return False

    target_dtype, rel_tol = _resolve_elu_tolerance(d_type)
    mismatch_files = 0
    for idx in range(gold_total):
        out_buf = np.fromfile(output_file_lists[idx], target_dtype)
        gold_buf = np.fromfile(golden_file_lists[idx], target_dtype)
        if gold_buf.size == 0 or out_buf.size != gold_buf.size:
            print("FAILED! elu empty buffer or element count mismatch.")
            return False
        close_mask = np.isclose(out_buf, gold_buf, rel_tol, 0, True)
        if bool(np.all(close_mask)):
            print("PASSED!")
            continue
        print("FAILED!")
        err_indices = np.nonzero(np.logical_not(close_mask))[0]
        for err_i in err_indices[:5]:
            print(
                f"index: {err_i}, output: {out_buf[err_i]}, golden: {gold_buf[err_i]}"
            )
        mismatch_files += 1
    return mismatch_files == 0


def get_file_lists(dtype):
    _ = dtype
    gold_list = [str(p) for p in sorted(ELU_DATA_DIR.glob("*golden*.bin"))]
    out_list = [str(p) for p in sorted(ELU_DATA_DIR.glob("*output*.bin"))]
    return gold_list, out_list


def process(d_type):
    pairs = get_file_lists(d_type)
    return compare_data(pairs[0], pairs[1], d_type)


if __name__ == "__main__":
    raise SystemExit(0 if process(sys.argv[1]) else 1)
