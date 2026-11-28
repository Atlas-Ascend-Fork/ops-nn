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
import glob
import os
import sys

import numpy as np

CURR_DIR = os.path.dirname(os.path.realpath(__file__))
CELU_PRECISION_MAP = {
    "float16": (np.float16, 1e-2),
    "float32": (np.float32, 1e-4),
}


def _check_celu_single_file(gold_file, out_file, elem_dtype, rtol_val):
    actual_vec = np.fromfile(out_file, dtype=elem_dtype)
    golden_vec = np.fromfile(gold_file, dtype=elem_dtype)
    if golden_vec.size == 0 or actual_vec.size != golden_vec.size:
        print(
            f"FAILED! celu size invalid: output={actual_vec.size}, golden={golden_vec.size}"
        )
        return None
    bad_positions = np.flatnonzero(
        ~np.isclose(actual_vec, golden_vec, rtol=rtol_val, atol=0.0, equal_nan=True)
    )
    if bad_positions.size == 0:
        print("PASSED!")
        return True
    print("FAILED!")
    for pos in bad_positions[:5]:
        print(f"index: {pos}, output: {actual_vec[pos]}, golden: {golden_vec[pos]}")
    return False


def compare_data(golden_file_lists, output_file_lists, d_type):
    if not golden_file_lists or len(golden_file_lists) != len(output_file_lists):
        print("FAILED! celu file list empty or count mismatch.")
        return False
    elem_dtype, rtol_val = CELU_PRECISION_MAP.get(d_type, (np.float32, 1e-2))
    overall_ok = True
    for gold_path, out_path in zip(golden_file_lists, output_file_lists):
        pair_status = _check_celu_single_file(gold_path, out_path, elem_dtype, rtol_val)
        if pair_status is None:
            return False
        overall_ok = overall_ok and pair_status
    return overall_ok


def get_file_lists(dtype):
    _ = dtype
    return (
        sorted(glob.glob(os.path.join(CURR_DIR, "*golden*.bin"))),
        sorted(glob.glob(os.path.join(CURR_DIR, "*output*.bin"))),
    )


def process(d_type):
    gold_files, out_files = get_file_lists(d_type)
    is_matched = compare_data(gold_files, out_files, d_type)
    sys.exit(0 if is_matched else 1)


if __name__ == "__main__":
    process(sys.argv[1])
