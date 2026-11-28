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

GLU_BASE_PATH = Path(__file__).parent.resolve()
GLU_SPECS = {
    "float16": (np.float16, 0.01),
    "float32": (np.float32, 0.0001),
}


def compare_data(golden_file_lists, output_file_lists, d_type):
    num_gold = len(golden_file_lists)
    num_out = len(output_file_lists)
    if num_gold <= 0 or num_gold != num_out:
        print(f"FAILED! glu file count invalid (golden={num_gold}, output={num_out})")
        return False

    dtype_cls, eps = GLU_SPECS.get(d_type, (np.float32, 0.01))
    has_failure = False
    file_index = 0
    while file_index < num_gold:
        cand_data = np.fromfile(output_file_lists[file_index], dtype=dtype_cls)
        bench_data = np.fromfile(golden_file_lists[file_index], dtype=dtype_cls)
        file_index += 1
        if bench_data.size <= 0 or cand_data.size != bench_data.size:
            print("FAILED! glu tensor empty or length mismatch.")
            return False
        equal_flags = np.isclose(
            cand_data, bench_data, rtol=eps, atol=0.0, equal_nan=True
        )
        bad_ids = [int(i) for i in np.where(~equal_flags)[0][:5]]
        if not bad_ids and bool(equal_flags.all()):
            print("PASSED!")
        else:
            print("FAILED!")
            for item_idx in bad_ids:
                print(
                    f"index: {item_idx}, output: {cand_data[item_idx]}, golden: {bench_data[item_idx]}"
                )
            has_failure = True
    return not has_failure


def get_file_lists(dtype):
    _ = dtype
    bench_paths = sorted(str(item) for item in GLU_BASE_PATH.glob("*golden*.bin"))
    cand_paths = sorted(str(item) for item in GLU_BASE_PATH.glob("*output*.bin"))
    return bench_paths, cand_paths


def process(d_type):
    bench_paths, cand_paths = get_file_lists(d_type)
    ok_flag = compare_data(bench_paths, cand_paths, d_type)
    if not ok_flag:
        return False
    return True


if __name__ == "__main__":
    if process(sys.argv[1]) is not True:
        raise SystemExit(1)
