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

GELU_MUL_DIR = os.path.dirname(os.path.realpath(__file__))


def _report_gelu_mul_diff(real_tensor, ref_tensor, diff_mask):
    diff_rows = np.where(~diff_mask)[0]
    if diff_rows.size == 0:
        print("PASSED!")
        return True
    print("FAILED!")
    preview_limit = min(5, int(diff_rows.size))
    for k in range(preview_limit):
        row_id = int(diff_rows[k])
        print(
            f"index: {row_id}, output: {real_tensor[row_id]}, golden: {ref_tensor[row_id]}"
        )
    return False


def compare_data(golden_file_lists, output_file_lists, d_type):
    if not output_file_lists or len(golden_file_lists) != len(output_file_lists):
        print("FAILED! gelu_mul golden/output file list invalid.")
        return False

    scalar_type = np.float32
    rtol = 1e-2
    if d_type == "float16":
        scalar_type = np.float16
    elif d_type == "float32":
        rtol = 1e-4

    verdict = True
    for ref_bin, real_bin in zip(golden_file_lists, output_file_lists):
        real_tensor = np.fromfile(real_bin, scalar_type)
        ref_tensor = np.fromfile(ref_bin, scalar_type)
        if ref_tensor.size == 0 or real_tensor.size != ref_tensor.size:
            print(
                f"FAILED! gelu_mul length mismatch: {real_tensor.size} != {ref_tensor.size}"
            )
            return False
        # 比对实测输出与金标数据，修复原脚本将金标与自身比对的笔误
        matched_mask = np.isclose(real_tensor, ref_tensor, rtol, 0, True)
        if not _report_gelu_mul_diff(real_tensor, ref_tensor, matched_mask):
            verdict = False
    return verdict


def get_file_lists(dtype):
    _ = dtype
    ref_bins = sorted(glob.glob(GELU_MUL_DIR + "/*golden*.bin"))
    real_bins = sorted(glob.glob(GELU_MUL_DIR + "/*output*.bin"))
    return ref_bins, real_bins


def process(d_type):
    ref_bins, real_bins = get_file_lists(d_type)
    return compare_data(ref_bins, real_bins, d_type)


if __name__ == "__main__":
    sys.exit(0 if process(sys.argv[1]) else 1)
