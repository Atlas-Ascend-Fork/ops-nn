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
import fnmatch
import os
import sys

import numpy as np

FATRELU_MUL_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_RTOL = 1 / 100
FP32_RTOL = 1 / 10000


def _read_fatrelu_arrays(gold_item, out_item, data_kind):
    arr_out = np.fromfile(out_item, data_kind)
    arr_gold = np.fromfile(gold_item, data_kind)
    valid_len = arr_gold.size > 0 and arr_out.size == arr_gold.size
    return valid_len, arr_out, arr_gold


def compare_data(golden_file_lists, output_file_lists, d_type):
    if len(golden_file_lists) == 0 or len(output_file_lists) != len(golden_file_lists):
        print("FAILED! fatrelu_mul missing golden/output files.")
        return False

    data_kind = np.float16 if d_type == "float16" else np.float32
    threshold = FP32_RTOL if d_type == "float32" else DEFAULT_RTOL
    all_passed = True

    pair_iter = iter(zip(golden_file_lists, output_file_lists))
    for gold_item, out_item in pair_iter:
        valid_len, arr_out, arr_gold = _read_fatrelu_arrays(
            gold_item, out_item, data_kind
        )
        if not valid_len:
            print("FAILED! fatrelu_mul array size check failed.")
            return False
        unequal_locs = (~np.isclose(arr_out, arr_gold, threshold, 0, True)).nonzero()[0]
        if len(unequal_locs) > 0:
            print("FAILED!")
            for loc in unequal_locs[:5]:
                print(
                    "index: %d, output: %s, golden: %s"
                    % (int(loc), arr_out[loc], arr_gold[loc])
                )
            all_passed = False
        else:
            print("PASSED!")
    return all_passed


def get_file_lists(dtype):
    _ = dtype
    entries = sorted(os.listdir(FATRELU_MUL_ROOT))
    golds = [
        os.path.join(FATRELU_MUL_ROOT, name)
        for name in entries
        if fnmatch.fnmatch(name, "*golden*.bin")
    ]
    outs = [
        os.path.join(FATRELU_MUL_ROOT, name)
        for name in entries
        if fnmatch.fnmatch(name, "*output*.bin")
    ]
    return golds, outs


def process(d_type):
    golds, outs = get_file_lists(d_type)
    return compare_data(golds, outs, d_type)


def _main():
    if not process(sys.argv[1]):
        sys.exit(1)


if __name__ == "__main__":
    _main()
