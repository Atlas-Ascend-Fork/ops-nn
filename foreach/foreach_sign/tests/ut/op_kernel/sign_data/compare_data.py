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
import glob
import os
import re
import sys

import numpy as np

curr_dir = os.path.dirname(os.path.realpath(__file__))

DTYPE_MAP = {
    "float32": np.float32,
    "float16": np.float16,
    "bfloat16_t": np.uint16,
    "int32": np.int32,
    "int16": np.int16,
    "int8": np.int8,
    "int64": np.int64,
    "uint8": np.uint8,
}


def _dtype_of(path):
    m = re.match(r"([A-Za-z0-9_]+?)_(golden|output)_", os.path.basename(path))
    return m.group(1) if m else None


def _load(path, dtype_name):
    raw = np.fromfile(path, DTYPE_MAP[dtype_name])
    if dtype_name == "bfloat16_t":
        return (raw.astype(np.uint32) << 16).view(np.float32)
    return raw.astype(np.float64)


def compare_data():
    golden_files = sorted(glob.glob(os.path.join(curr_dir, "*_golden_*.bin")))
    if not golden_files:
        print("FAILED! no golden files found")
        return False
    data_same = True
    for gold in golden_files:
        dtype_name = _dtype_of(gold)
        out = gold.replace("_golden_", "_output_")
        if dtype_name not in DTYPE_MAP:
            print("FAILED! unknown dtype for %s" % os.path.basename(gold))
            data_same = False
            continue
        if not os.path.exists(out):
            print("FAILED! missing output file %s" % os.path.basename(out))
            data_same = False
            continue
        tmp_gold = _load(gold, dtype_name)
        tmp_out = _load(out, dtype_name)
        if tmp_gold.size != tmp_out.size:
            print(
                "FAILED! size mismatch %s: golden=%d, output=%d"
                % (os.path.basename(gold), tmp_gold.size, tmp_out.size)
            )
            data_same = False
            continue
        diff_res = np.isclose(tmp_out, tmp_gold, 1 / 1000, 1 / 1000, True)
        diff_idx = np.where(~diff_res)[0]
        if len(diff_idx) == 0:
            print("PASSED!")
        else:
            print("FAILED!")
            for idx in diff_idx[:5]:
                print(
                    "index: %d, output: %s, golden: %s"
                    % (idx, tmp_out[idx], tmp_gold[idx])
                )
            data_same = False
    return data_same


if __name__ == "__main__":
    sys.exit(0 if compare_data() else 1)
