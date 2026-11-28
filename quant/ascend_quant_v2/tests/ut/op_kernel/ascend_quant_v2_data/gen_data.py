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
import sys
from pathlib import Path
import numpy as np


def _clean_bin_files():
    for bin_file in Path(".").glob("*.bin"):
        if bin_file.is_file():
            bin_file.unlink()


def gen_data_and_golden(dtype_x):
    np_dtype = np.dtype(dtype_x)
    _clean_bin_files()
    data_x = np.random.uniform(-2, 2, [10240, 1023]).astype(np_dtype)
    data_scale = np.random.uniform(-3, 2, [1023]).astype(np_dtype)
    data_offset = np.random.uniform(-3, 4, [1023]).astype(np_dtype)
    data_x.tofile("./x.bin")
    data_scale.tofile("./scale.bin")
    data_offset.tofile("./offset.bin")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python gen_data.py <dtype>", file=sys.stderr)
        sys.exit(1)
    gen_data_and_golden(sys.argv[1])
