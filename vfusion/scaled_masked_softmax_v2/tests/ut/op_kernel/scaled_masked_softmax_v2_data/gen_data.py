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
import numpy as np
import torch


def cast_for_file(values, dtype):
    array = np.asarray(values)
    if dtype == "bfloat16":
        bits = torch.from_numpy(np.ascontiguousarray(array, dtype=np.float64)).to(
            torch.bfloat16
        )
        return bits.contiguous().view(torch.int16).numpy()
    if dtype == "half":
        return array.astype(np.float16)
    return array.astype(np.float32)


def write_file(inputs):
    for input_name in inputs:
        inputs[input_name].tofile("./input_" + input_name + ".bin")


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


if __name__ == "__main__":
    N = int(sys.argv[1])
    C = int(sys.argv[2])
    H = int(sys.argv[3])
    W = int(sys.argv[4])
    maskN = int(sys.argv[5])
    maskC = int(sys.argv[6])
    dtype = sys.argv[7]

    setup_seed(20)
    x = cast_for_file(np.random.randn(N, C, H, W), dtype)
    mask = (np.random.randn(maskN, maskC, H, W)).astype(np.bool_)

    inputs_npu = {"x": x, "mask": mask}
    write_file(inputs_npu)
