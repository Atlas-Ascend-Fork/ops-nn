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
import json
import os
import sys

import numpy as np
from bfloat16 import bfloat16


def _load(path, dtype):
    if not os.path.exists(path):
        return None
    if dtype == "bfloat16":
        return np.fromfile(path, bfloat16).astype(np.float32)
    return np.fromfile(path, dtype)


def _compare(
    name, out_path, golden_path, dtype, allow_missing=False, rtol=0.005, atol=0.005
):
    output = _load(out_path, dtype)
    golden = _load(golden_path, dtype)
    if golden is None:
        if allow_missing:
            return
        raise RuntimeError(f"{name} golden file missing: {golden_path}")
    if output is None:
        if allow_missing:
            return
        raise RuntimeError(f"{name} output file missing: {out_path}")
    if output.size != golden.size:
        raise RuntimeError(
            f"{name} element count mismatch: output={output.size}, golden={golden.size}"
        )
    if not np.allclose(output, golden, rtol=rtol, atol=atol, equal_nan=True):
        raise RuntimeError(f"{name} compare failed")


def _read_meta():
    if not os.path.exists("./golden_meta.json"):
        return {}
    with open("./golden_meta.json", encoding="utf-8") as f:
        return json.load(f)


def compare_data(y_dtype, mean_dtype=None):
    meta = _read_meta()
    mean_dtype = mean_dtype or meta.get("mean_dtype") or y_dtype
    # Inference kernels do not write running stats / save stats (the existing
    # UT only dumps y.bin), so allow missing non-y outputs only in inference
    # mode. Training mode requires every output file to be present.
    allow_missing = meta.get("training") is False

    _compare("y", "./y.bin", "./golden_y.bin", y_dtype)
    _compare(
        "running_mean",
        "./mean_out.bin",
        "./golden_running_mean.bin",
        mean_dtype,
        allow_missing=allow_missing,
    )
    _compare(
        "running_var",
        "./variance_out.bin",
        "./golden_running_var.bin",
        mean_dtype,
        allow_missing=allow_missing,
    )
    _compare(
        "save_mean",
        "./batch_mean.bin",
        "./golden_save_mean.bin",
        "float32",
        allow_missing=allow_missing,
    )
    _compare(
        "save_rstd",
        "./batch_rstd.bin",
        "./golden_save_rstd.bin",
        "float32",
        allow_missing=allow_missing,
    )


if __name__ == "__main__":
    compare_data(*sys.argv[1:])
