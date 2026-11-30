# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import argparse
import math
import struct
import sys
from pathlib import Path


FORMATS = {"float16": "e", "float32": "f"}


def read_values(path, dtype_name):
    data = path.read_bytes()
    fmt = "<" + FORMATS[dtype_name]
    item_size = struct.calcsize(fmt)
    if not data or len(data) % item_size:
        return []
    return [value[0] for value in struct.iter_unpack(fmt, data)]


def compare_data(dtype_name):
    data_dir = Path(__file__).resolve().parent
    golden_path = data_dir / f"{dtype_name}_golden_t_gradient.bin"
    output_path = data_dir / f"{dtype_name}_output_t_gradient.bin"
    if not golden_path.is_file() or not output_path.is_file():
        missing_path = golden_path if not golden_path.is_file() else output_path
        print(f"FAILED! missing file: {missing_path}")
        return False

    golden = read_values(golden_path, dtype_name)
    output = read_values(output_path, dtype_name)
    if not golden or len(output) != len(golden):
        print(
            f"FAILED! element count mismatch: golden={len(golden)}, "
            f"output={len(output)}"
        )
        return False

    rtol, atol = (1e-3, 1e-3) if dtype_name == "float16" else (1e-5, 1e-6)
    for index, (actual, expected) in enumerate(zip(output, golden)):
        if not math.isfinite(actual) or not math.isclose(
            actual, expected, rel_tol=rtol, abs_tol=atol
        ):
            print(f"FAILED! index={index}, golden={expected}, output={actual}")
            return False

    print("PASSED!")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dtype", choices=("float16", "float32"))
    args = parser.parse_args()
    sys.exit(0 if compare_data(args.dtype) else 1)


if __name__ == "__main__":
    main()
