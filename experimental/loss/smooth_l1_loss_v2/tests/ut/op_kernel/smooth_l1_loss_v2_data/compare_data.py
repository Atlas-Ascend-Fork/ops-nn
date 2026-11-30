# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import argparse
import math
import struct
from pathlib import Path


FORMATS = {"float16": "e", "float32": "f"}


def read_values(path, dtype):
    if not path.is_file():
        raise FileNotFoundError(f"required data file is missing: {path.name}")
    item_size = struct.calcsize("<" + FORMATS[dtype])
    contents = path.read_bytes()
    if len(contents) % item_size != 0:
        raise ValueError(f"file size is not aligned to {item_size} bytes: {path.name}")
    return [item[0] for item in struct.iter_unpack("<" + FORMATS[dtype], contents)]


def compare_data(dtype):
    data_dir = Path(__file__).resolve().parent
    predict = read_values(data_dir / f"{dtype}_input_t_predict.bin", dtype)
    label = read_values(data_dir / f"{dtype}_input_t_label.bin", dtype)
    golden = read_values(data_dir / f"{dtype}_golden_t_loss.bin", dtype)
    output = read_values(data_dir / f"{dtype}_output_t_loss.bin", dtype)
    if not predict or len(predict) != len(label):
        print(f"input count mismatch: predict={len(predict)}, label={len(label)}")
        return 1
    if len(golden) != len(predict) or len(output) != len(predict):
        print(
            f"element count mismatch: input={len(predict)}, "
            f"golden={len(golden)}, output={len(output)}"
        )
        return 1

    relative_tolerance = 1e-2 if dtype == "float16" else 1e-5
    absolute_tolerance = 2e-3 if dtype == "float16" else 1e-6
    for index, (expected, actual) in enumerate(zip(golden, output)):
        if not math.isclose(
            actual, expected, rel_tol=relative_tolerance, abs_tol=absolute_tolerance
        ):
            print(f"mismatch at {index}: expected {expected}, got {actual}")
            return 1
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dtype", choices=tuple(FORMATS))
    args = parser.parse_args()
    try:
        return compare_data(args.dtype)
    except (OSError, ValueError) as exc:
        print(exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
