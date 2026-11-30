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
import ast
import math
import random
import struct
from pathlib import Path


FORMATS = {"float16": "e", "float32": "f"}


def parse_shape(text):
    shape = ast.literal_eval(text)
    if isinstance(shape, int):
        shape = (shape,)
    if (
        not isinstance(shape, tuple)
        or not shape
        or any(
            not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0
            for dim in shape
        )
    ):
        raise ValueError("shape must contain positive integers")
    return shape


def cast_value(value, dtype):
    fmt = "<" + FORMATS[dtype]
    return struct.unpack(fmt, struct.pack(fmt, value))[0]


def write_values(path, values, dtype):
    fmt = "<" + FORMATS[dtype]
    with path.open("wb") as output_file:
        for value in values:
            output_file.write(struct.pack(fmt, value))


def generate_data(shape, dtype, sigma):
    data_count = math.prod(shape)
    rng = random.Random(2026)
    predict = [cast_value(rng.uniform(-2.0, 2.0), dtype) for _ in range(data_count)]
    label = [cast_value(rng.uniform(-2.0, 2.0), dtype) for _ in range(data_count)]
    boundary_values = (0.0, 0.5 * sigma, 2.0 * sigma, -2.0 * sigma, sigma, -sigma)
    for index, value in enumerate(boundary_values[:data_count]):
        predict[index] = cast_value(value, dtype)
        label[index] = cast_value(0.0, dtype)

    golden = []
    for predict_value, label_value in zip(predict, label):
        absolute_diff = abs(predict_value - label_value)
        quadratic_diff = min(absolute_diff, sigma)
        linear_diff = absolute_diff - quadratic_diff
        loss = quadratic_diff * quadratic_diff * (0.5 / sigma) + linear_diff
        golden.append(cast_value(loss, dtype))

    data_dir = Path(__file__).resolve().parent
    write_values(data_dir / f"{dtype}_input_t_predict.bin", predict, dtype)
    write_values(data_dir / f"{dtype}_input_t_label.bin", label, dtype)
    write_values(data_dir / f"{dtype}_golden_t_loss.bin", golden, dtype)
    output_path = data_dir / f"{dtype}_output_t_loss.bin"
    if output_path.exists():
        output_path.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("shape")
    parser.add_argument("dtype", choices=tuple(FORMATS))
    parser.add_argument("sigma", type=float)
    args = parser.parse_args()
    if not math.isfinite(args.sigma) or args.sigma <= 0:
        parser.error("sigma must be a positive finite number")
    try:
        shape = parse_shape(args.shape)
    except (SyntaxError, ValueError) as exc:
        parser.error(str(exc))
    generate_data(shape, args.dtype, args.sigma)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
