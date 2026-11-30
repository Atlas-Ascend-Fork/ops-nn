# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import argparse
import ast
import random
import struct
from pathlib import Path


FORMATS = {"float16": "e", "float32": "f"}


def parse_shape(shape_text):
    shape = ast.literal_eval(shape_text)
    if isinstance(shape, int):
        shape = (shape,)
    if (
        not isinstance(shape, tuple)
        or not shape
        or any(not isinstance(dim, int) or dim <= 0 for dim in shape)
    ):
        raise ValueError("shape must be a tuple of positive integers")
    return shape


def cast_value(value, dtype):
    fmt = "<" + FORMATS[dtype]
    return struct.unpack(fmt, struct.pack(fmt, value))[0]


def write_values(path, values, dtype):
    fmt = "<" + FORMATS[dtype]
    with path.open("wb") as output_file:
        for value in values:
            output_file.write(struct.pack(fmt, value))


def generate_data(shape, dtype_name, sigma, reduction):
    rng = random.Random(2026)
    data_count = 1
    for dim in shape:
        data_count *= dim
    predict = [
        cast_value(rng.uniform(-2.0, 2.0), dtype_name) for _ in range(data_count)
    ]
    label = [cast_value(rng.uniform(-2.0, 2.0), dtype_name) for _ in range(data_count)]
    predict[:4] = [cast_value(value, dtype_name) for value in (0.25, 1.5, -0.5, -1.5)]
    label[:4] = [cast_value(0.0, dtype_name)] * 4

    if reduction == "none":
        dout = [
            cast_value(rng.uniform(-1.0, 1.0), dtype_name) for _ in range(data_count)
        ]
        dout[:4] = [cast_value(value, dtype_name) for value in (1.0, -2.0, 0.5, 3.0)]
    else:
        dout = [cast_value(1.25, dtype_name)]

    golden = []
    for index, (predict_value, label_value) in enumerate(zip(predict, label)):
        diff = predict_value - label_value
        if abs(diff) < sigma:
            grad_value = diff / (sigma + 1e-6)
        else:
            grad_value = 1.0 if diff > 0 else -1.0
        grad_value *= dout[index] if reduction == "none" else dout[0]
        if reduction == "mean":
            grad_value /= data_count
        golden.append(cast_value(grad_value, dtype_name))

    data_dir = Path(__file__).resolve().parent
    prefix = dtype_name
    write_values(data_dir / f"{prefix}_input_t_predict.bin", predict, dtype_name)
    write_values(data_dir / f"{prefix}_input_t_label.bin", label, dtype_name)
    write_values(data_dir / f"{prefix}_input_t_dout.bin", dout, dtype_name)
    write_values(data_dir / f"{prefix}_golden_t_gradient.bin", golden, dtype_name)
    output_file = data_dir / f"{prefix}_output_t_gradient.bin"
    if output_file.exists():
        output_file.unlink()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("shape")
    parser.add_argument("dtype", choices=("float16", "float32"))
    parser.add_argument("sigma", type=float)
    parser.add_argument("reduction", choices=("none", "mean", "sum"))
    args = parser.parse_args()
    if args.sigma <= 0:
        parser.error("sigma must be positive")
    try:
        shape = parse_shape(args.shape)
    except (SyntaxError, ValueError) as exc:
        parser.error(str(exc))
    generate_data(shape, args.dtype, args.sigma, args.reduction)


if __name__ == "__main__":
    main()
