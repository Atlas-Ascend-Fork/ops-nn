#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""Bitwise device checks for scalar repeats. Run with the custom OPP loaded."""

import torch
import torch_npu  # noqa: F401


def check_dtype(dtype):
    bits = torch.int16 if dtype == torch.bfloat16 else torch.int32
    limits = torch.iinfo(bits)
    generator = torch.Generator().manual_seed(8291)
    count = 0

    def make(*shape):
        # Include NaN payloads, subnormals and signed zero in the input domain.
        return torch.randint(
            limits.min, limits.max + 1, shape, generator=generator, dtype=bits
        ).view(dtype)

    def check(x, repeats, axis):
        nonlocal count
        actual = torch.repeat_interleave(x.to("npu"), repeats, dim=axis).cpu()
        expected = torch.repeat_interleave(x, repeats, dim=axis)
        if not torch.equal(actual.view(bits), expected.view(bits)):
            raise AssertionError((dtype, x.shape, x.stride(), repeats, axis))
        count += 1

    for repeats in (2, 3, 4):
        for length in (
            1,
            31,
            63,
            64,
            65,
            127,
            128,
            129,
            255,
            256,
            257,
            511,
            512,
            513,
            1023,
            1024,
            1025,
            4095,
            4096,
            4097,
            8193,
            57345,
            140023,
            785435,
            1654321,
        ):
            check(make(length), repeats, -1)
        for rows, width in (
            (2, 17),
            (33, 21),
            (16, 128),
            (32, 128),
            (32, 256),
            (64, 256),
            (48, 64),
            (256, 16),
            (48, 32),
            (128, 128),
            (56, 1024),
            (3, 2231),
            (16, 8192),
            (8, 65536),
            (7, 69124),
            (73, 9047),
            (2, 244117),
            (6, 65597),
            (100000, 33),
            (23456, 128),
            (99, 320),
        ):
            check(make(rows, width), repeats, 0)

    for repeats in (2, 3, 4, 6, 8, 9):
        for width in (
            16,
            17,
            31,
            32,
            33,
            64,
            96,
            128,
            192,
            256,
            320,
            512,
            1024,
            1025,
            1344,
            2048,
            2688,
            2816,
            4096,
            8192,
            16384,
            65536,
        ):
            check(make(1, width), repeats, 0)

    for rows, width in (
        (1, 65536),
        (8, 65536),
        (7, 66048),
        (16, 8192),
        (17, 8192),
        (8, 90001),
        (56, 1301),
        (57, 2049),
        (65, 65536),
    ):
        check(make(rows, width), 4, 0)

    for rank in range(2, 9):
        for axis in range(-rank, 0):
            check(make(*([2] * (rank - 2) + [7, 37])), 3, axis)

    for time in (127, 128, 129, 223, 224, 225, 789, 2001):
        for heads in (1, 3, 16):
            check(make(heads, 128, time).permute(2, 0, 1).unsqueeze(0), 3, -2)
    print(f"{dtype} passed {count} bitwise comparisons")


if __name__ == "__main__":
    torch.set_num_threads(2)
    for data_type in (torch.bfloat16, torch.float32):
        check_dtype(data_type)
