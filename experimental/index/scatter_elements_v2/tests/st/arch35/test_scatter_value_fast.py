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
"""Bitwise checks for dense scalar scatter and the view/subset fallbacks."""

import torch
import torch_npu  # noqa: F401


def check_scatter(x, dim, index, value):
    expected = x.cpu().clone().scatter_(dim, index.cpu(), value)
    result = x.scatter_(dim, index, value)
    assert result.data_ptr() == x.data_ptr()
    assert torch.equal(
        result.cpu().contiguous().view(torch.uint8),
        expected.contiguous().view(torch.uint8),
    ), (x.shape, dim, index.shape, value)


def test_scatter_reduce_mul_packed_repeated_indices():
    """Exercise packed CAS lanes at nonzero positions across 32-bit words."""
    index_cpu = torch.tensor(
        [[0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 7, 7, 9, 9]], dtype=torch.int64
    )
    updates_cpu = torch.tensor(
        [[2, 3, 2, 4, 2, 5, 2, 6, 2, 7, 2, 8, 2, 9, 2, 10]], dtype=torch.int64
    )
    for dtype in (torch.int8, torch.uint8, torch.int16):
        x_cpu = torch.ones((1, 10), dtype=dtype)
        x_cpu[0, 6] = 11
        x_cpu[0, 8] = 13
        expected = x_cpu.scatter_reduce(
            1, index_cpu, updates_cpu.to(dtype), reduce="prod", include_self=True
        )
        result = x_cpu.npu().scatter_reduce(
            1,
            index_cpu.npu(),
            updates_cpu.to(dtype).npu(),
            reduce="prod",
            include_self=True,
        )
        assert torch.equal(result.cpu(), expected), (dtype, result.cpu(), expected)


def test_scatter_value():
    rng = torch.Generator().manual_seed(23)
    for dtype in (torch.bfloat16, torch.float32):
        for rank in range(1, 9):
            for axis in range(rank):
                shape = [3] * rank
                shape[axis] = 19
                x = torch.randn(shape, dtype=dtype, generator=rng).npu()
                # Independent permutations exercise row and inner-stride addressing.
                index = (
                    torch.rand(shape, generator=rng)
                    .argsort(axis)
                    .narrow(axis, 0, 5)
                    .contiguous()
                )
                check_scatter(x, axis - rank, index.npu(), -2.375)

        x = torch.zeros((1,), dtype=dtype, device="npu")
        index = torch.zeros((1,), dtype=torch.int64, device="npu")
        for value in (1, 0, -0.0, -1.625, 1.1, float("inf"), 1.0, 0.0):
            check_scatter(x, 0, index, value)

        # Last-axis tiles, vector tails, repeated indices and larger SIMT grids.
        for rows, width, k in [
            (1, 1, 1),
            (7169, 1, 1),
            (8193, 1, 3),
            (458753, 1, 1),
            (51, 65, 5),
            (127, 32, 3),
            (257, 64, 4),
            (97, 19, 64),
            (11, 4096, 64),
            (11, 4097, 65),
            (4097, 67, 16),
            (53, 131, 33),
        ]:
            x = torch.randn((rows, width), dtype=dtype, generator=rng).npu()
            index = torch.randint(width, (rows, k), generator=rng).npu()
            check_scatter(x, 1, index, -0.0)
            check_scatter(x, 1, index, 0.625)

        # Column stripes use different DMA strides for indices and output.
        for width, inner, k in [
            (64, 128, 16),
            (15, 96, 3),
            (129, 64, 7),
            (17, 127, 31),
        ]:
            x = torch.randn((width, inner), dtype=dtype, generator=rng).npu()
            index = torch.randint(width, (k, inner), generator=rng).npu()
            check_scatter(x, 0, index, -2.375)
            check_scatter(x, 0, index, 0.0)

        # Tensor updates must still use the supplied values.
        x = torch.randn((31, 23), dtype=dtype, generator=rng)
        index = torch.rand(x.shape, generator=rng).argsort(1)[:, :7].contiguous()
        src = torch.randn(index.shape, dtype=dtype, generator=rng)
        assert torch.equal(
            x.npu().scatter_(1, index.npu(), src.npu()).cpu(), x.scatter(1, index, src)
        )

        x = torch.randn((13, 17), dtype=dtype, generator=rng).npu()
        index = torch.randint(17, (7, 3), generator=rng).npu()
        check_scatter(x, 1, index, 3.5)
        check_scatter(x[1:8], 1, index, -1.5)
        check_scatter(x[::2], 1, index, 2.0)
        check_scatter(x, 1, index[:0], 9.0)


if __name__ == "__main__":
    test_scatter_value()
    test_scatter_reduce_mul_packed_repeated_indices()
    print("Scalar scatter bitwise checks passed")
