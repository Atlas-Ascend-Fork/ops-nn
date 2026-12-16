# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Run on Ascend 950 with the OPP under test. Fixture construction uses only CPU tensors."""

import unittest

import torch


def full_bucket_fixture(buckets, tail, dtype, index_dtype):
    width = (1 << 17) if dtype == torch.uint8 else (1 << 16)
    size = buckets * width
    rows = (1 << 23) // buckets
    # Construct the golden output in destination order, then permute only the inputs.
    # In particular, lane i and lane i+256 must not have interchangeable payloads.
    row = torch.arange(rows, dtype=torch.int32)[:, None]
    bucket = torch.arange(buckets, dtype=torch.int32)
    grid = ((row * 17 + bucket * 7 + (bucket // 256) * 47) % 241 + 1).to(dtype)
    expected = torch.zeros((buckets, width), dtype=dtype)
    expected[:, 1 : rows + 1] = grid.T
    order = ((bucket * 727 + 139) % buckets).long()
    idx = ((bucket[order] * width) + row + 1).reshape(-1).to(index_dtype)
    src = grid.index_select(1, order).reshape(-1)

    # Tail-only destinations: a missed last vector (or its fourth group of 64 lanes)
    # cannot be hidden by any writer in an earlier batch.
    t = torch.arange(tail, dtype=torch.int32)
    tail_bucket = (t * 727 + 139) % buckets
    tail_idx = (tail_bucket * width + (width - 1 - t)).to(index_dtype)
    tail_src = (t + 1).to(dtype)
    if tail > 1:
        # Hit both sides of the 255/256 boundary, including a same-value duplicate.
        boundary = 256 * width if buckets > 256 else width
        tail_idx[:3] = torch.tensor(
            [boundary - 1, boundary, boundary], dtype=index_dtype
        )
        tail_src[:3] = torch.tensor([251, 252, 252], dtype=dtype)
    tail_idx[-1], tail_src[-1] = size - 1, 253
    expected = expected.flatten()
    expected[tail_idx.long()] = tail_src
    return torch.cat((idx, tail_idx)), torch.cat((src, tail_src)), expected


class TestWideBucketScatter(unittest.TestCase):
    def test_all_valid_buckets(self):
        import torch_npu  # noqa: F401

        previous = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(False)
        self.addCleanup(torch.use_deterministic_algorithms, previous)
        for buckets, tail, dtype, index_dtype in (
            (256, 1, torch.int16, torch.int64),
            (512, 193, torch.int16, torch.int32),
            (1024, 193, torch.uint8, torch.int32),
        ):
            with self.subTest(buckets=buckets, tail=tail):
                idx, src, expected = full_bucket_fixture(
                    buckets, tail, dtype, index_dtype
                )
                # Guard both sides of the unaligned output, not just the updated addresses.
                backing = torch.full(
                    (expected.numel() + 2,), 254, dtype=dtype, device="npu"
                )
                out = backing[1:-1]
                out.zero_()
                out.scatter_(0, idx.npu(), src.npu())
                result = backing.cpu()
                self.assertEqual((result[0].item(), result[-1].item()), (254, 254))
                self.assertTrue(torch.equal(result[1:-1], expected))


if __name__ == "__main__":
    unittest.main(verbosity=2)
