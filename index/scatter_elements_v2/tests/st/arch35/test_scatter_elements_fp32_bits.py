# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Bit-exact public scatter-none ST; the oracle never does floating-point arithmetic."""

import unittest

import torch


def fixture(size, count, index_dtype):
    # Positive/negative zero, distinct signed quiet and signaling NaNs, subnormals,
    # infinities, and ordinary values. Use signed integer storage, even in the oracle.
    words = [
        0,
        0x80000000,
        0x7FC01234,
        0xFFC05678,
        0x7F800001,
        0xFF800042,
        1,
        0x80000001,
        0x7F800000,
        0xFF800000,
        0x3F800001,
        0xBF000003,
    ]
    palette = torch.tensor(
        [w if w < 2**31 else w - 2**32 for w in words], dtype=torch.int32
    )
    lane = torch.arange(count, dtype=torch.int32)
    # Leave the middle third untouched. All duplicate writers to a destination agree.
    side = size // 3 - 32
    idx = (lane * 17 % side) + 16 + ((lane // 8191) % 2) * (size - side - 32)
    idx[::127] = 16
    # Reserved destinations for the last partial vector. No earlier writer can hide a lost tail.
    tail = min(13, count)
    idx[-tail:] = torch.arange(size - tail, size, dtype=idx.dtype)
    src = palette[idx.long() % len(words)]
    src[-tail:] = palette[torch.arange(tail) % len(words)]
    x = torch.full((size,), 0x41234567, dtype=torch.int32)
    x[::5] = -2147483648
    x[1::5] = 0x7FC0ABCD
    expected = x.clone()
    expected[idx.long()] = src
    src = torch.cat((src, torch.full((3,), 0x76543210, dtype=src.dtype)))
    return x.view(torch.float32), idx.to(index_dtype), src.view(torch.float32), expected


class TestScatterFp32Bits(unittest.TestCase):
    def check(self, size, count, det):
        import torch_npu  # noqa: F401

        previous = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        self.addCleanup(
            torch.use_deterministic_algorithms, previous, warn_only=warn_only
        )
        torch.use_deterministic_algorithms(det)
        for dt in (torch.int32, torch.int64):
            with self.subTest(index_dtype=dt):
                base, idx, src, expected = fixture(size, count, dt)
                backing = torch.full((size + 2,), 0x12345678, dtype=torch.int32).npu()
                out = backing[1:-1].view(torch.float32)
                out.copy_(base)
                out.scatter_(-1, idx.npu(), src.npu())
                result = backing.cpu()
                self.assertEqual(
                    (result[0].item(), result[-1].item()), (0x12345678,) * 2
                )
                self.assertTrue(
                    torch.equal(result[1:-1], expected),
                    "FP32 payload or untouched bits changed",
                )

    def test_sparse_duplicates_and_multibatch_tail(self):
        self.check(18_821_439, 18_821_432, False)

    def test_small_fallback(self):
        self.check(257, 193, False)

    def test_deterministic_fallback(self):
        self.check(5_000_007, 5_000_001, True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
