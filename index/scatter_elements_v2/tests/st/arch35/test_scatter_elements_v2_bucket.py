# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
"""Run on a 950 with the desired OPP selected before importing torch_npu."""

import unittest

import torch
import torch_npu  # noqa: F401


class TestBucketScatterNone(unittest.TestCase):
    def setUp(self):
        self.previous = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(False)
        self.addCleanup(torch.use_deterministic_algorithms, self.previous)

    def check_case(self, n, dtype, *, offset=0, duplicates=False):
        idx_type = torch.int64 if dtype == torch.bfloat16 else torch.int32
        length = 1 << (n - 1).bit_length()
        positions = torch.arange(n)
        idx = ((positions * 17 + 11) % (length // 8 if duplicates else length)).to(
            idx_type
        )
        src = torch.empty(n + 3 + offset, dtype=dtype)
        # Duplicate writers agree on their value, so the oracle does not impose a last writer.
        src[offset : n + offset] = (
            (idx % 101 if duplicates else positions % 101) - 50
        ).to(dtype)
        src[n + offset :] = 123
        target = torch.full((length,), -99, dtype=dtype)
        expected = target.clone()
        expected[idx.long()] = src[offset : n + offset]
        # Slice on the device: .to() on an existing CPU view could silently realign it.
        device_src = src.npu()[offset:]
        if dtype == torch.bfloat16:
            self.assertEqual(device_src.data_ptr() % 4, 2 * (offset % 2))
        out = target.npu()
        out.scatter_(0, idx.npu(), device_src)
        self.assertTrue(torch.equal(out.cpu(), expected))

    def test_full_tile_and_tails(self):
        for dtype in (torch.bfloat16, torch.int8):
            for tail in (0, 1, 31, 32, 33, 63):
                with self.subTest(dtype=dtype, tail=tail):
                    self.check_case((1 << 18) + tail, dtype)
            self.check_case((1 << 18) + 1, dtype, duplicates=True)

    def test_unaligned_updates(self):
        self.check_case((1 << 18) + 31, torch.bfloat16, offset=1)

    def test_large_scatter_across_batches(self):
        # Odd output/chunk tails; more records than fit in the 32 MiB budget.
        n = (1 << 23) + 29
        size = (1 << 23) + 17
        positions = torch.arange(n, dtype=torch.int64)
        idx = (positions * 65537 + 7) % size
        # Leave one output bucket untouched except for its final element.
        idx[idx < 65535] = size - 1
        # No preceding batch can touch this address: dropping the final batch must fail.
        idx[-1] = 0
        for dtype in (torch.bfloat16, torch.float16, torch.int16):
            with self.subTest(dtype=dtype):
                values = (idx % 97).to(dtype)
                expected = torch.full((size,), -1, dtype=dtype)
                expected[idx] = values
                out = torch.full_like(expected, -1).npu()
                out.scatter_(-1, idx.npu(), values.npu())
                self.assertTrue(torch.equal(out.cpu(), expected))

    def test_large_sequential_with_exceptions(self):
        n = (1 << 23) + 37
        idx = torch.arange(n, dtype=torch.int64)
        idx[137], idx[193] = 193, 137
        values = (torch.arange(n) % 127).to(torch.bfloat16)
        expected = torch.empty_like(values)
        expected[idx] = values
        for offset in (0, 1):
            with self.subTest(offset=offset):
                out = torch.full((n + offset,), -1, dtype=torch.bfloat16).npu()[offset:]
                out.scatter_(0, idx.npu(), values.npu())
                self.assertTrue(torch.equal(out.cpu(), expected))

    def test_byte_bucket_key_boundary(self):
        n = (1 << 23) + 33
        pos = torch.arange(n, dtype=torch.int64)
        for buckets in (255, 256):
            with self.subTest(buckets=buckets):
                size = (buckets - 1) * 65536 + 17
                # Leave different buckets empty in adjacent chunks; hit the last partial bucket.
                idx = (pos * 17) % 65536 + ((pos // 8192) % (buckets - 1)) * 65536
                idx[::127] = size - 1
                src = (idx % 101).to(torch.bfloat16)
                for offset in (0, 1):
                    with self.subTest(offset=offset):
                        expected = torch.full((size + 2,), -1, dtype=torch.bfloat16)
                        backing = expected.npu()
                        out = backing[offset : offset + size]
                        inputs = []
                        for t in (idx, src):
                            view = torch.empty(n + offset, dtype=t.dtype, device="npu")[
                                offset:
                            ]
                            view.copy_(t)
                            inputs.append(view)
                        for t in (out, *inputs):
                            self.assertEqual(
                                t.data_ptr() % 32, offset * t.element_size()
                            )
                        expected[offset : offset + size][idx] = src
                        out.scatter_(0, *inputs)
                        self.assertTrue(torch.equal(backing.cpu(), expected))

    def test_sorted_payload_permutation(self):
        # Distinct destinations and input-dependent payloads expose lane permutations;
        # the tail also exercises a partial fourth group of 64 packed words.
        for tail in (1, 193):
            with self.subTest(tail=tail):
                n = (1 << 23) + tail
                positions = torch.arange(n, dtype=torch.int64)
                buckets, width = 193, 1 << 16
                idx = (positions % buckets) * width + positions // buckets
                values = ((positions * 17 + positions // 256) % 251).to(torch.bfloat16)
                expected = torch.full((buckets * width,), -1, dtype=values.dtype)
                output = expected.npu()
                expected[idx] = values
                output.scatter_(0, idx.npu(), values.npu())
                self.assertTrue(torch.equal(output.cpu(), expected))

    def test_int8_bucket_across_batches(self):
        width = 1 << 17
        size = 513 * width + 17
        n = (1 << 23) + 33
        step = torch.arange(n, dtype=torch.int32)
        idx = step % width + ((step // width) % 2) * (512 * width)
        idx[::8191] = size - 1
        idx[0] = width + 1
        idx[-1] = width
        src = ((idx % 256) - 128).to(torch.int8)
        expected = torch.full((size + 2,), 47, dtype=torch.int8)
        backing = expected.npu()
        expected[1 : size + 1][idx.long()] = src
        device_idx = torch.empty(n + 1, dtype=torch.int32, device="npu")[1:]
        device_src = torch.empty(n + 1, dtype=torch.int8, device="npu")[1:]
        device_idx.copy_(idx)
        device_src.copy_(src)
        backing[1 : size + 1].scatter_(0, device_idx, device_src)
        self.assertTrue(torch.equal(backing.cpu(), expected))

    def test_idx32_sorted_bucket_types(self):
        n = (1 << 23) + 41
        size = (1 << 23) + 17
        seq = torch.arange(n, dtype=torch.int32)
        idx = (seq * 17) % (size - 4) + 2
        idx[::53] = size - 1
        idx[0], idx[-1] = 0, 1
        for dtype in (
            torch.bfloat16,
            torch.float16,
            torch.int16,
            torch.uint8,
            torch.int8,
        ):
            with self.subTest(dtype=dtype):
                codes = idx % 256
                src = (codes - 128 if dtype == torch.int8 else codes).to(dtype)
                src[0], src[-1] = 1, 1
                expected = torch.zeros(size + 2, dtype=dtype)
                backing = expected.npu()
                expected[1:-1][idx.long()] = src
                di = torch.empty(n + 1, dtype=torch.int32, device="npu")[1:]
                ds = torch.empty(n + 1, dtype=dtype, device="npu")[1:]
                di.copy_(idx)
                ds.copy_(src)
                backing[1:-1].scatter_(0, di, ds)
                self.assertTrue(torch.equal(backing.cpu(), expected))

    def test_small_and_launch_boundaries(self):
        # Straddle small-shape and multi-core launch boundaries on the reference 56-core 950.
        for n in (8192, 8193, 56 * 1024 * 2 - 1, 56 * 1024 * 2, 56 * 1024 * 2 + 1):
            for dtype in (torch.bfloat16, torch.int8):
                with self.subTest(n=n, dtype=dtype):
                    self.check_case(n, dtype)

    def test_deterministic_and_scalar_fallback(self):
        n = 1 << 18
        idx = (torch.arange(n, dtype=torch.int64) + 7) % n
        src = (torch.arange(n) % 97).to(torch.bfloat16)
        torch.use_deterministic_algorithms(True)
        expected = torch.empty_like(src)
        expected[idx] = src
        value = torch.zeros_like(src).npu()
        value.scatter_(0, idx.npu(), src.npu())
        self.assertTrue(torch.equal(value.cpu(), expected))
        torch.use_deterministic_algorithms(False)
        value.scatter_(0, idx.npu(), 19.0)
        self.assertTrue(torch.equal(value.cpu(), torch.full_like(src, 19.0)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
