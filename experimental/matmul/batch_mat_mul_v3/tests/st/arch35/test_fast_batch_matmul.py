# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Exercise the Ascend 950 BMM dispatch with a custom OPP on the visible device."""

import unittest

import torch
import torch_npu  # noqa: F401


class TestFastBatchMatmul(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(734)

    def sample(self, shape, dtype=torch.float32):
        return torch.rand(shape, dtype=dtype, generator=self.rng) - 0.5

    def check_product(self, a, b):
        expected = torch.matmul(a.cpu().float(), b.cpu().float()).to(a.dtype)
        actual = torch.matmul(a, b).cpu()
        tol = 1e-4 if a.dtype == torch.float32 else 1e-2
        torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)

    def test_left_pitch_and_offset(self):
        # Reuse logical sizes with different pitches to catch stale cached tiling.
        for transpose in (False, True):
            for rank in (3, 4):
                for pitch, offset in ((8192 + 32, 16), (65536, 0), (8192 + 48, 7)):
                    with self.subTest(transpose=transpose, rank=rank, pitch=pitch):
                        backing = torch.full((32, pitch), float("nan"))
                        backing[:, offset : offset + 8192] = self.sample((32, 8192))
                        a = backing.npu()[:, offset : offset + 8192].view(32, 64, 128)
                        if transpose:
                            a = a.transpose(-1, -2)
                        b = self.sample((32, a.size(-1), 128)).npu()
                        if rank == 4:
                            a, b = a.unsqueeze(0), b.unsqueeze(0)
                        self.check_product(a, b)

    def test_panels_and_tail(self):
        for dtype in (torch.float32, torch.bfloat16):
            for batch, m, k, n in (
                (2, 16, 16, 16),
                (28, 64, 32, 48),
                (29, 112, 80, 64),
                (29, 128, 80, 128),
                (30, 128, 96, 128),
                (31, 128, 112, 128),
                (32, 128, 64, 128),
                (32, 128, 128, 128),
                (32, 64, 128, 128),
                (33, 128, 64, 128),
                (48, 64, 128, 128),
                (57, 80, 80, 96),
                (35, 48, 112, 128),
                (36, 128, 64, 64),
                (42, 64, 128, 64),
                (43, 64, 128, 64),
                (49, 64, 64, 128),
                (50, 64, 64, 128),
                (85, 128, 128, 128),
            ):
                for ta, tb in (
                    (False, False),
                    (False, True),
                    (True, False),
                    (True, True),
                ):
                    with self.subTest(dtype=dtype, batch=batch, ta=ta, tb=tb):
                        a = self.sample(
                            (batch, k, m) if ta else (batch, m, k), dtype
                        ).npu()
                        b = self.sample(
                            (batch, n, k) if tb else (batch, k, n), dtype
                        ).npu()
                        self.check_product(a.mT if ta else a, b.mT if tb else b)

    def test_single_panel_reuse(self):
        # On 28 cores, the fifth and ninth waves wrap the four L1 slots.
        for batch in (111, 112, 113, 224, 225):
            for ta, tb in ((False, True), (True, False)):
                with self.subTest(batch=batch, ta=ta, tb=tb):
                    a = self.sample(
                        (batch, 128, 48) if ta else (batch, 48, 128), torch.bfloat16
                    ).npu()
                    b = self.sample(
                        (batch, 96, 128) if tb else (batch, 128, 96), torch.bfloat16
                    ).npu()
                    self.check_product(a.mT if ta else a, b.mT if tb else b)

    def test_dense_batch_limit(self):
        # Include the rank-five transposed-B product with 6,096 dense matrices.
        for prefix in ((256,), (257,), (1, 48, 127)):
            with self.subTest(prefix=prefix):
                a = self.sample((*prefix, 64, 128)).npu()
                b = self.sample((*prefix, 64, 128)).npu()
                self.check_product(a, b.mT)

        # A gap between matrices keeps this product eligible above the dense limit.
        a = self.sample((257, 65, 128)).npu()[:, :64, :]
        self.check_product(a, self.sample((257, 128, 64)).npu())

    def test_output_grid_and_fallbacks(self):
        for dtype in (torch.float32, torch.bfloat16):
            # Cross both batch boundaries and exercise grids with unequal row and column counts.
            for batch, m, n in (
                (1, 256, 256),
                (2, 256, 256),
                (3, 384, 512),
                (8, 512, 512),
                (16, 512, 384),
                (17, 512, 384),
            ):
                with self.subTest(dtype=dtype, batch=batch, m=m, n=n):
                    a = self.sample((batch, m, 128), dtype).npu()
                    b = self.sample((batch, 128, n), dtype).npu()
                    self.check_product(a, b)
            with self.subTest(dtype=dtype):
                a = self.sample((2, 4, 512, 128), dtype).npu()
                b = self.sample((2, 4, 128, 512), dtype).npu()
                self.check_product(a, b)
                self.check_product(a, a.mT)
                self.check_product(b.mT, b)
                self.check_product(a[..., :496, :].contiguous(), b)
                self.check_product(a, b[..., :496].contiguous())
                self.check_product(
                    a[..., :112].contiguous(), b[..., :112, :].contiguous()
                )

    def test_single_wave_boundary(self):
        for dtype in (torch.float32, torch.bfloat16):
            for batch in (27, 28, 29):
                for m, k, n in ((128, 64, 128), (128, 80, 128), (64, 128, 64)):
                    with self.subTest(dtype=dtype, batch=batch, m=m, k=k, n=n):
                        a = self.sample((batch, m, k), dtype).npu()
                        b = self.sample((batch, n, k), dtype).npu()
                        self.check_product(a, b.mT)

    def test_supported_ranks(self):
        for dtype in (torch.float32, torch.bfloat16):
            for rank in range(1, 7):
                prefix = (2,) * (rank - 2)
                a = self.sample((*prefix, 32, 64) if rank > 1 else (64,), dtype)
                b = self.sample((*prefix, 64, 48) if rank > 1 else (64,), dtype)
                self.check_product(a.npu(), b.npu())

    def test_vector_fallbacks(self):
        v = self.sample((64,)).npu()
        for a, b in (
            (v, v),
            (v, self.sample((64, 32)).npu()),
            (self.sample((32, 64)).npu(), v),
            (v, self.sample((2, 64, 32)).npu()),
            (self.sample((2, 32, 64)).npu(), v),
        ):
            self.check_product(a, b)

    def test_padded_panels(self):
        for dtype in (torch.float32, torch.bfloat16):
            for batch, m, k, n in (
                (7, 37, 65, 137),
                (7, 64, 96, 160),
                (2, 16, 64, 129),
                (8, 37, 65, 137),
                (14, 63, 95, 159),
                (15, 64, 96, 160),
                (28, 64, 96, 160),
                (2, 17, 81, 157),
                (28, 63, 95, 159),
                (29, 37, 65, 137),
                (8, 64, 97, 160),
            ):
                with self.subTest(dtype=dtype, batch=batch, m=m, k=k, n=n):
                    self.check_product(
                        self.sample((batch, m, k), dtype).npu(),
                        self.sample((batch, k, n), dtype).npu(),
                    )

    def test_flat_storage_and_leading_singleton(self):
        for transpose in (True, False):
            pitch = 16384
            a = (
                self.sample((48 * pitch,))
                .npu()
                .as_strided((1, 48, 64, 128), (48 * pitch, pitch, 128, 1), 13)
            )
            a = a.mT if transpose else a
            self.check_product(a, self.sample((1, 48, a.size(-1), 128)).npu())

    def test_decode_and_fallbacks(self):
        for dtype in (torch.float32, torch.bfloat16):
            for batch, k, n in (
                (27, 128, 512),
                (28, 128, 256),
                (31, 128, 384),
                (32, 128, 512),
                (56, 128, 512),
                (57, 128, 512),
                (32, 128, 320),
                (32, 112, 512),
            ):
                with self.subTest(dtype=dtype, batch=batch, k=k, n=n):
                    a = self.sample((batch, 1, k), dtype).npu()
                    b = self.sample((batch, k, n), dtype).npu()
                    self.check_product(a, b)
            self.check_product(
                self.sample((2, 16, 1, 128), dtype).npu(),
                self.sample((2, 16, 512, 128), dtype).npu().mT,
            )
            self.check_product(
                self.sample((2, 1, 32, 64), dtype).npu(),
                self.sample((1, 3, 64, 32), dtype).npu(),
            )
            self.check_product(
                self.sample((3, 32, 128), dtype).npu()[:, :, ::2],
                self.sample((3, 64, 64), dtype).npu(),
            )


if __name__ == "__main__":
    unittest.main()
