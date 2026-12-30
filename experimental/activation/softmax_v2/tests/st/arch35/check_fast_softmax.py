# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""Run with the installed custom OPP and one visible Ascend 950 device."""

import torch
import torch_npu  # noqa: F401


def cases(dtype):
    widths = (
        1,
        3,
        8,
        16,
        17,
        19,
        31,
        32,
        33,
        63,
        64,
        65,
        93,
        127,
        128,
        129,
        137,
        159,
        191,
        192,
        193,
        255,
        256,
        257,
        319,
        320,
        384,
        448,
        511,
        512,
        513,
        768,
        1023,
        1024,
        1025,
        2047,
        2048,
        2049,
        4095,
        4096,
        4097,
        8191,
        8192,
        8193,
        12017,
        16383,
        16384,
        16385,
    )
    for width in widths:
        rows = (1, 2, 5, 7, 8, 9, 32, 56, 57, 128) if width <= 512 else (1, 8, 56, 57)
        for n in rows:
            yield (torch.randn(n, width) * 4 - 8).to(dtype), -1

    # Put adjacent maxima at opposite ends with a large difference in
    # magnitude so cross-row leakage is visible in both compact layouts.
    for width in range(1, 33):
        for n in (16, 32, 96, 128, 224, 256, 896):
            x = torch.full((n, width), -500.0, dtype=dtype)
            x[::2, 0] = -100
            x[1::2, -1] = 100
            yield x, 1

    # Test both sides of full partitions, with separate maxima in every
    # row. Include the transition to a partial core at the device limit.
    for width, pack in ((32, 16), (64, 16), (256, 8), (512, 8), (1024, 4)):
        for n in (pack, 3 * pack, 55 * pack, 56 * pack - 1, 56 * pack, 56 * pack + 1):
            x = torch.full((n, width), -70.0, dtype=dtype)
            i = torch.arange(n)
            x[i, (i * 17 + i // (pack // 2)) % width] = 70
            yield x, -1

    for n in (1792, 1856, 2048, 2240, 2304, 3520, 3584, 3648):
        x = torch.full((n, 128), -100.0, dtype=dtype)
        i = torch.arange(n)
        x[i, (i * 17 + i // 32) % 128] = 100
        yield x, -1

    # Exercise the first and last incomplete DMA slots and changes in core count.
    for n in (
        16,
        32,
        55,
        56,
        224,
        225,
        895,
        896,
        897,
        1791,
        1792,
        1793,
        1800,
        1999,
        2000,
        2048,
        2199,
        2200,
        2201,
        2239,
        2240,
        2241,
        3584,
        3585,
        3609,
        4450,
        16120,
    ):
        for width in (128, 256):
            yield torch.randn(n, width, dtype=dtype), 1

    for width in (64, 128, 256, 512, 1024):
        rows_per_tile = 4096 // width
        for tiles in (1, 2, 3, 5):
            for tail in (-1, 0, 1, 3):
                n = 56 * tiles * rows_per_tile + tail
                yield torch.randn(n, width, dtype=dtype), -1

    # Vary the location of the only large value across both halves of a
    # packed BF16 load, across vectors, and across 512-element groups.
    for width in (512, 1024, 1536, 2048, 3584, 4096, 4608, 8192, 16384):
        for index in (0, 1, 63, 64, 126, 127, 128, 255, 510, 511, width - 2, width - 1):
            x = torch.full((1, width), -1000.0, dtype=dtype)
            x[0, index] = 1000
            yield x, 1

    # Equal peaks in each register expose missing terms in the sum
    # even when the input contains one partially masked vector.
    for width in (511, 512, 767, 768, 1023, 1024):
        x = torch.full((1, width), -70.0, dtype=dtype)
        x[0, ::64] = 10
        x[0, -1] = 10
        yield x, -1

    # Sweep every possible partial vector and every single-row dispatch key.
    for width in range(1, 1025):
        x = (torch.rand(width) * 5 - 20).to(dtype)
        x[-1] = -14
        yield x, 0

    # A single row uses up to four tail masks. Exercise the first and last
    # valid lanes in every final vector and negative padding-sensitive data.
    for boundary in range(256, 1025, 64):
        for width in (boundary - 1, boundary, boundary + 1):
            x = torch.full((width,), -120.0, dtype=dtype)
            x[::64] = -32
            x[-1] = -31
            yield x, 0
            yield (torch.randn(width) * 3 - 40).to(dtype), -1

    # Check normalizers across the full row, including the final quarter.
    for n in (1, 8, 56):
        x = torch.full((n, 4096), -30.0, dtype=dtype)
        x[:, [0, 63, 1024, 3071, 3072, 4095]] = 5
        x[::2, 3071] = 6
        x[1::2, 3072] = 6
        yield x, 1

    for n in (1, 8, 56):
        for index in (0, 1, 2046, 2047, 2048, 2049, 4094, 4095):
            x = torch.full((n, 4096), -100.0, dtype=dtype)
            x[:, 2047:2049] = -11
            x[:, index] = -5
            x[1::2, 4095 - index] = -4
            yield x, -1

    # Exercise slot reuse and a final partial register batch simultaneously.
    tile_rows = 24 if dtype == torch.float32 else 20
    for tiles in (3, 4, 5, 7, 8, 9, 12, 15, 16, 17):
        for tail in (-5, -1, 0, 1, 4, 5, 7):
            yield torch.randn(56 * tiles * tile_rows + tail, 256, dtype=dtype), 1

    # Shift the peak across vector boundaries. At each wrap, stale data
    # would put the peak at the wrong column, including on a partial core.
    for tiles in (4, 8, 16):
        for delta in (-57, -7, -1, 0, 1, 7, 57):
            rows = 56 * tiles * tile_rows + delta
            x = torch.full((rows, 256), -500.0, dtype=dtype)
            i = torch.arange(rows)
            x[i, (i * 53 + i // tile_rows + i // 256) % 256] = 100
            yield x, -1

    # Cover changes in the number of active cores and the first partial
    # tile after each core processes a whole number of DMA tiles.
    batch = tile_rows // 4
    for batches in (512, 640, 768, 896, 1120, 1344, 1568):
        for delta in (-1, 0, 1, batch + 1, 56 * batch - 1):
            rows = batches * batch + delta
            x = torch.full((rows, 256), -100.0, dtype=dtype)
            i = torch.arange(rows)
            x[i, (i * 13 + i // 256) % 256] = 100
            yield x, 1

    # Shift the tail by a row across complete tile and core boundaries.
    for tiles in (5, 7, 11, 12, 16):
        for active in (54, 55, 56):
            for delta in (-1, 0, 1):
                rows = active * tiles * tile_rows + delta
                x = torch.full((rows, 256), -90.0, dtype=dtype)
                i = torch.arange(rows)
                x[i, (i * 71 + i // tile_rows) % 256] = 90
                yield x, 1

    for tiles in (5, 8, 9, 12, 16, 17):
        for delta in (-1, 0, 1):
            n = 56 * (tiles * tile_rows + tile_rows // 2) + delta
            x = torch.full((n, 256), -85.0, dtype=dtype)
            i = torch.arange(n)
            x[i, (i * 11 + i // (tile_rows // 2)) % 256] = 85
            yield x, 1

    # The paired FP32 stores use a group-relative output address. Cover
    # multiple groups, both DMA slots, and the partial final group.
    for rows in (4, 7, 63, 128, 224, 448, 449, 512, 895, 897, 2049):
        x = torch.full((rows, 512), -50.0, dtype=dtype)
        i = torch.arange(rows)
        x[i, (i * 193 + 1) % 512] = 50
        yield x, 1

    for width in (
        65,
        79,
        95,
        96,
        113,
        127,
        129,
        137,
        159,
        191,
        192,
        193,
        201,
        223,
        240,
        255,
    ):
        stride = (width + 63) // 64 * 64
        for n in (56 * (4096 // stride), 56 * (4096 // stride) + 1, 4450, 8193):
            yield (torch.randn(n, width) - 50).to(dtype), -1

    # The 512-wide tile masks up to four vectors and handles incomplete row pairs.
    for width in (257, 319, 320, 321, 383, 384, 385, 447, 448, 449, 511):
        for n in (447, 448, 449, 450, 895, 896, 897, 2049):
            yield (torch.rand(n, width) * 20 - 100).to(dtype), -1

    for width in (
        513,
        575,
        576,
        639,
        640,
        704,
        767,
        768,
        769,
        832,
        895,
        896,
        959,
        960,
        1023,
    ):
        for n in (223, 224, 225, 279, 280, 281, 2048):
            yield (torch.rand(n, width) * 20 - 100).to(dtype), -1

    # Alternate the DMA buffers through several wraps, including short last tiles.
    for width in (
        257,
        319,
        384,
        511,
        513,
        768,
        1023,
        1025,
        1985,
        2048,
        2049,
        3969,
        4096,
        4097,
        7937,
        8192,
    ):
        rows_per_tile = 8192 // ((width + 63) // 64 * 64)
        for tiles in (1, 3, 5):
            for tail in (-1, 0, 1):
                n = 56 * tiles * rows_per_tile + tail
                yield (torch.rand(n, width) * 12 - 100).to(dtype), -1

    # Keep maxima negative so a zero-filled tail cannot stand in for minus infinity.
    for width in (
        32,
        128,
        137,
        193,
        256,
        489,
        512,
        965,
        1024,
        1025,
        2048,
        3009,
        4096,
        8001,
        8192,
        8197,
        16384,
    ):
        for n in (3, 11, 25, 48, 55, 111, 280, 385, 447, 448, 449, 895, 896, 897):
            if n * width <= 1100000:
                yield (torch.rand(n, width) * 40 - 60).to(dtype), -1

    # Every column reduces independently, including adjacent pairs of rows
    # packed into the same vector. Check both sides of the core limit.
    for n in (1, 4, 55, 56, 57):
        x = torch.full((n, 64, 32), -1000.0, dtype=dtype)
        i = torch.arange(n)[:, None]
        j = torch.arange(32)
        x[i, (i + j * 17) % 64, j] = 1000
        yield x, -2

    for n in (1, 3, 7, 14, 28, 56, 57):
        for columns in (31, 32, 63, 64, 65, 95, 127, 129, 255):
            for rows in (8, 13, 63, 64, 127, 128):
                yield (torch.randn(n, rows, columns) * 3 - 8).to(dtype), 1
    for rows in (5, 8, 9, 11, 16, 31, 32, 33, 61, 63, 64, 65, 96, 120, 127, 128, 129):
        for columns in (
            7,
            16,
            17,
            31,
            32,
            33,
            49,
            63,
            64,
            65,
            96,
            127,
            128,
            129,
            192,
            257,
        ):
            yield torch.randn(4, rows, columns, dtype=dtype), -2

    for width in (128, 256, 512):
        for start in (0, 1, 3, 7):
            # Contiguous view with a nonzero storage offset.
            x = torch.randn(width + start, dtype=dtype)[start:]
            yield x, -1
            x[0::2] = -torch.inf
            yield x, 0
        for value in (torch.inf, -torch.inf, torch.nan):
            x = torch.full((1, width), -torch.inf, dtype=dtype)
            x[0, -1] = value
            yield x, -1

    for rank in range(1, 9):
        for axis in range(rank):
            shape = [2] * rank
            shape[axis] = 137
            yield torch.randn(shape, dtype=dtype), axis

    for width in (3, 32, 64, 128, 137, 191, 256, 257, 512, 1024, 4096, 8193, 16384):
        x = torch.full((7, width), -10.0, dtype=dtype)
        x[1, 0] = 2e4
        x[2, 1::2] = -torch.inf
        x[3] = torch.arange(width).float() * 0.01 - 30
        yield x, -1
        yield x.T, 0


def verify(dtype):
    tol = 0.004 if dtype == torch.bfloat16 else 1e-5
    worst = 0.0
    count = 0
    for x, axis in cases(dtype):
        expected = torch.softmax(x.float(), axis)
        if x.storage_offset():
            offset = x.storage_offset()
            device_x = torch.nn.functional.pad(x, (offset, 0)).npu()[offset:]
        else:
            device_x = x.npu()
        actual = torch.softmax(device_x, axis).cpu()
        assert actual.dtype == dtype
        torch.testing.assert_close(
            actual.float(),
            expected,
            rtol=tol,
            atol=tol,
            equal_nan=True,
            msg=lambda msg: f"{dtype} {tuple(x.shape)} axis={axis}\n{msg}",
        )
        count += 1
        worst = max(worst, (expected - actual.float()).abs().nan_to_num().max().item())
    print(f"{dtype} {count} passed, max_abs={worst:.8g}")


if __name__ == "__main__":
    torch.manual_seed(345)
    torch.set_num_threads(1)
    torch.npu.set_device("npu:0")
    for data_type in (torch.bfloat16, torch.float32):
        verify(data_type)
