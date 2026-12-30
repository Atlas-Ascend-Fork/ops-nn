<!--
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
-->

# Ascend 950 BatchMatMulV3 Cube dispatch

The DAV_3510 strategy computes `[..., M, K] @ [..., K, N]` with FP32 accumulation.
M, K and N below are logical dimensions after applying transpose attributes.
The hardware and tiling gates must both match. The kernel requires a binary
build with the extra tiling keys.

## Eligible products

* The SoC is ASCEND950. Both inputs and the output are ND with identical
  types, either FP32 or BF16. Bias, scale, X3, HF32 and forced grouped FP32
  accumulation are excluded.
* All three tensors have the same rank from 3 through 6 and identical batch
  dimensions. Their product is 2 through 65,535. There is no broadcasting.
* Each physical matrix is dense in row-major order. B matrices are contiguous.
  A matrices have one constant pitch in elements, from M × K through UINT32_MAX.
  The batch axes must collapse to this single pitch, ignoring size-one axes.
* One of the following rows applies.

| Family | Type | M | K | N | Transposes | Batch count on 950PR |
| --- | --- | --- | --- | --- | --- | --- |
| Aligned | Both | 16–128, step 16 | 16–128, step 16 | 16–128, step 16 | Any A/B combination | 2–256 for dense A, 2–65,535 for strided A |
| Padded | BF16 | 16–64 | 64–96 | 129–160 | Neither | 2–28 |
| Padded | FP32 | 16–64 | 64–96 | 129–160 | Neither | 2–7 |
| Decode | Both | 1 | 128 | 256, 384, 512 | Neither | 28–56 |
| Output grid | Both | 256, 384, 512 | 128 | 256, 384, 512 | Neither | 2–16 |

When A's pitch equals M × K, batches above 256 use stock BatchMatMulV3
for every transpose combination. This includes the 6,096-matrix FP32
product with M = N = 64, K = 128 and transposed B.

Padded and decode thresholds use the available Cube core count C (28 on 950PR).
The padded limits are C for BF16 and floor(C/4) for FP32. Decode requires
C through 2C batches. A decode matrix has an explicit row axis of length
one. Vector operands continue through the original rank checks.

The kernel rounds physical L1 and L0 panels up to multiples of 16. MMAD
and Fixpipe use logical sizes, including the actual last stripe width.
The largest A or B panel occupies 32 KiB. L0A and L0B each have two slots.
L1 has two slots per operand for a single wave or a multi-panel reduction
and four for multi-wave products with one panel per task. Maximum L1 usage
is 256 KiB. A single L0C tile holds up to 128 × 128 FP32 elements.
MMAD unit flag 2 denotes partial sums and flag 3 releases the final result
to Fixpipe. Each stripe has exactly one writer and reduces the entire K
axis in order, with no workspace reduction.

## Strided input in the shared BMM API

The public `aclnnBatchMatMulGetWorkspaceSize` entry point requires rank-three
inputs and output. The rank-four case below applies to callers of the shared
`ExecBmmOpWithBiasV2` helper that pass a leading singleton directly.

In both standalone and full builds, `ExecBmmOpWithBiasV2` checks
`CanPassBatchStride` on DAV_3510 / ASCEND950 before making inputs contiguous.
The view path accepts only the aligned FP32 family with
`cubeMathType == 0`, no bias or baddbmm, contiguous B and an A pitch strictly
greater than M × K. A, B and output storage formats must be ND, NCL, NCHW,
NHWC, NCDHW or NDHWC. Both inputs have rank 3 or both have rank 4 with leading
dimension 1. A's final strides must be (K, 1) or (1, M), and the final matrix
including its offset must fit the backing storage.

The API maps the inner transpose to a Cube attribute. It drops a leading
singleton before tiling because flat storage uses the rank-3 view contract.
It restores the output rank after BMM. All other inputs follow normal API
preprocessing, which may still yield an eligible dense BMM. Broadcasting
and larger GEMMs outside the table retain stock handling.

## Scheduling

The host computes the schedule once and passes a 32-byte descriptor.
Dimensions, A pitch and task counts use 32 bits. The stripe width uses 16
bits. K steps, stripe count, grid size and the input cache flag use 8 bits
each. The final byte is reserved and zeroed. The kernel prefetches the
descriptor before initializing Cube state and reads it with a fixed-size
scalar copy before issuing any panel DMA.
Deploy the tiling library and kernel binaries together.

Cube cores take tasks in block-strided order. A dedicated fast key with
`MAT_MUL_AB_FULL_LOAD` handles non-grid products when the task count
equals the launched block count and the K step equals K. It skips all buffer reuse
events. It still synchronizes both GM transfers with L1 loads, L1 loads
with MMAD, and MMAD with Fixpipe. For multiple waves of one-panel tasks,
the two transfers in L1 slot s use events 2s and 2s + 1. The producer
waits for MTE1 after four tasks, while MTE1 waits for MMAD after two.

* The output grid partitions both M and N. FP32 uses 64 × 64 output tiles
  with four K panels of 32 elements. BF16 uses 128 × 128 tiles and a single
  K panel. M and N are independent multiples of 128, so both grid sizes
  cover the output exactly. Eight 512 × 512 outputs give 512 FP32 or 128
  BF16 tasks on 28 cores. Each core derives the batch, row and column
  from its task index, reads the corresponding A rows and B columns, and
  writes directly to the output using the full N stride.
* Decode splits every matrix into 64-column FP32 or 128-column BF16 stripes.
  Each tile takes a single K panel and fills one 32 KiB B slot. This
  distributes the memory traffic across cores even with a short final wave.
* Padded FP32 uses four stripes per matrix with widths 32, 32, 32 and
  N − 96. Padded BF16 uses widths 80 and N − 80 for up to floor(C/2)
  batches, then one whole matrix per task. All tasks fit in one wave.
* Aligned products start with whole matrices. For C < batch ≤ 2C and N
  divisible by 64, residual BF16 matrices split in two if the stripes fit
  one wave. For FP32 let R = batch − C. Use the first applicable rule below.
  All other aligned products use whole matrices.

| FP32 residual condition | Tiles per residual matrix |
| --- | --- |
| 7R ≤ C, N = 128, M = 128 and K ≥ 64 | Four 80 × 32 tiles above two 48 × 48 tiles and one 48 × 32 tile |
| 7R ≤ C, N = 128, M = 64 and K = 128 | Four 32 × 32 tiles above two 32 × 48 tiles and one 32 × 32 tile |
| 4R ≤ C, or 4R ≤ 3C with N = 128 and M, K ≥ 64 | Four equal column stripes |

The seven-tile rule covers batches 29–32 on 950PR and applies to every
transpose combination. Row offsets use the physical A stride, including
when the M dimension is innermost. Every tile writes directly to its own
rows and columns in the full output matrix.

BF16 takes one K panel. Aligned FP32 normally uses up to 32 K elements.
It uses up to 64 for residual stripes, batches above 2C and single-wave
products with K ≤ 64. In the two-wave range with N = 128 and M and K ≥ 64,
full matrices use 16 when the residual is striped or M × K ≥ 8,192.

For aligned products the kernel bypasses input L2 caching when the combined
logical A and B byte count reaches the nonzero L2 size reported by the
platform. Fixpipe writes retain default L2 caching for every output size.

## Verification scope

Run `tests/st/arch35/test_fast_batch_matmul.py` with the binary package active
on an Ascend 950. It compares against CPU FP32 products, including ranks 1–6,
flat storage, offsets, transpose combinations, stripe and panel boundaries,
the 27–33 batch transitions, rectangular grids and their batch limits,
four-slot L1 reuse, the 256/257 dense batch boundary and the rank-five
6,096-matrix product. Numerical comparisons alone cannot verify dispatch.
The host tiling test `dav3510_fast_batch_dispatch` checks the dispatch keys
and A pitch directly. Rank 7 and 8 inputs use the stock strategy on DAV_3510.

## Profiled einsum products

The four equations below have aligned FP32 dimensions and reach
`aclnnBatchMatMul`. The batch count is 64 times the input c dimension.
With dense A, c > 4 selects stock BatchMatMulV3.
The dimensions describe the logical product observed after layout conversion.

| Equation | M | K | N | Cube transpose |
| --- | --- | --- | --- | --- |
| `bclhn,bcshn->bclsh` | 128 | 128 | 128 | Neither |
| `bclhn,bchpn->bclhp` | 128 | 128 | 64 | B |
| `bclsh,bcshp->bclhp` | 128 | 128 | 64 | Neither |
| `bclhn,bclhp->bchpn` | 64 | 128 | 128 | Neither |

All eleven profiled calls issue two `aclnnInplaceCopy` operations before
`aclnnBatchMatMul`. The caller materializes both inputs before BMM sees
them. Eliminating those copies would require changing how the caller
lowers the contraction. The shared BMM view path cannot eliminate copies
that precede the call.
