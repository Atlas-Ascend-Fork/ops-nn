# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
# ruff: noqa: F821
# (The PyPTO DSL injects compile-time constants such as data_dtype/RadiusCap/PBranch/io_dtype/LANES
#  into @pl.vector_function/@pl.jit functions at codegen time; they are invisible to the static
#  checker, so undefined names are exempted file-wide.)

"""LRNGrad kernel — PyPTO Pro DSL implementation of the LRN backward gradient.

Semantic contract (TensorFlow LRNGrad, CANN NCHW layout):

    D_j = bias + alpha * sum_{k in W(j)} x_k^2        (W(j) = [max(0,j-r), min(C-1,j+r)])
    z_j = grads_j * D_j^(-beta) - 2*alpha*beta * x_j * sum_{k in W(j)} y_k*grads_k/D_k

Inputs grads/x/y and output z are [N, C, H, W] (viewed as [N, C, H*W]); the
normalization window slides along the channel axis C with radius depth_radius.
D is recomputed from x (the truth source); y is reused only through the
y*grads/D cross term, exactly like the TensorFlow CPU kernel.

dtype handling: FP16 and FP32 tensors share one kernel source through the
``datatype`` specialization. Compute is always FP32: FP16 tiles are loaded to
16-bit staging tiles and widened with ``pl.cast``; the FP32 result is narrowed
once at the output (CAST_RINT).

Tiling: one task covers CHANNEL_BLOCK output channels times VL spatial
positions. The x tile additionally carries a 2*radius halo (D over W(j) needs
x over W(W(j))), grads/y tiles carry a radius halo. Work is distributed with
``pl.range(block_idx, total_tasks, block_num)``.

Per task the math runs as four sequential vector_function calls, each with a
flat data flow (fresh loads in, one tile out). No vector division consumes a
loop-carried accumulator and no value with a multi-cycle producer (vln/vexp)
stays live across an inner accumulation loop:

  1. ``_d_rows``      : D_k for the halo-extended channel range -> d tile
  2. ``_inner_rows``  : (y_k*grads_k*neg_two_ab)/D_k (inputs re-loaded from tiles) -> inner tile
  3. ``_s_rows``      : S_j = window sum of inner over W(j) -> s tile
  4. ``_final_rows``  : z_j = grads_j*D_j^(-beta) + x_j*S_j -> z tile (-2*alpha*beta is folded into S)

Cross-call ordering of the UB intermediates relies on the tile-group
synchronization the framework inserts between separate VF calls.
"""

import math
from dataclasses import dataclass

import pypto_pro.language as pl
from pypto_pro.language import Vf as vf  # noqa: N813
from pypto_pro.runtime.tilingkey import TilingKeyField

FP32 = pl.DT_FP32
FP16 = pl.DT_FP16

# Spatial lanes per tile row: one FP32 VF register.
VL = 64
# Output channels per task (compile-time: tile shapes are static).
CHANNEL_BLOCK = 16
# Compile-time halo radius buckets; runtime depth_radius must be <= RadiusCap.
RADIUS_CAPS = (0, 2, 4, 8, 16, 32, 48)

# UB byte plan (worst case: FP16 branch, RadiusCap=48), tile rows:
#   x32 CB+4R | g32/y32/d32/inner32 CB+2R | s32 CB | z32 CB
#   = 208 + 4*112 + 2*16 rows -> 176128 B; FP16 staging x16/g16/y16/z16 -> 57344 B;
#   total 233472 <= 262144 (Vec space, Ascend950PR).
_X32_ROWS = CHANNEL_BLOCK + 4 * 48
_G32_ROWS = CHANNEL_BLOCK + 2 * 48
_X32_BYTES = _X32_ROWS * VL * 4
_G32_BYTES = _G32_ROWS * VL * 4
_CBLK_BYTES = CHANNEL_BLOCK * VL * 4
_FP32_BYTES = _X32_BYTES + 4 * _G32_BYTES + 2 * _CBLK_BYTES
_X16_BYTES = _X32_ROWS * VL * 2
_G16_BYTES = _G32_ROWS * VL * 2
_Z16_BYTES = CHANNEL_BLOCK * VL * 2

# Constants for the exact-division refinement: the Veltkamp split constant 2^12 + 1 and the
# magnitude range [FLT_MIN, 8e34) in which a value can be split (the upper bound is f32 max /
# 4097 ~= 8.3e34 so that 4097*x does not overflow; splitting a subnormal value is inexact).
_SPLIT = 4097.0
_FLT_MIN = 1.1754943508222875e-38
_SPLIT_HI = 8.0e34


# ================================================================
#  Tiling data — mirrored on the host by LRNGradTilingData
# ================================================================
@dataclass
class LRNGradTiling:
    nTotal: int  # batch N
    channels: int  # C (NCHW channel count, window axis)
    hw: int  # H*W spatial positions
    radius: int  # depth_radius (runtime, <= RadiusCap of the tiling key)
    alpha: float
    beta: float
    bias: float
    negTwoAb: (
        float  # -2*alpha*beta, computed in f64 on the host (an f32 recomputation in the
    )
    # kernel overflows to inf for very large alpha/beta)


# ================================================================
#  TilingKey — RadiusCap selects the compile-time halo template
# ================================================================
class LRNGradTilingKey:
    # values are the actual caps; the packed key stores the value index.
    RadiusCap = TilingKeyField(bits=3, values=list(RADIUS_CAPS))


def _pick_radius_cap(radius: int) -> int:
    """Smallest compile-time cap covering the runtime radius."""
    for cap in RADIUS_CAPS:
        if radius <= cap:
            return cap
    raise ValueError(f"depth_radius {radius} exceeds max supported {RADIUS_CAPS[-1]}")


@pl.vector_function
def _d_rows(x_tile, d_tile, glo, grows, xlo, channels, radius, alpha, bias, active):
    """Phase 1: D_k = bias + alpha * window_sum(x^2) for k in [glo, glo+grows)."""
    preg = vf.update_mask(active, dtype=FP32)
    for lk in pl.range(0, grows):
        k = glo + lk
        acc = vf.full(0.0, preg)
        n_lo = pl.max(0, k - radius)
        n_hi = pl.min(channels - 1, k + radius)
        # The loop variable is the row offset relative to xlo (always within the tile). Codegen
        # narrows VF loop variables to uint16: an absolute channel number >= 65536 gets truncated,
        # the row index n - xlo turns into a large negative value and the load reads out of bounds
        # (vector core error 341; every case with C > 65535 crashed).
        for dn in pl.range(n_lo - xlo, n_hi + 1 - xlo):
            xn = vf.load_align(x_tile, [dn, 0])
            sq = vf.mul(xn, xn, preg)
            acc = vf.add(acc, sq, preg)
        acc_scaled = vf.muls(acc, alpha, preg)
        d_row = vf.adds(acc_scaled, bias, preg)
        vf.store_align(d_tile, d_row, preg, [lk, 0])


@pl.vector_function
def _inner_rows(g_tile, y_tile, d_tile, inner_tile, grows, neg_two_ab, active):
    """Phase 2: inner_k = ((y_k·g_k) | g_k==0→0)·(-2αβ) / D_k for the same extended rows.

    The coefficient -2*alpha*beta arrives through tiling (computed in f64 on the host and
    narrowed) and is multiplied in once before the division (mathematically equivalent; S then
    carries the full coefficient): for a huge alpha, D is of order alpha and y*g/D lands in the
    f32 denormal range (< 1.18e-38) where the hardware flushes it to zero, wiping out the cross
    term; with the coefficient applied first, y*g*(-2*alpha*beta) has the same magnitude as D and
    everything stays normal. Recomputing (2*alpha)*beta inside the kernel overflows to inf when
    alpha/beta > 1.7e38, which is why it is not done there.
    y*g is forced to 0 when grads == 0: with +/-inf in y, IEEE 0*inf = nan is an artifact and the
    true value is 0 (same semantics as TensorFlow).
    The division is refined to a correctly rounded quotient with an exact residual plus one
    Newton step: the PyPTO of the repository CI baseline does not support the precision argument
    of vf.div, while the default vdiv differs from correct rounding by 1 ulp in about 9% of the
    results, to which large-beta cases are sensitive near the fp16 saturation boundary
    (L1_025/L1_136). The residual a - q0*d is computed exactly with Dekker's two-product split
    (no FMA), so q1 = q0 + (a - q0*d)/d only incurs the final rounding.
    Lanes whose quotient or divisor is inf/nan, subnormal or outside the splittable range
    (|x| >= 8e34, where 4097*x overflows) fall back to q0, keeping IEEE semantics.
    """
    preg = vf.update_mask(active, dtype=FP32)
    flt_min = vf.full(_FLT_MIN, preg)
    split_hi = vf.full(_SPLIT_HI, preg)
    for lk in pl.range(0, grows):
        y_k = vf.load_align(y_tile, [lk, 0])
        g_k = vf.load_align(g_tile, [lk, 0])
        d_k = vf.load_align(d_tile, [lk, 0])
        prod = vf.mul(y_k, g_k, preg)
        zero_reg = vf.full(0.0, preg)
        g_is_zero = vf.eq(g_k, zero_reg, preg)
        prod = vf.select(zero_reg, prod, g_is_zero)
        prod_scaled = vf.muls(prod, neg_two_ab, preg)
        q0 = vf.div(prod_scaled, d_k, preg)
        # Veltkamp split: q0 = q_hi + q_lo and d = d_hi + d_lo (12 significant bits each, so
        # q_hi*d_hi is exact).
        qs0 = vf.muls(q0, _SPLIT, preg)
        qs1 = vf.sub(qs0, q0, preg)
        q_hi = vf.sub(qs0, qs1, preg)
        q_lo = vf.sub(q0, q_hi, preg)
        ds0 = vf.muls(d_k, _SPLIT, preg)
        ds1 = vf.sub(ds0, d_k, preg)
        d_hi = vf.sub(ds0, ds1, preg)
        d_lo = vf.sub(d_k, d_hi, preg)
        # q0*d = p + e (p exact, e the low part), so rem = a - q0*d is exact.
        p = vf.mul(q_hi, d_hi, preg)
        e = vf.mul(q_hi, d_lo, preg)
        e2 = vf.mul(q_lo, d_hi, preg)
        e = vf.add(e, e2, preg)
        e2 = vf.mul(q_lo, d_lo, preg)
        e = vf.add(e, e2, preg)
        rem = vf.sub(prod_scaled, p, preg)
        rem = vf.sub(rem, e, preg)
        corr = vf.div(rem, d_k, preg)
        q1 = vf.add(q0, corr, preg)
        # Fallback: keep q0 when q0 or d is inf/nan, subnormal or outside the splittable range
        # (an overflowing split yields NaN).
        aq = vf.abs(q0, preg)
        ad = vf.abs(d_k, preg)
        ok_q_lo = vf.ge(aq, flt_min, preg)
        ok_q_hi = vf.lt(aq, split_hi, preg)
        ok_d_lo = vf.ge(ad, flt_min, preg)
        ok_d_hi = vf.lt(ad, split_hi, preg)
        ok_q = vf.and_(ok_q_lo, ok_q_hi, preg)
        ok_d = vf.and_(ok_d_lo, ok_d_hi, preg)
        ok = vf.and_(ok_q, ok_d, preg)
        inner = vf.select(q1, q0, ok)
        vf.store_align(inner_tile, inner, preg, [lk, 0])


@pl.vector_function
def _s_rows(inner_tile, s_tile, c0, out_rows, glo, channels, radius, active):
    """Phase 3: S_j = sum_{k in W(j)} inner_k for the output channels."""
    preg = vf.update_mask(active, dtype=FP32)
    for lj in pl.range(0, out_rows):
        j = c0 + lj
        s_j = vf.full(0.0, preg)
        k_lo = pl.max(0, j - radius)
        k_hi = pl.min(channels - 1, j + radius)
        # Same as _d_rows: the loop variable is the row offset relative to glo, which avoids
        # truncating an absolute channel number to uint16.
        for dk in pl.range(k_lo - glo, k_hi + 1 - glo):
            iv = vf.load_align(inner_tile, [dk, 0])
            s_j = vf.add(s_j, iv, preg)
        vf.store_align(s_tile, s_j, preg, [lj, 0])


@pl.vector_function
def _final_rows(
    x_tile,
    g_tile,
    d_tile,
    s_tile,
    z_tile,
    c0,
    out_rows,
    xlo,
    glo,
    beta,
    active,
):
    """Phase 4: z_j = grads_j*D_j^(-beta) + x_j*S_j.

    -2*alpha*beta was already folded into S by _inner_rows (mathematically equivalent); this
    phase applies no further coefficient, which removes the denormal risk of the former
    s_scaled step and shortens the dependency chain.

    Straight-line per row: no value with a multi-cycle producer (vln/vexp)
    survives an inner accumulation loop, only fresh loads combined once.
    """
    preg = vf.update_mask(active, dtype=FP32)
    for lj in pl.range(0, out_rows):
        j = c0 + lj
        d_j = vf.load_align(d_tile, [j - glo, 0])
        ln_d = vf.ln(d_j, preg)
        ln_scaled = vf.muls(ln_d, -beta, preg)
        d_mb = vf.exp(ln_scaled, preg)
        g_j = vf.load_align(g_tile, [j - glo, 0])
        term1 = vf.mul(g_j, d_mb, preg)
        # With grads == 0 and d_mb overflowing to inf, IEEE 0*inf = nan is an artifact whose true
        # value is 0 (same semantics as TF): select 0 explicitly where g == 0 (cases with a tiny D
        # and a large beta). Do not zero z itself: the cross term S_j sums the other g_k of the
        # window, so term2 need not be 0 when g_j == 0.
        zero_reg = vf.full(0.0, preg)
        g_is_zero = vf.eq(g_j, zero_reg, preg)
        term1 = vf.select(zero_reg, term1, g_is_zero)
        x_j = vf.load_align(x_tile, [j - xlo, 0])
        s_j = vf.load_align(s_tile, [lj, 0])
        term2 = vf.mul(x_j, s_j, preg)
        z_row = vf.add(term1, term2, preg)
        vf.store_align(z_tile, z_row, preg, [lj, 0])


@pl.jit(
    auto_mutex=True,
    arch="a5",
    tiling_key=LRNGradTilingKey,
    datatype={
        "grads": "data_dtype",
        "x": "data_dtype",
        "y": "data_dtype",
        "z": "data_dtype",
    },
)
def lrn_grad(
    grads: pl.Ptr[pl.DT_UINT8],
    x: pl.Ptr[pl.DT_UINT8],
    y: pl.Ptr[pl.DT_UINT8],
    z: pl.Ptr[pl.DT_UINT8],
    workspace: pl.Ptr[pl.DT_UINT8],
    tiling: LRNGradTiling,
):
    """LRNGrad entry for offline (OPC) delivery; see the module docstring."""
    channels = tiling.channels
    hw = tiling.hw
    grads_tensor = pl.make_tensor(
        grads, [tiling.nTotal, channels, hw], [channels * hw, hw, 1], dtype=data_dtype
    )
    x_tensor = pl.make_tensor(
        x, [tiling.nTotal, channels, hw], [channels * hw, hw, 1], dtype=data_dtype
    )
    y_tensor = pl.make_tensor(
        y, [tiling.nTotal, channels, hw], [channels * hw, hw, 1], dtype=data_dtype
    )
    z_tensor = pl.make_tensor(
        z, [tiling.nTotal, channels, hw], [channels * hw, hw, 1], dtype=data_dtype
    )

    radius = tiling.radius
    c_blocks = (channels + CHANNEL_BLOCK - 1) // CHANNEL_BLOCK
    w_blocks = (hw + VL - 1) // VL
    total_tasks = tiling.nTotal * c_blocks * w_blocks

    with pl.section_vector():
        x32_group = pl.make_tile_group(
            type=pl.TileType(
                shape=[CHANNEL_BLOCK + 4 * RadiusCap, VL],
                dtype=FP32,
                target_memory=pl.MemorySpace.Vec,
                valid_shape=[-1, -1],
            ),
            addrs=[0],
            mutex_ids=[0],
        )
        g32_group = pl.make_tile_group(
            type=pl.TileType(
                shape=[CHANNEL_BLOCK + 2 * RadiusCap, VL],
                dtype=FP32,
                target_memory=pl.MemorySpace.Vec,
                valid_shape=[-1, -1],
            ),
            addrs=[_X32_BYTES],
            mutex_ids=[1],
        )
        y32_group = pl.make_tile_group(
            type=pl.TileType(
                shape=[CHANNEL_BLOCK + 2 * RadiusCap, VL],
                dtype=FP32,
                target_memory=pl.MemorySpace.Vec,
                valid_shape=[-1, -1],
            ),
            addrs=[_X32_BYTES + _G32_BYTES],
            mutex_ids=[2],
        )
        d32_group = pl.make_tile_group(
            type=pl.TileType(
                shape=[CHANNEL_BLOCK + 2 * RadiusCap, VL],
                dtype=FP32,
                target_memory=pl.MemorySpace.Vec,
                valid_shape=[-1, -1],
            ),
            addrs=[_X32_BYTES + 2 * _G32_BYTES],
            mutex_ids=[3],
        )
        inner32_group = pl.make_tile_group(
            type=pl.TileType(
                shape=[CHANNEL_BLOCK + 2 * RadiusCap, VL],
                dtype=FP32,
                target_memory=pl.MemorySpace.Vec,
                valid_shape=[-1, -1],
            ),
            addrs=[_X32_BYTES + 3 * _G32_BYTES],
            mutex_ids=[4],
        )
        s32_group = pl.make_tile_group(
            type=pl.TileType(
                shape=[CHANNEL_BLOCK, VL],
                dtype=FP32,
                target_memory=pl.MemorySpace.Vec,
                valid_shape=[-1, -1],
            ),
            addrs=[_X32_BYTES + 4 * _G32_BYTES],
            mutex_ids=[5],
        )
        z32_group = pl.make_tile_group(
            type=pl.TileType(
                shape=[CHANNEL_BLOCK, VL],
                dtype=FP32,
                target_memory=pl.MemorySpace.Vec,
                valid_shape=[-1, -1],
            ),
            addrs=[_X32_BYTES + 4 * _G32_BYTES + _CBLK_BYTES],
            mutex_ids=[10],
        )
        x32 = x32_group.current()
        g32 = g32_group.current()
        y32 = y32_group.current()
        d32 = d32_group.current()
        inner32 = inner32_group.current()
        s32 = s32_group.current()
        z32 = z32_group.current()

        if data_dtype == pl.DT_FP16:
            x16_group = pl.make_tile_group(
                type=pl.TileType(
                    shape=[CHANNEL_BLOCK + 4 * RadiusCap, VL],
                    dtype=FP16,
                    target_memory=pl.MemorySpace.Vec,
                    valid_shape=[-1, -1],
                ),
                addrs=[_FP32_BYTES],
                mutex_ids=[6],
            )
            g16_group = pl.make_tile_group(
                type=pl.TileType(
                    shape=[CHANNEL_BLOCK + 2 * RadiusCap, VL],
                    dtype=FP16,
                    target_memory=pl.MemorySpace.Vec,
                    valid_shape=[-1, -1],
                ),
                addrs=[_FP32_BYTES + _X16_BYTES],
                mutex_ids=[7],
            )
            y16_group = pl.make_tile_group(
                type=pl.TileType(
                    shape=[CHANNEL_BLOCK + 2 * RadiusCap, VL],
                    dtype=FP16,
                    target_memory=pl.MemorySpace.Vec,
                    valid_shape=[-1, -1],
                ),
                addrs=[_FP32_BYTES + _X16_BYTES + _G16_BYTES],
                mutex_ids=[8],
            )
            z16_group = pl.make_tile_group(
                type=pl.TileType(
                    shape=[CHANNEL_BLOCK, VL],
                    dtype=FP16,
                    target_memory=pl.MemorySpace.Vec,
                    valid_shape=[-1, -1],
                ),
                addrs=[_FP32_BYTES + _X16_BYTES + 2 * _G16_BYTES],
                mutex_ids=[9],
            )
            x16 = x16_group.current()
            g16 = g16_group.current()
            y16 = y16_group.current()
            z16 = z16_group.current()

        for task in pl.range(pl.get_block_idx(), total_tasks, pl.get_block_num()):
            n = task // (c_blocks * w_blocks)
            rem = task % (c_blocks * w_blocks)
            cb = rem // w_blocks
            wb = rem % w_blocks
            c0 = cb * CHANNEL_BLOCK
            w0 = wb * VL
            out_rows = pl.min(CHANNEL_BLOCK, channels - c0)
            active = pl.min(VL, hw - w0)
            xlo = pl.max(0, c0 - 2 * radius)
            xhi = pl.min(channels, c0 + CHANNEL_BLOCK + 2 * radius)
            glo = pl.max(0, c0 - radius)
            ghi = pl.min(channels, c0 + CHANNEL_BLOCK + radius)
            grows = ghi - glo

            if data_dtype == pl.DT_FP16:
                # Issue all MTE2 copies first, wait for them once, then run the V-side casts.
                pl.set_validshape(x16, [xhi - xlo, active])
                pl.load(x16, x_tensor, [n, xlo, w0])
                pl.set_validshape(g16, [grows, active])
                pl.load(g16, grads_tensor, [n, glo, w0])
                pl.set_validshape(y16, [grows, active])
                pl.load(y16, y_tensor, [n, glo, w0])
                pl.system.sync_src(
                    set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=0
                )
                pl.system.sync_dst(
                    set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=0
                )
                pl.set_validshape(x32, [xhi - xlo, active])
                pl.cast(x32, x16)
                pl.set_validshape(g32, [grows, active])
                pl.cast(g32, g16)
                pl.set_validshape(y32, [grows, active])
                pl.cast(y32, y16)
            else:
                pl.set_validshape(x32, [xhi - xlo, active])
                pl.load(x32, x_tensor, [n, xlo, w0])
                pl.set_validshape(g32, [grows, active])
                pl.load(g32, grads_tensor, [n, glo, w0])
                pl.set_validshape(y32, [grows, active])
                pl.load(y32, y_tensor, [n, glo, w0])
                # Explicit pipe synchronization: V may only touch the tiles after MTE2 completes.
                # Hardening on top of auto_mutex against DMA/VF races once the offline compiler
                # software-pipelines across tasks (especially for fp32, where there is no cast to
                # split the stages naturally).
                pl.system.sync_src(
                    set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=0
                )
                pl.system.sync_dst(
                    set_pipe=pl.PipeType.MTE2, wait_pipe=pl.PipeType.V, event_id=0
                )

            _d_rows(
                x32,
                d32,
                glo,
                grows,
                xlo,
                channels,
                radius,
                tiling.alpha,
                tiling.bias,
                active,
            )
            _inner_rows(g32, y32, d32, inner32, grows, tiling.negTwoAb, active)
            _s_rows(inner32, s32, c0, out_rows, glo, channels, radius, active)
            _final_rows(
                x32,
                g32,
                d32,
                s32,
                z32,
                c0,
                out_rows,
                xlo,
                glo,
                tiling.beta,
                active,
            )

            if data_dtype == pl.DT_FP16:
                pl.set_validshape(z16, [out_rows, active])
                pl.cast(z16, z32, mode=pl.RoundMode.CAST_RINT)
            # Explicit pipe synchronization: MTE3 may write back to GM only after all V work
            # (including the fp16 output narrowing cast) completes.
            pl.system.sync_src(
                set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=1
            )
            pl.system.sync_dst(
                set_pipe=pl.PipeType.V, wait_pipe=pl.PipeType.MTE3, event_id=1
            )

            if data_dtype == pl.DT_FP16:
                pl.store(z_tensor, z16, [n, c0, w0])
            else:
                pl.set_validshape(z32, [out_rows, active])
                pl.store(z_tensor, z32, [n, c0, w0])


def run(grads, x, y, z, depth_radius, bias, alpha, beta, workers=1):
    """Host launch for NCHW tensors (fp16/fp32, contiguous, same NPU device).

    workers selects the block count; each task covers CHANNEL_BLOCK channels
    times VL spatial positions of one batch.
    """
    shapes = {tuple(t.shape) for t in (grads, x, y, z)}
    if len(shapes) != 1:
        raise ValueError("grads/x/y/z must share one [N, C, H, W] shape")
    if any(t.dtype != grads.dtype for t in (x, y, z)):
        raise TypeError("grads/x/y/z must share one dtype")
    if str(grads.dtype) == "torch.float16":
        dtype = pl.DT_FP16
    elif str(grads.dtype) == "torch.float32":
        dtype = pl.DT_FP32
    else:
        raise TypeError("LRNGrad supports torch.float16 and torch.float32 only")
    n, c, h, w = grads.shape
    hw = h * w
    if not isinstance(depth_radius, int) or isinstance(depth_radius, bool):
        raise TypeError("depth_radius must be a Host integer")
    if depth_radius < 0 or depth_radius > RADIUS_CAPS[-1]:
        raise ValueError(f"depth_radius must be in [0, {RADIUS_CAPS[-1]}]")
    # Same contract as the host tiling: NaN compares false against everything, so the finiteness
    # check must come first; +/-inf would degenerate D and D**(-beta). bias and alpha must also be
    # positive; beta is only required to be finite, consistent with the CANN built-in LRNGrad.
    for name, value in (("bias", bias), ("alpha", alpha)):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be a finite positive value")
    if not math.isfinite(beta):
        raise ValueError("beta must be a finite value")
    if workers < 1:
        raise ValueError("workers must be positive")

    tiling = LRNGradTiling(
        nTotal=n,
        channels=c,
        hw=hw,
        radius=depth_radius,
        alpha=float(alpha),
        beta=float(beta),
        bias=float(bias),
        negTwoAb=float(-2.0 * float(alpha) * float(beta)),
    )
    key = {"RadiusCap": _pick_radius_cap(depth_radius)}
    dtype_key = {"grads": dtype, "x": dtype, "y": dtype, "z": dtype}
    lrn_grad[None, workers, key, dtype_key](grads, x, y, z, None, tiling)
