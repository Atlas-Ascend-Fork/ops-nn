# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""LRN kernel (PyPTO-Pro) on Ascend950.

  * y = x / (bias + alpha * sum_{j in win(c)} x_j^2)^beta with the clipped
    channel window win(c) = [max(0, c-r), min(C-1, c+r)] — TF/GEIR
    semantics (alpha NOT divided by the window width); the power runs the
    stable exp(-beta * ln(norm)) path in the FP32 domain.
  * fp16 combo: astype(ZERO/ONE) widen -> fp32 square/accumulate ->
    muls/adds -> ln/muls(-beta)/exp -> mul -> INTLV_B32 staging store into
    an fp32 tile -> pl.cast(CAST_RINT). fp32 combo: no astype / no INTLV /
    no cast. Compile-time datatype specialization
    (datatype={"x": "io_dtype", "y": "io_dtype"}); the io_dtype branch is
    folded per dtype instance, so the two chains never coexist in one
    compiled binary.
  * H*W merge INSIDE the kernel via pl.make_tensor ([N*C, HW] view); the
    host does no view/reshape/cast.
  * Channel-window square-sum via whole-row-multiple vf.load_align offsets
    with dynamic loop bounds absorbed into an outer-scalar base
    (sub-register lane shifts are forbidden).
  * Tail handling: physical tiles stay legal ([c_ext,hw_tile] /
    [c_chunk,hw_tile] = [64..160,128] / [64,128] on a5 — c_ext shrinks with
    the RTier halo tier, 32B aligned); runtime
    valid windows via set_validshape before every load / compute / store;
    VF runs full width (per-lane independent, garbage never reaches GM).
  * Multi-core, two task decompositions selected by the TilingKey
    TaskMode field (see LRN_MODE_* constants):
      - CHUNK (C > CChunk): flattened task grid N x ceil(C/c_chunk) x
        ceil(HW/hw_tile) with halo rows around each channel chunk; the
        host tiling launches blockDim = min(aivNum, total_tasks).
      - BATCH / BATCH_WHOLE (C <= CChunk): one task covers NB = TilingData
        nb whole images (host picks NB*C <= CChunk, load-balanced against
        aivNum) — adjacent images are adjacent row blocks, so no halo
        rows are needed and per-task overhead (tile ops + MTE issues)
        amortizes over NB images; BATCH_WHOLE additionally shares the
        whole-image window square-sum across the image's rows when
        r >= C-1 (bit-exact: same summands, same ascending order).
    Both walk their task grid with the grid-stride interleave
    pl.range(core_id, total_tasks, num_cores): every concurrent wave of
    tasks covers one contiguous run of the grid (per-core contiguous runs
    were measured net-negative — up to +17% — because they interleave the
    wave's GM footprint); any blockDim is safe.

Kernel / host contract:
  * all scalar parameters ride the LRNTiling tiling struct (n/c/hw/r as
    int64 fields; bias/alpha/beta as FP32 fields); the tile geometry
    (hw_tile / c_chunk / halo tier) rides the TilingKey instead
    (compile-time per instance; see LRNTilingKey);
  * the GE task arg layout is <tensors> + <workspace> + <tiling>: LRN has
    no custom workspace, so the GM workspace pointer stays as a positional
    placeholder between the output and the tiling parameter to keep the
    trailing tiling pointer arg aligned.

"""

from dataclasses import dataclass

import pypto_pro.language as pl
from pypto_pro.language import Vf as vf  # noqa: N813
from pypto_pro.runtime.tilingkey import TilingKeyField


# ================================================================
# Tile geometry — TilingKey-driven compile-time constants.
#
# pl.TileType shape is a compile-time contract (constant integer list),
# and the UB address map / load_align strides are baked from it, so the
# tile values cannot ride TilingData (runtime) — they ride the
# TilingKey: each key compiles a dedicated kernel instance with the
# values folded to constants. Shared contract with
# op_host/arch35/lrn_tiling.cpp (LRN_HW_TILE / LRN_C_CHUNK / LRN_R_TIERS):
#
#   * HwTile (candidates declared here, currently [128] for a5) — tile
#     row width = fp16 lanes per VF register (256B / 2B). The kernel
#     cannot query the vreg width itself, so the host carries the same
#     literal (LRN_HW_TILE in op_host/arch35/lrn_tiling.cpp) —
#     same-literal contract as CChunk; change BOTH sides together when
#     porting to another platform. The packed-key membership validation
#     (GET_TPL_TILING_KEY -> INVALID_TILING_KEY) fail-closes any one-sided
#     drift.
#   * CChunk (64) — output-channel rows per task, a scheduling choice:
#     more (smaller) tasks split better across cores (multi-core first)
#     rather than maximizing the UB held per task.
#   * RTier ({0,1,2,4,8,16,32,48}) — halo tier: the host picks the
#     smallest candidate >= the ACTUAL depth_radius, so the per-instance
#     x-slot reservation is c_chunk + 2*RTier rows (64..160) instead of
#     the worst case c_chunk + 2*48. The window MATH still uses the
#     exact runtime r from TilingData (clipping unchanged); only the
#     buffer reservation is tiered.
#
# The kernel's task-grid arithmetic uses these constants directly (no
# TilingData tile fields — single source via the key), and the VF chains
# receive them as unannotated literal parameters folded per instance
# (call-site literal args trace to constants, so in-VF arithmetic like
# k * hw_tile lowers identically to the former module-global form).
# ================================================================


# ================================================================
# Task-decomposition modes (TilingKey TaskMode field values).
#
#   CHUNK (0)       — C > CChunk: one task per (image, c_chunk, hw_tile)
#                    block with halo rows loaded around the chunk.
#   BATCH (1)       — C <= CChunk: one task covers NB whole images
#                    (NB = TilingData nb, host-picked, NB*C <= CChunk).
#                    Consecutive images are adjacent row blocks in the
#                    [N*C, HW] view, and the clipped window of any row
#                    is inside its own image, so the task needs NO halo
#                    rows and loads exactly [NB*C, hw_eff] contiguous
#                    rows. Bit-exact vs CHUNK for the same outputs: the
#                    window rows [ibase+max(0,c-r), ibase+min(C-1,c+r)]
#                    and the ascending accumulation order are identical
#                    (CHUNK with C <= CChunk degenerates to g_lo=0,
#                    g_hi=C, off=r, u_c=i — same terms, same order).
#   BATCH_WHOLE (2) — BATCH plus r >= C-1: every row's clipped window
#                    IS the whole image, so the window square-sum is
#                    computed once per image (k = 0..C-1 ascending —
#                    the exact term order of the per-row loop) and
#                    reused by all C output rows of that image. Same
#                    summands, same order -> bit-exact vs BATCH.
#   NHWC (3)        — data_format=NHWC. The tensor is viewed as
#                    [N*H*W positions, C channels] and the reduction
#                    window runs along the CONTIGUOUS channel (last) axis,
#                    so it is a clipped 1-D sliding window per position —
#                    the transpose of the NCHW decomposition (where the
#                    window runs along channel ROWS and the columns are
#                    spatial). One task = a BATCH of nb positions
#                    (TilingData nb, <= LRN_NHWC_POS_MAX) x one channel
#                    block (CChunk channels); batching amortizes the
#                    per-task DMA/launch overhead. The window neighbours
#                    are fetched with vf.gather (index p*tile_w + local)
#                    and the out-of-window lanes select the additive
#                    identity 0 (clipped TF window). All window math runs
#                    in FP32 (FP16 sources are widened into an FP32
#                    staging tile first).
# ================================================================
LRN_MODE_CHUNK = 0
LRN_MODE_BATCH = 1
LRN_MODE_BATCH_WHOLE = 2
LRN_MODE_NHWC = 3
# Packed small-C NHWC (C in {8,16,32}, C | 64): pack = 64//C consecutive
# positions into one 64-lane register row so the whole FP32 chain runs at full
# width (the plain NHWC path uses only C lanes when C is small). Selected by the
# host when c_size is a power of two in {8,16,32}.
LRN_MODE_NHWC_PACK = 4

# NHWC batches up to this many spatial positions per task (tile physical row
# bound; TilingData nb carries the per-launch value <= this). Batching amortizes
# the per-task DMA/launch overhead that dominates single-position tasks.
LRN_NHWC_POS_MAX = 64
# Packed NHWC: packed rows per task (each packed row = 64//C positions) and the
# compile-time register row width (64 FP32 lanes).
LRN_NHWC_PACK_ROWS = 16
LRN_PACK_W = 64


# ================================================================
# datatype-schema placeholder dtype (module level so the Python
# annotation expressions evaluate at def time; at parse time the
# datatype constant of the active launch key overrides it)
# ================================================================
io_dtype = pl.DT_FP16


# ================================================================
# Tiling data (mirrors LRNTilingData in op_host/lrn_tiling.h)
# ================================================================
@dataclass
class LRNTiling:
    n: int  # batch N
    c: int  # channels C
    hw: int  # H*W merged columns
    r: int  # depth_radius (exact runtime value for the window clipping)
    nb: int  # images per task (BATCH modes; 1 for CHUNK — task-grid
    # arithmetic only, so a runtime TilingData field is the
    # sanctioned channel, not the TilingKey)
    bias: float
    alpha: float
    beta: float


# ================================================================
# TilingKey — tile-template selection (compile-time per instance)
# ================================================================
class LRNTilingKey:
    # Field names are usable directly inside the kernel body as
    # per-instance compile-time constants (and fold to literals at VF
    # call sites). The fp16/fp32 dtype matrix is dispatched through the
    # datatype schema (per-signature ORIG_DTYPE macros of the AscendC
    # binary build), NOT through this key — the build enumerates one
    # kernel instance per (key, datatype) combination: 8 tiers x 5 modes
    # x 2 dtypes = 80 instances (packed keys; HwTile/CChunk contribute
    # 0 bits as single candidates; BATCH modes always run tier 0 — no
    # halo — so their tier-1..48 combinations compile but are never
    # selected by the host).
    HwTile = TilingKeyField(bits=2, values=[128])  # fp16 lanes per VF register
    CChunk = TilingKeyField(bits=2, values=[64])  # output-channel rows/block per task
    RTier = TilingKeyField(bits=3, values=[0, 1, 2, 4, 8, 16, 32, 48])
    TaskMode = TilingKeyField(
        bits=3,
        values=[
            LRN_MODE_CHUNK,
            LRN_MODE_BATCH,
            LRN_MODE_BATCH_WHOLE,
            LRN_MODE_NHWC,
            LRN_MODE_NHWC_PACK,
        ],
    )


# ================================================================
# VF register-domain compute chains
# ================================================================
@pl.vector_function
def lrn_fp16_vf(
    x_tile,
    y32_tile,
    c_eff: pl.DT_INT64,
    g_rows: pl.DT_INT64,
    off: pl.DT_INT64,
    r: pl.DT_INT64,
    hw_tile,
    alpha: pl.DT_FP32,
    bias: pl.DT_FP32,
    beta: pl.DT_FP32,
):
    """fp16 combo VF chain (widen -> fp32 compute -> INTLV_B32 staging store).

    tile row u maps to GM channel row g_lo + u. For output row i (GM row
    c0 + i) the clipped window is j in [j_lo, j_hi] with
        j_lo = max(0, off - i), j_hi = min(2r, g_rows + off - i - 1),
        u = i + j - off  (whole-row-multiple offset, u in [0, g_rows)).
    The window centre (GM row c0 + i) is tile row u_c = i + r - off; the
    centre row is reloaded once outside the window loop — same address,
    same data, simplest control flow.

    hw_tile is an unannotated literal parameter (TilingKey constant folded
    at the call site), so the addressing arithmetic below is compile-time
    per instance.
    """
    # mask width follows the *source* dtype of each consuming instruction:
    # astype's preg is b16 (fp16 source reg); fp32-domain arithmetic and the
    # INTLV store's preg are b32 (fp32 half regs).
    m16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
    m32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    neg_beta = -beta
    two_r = 2 * r
    for i in pl.range(0, c_eff):
        # clipped window in tile-row space: u in [u_lo, u_hi], equivalent to
        # j in [j_lo, j_hi] via u = i + j - off (the clipped window
        # term-by-term)
        u_lo = pl.max(0, i - off)
        u_hi = pl.min(i + two_r - off, g_rows - 1)
        acc_e = vf.full(0.0, m32, dtype=pl.DT_FP32)
        acc_o = vf.full(0.0, m32, dtype=pl.DT_FP32)
        # The dynamic window start is absorbed into an OUTER-scalar base
        # (base = u_lo * hw_tile: load_align(in_tile, base + r * LANES)
        # with r a zero-start inner loop variable). A dynamic inner-loop
        # START miscompiles the in-loop load addressing (the backend lowers
        # vlds with a runtime loop base incorrectly), and an in-loop scalar
        # vmuls operand is rejected ("must be hoisted"), so the
        # constant-zero-start inner loop over k with an outer base is
        # the required form. Mathematically the window is
        # still the exact clipped [u_lo, u_hi] term-by-term (no differencing).
        base = u_lo * hw_tile
        wlen = u_hi - u_lo + 1
        for k in pl.range(0, wlen):
            reg16 = vf.load_align(x_tile, base + k * hw_tile)  # 128 fp16/row
            # widen BEFORE squaring (65504^2 overflows fp16); one astype call
            # yields only 64 fp32, so ZERO (even elems [2k]) + ONE (odd elems
            # [2k+1]) together cover the full 128-fp16 register.
            f_e = vf.astype(reg16, m16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO)
            f_o = vf.astype(reg16, m16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE)
            # vf.* results must be bound to a variable before reuse (no
            # nested expressions in the statement form)
            sq_e = vf.mul(f_e, f_e, m32)
            sq_o = vf.mul(f_o, f_o, m32)
            acc_e = vf.add(acc_e, sq_e, m32)
            acc_o = vf.add(acc_o, sq_o, m32)
        # centre row x itself, reloaded once outside the window loop
        u_c = i + r - off
        creg = vf.load_align(x_tile, u_c * hw_tile)
        x_e = vf.astype(creg, m16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO)
        x_o = vf.astype(creg, m16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE)
        # norm = bias + alpha * S  (fp32 scalars; norm > 0 by bias > 0)
        sa_e = vf.muls(acc_e, alpha, m32)
        sa_o = vf.muls(acc_o, alpha, m32)
        norm_e = vf.adds(sa_e, bias, m32)
        norm_o = vf.adds(sa_o, bias, m32)
        # pow = norm^(-beta) = exp(-beta * ln(norm)) — generic stable path
        ln_e = vf.ln(norm_e, m32)
        ln_o = vf.ln(norm_o, m32)
        nb_e = vf.muls(ln_e, neg_beta, m32)
        nb_o = vf.muls(ln_o, neg_beta, m32)
        pow_e = vf.exp(nb_e, m32)
        pow_o = vf.exp(nb_o, m32)
        y_e = vf.mul(x_e, pow_e, m32)
        y_o = vf.mul(x_o, pow_o, m32)
        # (even, odd) halves interleaved back into 128 contiguous fp32 — the
        # exact inverse of the ZERO/ONE widen semantics.
        vf.store_align(
            y32_tile + i * hw_tile, y_e, y_o, m32, dist=pl.StoreDist.INTLV_B32
        )


@pl.vector_function
def lrn_fp32_vf(
    x_tile,
    y32_tile,
    c_eff: pl.DT_INT64,
    g_rows: pl.DT_INT64,
    off: pl.DT_INT64,
    r: pl.DT_INT64,
    hw_tile,
    n_q,
    lanes_f32,
    alpha: pl.DT_FP32,
    bias: pl.DT_FP32,
    beta: pl.DT_FP32,
):
    """fp32 combo VF chain — no astype, no INTLV, no pl.cast.

    hw_tile / n_q / lanes_f32 are unannotated literal parameters (TilingKey
    constants folded at the call site) — compile-time per instance.
    """
    m32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    neg_beta = -beta
    two_r = 2 * r
    for i in pl.range(0, c_eff):
        # clipped window in tile-row space (same as fp16; see the addressing
        # note in lrn_fp16_vf — outer base + zero-start inner loop)
        u_lo = pl.max(0, i - off)
        u_hi = pl.min(i + two_r - off, g_rows - 1)
        base = u_lo * hw_tile
        wlen = u_hi - u_lo + 1
        u_c = i + r - off
        for q in pl.range(0, n_q):  # column-block q in [0, n_q)
            acc = vf.full(0.0, m32, dtype=pl.DT_FP32)
            for k in pl.range(0, wlen):
                f = vf.load_align(x_tile, base + k * hw_tile + q * lanes_f32)
                sq = vf.mul(f, f, m32)
                acc = vf.add(acc, sq, m32)
            x_c = vf.load_align(x_tile, u_c * hw_tile + q * lanes_f32)
            sa = vf.muls(acc, alpha, m32)
            norm = vf.adds(sa, bias, m32)
            ln_v = vf.ln(norm, m32)
            nb = vf.muls(ln_v, neg_beta, m32)
            pw = vf.exp(nb, m32)
            y_v = vf.mul(x_c, pw, m32)
            vf.store_align(y32_tile + i * hw_tile + q * lanes_f32, y_v, m32)


@pl.vector_function
def lrn_fp16_batch_vf(
    x_tile,
    y32_tile,
    imgs: pl.DT_INT64,
    c_dim: pl.DT_INT64,
    r: pl.DT_INT64,
    hw_tile,
    alpha: pl.DT_FP32,
    bias: pl.DT_FP32,
    beta: pl.DT_FP32,
):
    """fp16 BATCH combo: whole-image rows, interior windows (TaskMode=BATCH).

    Tile rows are NB consecutive images: row ibase+c is channel c of image
    img (ibase = img*c_dim). The clipped window of output row (img, c) is
    tile rows [ibase+max(0,c-r), ibase+min(c_dim-1,c+r)] — interior to the
    task block, no halo rows. The centre row is the output row itself
    (u_c = ibase+c; the CHUNK path's r-off shift disappears because the
    tile no longer carries halo rows). Window terms accumulate ascending —
    bit-exact vs the CHUNK path for C <= c_chunk.

    Loop nest img -> c -> k (3 levels, same depth as the fp32
    combo); the dynamic window start is absorbed into an outer-scalar base
    (the same addressing form as lrn_fp16_vf).
    """
    m16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
    m32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    neg_beta = -beta
    for img in pl.range(0, imgs):
        ibase = img * c_dim
        for c in pl.range(0, c_dim):
            j_lo = pl.max(0, c - r)
            j_hi = pl.min(c_dim - 1, c + r)
            base = (ibase + j_lo) * hw_tile
            wlen = j_hi - j_lo + 1
            acc_e = vf.full(0.0, m32, dtype=pl.DT_FP32)
            acc_o = vf.full(0.0, m32, dtype=pl.DT_FP32)
            for k in pl.range(0, wlen):
                reg16 = vf.load_align(x_tile, base + k * hw_tile)
                f_e = vf.astype(reg16, m16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO)
                f_o = vf.astype(reg16, m16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE)
                sq_e = vf.mul(f_e, f_e, m32)
                sq_o = vf.mul(f_o, f_o, m32)
                acc_e = vf.add(acc_e, sq_e, m32)
                acc_o = vf.add(acc_o, sq_o, m32)
            # centre row x itself, reloaded once outside the window loop
            creg = vf.load_align(x_tile, (ibase + c) * hw_tile)
            x_e = vf.astype(creg, m16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO)
            x_o = vf.astype(creg, m16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE)
            sa_e = vf.muls(acc_e, alpha, m32)
            sa_o = vf.muls(acc_o, alpha, m32)
            norm_e = vf.adds(sa_e, bias, m32)
            norm_o = vf.adds(sa_o, bias, m32)
            ln_e = vf.ln(norm_e, m32)
            ln_o = vf.ln(norm_o, m32)
            nb_e = vf.muls(ln_e, neg_beta, m32)
            nb_o = vf.muls(ln_o, neg_beta, m32)
            pow_e = vf.exp(nb_e, m32)
            pow_o = vf.exp(nb_o, m32)
            y_e = vf.mul(x_e, pow_e, m32)
            y_o = vf.mul(x_o, pow_o, m32)
            vf.store_align(
                y32_tile + (ibase + c) * hw_tile,
                y_e,
                y_o,
                m32,
                dist=pl.StoreDist.INTLV_B32,
            )


@pl.vector_function
def lrn_fp16_batch_whole_vf(
    x_tile,
    y32_tile,
    imgs: pl.DT_INT64,
    c_dim: pl.DT_INT64,
    hw_tile,
    alpha: pl.DT_FP32,
    bias: pl.DT_FP32,
    beta: pl.DT_FP32,
):
    """fp16 BATCH_WHOLE combo (TaskMode=BATCH_WHOLE, host-guaranteed
    r >= c_dim-1: every row's clipped window IS the whole image).

    The window square-sum is computed once per image (k = 0..c_dim-1
    ascending — the exact term order of the per-row window loop, so the
    result is bit-exact vs lrn_fp16_batch_vf) and reused by all c_dim
    output rows of the image. r itself drops out of the math.
    """
    m16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP16)
    m32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    neg_beta = -beta
    for img in pl.range(0, imgs):
        ibase = img * c_dim
        acc_e = vf.full(0.0, m32, dtype=pl.DT_FP32)
        acc_o = vf.full(0.0, m32, dtype=pl.DT_FP32)
        # whole-image square sum, ascending rows — shared by every output row
        for k in pl.range(0, c_dim):
            reg16 = vf.load_align(x_tile, (ibase + k) * hw_tile)
            f_e = vf.astype(reg16, m16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO)
            f_o = vf.astype(reg16, m16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE)
            sq_e = vf.mul(f_e, f_e, m32)
            sq_o = vf.mul(f_o, f_o, m32)
            acc_e = vf.add(acc_e, sq_e, m32)
            acc_o = vf.add(acc_o, sq_o, m32)
        for c in pl.range(0, c_dim):
            creg = vf.load_align(x_tile, (ibase + c) * hw_tile)
            x_e = vf.astype(creg, m16, dtype=pl.DT_FP32, layout=pl.CastLayout.ZERO)
            x_o = vf.astype(creg, m16, dtype=pl.DT_FP32, layout=pl.CastLayout.ONE)
            sa_e = vf.muls(acc_e, alpha, m32)
            sa_o = vf.muls(acc_o, alpha, m32)
            norm_e = vf.adds(sa_e, bias, m32)
            norm_o = vf.adds(sa_o, bias, m32)
            ln_e = vf.ln(norm_e, m32)
            ln_o = vf.ln(norm_o, m32)
            nb_e = vf.muls(ln_e, neg_beta, m32)
            nb_o = vf.muls(ln_o, neg_beta, m32)
            pow_e = vf.exp(nb_e, m32)
            pow_o = vf.exp(nb_o, m32)
            y_e = vf.mul(x_e, pow_e, m32)
            y_o = vf.mul(x_o, pow_o, m32)
            vf.store_align(
                y32_tile + (ibase + c) * hw_tile,
                y_e,
                y_o,
                m32,
                dist=pl.StoreDist.INTLV_B32,
            )


@pl.vector_function
def lrn_fp32_batch_vf(
    x_tile,
    y_tile,
    imgs: pl.DT_INT64,
    c_dim: pl.DT_INT64,
    r: pl.DT_INT64,
    hw_tile,
    lanes_f32,
    alpha: pl.DT_FP32,
    bias: pl.DT_FP32,
    beta: pl.DT_FP32,
):
    """fp32 BATCH combo: whole-image rows, interior windows (TaskMode=BATCH).

    The n_q column-block loop of the fp32 combo (hw_tile/lanes_f32 = 2 on
    a5) is unrolled (q0/q1) so the loop nest stays at 3
    levels (img -> c -> k). Both column blocks of one window row are
    loaded back-to-back inside the same k iteration.
    """
    m32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    neg_beta = -beta
    q1 = 1 * lanes_f32
    for img in pl.range(0, imgs):
        ibase = img * c_dim
        for c in pl.range(0, c_dim):
            j_lo = pl.max(0, c - r)
            j_hi = pl.min(c_dim - 1, c + r)
            base = (ibase + j_lo) * hw_tile
            wlen = j_hi - j_lo + 1
            acc0 = vf.full(0.0, m32, dtype=pl.DT_FP32)
            acc1 = vf.full(0.0, m32, dtype=pl.DT_FP32)
            for k in pl.range(0, wlen):
                f0 = vf.load_align(x_tile, base + k * hw_tile)
                f1 = vf.load_align(x_tile, base + k * hw_tile + q1)
                s0 = vf.mul(f0, f0, m32)
                s1 = vf.mul(f1, f1, m32)
                acc0 = vf.add(acc0, s0, m32)
                acc1 = vf.add(acc1, s1, m32)
            xc0 = vf.load_align(x_tile, (ibase + c) * hw_tile)
            xc1 = vf.load_align(x_tile, (ibase + c) * hw_tile + q1)
            sa0 = vf.muls(acc0, alpha, m32)
            sa1 = vf.muls(acc1, alpha, m32)
            norm0 = vf.adds(sa0, bias, m32)
            norm1 = vf.adds(sa1, bias, m32)
            ln0 = vf.ln(norm0, m32)
            ln1 = vf.ln(norm1, m32)
            nb0 = vf.muls(ln0, neg_beta, m32)
            nb1 = vf.muls(ln1, neg_beta, m32)
            pw0 = vf.exp(nb0, m32)
            pw1 = vf.exp(nb1, m32)
            y0 = vf.mul(xc0, pw0, m32)
            y1 = vf.mul(xc1, pw1, m32)
            vf.store_align(y_tile + (ibase + c) * hw_tile, y0, m32)
            vf.store_align(y_tile + (ibase + c) * hw_tile + q1, y1, m32)


@pl.vector_function
def lrn_fp32_batch_whole_vf(
    x_tile,
    y_tile,
    imgs: pl.DT_INT64,
    c_dim: pl.DT_INT64,
    hw_tile,
    lanes_f32,
    alpha: pl.DT_FP32,
    bias: pl.DT_FP32,
    beta: pl.DT_FP32,
):
    """fp32 BATCH_WHOLE combo (r >= c_dim-1, host-guaranteed): the
    whole-image square sum is computed once per image and shared by all
    c_dim output rows (ascending k — bit-exact vs lrn_fp32_batch_vf).
    Column blocks unrolled q0/q1 as in lrn_fp32_batch_vf.
    """
    m32 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    neg_beta = -beta
    q1 = 1 * lanes_f32
    for img in pl.range(0, imgs):
        ibase = img * c_dim
        acc0 = vf.full(0.0, m32, dtype=pl.DT_FP32)
        acc1 = vf.full(0.0, m32, dtype=pl.DT_FP32)
        for k in pl.range(0, c_dim):
            f0 = vf.load_align(x_tile, (ibase + k) * hw_tile)
            f1 = vf.load_align(x_tile, (ibase + k) * hw_tile + q1)
            s0 = vf.mul(f0, f0, m32)
            s1 = vf.mul(f1, f1, m32)
            acc0 = vf.add(acc0, s0, m32)
            acc1 = vf.add(acc1, s1, m32)
        for c in pl.range(0, c_dim):
            xc0 = vf.load_align(x_tile, (ibase + c) * hw_tile)
            xc1 = vf.load_align(x_tile, (ibase + c) * hw_tile + q1)
            sa0 = vf.muls(acc0, alpha, m32)
            sa1 = vf.muls(acc1, alpha, m32)
            norm0 = vf.adds(sa0, bias, m32)
            norm1 = vf.adds(sa1, bias, m32)
            ln0 = vf.ln(norm0, m32)
            ln1 = vf.ln(norm1, m32)
            nb0 = vf.muls(ln0, neg_beta, m32)
            nb1 = vf.muls(ln1, neg_beta, m32)
            pw0 = vf.exp(nb0, m32)
            pw1 = vf.exp(nb1, m32)
            y0 = vf.mul(xc0, pw0, m32)
            y1 = vf.mul(xc1, pw1, m32)
            vf.store_align(y_tile + (ibase + c) * hw_tile, y0, m32)
            vf.store_align(y_tile + (ibase + c) * hw_tile + q1, y1, m32)


@pl.vector_function
def lrn_nhwc_vf(
    x32_tile,
    y32_tile,
    imgs: pl.DT_INT64,
    live: pl.DT_INT64,
    origin: pl.DT_INT64,
    active: pl.DT_INT64,
    r: pl.DT_INT64,
    tile_w,
    alpha: pl.DT_FP32,
    bias: pl.DT_FP32,
    beta: pl.DT_FP32,
):
    """NHWC combo: clipped channel-window square-sum along the CONTIGUOUS axis.

    Batched form: the loaded source tile is ``[imgs, tile_w]`` (imgs positions
    x a padded channel window). For each position p in [0, imgs) the lane i is
    its output channel and maps to the source element at linear index
    ``p*tile_w + origin + i`` (origin = block start inside the loaded channel
    window). The clipped window is the sliding_max-style loop over step=-r..r
    with validity ``0 <= local < live`` (``live`` is the exact clipped channel
    range, so this is bit-identical to clipping to [0, C-1]); out-of-window
    lanes select the additive identity 0. ``tile_w`` is the physical source
    row stride (compile-time constant folded at the call site), so the gather
    index ``p*tile_w + local`` addresses the correct row of the batched tile.

    Inputs are FP32 (FP16 callers widen the source tile first); the ±beta power
    runs the stable exp(-beta*ln(norm)) path, matching the NCHW combos.
    """
    mask = vf.update_mask(active, dtype=pl.DT_FP32)
    lanes = vf.arange(0, dtype=pl.DT_INT32)
    zero_i = vf.full(0, mask, dtype=pl.DT_INT32)
    live_i = vf.full(live, mask, dtype=pl.DT_INT32)
    zero_f = vf.full(0.0, mask, dtype=pl.DT_FP32)
    neg_beta = -beta
    two_r = 2 * r
    for p in pl.range(0, imgs):
        rowbase = p * tile_w
        centers = vf.adds(lanes, origin, mask)
        acc = vf.full(0.0, mask, dtype=pl.DT_FP32)
        for step in pl.range(0, two_r + 1):
            offset = step - r
            indices = vf.adds(centers, offset, mask)
            valid_left = vf.ge(indices, zero_i, mask)
            valid_right = vf.lt(indices, live_i, mask)
            valid = vf.and_(valid_left, valid_right, mask)
            # clamp out-of-window lanes to the always-valid centre index before
            # the gather (Tile->reg gather requires indices in the valid range),
            # then select the identity 0 for them after the gather.
            safe_indices = vf.select(indices, centers, valid)
            row_indices = vf.adds(safe_indices, rowbase, mask)
            gather_indices = vf.bit_cast(row_indices, dtype=pl.DT_UINT32)
            gathered = vf.gather(x32_tile, gather_indices, mask)
            cand = vf.select(gathered, zero_f, valid)
            sq = vf.mul(cand, cand, mask)
            acc = vf.add(acc, sq, mask)
        # centre x itself for this position
        center_valid = vf.lt(centers, live_i, mask)
        safe_centers = vf.select(centers, zero_i, center_valid)
        xc_row = vf.adds(safe_centers, rowbase, mask)
        xc_indices = vf.bit_cast(xc_row, dtype=pl.DT_UINT32)
        xc = vf.gather(x32_tile, xc_indices, mask)
        # norm = bias + alpha * S (fp32 scalars; norm > 0 by bias > 0)
        sa = vf.muls(acc, alpha, mask)
        norm = vf.adds(sa, bias, mask)
        ln_v = vf.ln(norm, mask)
        nb = vf.muls(ln_v, neg_beta, mask)
        pw = vf.exp(nb, mask)
        yv = vf.mul(xc, pw, mask)
        vf.store_align(y32_tile, yv, mask, [p, 0])


@pl.vector_function
def lrn_nhwc_pack_vf(
    x32_tile,
    y32_tile,
    rows: pl.DT_INT64,
    sh: pl.DT_INT64,
    cdim: pl.DT_INT64,
    r: pl.DT_INT64,
    alpha: pl.DT_FP32,
    bias: pl.DT_FP32,
    beta: pl.DT_FP32,
):
    """Packed small-C NHWC: `pack = 64//C` consecutive positions per 64-lane row.

    For small C the plain NHWC chain runs on only C lanes. When C divides 64,
    `pack = 64//C` consecutive positions are contiguous in GM and fill one
    64-lane register row exactly: lane l = position (l//C) channel (l%C).
    `sh = log2(C)` gives the group base ``gbase = (l>>sh)<<sh`` and local
    ``l - gbase``; the clipped channel window stays inside the group, so the
    gather index ``rowbase + gbase + clamp(local+step-r, 0, C-1)`` is exact and
    the full chain runs at 64-lane width (bit-exact: same per-window ascending
    sum as the plain path). ``rows`` packed rows are processed per call; the
    last row may be partial (cols < 64), masked by the tile valid_shape.
    """
    mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=pl.DT_FP32)
    lanes = vf.arange(0, dtype=pl.DT_INT32)
    cdim_i = vf.full(cdim, mask, dtype=pl.DT_INT32)
    zero_i = vf.full(0, mask, dtype=pl.DT_INT32)
    zero_f = vf.full(0.0, mask, dtype=pl.DT_FP32)
    hi = vf.shift_right(lanes, sh, mask)
    gbase = vf.shift_left(hi, sh, mask)
    local = vf.sub(lanes, gbase, mask)
    neg_beta = -beta
    two_r = 2 * r
    for rho in pl.range(0, rows):
        rowbase = rho * LRN_PACK_W
        xc = vf.load_align(x32_tile, rowbase)  # centre = the row itself
        acc = vf.full(0.0, mask, dtype=pl.DT_FP32)
        for step in pl.range(0, two_r + 1):
            offset = step - r
            cand_local = vf.adds(local, offset, mask)
            valid_left = vf.ge(cand_local, zero_i, mask)
            valid_right = vf.lt(cand_local, cdim_i, mask)
            valid = vf.and_(valid_left, valid_right, mask)
            safe_local = vf.select(cand_local, local, valid)
            gather_idx = vf.add(gbase, safe_local, mask)
            gather_idx = vf.adds(gather_idx, rowbase, mask)
            gather_u32 = vf.bit_cast(gather_idx, dtype=pl.DT_UINT32)
            gathered = vf.gather(x32_tile, gather_u32, mask)
            cand = vf.select(gathered, zero_f, valid)
            sq = vf.mul(cand, cand, mask)
            acc = vf.add(acc, sq, mask)
        sa = vf.muls(acc, alpha, mask)
        norm = vf.adds(sa, bias, mask)
        ln_v = vf.ln(norm, mask)
        nb = vf.muls(ln_v, neg_beta, mask)
        pw = vf.exp(nb, mask)
        yv = vf.mul(xc, pw, mask)
        vf.store_align(y32_tile, yv, mask, [rho, 0])


# ================================================================
# Kernel — dynamic rank: raw pointers, shapes/attrs come from tiling
# ================================================================


@pl.jit(
    arch="a5",
    auto_mutex=True,
    tiling_key=LRNTilingKey,
    datatype={"x": "io_dtype", "y": "io_dtype"},
)
def lrn(
    x: pl.Ptr[pl.DT_UINT8],
    y: pl.Ptr[pl.DT_UINT8],
    workspace: pl.Ptr[pl.DT_UINT8],
    tiling: LRNTiling,
):
    """LRN forward (TF across-channels semantics) in one section_vector.

    The ``workspace`` parameter is part of the GE task arg layout
    (``<tensors> + <workspace> + <tiling>``); LRN has no custom workspace,
    so the pointer is an unused positional placeholder that keeps the
    trailing tiling pointer arg aligned.
    """
    n_dim = tiling.n
    c_dim = tiling.c
    hw = tiling.hw
    r = tiling.r
    bias = tiling.bias
    alpha = tiling.alpha
    beta = tiling.beta
    # Tensor view INSIDE the kernel (host does zero view/reshape). The view
    # dtype comes from the compile-time io_dtype specialization.
    #   NCHW: [N*C, HW] — rows are channels, columns are merged spatial.
    #   NHWC: [N*H*W, C] — rows are spatial positions, columns are the
    #         contiguous channels (the reduction axis). Both are plain
    #         contiguous strided views of the same buffer.
    #   NHWC_PACK: [ceil(N*H*W*C/64), 64] — one packed row = 64//C consecutive
    #         positions (C | 64); a plain contiguous view of the same buffer.
    if TaskMode == LRN_MODE_NHWC:  # noqa: F821  (injected by the tiling key)
        x2d = pl.make_tensor(x, [n_dim * hw, c_dim], [c_dim, 1], dtype=io_dtype)
        y2d = pl.make_tensor(y, [n_dim * hw, c_dim], [c_dim, 1], dtype=io_dtype)
    elif TaskMode == LRN_MODE_NHWC_PACK:  # noqa: F821
        rows_view = (n_dim * hw * c_dim + LRN_PACK_W - 1) // LRN_PACK_W
        x2d = pl.make_tensor(
            x, [rows_view, LRN_PACK_W], [LRN_PACK_W, 1], dtype=io_dtype
        )
        y2d = pl.make_tensor(
            y, [rows_view, LRN_PACK_W], [LRN_PACK_W, 1], dtype=io_dtype
        )
    else:
        x2d = pl.make_tensor(x, [n_dim * c_dim, hw], [hw, 1], dtype=io_dtype)
        y2d = pl.make_tensor(y, [n_dim * c_dim, hw], [hw, 1], dtype=io_dtype)

    # ---- tile geometry from the TilingKey (per-instance constants) ----
    hw_tile = HwTile  # noqa: F821  (injected by the tiling key) fp16 lanes per VF register (a5: 128)
    lanes_f32 = hw_tile // 2  # fp32 lanes per VF register (vreg bytes / 4):
    #   fp16 is 2 B and fp32 is 4 B per element, so
    #   exactly half the fp16 lane count (a5: 64)
    c_chunk = CChunk  # noqa: F821  (injected by the tiling key) 64 (output-channel rows per task)
    c_ext = c_chunk + 2 * RTier  # noqa: F821  (injected by the tiling key) x tile physical rows: 64..160,
    #   shrunk to this instance's halo tier
    #   (worst case was c_chunk + 2*48 = 160)
    n_q = hw_tile // lanes_f32  # 2, fp32 combo column blocks per row:
    #   fp16 combo = 1 x full-register row; fp32 combo
    #   = n_q x lanes_f32-lane blocks; any even vreg
    #   width keeps n_q = 2
    #   row pitch bytes: fp16 hw_tile*2, fp32 hw_tile*4 — 32B aligned

    # ---- Tile declarations + UB(Vec) address tables (outside the section) ----
    if TaskMode == LRN_MODE_NHWC:  # noqa: F821  (injected by the tiling key)
        # NHWC combo: batched per-position channel-block tiles. Each task handles
        # up to LRN_NHWC_POS_MAX positions; the tile is [pos_max, tile_w] and the
        # actual batch m rides valid_shape. The FP32 source tile is the vf.gather
        # source (base 32B aligned); FP16 sources get an extra FP32 staging tile
        # (widen once per batch) so all window math stays FP32 and the gather
        # index is uniformly UINT32 (64 lanes). Batching amortizes the per-task
        # DMA/launch overhead that dominated the single-position version.
        #   src_w = c_chunk + 2*RTier  (halo tier width, clipped at tensor ends)
        # Physical tile width padded so Cols*elem_bytes is 32B aligned (the
        # TileType layout contract) and every slot base stays 32B aligned (the
        # vf.gather source requirement). Padding lanes cover uninitialized UB,
        # never read: gather indices are < live <= src_w <= tile_w within each row.
        nhwc_pos_max = LRN_NHWC_POS_MAX
        nhwc_src_w = c_chunk + 2 * RTier  # noqa: F821
        nhwc_tile_w = ((nhwc_src_w + 15) // 16) * 16  # 16 elem = 32B@fp16 / 64B@fp32
        # 32B-aligned UB slot offsets (gather source base alignment)
        nhwc_x_native_bytes = (
            nhwc_pos_max * nhwc_tile_w * (2 if io_dtype == pl.DT_FP16 else 4)
        )
        nhwc_x32_bytes = nhwc_pos_max * nhwc_tile_w * 4
        nhwc_y32_bytes = nhwc_pos_max * c_chunk * 4
        na_x_native = 0x00000
        na_x32 = na_x_native + ((nhwc_x_native_bytes + 31) // 32) * 32
        na_y32 = na_x32 + ((nhwc_x32_bytes + 31) // 32) * 32
        na_y16 = na_y32 + ((nhwc_y32_bytes + 31) // 32) * 32
        if io_dtype == pl.DT_FP16:
            x_native_type = pl.TileType(
                shape=[nhwc_pos_max, nhwc_tile_w],
                dtype=pl.DT_FP16,
                target_memory=pl.MemorySpace.Vec,
                valid_shape=[-1, -1],
            )
            y16_type_nh = pl.TileType(
                shape=[nhwc_pos_max, c_chunk],
                dtype=pl.DT_FP16,
                target_memory=pl.MemorySpace.Vec,
                valid_shape=[-1, -1],
            )
            x_group = pl.make_tile_group(
                type=x_native_type, addrs=[na_x_native], mutex_ids=[0]
            )
            y16_group = pl.make_tile_group(
                type=y16_type_nh, addrs=[na_y16], mutex_ids=[4]
            )
        else:
            x32_native_type = pl.TileType(
                shape=[nhwc_pos_max, nhwc_tile_w],
                dtype=pl.DT_FP32,
                target_memory=pl.MemorySpace.Vec,
                valid_shape=[-1, -1],
            )
            x_group = pl.make_tile_group(
                type=x32_native_type, addrs=[na_x_native], mutex_ids=[0]
            )
        x32_type_nh = pl.TileType(
            shape=[nhwc_pos_max, nhwc_tile_w],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        )
        y32_type_nh = pl.TileType(
            shape=[nhwc_pos_max, c_chunk],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        )
        x32_group = pl.make_tile_group(type=x32_type_nh, addrs=[na_x32], mutex_ids=[5])
        y32_group = pl.make_tile_group(type=y32_type_nh, addrs=[na_y32], mutex_ids=[6])
    elif TaskMode == LRN_MODE_NHWC_PACK:  # noqa: F821  (injected by the tiling key)
        # Packed small-C combo: one 64-lane-wide register row = 64//C positions.
        # Tiles are [PACK_ROWS, 64]; the gather source (FP32) base is 32B aligned.
        pack_rows = LRN_NHWC_PACK_ROWS
        pk_w = LRN_PACK_W
        pk_x_native_bytes = pack_rows * pk_w * (2 if io_dtype == pl.DT_FP16 else 4)
        pk_x32_bytes = pack_rows * pk_w * 4
        pk_y32_bytes = pack_rows * pk_w * 4
        pka_x_native = 0x00000
        pka_x32 = pka_x_native + ((pk_x_native_bytes + 31) // 32) * 32
        pka_y32 = pka_x32 + ((pk_x32_bytes + 31) // 32) * 32
        pka_y16 = pka_y32 + ((pk_y32_bytes + 31) // 32) * 32
        if io_dtype == pl.DT_FP16:
            pk_x_native_type = pl.TileType(
                shape=[pack_rows, pk_w],
                dtype=pl.DT_FP16,
                target_memory=pl.MemorySpace.Vec,
                valid_shape=[-1, -1],
            )
            pk_y16_type = pl.TileType(
                shape=[pack_rows, pk_w],
                dtype=pl.DT_FP16,
                target_memory=pl.MemorySpace.Vec,
                valid_shape=[-1, -1],
            )
            x_group = pl.make_tile_group(
                type=pk_x_native_type, addrs=[pka_x_native], mutex_ids=[0]
            )
            y16_group = pl.make_tile_group(
                type=pk_y16_type, addrs=[pka_y16], mutex_ids=[4]
            )
        else:
            pk_x32_native_type = pl.TileType(
                shape=[pack_rows, pk_w],
                dtype=pl.DT_FP32,
                target_memory=pl.MemorySpace.Vec,
                valid_shape=[-1, -1],
            )
            x_group = pl.make_tile_group(
                type=pk_x32_native_type, addrs=[pka_x_native], mutex_ids=[0]
            )
        pk_x32_type = pl.TileType(
            shape=[pack_rows, pk_w],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        )
        x32_group = pl.make_tile_group(type=pk_x32_type, addrs=[pka_x32], mutex_ids=[5])
        y32_group = pl.make_tile_group(type=pk_x32_type, addrs=[pka_y32], mutex_ids=[6])
    elif io_dtype == pl.DT_FP16:
        # fp16 canonical combo: x16 rotating x2 + y32 resident x1 + y16 rotating x2
        #   x16_group [c_ext,128] FP16 x2 rotating
        #   y32_group [  64,128] FP32 x1 resident
        #   y16_group [  64,128] FP16 x2 rotating
        #   total = 2*(c_ext*256) + 32768 + 2*16384 (a5 tier48: 147456 B / 253952 B)
        x16_slot_bytes = c_ext * hw_tile * 2
        y32_slot_bytes = c_chunk * hw_tile * 4
        y16_slot_bytes = c_chunk * hw_tile * 2
        va16_x0 = 0x00000
        va16_x1 = va16_x0 + x16_slot_bytes
        va16_y32 = va16_x1 + x16_slot_bytes
        va16_y0 = va16_y32 + y32_slot_bytes
        va16_y1 = va16_y0 + y16_slot_bytes
        x16_type = pl.TileType(
            shape=[c_ext, hw_tile],
            dtype=pl.DT_FP16,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        )
        y32_type = pl.TileType(
            shape=[c_chunk, hw_tile],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        )
        y16_type = pl.TileType(
            shape=[c_chunk, hw_tile],
            dtype=pl.DT_FP16,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        )
        x_group = pl.make_tile_group(
            type=x16_type, addrs=[va16_x0, va16_x1], mutex_ids=[0, 1]
        )
        y32_group = pl.make_tile_group(type=y32_type, addrs=[va16_y32], mutex_ids=[2])
        y16_group = pl.make_tile_group(
            type=y16_type, addrs=[va16_y0, va16_y1], mutex_ids=[3, 4]
        )
    else:
        # fp32 variant combo: x32 rotating x2 + y32 rotating x2
        #   x32_group [c_ext,128] FP32 x2 rotating
        #   y32_group [  64,128] FP32 x2 rotating
        #   total = 2*(c_ext*512) + 2*32768 (a5 tier48: 229376 B / 253952 B)
        x32_slot_bytes = c_ext * hw_tile * 4
        y32_out_slot_bytes = c_chunk * hw_tile * 4
        va32_x0 = 0x00000
        va32_x1 = va32_x0 + x32_slot_bytes
        va32_y0 = va32_x1 + x32_slot_bytes
        va32_y1 = va32_y0 + y32_out_slot_bytes
        x32_type = pl.TileType(
            shape=[c_ext, hw_tile],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        )
        y_out_type = pl.TileType(
            shape=[c_chunk, hw_tile],
            dtype=pl.DT_FP32,
            target_memory=pl.MemorySpace.Vec,
            valid_shape=[-1, -1],
        )
        x_group = pl.make_tile_group(
            type=x32_type, addrs=[va32_x0, va32_x1], mutex_ids=[0, 1]
        )
        y_out_group = pl.make_tile_group(
            type=y_out_type, addrs=[va32_y0, va32_y1], mutex_ids=[2, 3]
        )

    with pl.section_vector():
        core_id = pl.get_block_idx()
        num_cores = pl.get_block_num()

        if TaskMode == LRN_MODE_NHWC:  # noqa: F821  (injected by the tiling key)
            # ---- NHWC path: batched per-position channel-block sliding window ----
            # x2d is [N*H*W positions, C channels]; every position's window runs
            # along its contiguous C channels. One task = (position batch, channel
            # block): nb positions (TilingData nb, <= LRN_NHWC_POS_MAX) x one
            # c_chunk channel block with an r-channel halo on each side (clipped
            # at the position's [0, C) range). Batching amortizes the per-task
            # DMA/launch overhead. The grid-stride walk keeps consecutive waves on
            # a contiguous run of positions (same wave-locality choice as NCHW).
            pos_total = n_dim * hw
            nb = tiling.nb
            c_blks = (c_dim + c_chunk - 1) // c_chunk
            pos_blks = (pos_total + nb - 1) // nb
            total_tasks = pos_blks * c_blks
            for task_id in pl.range(core_id, total_tasks, num_cores):
                pb = task_id // c_blks
                cb = task_id % c_blks
                pos0 = pb * nb
                m = pl.min(nb, pos_total - pos0)  # positions in this task
                out_start = cb * c_chunk
                active = pl.min(c_chunk, c_dim - out_start)
                load_start = pl.max(0, out_start - r)
                load_end = pl.min(c_dim, out_start + c_chunk + r)
                live = load_end - load_start
                origin = out_start - load_start

                x_slot = x_group.next()
                pl.set_validshape(x_slot, [m, live])  # set BEFORE load
                pl.load(x_slot, x2d, [pos0, load_start])

                if io_dtype == pl.DT_FP16:
                    x32_slot = x32_group.current()
                    pl.set_validshape(x32_slot, [m, live])
                    pl.cast(x32_slot, x_slot)  # widen fp16 -> fp32 (exact)
                else:
                    x32_slot = x_slot

                y32_slot = y32_group.next()
                pl.set_validshape(y32_slot, [m, active])
                lrn_nhwc_vf(
                    x32_slot,
                    y32_slot,
                    m,
                    live,
                    origin,
                    active,
                    r,
                    nhwc_tile_w,
                    alpha,
                    bias,
                    beta,
                )

                if io_dtype == pl.DT_FP16:
                    y16_slot = y16_group.next()
                    pl.set_validshape(y16_slot, [m, active])  # same as y32 (cast)
                    pl.cast(y16_slot, y32_slot, mode=pl.RoundMode.CAST_RINT)
                    pl.store(y2d, y16_slot, [pos0, out_start])
                else:
                    pl.store(y2d, y32_slot, [pos0, out_start])
        elif TaskMode == LRN_MODE_NHWC_PACK:  # noqa: F821  (injected by the tiling key)
            # ---- Packed small-C NHWC: 64//C positions per 64-lane row ----
            # C in {8,16,32} (host-selected). Each task processes up to
            # LRN_NHWC_PACK_ROWS packed rows; the last packed row may be partial
            # (rem = P % pack positions) and is handled by a scalar-guarded task
            # with valid_shape cols = rem*C (no GM over-read / over-write).
            pos_total = n_dim * hw
            pack = LRN_PACK_W // c_dim
            full_rows = pos_total // pack
            rem = pos_total - full_rows * pack
            has_tail = pl.min(rem, 1)  # 1 if rem > 0 else 0
            nfull_tasks = (full_rows + LRN_NHWC_PACK_ROWS - 1) // LRN_NHWC_PACK_ROWS
            total_tasks = nfull_tasks + has_tail
            # log2(c_dim) for the lane-group split (c_dim in {8,16,32})
            sh = 3
            if c_dim == 32:
                sh = 5
            elif c_dim == 16:
                sh = 4
            for task_id in pl.range(core_id, total_tasks, num_cores):
                # scalar layout per task: full batches of PACK_ROWS full rows, or
                # the single trailing partial row (valid cols = rem*C).
                if task_id < nfull_tasks:
                    r0 = task_id * LRN_NHWC_PACK_ROWS
                    mr = pl.min(LRN_NHWC_PACK_ROWS, full_rows - r0)
                    cols = LRN_PACK_W
                else:
                    r0 = full_rows
                    mr = 1
                    cols = rem * c_dim
                x_slot = x_group.next()
                pl.set_validshape(x_slot, [mr, cols])
                pl.load(x_slot, x2d, [r0, 0])
                if io_dtype == pl.DT_FP16:
                    x32_slot = x32_group.current()
                    pl.set_validshape(x32_slot, [mr, cols])
                    pl.cast(x32_slot, x_slot)
                else:
                    x32_slot = x_slot
                y32_slot = y32_group.next()
                pl.set_validshape(y32_slot, [mr, cols])
                lrn_nhwc_pack_vf(
                    x32_slot, y32_slot, mr, sh, c_dim, r, alpha, bias, beta
                )
                if io_dtype == pl.DT_FP16:
                    y16_slot = y16_group.next()
                    pl.set_validshape(y16_slot, [mr, cols])
                    pl.cast(y16_slot, y32_slot, mode=pl.RoundMode.CAST_RINT)
                    pl.store(y2d, y16_slot, [r0, 0])
                else:
                    pl.store(y2d, y32_slot, [r0, 0])
        elif TaskMode == LRN_MODE_CHUNK:  # noqa: F821  (injected by the tiling key)
            # ---- CHUNK path (C > CChunk): per-image channel chunks + halo ----
            # task-grid arithmetic uses the key-frozen compile-time constants
            # (single source — no TilingData tile fields)
            c_blks = (c_dim + c_chunk - 1) // c_chunk
            hw_blks = (hw + hw_tile - 1) // hw_tile
            total_tasks = n_dim * c_blks * hw_blks

            # grid-stride task walk (kept over per-core contiguous splits
            # after measurement): with stride = num_cores every WAVE of
            # concurrent tasks covers one contiguous run of the task grid,
            # so the instantaneous GM footprint of all cores stays
            # contiguous — per-core contiguous runs instead interleave the
            # wave (core c works on tasks cW..cW+W-1), which measured
            # NET-NEGATIVE (20/26 cases slower, up to +17%; only the
            # fully-L2-resident shapes were neutral).
            for task_id in pl.range(core_id, total_tasks, num_cores):
                # task grid unravel: n outer, c_blk middle, hw_blk innermost
                # (GM access locality within one c block)
                n_idx = task_id // (c_blks * hw_blks)
                rem = task_id % (c_blks * hw_blks)
                c_blk = rem // hw_blks
                hw_blk = rem % hw_blks
                c0 = c_blk * c_chunk
                hw_off = hw_blk * hw_tile
                # halo window actually loaded (clipped to [0, C))
                g_lo = pl.max(0, c0 - r)
                g_hi = pl.min(c_dim, c0 + c_chunk + r)
                g_rows = g_hi - g_lo
                # per-task valid extents (all min/max clamps)
                c_eff = pl.min(c_chunk, c_dim - c0)
                hw_eff = pl.min(hw_tile, hw - hw_off)
                off = g_lo - c0 + r

                x_slot = x_group.next()
                pl.set_validshape(x_slot, [g_rows, hw_eff])  # set BEFORE load
                pl.load(x_slot, x2d, [n_idx * c_dim + g_lo, hw_off])

                if io_dtype == pl.DT_FP16:
                    y32_slot = y32_group.current()  # resident single slot
                    pl.set_validshape(y32_slot, [c_eff, hw_eff])
                    lrn_fp16_vf(
                        x_slot,
                        y32_slot,
                        c_eff,
                        g_rows,
                        off,
                        r,
                        hw_tile,
                        alpha,
                        bias,
                        beta,
                    )
                    y16_slot = y16_group.next()
                    pl.set_validshape(y16_slot, [c_eff, hw_eff])  # same as y32 (cast)
                    pl.cast(y16_slot, y32_slot, mode=pl.RoundMode.CAST_RINT)
                    pl.store(y2d, y16_slot, [n_idx * c_dim + c0, hw_off])
                else:
                    y_slot = y_out_group.next()
                    pl.set_validshape(y_slot, [c_eff, hw_eff])
                    lrn_fp32_vf(
                        x_slot,
                        y_slot,
                        c_eff,
                        g_rows,
                        off,
                        r,
                        hw_tile,
                        n_q,
                        lanes_f32,
                        alpha,
                        bias,
                        beta,
                    )
                    pl.store(y2d, y_slot, [n_idx * c_dim + c0, hw_off])
        else:
            # ---- BATCH path (C <= CChunk): NB whole images per task ----
            # No halo rows: consecutive images are adjacent row blocks in
            # the [N*C, HW] view and every clipped window is interior to
            # its own image. Task rows = m*C <= nb*C <= CChunk (= c_ext at
            # tier 0, the tier the host pairs with the BATCH modes).
            nb = tiling.nb
            n_blks = (n_dim + nb - 1) // nb
            hw_blks = (hw + hw_tile - 1) // hw_tile
            total_tasks = n_blks * hw_blks

            # grid-stride task walk (same interleave as the CHUNK path —
            # see the comment there for the measured wave-locality note):
            # every concurrent wave covers a contiguous run of the task
            # grid, which beat per-core contiguous runs on measurement.
            for task_id in pl.range(core_id, total_tasks, num_cores):
                # task grid unravel: n_blk outer, hw_blk innermost
                n_blk = task_id // hw_blks
                hw_blk = task_id % hw_blks
                n0 = n_blk * nb
                m = pl.min(nb, n_dim - n0)  # images in this task
                rows = m * c_dim
                hw_off = hw_blk * hw_tile
                hw_eff = pl.min(hw_tile, hw - hw_off)

                x_slot = x_group.next()
                pl.set_validshape(x_slot, [rows, hw_eff])  # set BEFORE load
                pl.load(x_slot, x2d, [n0 * c_dim, hw_off])

                if io_dtype == pl.DT_FP16:
                    y32_slot = y32_group.current()  # resident single slot
                    pl.set_validshape(y32_slot, [rows, hw_eff])
                    if TaskMode == LRN_MODE_BATCH_WHOLE:  # noqa: F821  (injected by the tiling key)
                        lrn_fp16_batch_whole_vf(
                            x_slot, y32_slot, m, c_dim, hw_tile, alpha, bias, beta
                        )
                    else:
                        lrn_fp16_batch_vf(
                            x_slot, y32_slot, m, c_dim, r, hw_tile, alpha, bias, beta
                        )
                    y16_slot = y16_group.next()
                    pl.set_validshape(y16_slot, [rows, hw_eff])  # same as y32 (cast)
                    pl.cast(y16_slot, y32_slot, mode=pl.RoundMode.CAST_RINT)
                    pl.store(y2d, y16_slot, [n0 * c_dim, hw_off])
                else:
                    y_slot = y_out_group.next()
                    pl.set_validshape(y_slot, [rows, hw_eff])
                    if TaskMode == LRN_MODE_BATCH_WHOLE:  # noqa: F821  (injected by the tiling key)
                        lrn_fp32_batch_whole_vf(
                            x_slot,
                            y_slot,
                            m,
                            c_dim,
                            hw_tile,
                            lanes_f32,
                            alpha,
                            bias,
                            beta,
                        )
                    else:
                        lrn_fp32_batch_vf(
                            x_slot,
                            y_slot,
                            m,
                            c_dim,
                            r,
                            hw_tile,
                            lanes_f32,
                            alpha,
                            bias,
                            beta,
                        )
                    pl.store(y2d, y_slot, [n0 * c_dim, hw_off])
    return
