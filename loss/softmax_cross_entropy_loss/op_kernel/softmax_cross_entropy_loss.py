# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""SoftmaxCrossEntropyLoss kernel — PyPTO DSL (OPC binary-delivery form).

Op contract (ONNX SoftmaxCrossEntropyLoss, CANN op_proto nn_norm_ops.h:2232):

    scores   [N, C] (last dim = classes), FP16/BF16/FP32, ND contiguous
    labels   [N] flattened sample indices, INT32/INT64, value in [0, C) or == ignore_index
    weights  optional [C] per-class weights, same dtype as scores
    attrs    ignore_index (INT, default 0), reduction ("none"/"sum"/"mean", default "mean")
    loss     reduction="none" -> [N] per-sample; otherwise scalar [1]
    log_prop [N, C] log_softmax(scores), always materialized

Math (numerically stable, FP32 accumulate for 16-bit inputs):

    m_i  = max_c x_ic                       (streaming running max)
    s_i  = sum_c exp(x_ic - m_i)            (streaming rescaled sum, s_i >= 1)
    log_prop_ic = (x_ic - m_i) - log(s_i)   (subtract the max first: forming m_i + log(s_i)
                                             in FP32 would absorb log(s_i) for large |x|)
    W_i  = (label_i == ignore_index) ? 0 : (weights ? weights[y_i] : 1)
    elem_i = W_i * (log(s_i) - (x_i,y_i - m_i))   (= -W_i * log_prop at label)
    loss  = reduction none: elem | sum: sum_i elem_i | mean: sum_i elem_i / sum_i W_i

Multi-core plan: rows striped over AIV threads (grid-stride over the flattened
MIX_AIC_1_2 AIV index; the tiling caps the group count at min(AIC cores,
AIV cores / 2) so every block is physically co-resident). reduction != none uses
a two-phase pattern: every AIV thread writes its (loss, weight) partials into
the workspace at the tiling-supplied fp32 offset `ws_loss_offset` (the runtime
allocates exactly the tiling-requested bytes and passes the allocation base),
bar_all drains this core's pipes, sync_all(AIV_ONLY) is the grid barrier, then
AIV thread 0 folds all `get_block_num()` partials and writes the scalar loss.
Under the JIT harness the same kernel runs with a plain tensor workspace and
offset 0.

UB layout (byte ranges, CHUNK=16384 elements, FP32 worst case 64 KB data tile):
    data tile   [0x00000, 0x10000)  single-slot group, mutex 0
    stats tiles [0x11000, 0x11800)  one single-slot group per tile, mutex 1..8
High-water 0x11800 (< 248 KB UB).

VF style note: this file targets the pypto_pro bundled with CANN 9.2.0, where
result-producing vf ops must appear in assignment form (no nested call results).
"""

from dataclasses import dataclass

import pypto_pro.language as pl
from pypto_pro.language import Vf as vf  # noqa: N813
from pypto_pro.runtime.tilingkey import TilingKeyField

FP32 = pl.DT_FP32
VL = 64  # FP32 lanes per register; UNPK widens 64 source 16-bit values per load
CHUNK = 16384  # row elements per streaming pass; 64 KB at FP32
_INITIAL_MAX = -3.0e38  # finite sentinel: exp(sentinel - m) underflows to exactly 0


# ================================================================
#  Tiling data — mirrored on the host by SoftmaxCrossEntropyLossTilingData
# ================================================================
@dataclass
class SoftmaxCrossEntropyLossTiling:
    n_rows: int  # flattened sample count N
    n_cols: int  # class count C (>= 1)
    ignore_index: int  # masked label value (INT attr)
    ws_loss_offset: int  # fp32-element offset of the partials region in workspace
    ws_size: int  # total fp32 elements of the workspace view used by the kernel


# ================================================================
#  TilingKey — Reduction (0=none 1=sum 2=mean), HasWeights (0/1),
#  LabelsInt64 (0=int32 labels, 1=int64 labels)
# ================================================================
class SoftmaxCrossEntropyLossTilingKey:
    Reduction = TilingKeyField(bits=2, values=[0, 1, 2])
    HasWeights = TilingKeyField(bits=1, values=[0, 1])
    LabelsInt64 = TilingKeyField(bits=1, values=[0, 1])


# ================================================================
#  VF helpers (all FP32 arithmetic; 16-bit IO widened via UNPK)
# ================================================================
@pl.vector_function
def _init_lane0(tile_a, tile_b):
    first_lane = vf.update_mask(1, dtype=FP32)
    zeros = vf.full(0.0, first_lane)
    vf.store_align(tile_a, zeros, first_lane, 0)
    vf.store_align(tile_b, zeros, first_lane, 0)


@pl.vector_function
def _init_stats(max_tile, sum_tile):
    first_lane = vf.update_mask(1, dtype=FP32)
    init_max = vf.full(_INITIAL_MAX, first_lane)
    zeros = vf.full(0.0, first_lane)
    vf.store_align(max_tile, init_max, first_lane, 0)
    vf.store_align(sum_tile, zeros, first_lane, 0)


@pl.vector_function
def _update_stats_f32(tile, max_tile, sum_tile, valid_cols):
    """FP32 source: VL elements per register, no widening."""
    all_lanes = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    first_lane = vf.update_mask(1, dtype=FP32)
    zeros = vf.full(0.0, all_lanes)
    max_reg = vf.load_align(max_tile, 0)
    sum_reg = vf.load_align(sum_tile, 0)
    for inner in pl.range(0, valid_cols, VL):
        active = pl.min(VL, valid_cols - inner)
        prefix = vf.update_mask(active, dtype=FP32)
        values = vf.load_align(tile, inner)
        max_broadcast = vf.full(max_reg, all_lanes)
        safe = vf.select(values, max_broadcast, prefix)
        block_max = vf.reduce_max(safe, all_lanes)
        next_max = vf.max(max_reg, block_max, first_lane)
        next_max_broadcast = vf.full(next_max, all_lanes)

        shifted = vf.sub(safe, next_max_broadcast, all_lanes)
        exponents = vf.exp(shifted, all_lanes)
        active_exponents = vf.select(exponents, zeros, prefix)
        block_sum = vf.reduce_sum(active_exponents, all_lanes)

        old_delta = vf.sub(max_reg, next_max, first_lane)
        old_scale = vf.exp(old_delta, first_lane)
        scaled_sum = vf.mul(sum_reg, old_scale, first_lane)
        next_sum = vf.add(scaled_sum, block_sum, first_lane)
        max_reg = vf.move(next_max, all_lanes)
        sum_reg = vf.move(next_sum, all_lanes)
    vf.store_align(max_tile, max_reg, first_lane, 0)
    vf.store_align(sum_tile, sum_reg, first_lane, 0)


@pl.vector_function
def _update_stats_unpk(tile, max_tile, sum_tile, valid_cols):
    """16-bit source (FP16/BF16): order-preserving UNPK widen to FP32, 64 per load."""
    all_lanes = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    first_lane = vf.update_mask(1, dtype=FP32)
    zeros = vf.full(0.0, all_lanes)
    max_reg = vf.load_align(max_tile, 0)
    sum_reg = vf.load_align(sum_tile, 0)
    for inner in pl.range(0, valid_cols, VL):
        active = pl.min(VL, valid_cols - inner)
        prefix = vf.update_mask(active, dtype=FP32)
        expanded = vf.load_align(tile, inner, dist=pl.LoadDist.UNPK)
        values = vf.astype(expanded, prefix, dtype=FP32, layout=pl.CastLayout.ZERO)

        max_broadcast = vf.full(max_reg, all_lanes)
        safe = vf.select(values, max_broadcast, prefix)
        block_max = vf.reduce_max(safe, all_lanes)
        next_max = vf.max(max_reg, block_max, first_lane)
        next_max_broadcast = vf.full(next_max, all_lanes)

        shifted = vf.sub(safe, next_max_broadcast, all_lanes)
        exponents = vf.exp(shifted, all_lanes)
        active_exponents = vf.select(exponents, zeros, prefix)
        block_sum = vf.reduce_sum(active_exponents, all_lanes)

        old_delta = vf.sub(max_reg, next_max, first_lane)
        old_scale = vf.exp(old_delta, first_lane)
        scaled_sum = vf.mul(sum_reg, old_scale, first_lane)
        next_sum = vf.add(scaled_sum, block_sum, first_lane)
        max_reg = vf.move(next_max, all_lanes)
        sum_reg = vf.move(next_sum, all_lanes)
    vf.store_align(max_tile, max_reg, first_lane, 0)
    vf.store_align(sum_tile, sum_reg, first_lane, 0)


@pl.vector_function
def _write_log_sum(sum_tile, ls_tile):
    """ls = log(s); s >= 1 always (the max element contributes exp(0)=1).

    The row max stays in max_tile: consumers form (x - max) first and only then
    subtract ls, so log(s) is never absorbed by a large max in FP32.
    """
    first_lane = vf.update_mask(1, dtype=FP32)
    sum_reg = vf.load_align(sum_tile, 0)
    log_sum = vf.log(sum_reg, first_lane)
    vf.store_align(ls_tile, log_sum, first_lane, 0)


@pl.vector_function
def _emit_logprob_f32(tile, max_tile, ls_tile, active):
    """FP32 group at fixed tile position 0: log_prop = (x - max) - ls.

    The driver loop supplies the GM coordinate; all VF offsets are compile-time
    constants (this pypto build drops runtime offsets in store_align).
    """
    all_lanes = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    max_reg = vf.load_align(max_tile, 0)
    max_broadcast = vf.full(max_reg, all_lanes)
    ls_reg = vf.load_align(ls_tile, 0)
    ls_broadcast = vf.full(ls_reg, all_lanes)
    store_mask = vf.update_mask(active, dtype=FP32)
    values = vf.load_align(tile, 0)
    shifted = vf.sub(values, max_broadcast, all_lanes)
    lp = vf.sub(shifted, ls_broadcast, all_lanes)
    vf.store_align(tile, lp, store_mask, 0)


@pl.vector_function
def _emit_logprob_unpk(tile, max_tile, ls_tile, active):
    """16-bit group (<=128 elements) at fixed tile position 0: (x - max) - ls.

    Two UNPK loads (64 source values each) at constant offsets 0 and 64, FP32
    subtract, two ZERO-layout narrowings, de_interleave packs 128 dense io
    values, and one masked store at constant offset 0 writes them back.
    """
    all_lanes = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    max_reg = vf.load_align(max_tile, 0)
    max_broadcast = vf.full(max_reg, all_lanes)
    ls_reg = vf.load_align(ls_tile, 0)
    ls_broadcast = vf.full(ls_reg, all_lanes)

    active_a = pl.min(active, VL)
    active_b = active - active_a
    mask_a = vf.update_mask(active_a, dtype=FP32)
    mask_b = vf.update_mask(active_b, dtype=FP32)

    expanded_a = vf.load_align(tile, 0, dist=pl.LoadDist.UNPK)
    values_a = vf.astype(expanded_a, mask_a, dtype=FP32, layout=pl.CastLayout.ZERO)
    expanded_b = vf.load_align(tile, VL, dist=pl.LoadDist.UNPK)
    values_b = vf.astype(expanded_b, mask_b, dtype=FP32, layout=pl.CastLayout.ZERO)

    shifted_a = vf.sub(values_a, max_broadcast, all_lanes)
    shifted_b = vf.sub(values_b, max_broadcast, all_lanes)
    lp_a = vf.sub(shifted_a, ls_broadcast, all_lanes)
    lp_b = vf.sub(shifted_b, ls_broadcast, all_lanes)
    narrow_a = vf.astype(lp_a, mask_a, dtype=io_dtype, layout=pl.CastLayout.ZERO)  # noqa: F821  (datatype-key injected)
    narrow_b = vf.astype(lp_b, mask_b, dtype=io_dtype, layout=pl.CastLayout.ZERO)  # noqa: F821  (datatype-key injected)
    packed, packed_aux = vf.de_interleave(narrow_a, narrow_b)
    out_mask = vf.update_mask(active, dtype=io_dtype)  # noqa: F821  (datatype-key injected)
    vf.store_align(tile, packed, out_mask, 0)


@pl.vector_function
def _row_loss_f32(elem_tile, max_tile, ls_tile, target, weight):
    """elem = weight * (ls - (x[row, y] - max)); FP32 output tile."""
    first_lane = vf.update_mask(1, dtype=FP32)
    max_reg = vf.load_align(max_tile, 0)
    ls_reg = vf.load_align(ls_tile, 0)
    target_reg = vf.full(target, first_lane, dtype=FP32)
    weight_reg = vf.full(weight, first_lane, dtype=FP32)
    gap = vf.sub(max_reg, target_reg, first_lane)
    diff = vf.add(gap, ls_reg, first_lane)
    elem = vf.mul(diff, weight_reg, first_lane)
    vf.store_align(elem_tile, elem, first_lane, 0)


@pl.vector_function
def _row_loss_narrow(io_tile, max_tile, ls_tile, target, weight):
    """Same scalar, narrowed into the io-dtype staging tile (lane 0)."""
    first_lane = vf.update_mask(1, dtype=FP32)
    all16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=io_dtype)  # noqa: F821  (datatype-key injected)
    max_reg = vf.load_align(max_tile, 0)
    ls_reg = vf.load_align(ls_tile, 0)
    if io_dtype == pl.DT_BF16:  # noqa: F821  (datatype-key injected)
        # bf16: the a5 scalar unit has no bf16<->f32 conversion, so the io-dtype scalars are
        # broadcast as io-dtype vectors and promoted with a vector cast, and the result is
        # narrowed with an all-lane vector cast (only lane 0 is consumed by the later store)
        all_lanes = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
        target_io = vf.full(target, all16, dtype=io_dtype)  # noqa: F821  (datatype-key injected)
        target_reg = vf.astype(
            target_io, all_lanes, dtype=FP32, layout=pl.CastLayout.ZERO
        )
        weight_io = vf.full(weight, all16, dtype=io_dtype)  # noqa: F821  (datatype-key injected)
        weight_reg = vf.astype(
            weight_io, all_lanes, dtype=FP32, layout=pl.CastLayout.ZERO
        )
        gap = vf.sub(max_reg, target_reg, all_lanes)
        diff = vf.add(gap, ls_reg, all_lanes)
        elem = vf.mul(diff, weight_reg, all_lanes)
        narrow = vf.astype(elem, all_lanes, dtype=io_dtype, layout=pl.CastLayout.ZERO)  # noqa: F821  (datatype-key injected)
    else:
        target_reg = vf.full(target, first_lane, dtype=FP32)
        weight_reg = vf.full(weight, first_lane, dtype=FP32)
        gap = vf.sub(max_reg, target_reg, first_lane)
        diff = vf.add(gap, ls_reg, first_lane)
        elem = vf.mul(diff, weight_reg, first_lane)
        narrow = vf.astype(elem, first_lane, dtype=io_dtype, layout=pl.CastLayout.ZERO)  # noqa: F821  (datatype-key injected)
    vf.store_align(io_tile, narrow, all16, dist=pl.StoreDist.NORM_B16)


@pl.vector_function
def _row_accumulate(
    elem_tile, max_tile, ls_tile, acc_loss_tile, acc_w_tile, target, weight
):
    """reduction != none: elem into lane0 of elem_tile, accumulate elem/weight."""
    first_lane = vf.update_mask(1, dtype=FP32)
    max_reg = vf.load_align(max_tile, 0)
    ls_reg = vf.load_align(ls_tile, 0)
    if io_dtype == pl.DT_BF16:  # noqa: F821  (datatype-key injected)
        # bf16: promote the io-dtype scalars through vector casts (see _row_loss_narrow)
        all16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=io_dtype)  # noqa: F821  (datatype-key injected)
        all_lanes = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
        target_io = vf.full(target, all16, dtype=io_dtype)  # noqa: F821  (datatype-key injected)
        target_reg = vf.astype(
            target_io, all_lanes, dtype=FP32, layout=pl.CastLayout.ZERO
        )
        weight_io = vf.full(weight, all16, dtype=io_dtype)  # noqa: F821  (datatype-key injected)
        weight_reg = vf.astype(
            weight_io, all_lanes, dtype=FP32, layout=pl.CastLayout.ZERO
        )
        gap = vf.sub(max_reg, target_reg, first_lane)
        diff = vf.add(gap, ls_reg, first_lane)
        elem = vf.mul(diff, weight_reg, first_lane)
    else:
        target_reg = vf.full(target, first_lane, dtype=FP32)
        weight_reg = vf.full(weight, first_lane, dtype=FP32)
        gap = vf.sub(max_reg, target_reg, first_lane)
        diff = vf.add(gap, ls_reg, first_lane)
        elem = vf.mul(diff, weight_reg, first_lane)
    vf.store_align(elem_tile, elem, first_lane, 0)
    acc_loss = vf.load_align(acc_loss_tile, 0)
    acc_w = vf.load_align(acc_w_tile, 0)
    next_loss = vf.add(acc_loss, elem, first_lane)
    next_w = vf.add(acc_w, weight_reg, first_lane)
    vf.store_align(acc_loss_tile, next_loss, first_lane, 0)
    vf.store_align(acc_w_tile, next_w, first_lane, 0)


@pl.vector_function
def _store_zero_lane0(io_tile):
    first_lane = vf.update_mask(1, dtype=FP32)
    all16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=io_dtype)  # noqa: F821  (datatype-key injected)
    zeros = vf.full(0.0, first_lane)
    if io_dtype == pl.DT_BF16:  # noqa: F821  (datatype-key injected)
        # bf16: all-lane vector cast instead of the lane-0 scalar cast (see _row_loss_narrow)
        all_lanes = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
        zeros = vf.full(0.0, all_lanes)
        narrow = vf.astype(zeros, all_lanes, dtype=io_dtype, layout=pl.CastLayout.ZERO)  # noqa: F821  (datatype-key injected)
    else:
        narrow = vf.astype(zeros, first_lane, dtype=io_dtype, layout=pl.CastLayout.ZERO)  # noqa: F821  (datatype-key injected)
    vf.store_align(io_tile, narrow, all16, dist=pl.StoreDist.NORM_B16)


@pl.vector_function
def _store_zero_lane0_f32(io_tile):
    first_lane = vf.update_mask(1, dtype=FP32)
    zeros = vf.full(0.0, first_lane)
    vf.store_align(io_tile, zeros, first_lane, 0)


@pl.vector_function
def _acc_partials(acc_tile, partial_tile, active):
    """acc_lane0 += sum(first `active` lanes of partial_tile); tail lanes zeroed."""
    all_lanes = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    first_lane = vf.update_mask(1, dtype=FP32)
    zeros = vf.full(0.0, all_lanes)
    prefix = vf.update_mask(active, dtype=FP32)
    values = vf.load_align(partial_tile, 0)
    active_values = vf.select(values, zeros, prefix)
    block_sum = vf.reduce_sum(active_values, all_lanes)
    acc = vf.load_align(acc_tile, 0)
    next_acc = vf.add(acc, block_sum, first_lane)
    vf.store_align(acc_tile, next_acc, first_lane, 0)


@pl.vector_function
def _finalize(acc_loss_tile, acc_w_tile, io_tile, is_mean):
    """loss = is_mean ? total/wtotal : total; narrowed into io staging lane0."""
    first_lane = vf.update_mask(1, dtype=FP32)
    all16 = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=io_dtype)  # noqa: F821  (datatype-key injected)
    total = vf.load_align(acc_loss_tile, 0)
    if io_dtype == pl.DT_BF16:  # noqa: F821  (datatype-key injected)
        # bf16: all-lane vector cast instead of the lane-0 scalar cast (see _row_loss_narrow)
        cast_mask = vf.create_mask(pattern=pl.MaskPattern.ALL, dtype=FP32)
    else:
        cast_mask = first_lane
    if is_mean:
        wtotal = vf.load_align(acc_w_tile, 0)
        result = vf.div(total, wtotal, cast_mask)
    else:
        result = total
    narrow = vf.astype(result, cast_mask, dtype=io_dtype, layout=pl.CastLayout.ZERO)  # noqa: F821  (datatype-key injected)
    vf.store_align(io_tile, narrow, all16, dist=pl.StoreDist.NORM_B16)


@pl.vector_function
def _finalize_f32(acc_loss_tile, acc_w_tile, io_tile, is_mean):
    first_lane = vf.update_mask(1, dtype=FP32)
    total = vf.load_align(acc_loss_tile, 0)
    if is_mean:
        wtotal = vf.load_align(acc_w_tile, 0)
        result = vf.div(total, wtotal, first_lane)
    else:
        result = total
    vf.store_align(io_tile, result, first_lane, 0)


# ================================================================
#  Kernel (OPC signature: inputs -> outputs -> workspace -> tiling)
# ================================================================
@pl.jit(
    arch="a5",
    auto_mutex=True,
    tiling_key=SoftmaxCrossEntropyLossTilingKey,
    datatype={
        "scores": "io_dtype",  # noqa: F821  (datatype-key injected)
        "loss": "io_dtype",  # noqa: F821  (datatype-key injected)
        "log_prop": "io_dtype",  # noqa: F821  (datatype-key injected)
    },
)
def softmax_cross_entropy_loss(
    scores: pl.Ptr[pl.DT_UINT8],
    labels: pl.Ptr[pl.DT_UINT8],
    weights: pl.Ptr[pl.DT_UINT8],
    loss: pl.Ptr[pl.DT_UINT8],
    log_prop: pl.Ptr[pl.DT_UINT8],
    workspace: pl.Ptr[pl.DT_UINT8],
    tiling: SoftmaxCrossEntropyLossTiling,
):
    n_rows = tiling.n_rows
    n_cols = tiling.n_cols
    ignore_index = tiling.ignore_index

    x_t = pl.make_tensor(scores, [n_rows, n_cols], [n_cols, 1], dtype=io_dtype)  # noqa: F821  (datatype-key injected)
    # labels dtype rides on the tiling key (LabelsInt64), not the datatype schema:
    # configure-time codegen specializes datatype vars to FP16, which cannot
    # index; the key keeps label arithmetic integer in every specialization.
    if LabelsInt64 == 1:  # noqa: F821  (injected by the tiling key)
        label_tensor_dtype = pl.DT_INT64
    else:
        label_tensor_dtype = pl.DT_INT32
    labels_t = pl.make_tensor(labels, [n_rows], [1], dtype=label_tensor_dtype)
    loss_t = pl.make_tensor(loss, [n_rows], [1], dtype=io_dtype)  # noqa: F821  (datatype-key injected)
    log_prob_t = pl.make_tensor(log_prop, [n_rows, n_cols], [n_cols, 1], dtype=io_dtype)  # noqa: F821  (datatype-key injected)
    if HasWeights == 1:  # noqa: F821  (injected by the tiling key)
        weights_t = pl.make_tensor(weights, [n_cols], [1], dtype=io_dtype)  # noqa: F821  (datatype-key injected)

    # FP32: plain loads; FP16/BF16: UNPK widen
    is_wide = io_dtype == pl.DT_FP32  # noqa: F821  (datatype-key injected)

    # NOTE: each tile is its own single-slot group (portable across pypto versions:
    # multi-slot groups only support next()/current(), not constant slot indexing).
    data_type = pl.TileType(
        shape=[1, CHUNK],
        dtype=io_dtype,  # noqa: F821  (datatype-key injected)
        target_memory=pl.MemorySpace.Vec,
        valid_shape=[-1, -1],
    )
    stats_type = pl.TileType(
        shape=[1, VL], dtype=FP32, target_memory=pl.MemorySpace.Vec
    )
    if is_wide:
        io_type = stats_type
    else:
        # 16-bit staging tile: [1, 2*VL] io values = same 256-byte footprint
        io_type = pl.TileType(
            shape=[1, 2 * VL],
            dtype=io_dtype,  # noqa: F821  (datatype-key injected)
            target_memory=pl.MemorySpace.Vec,
        )
    data_group = pl.make_tile_group(type=data_type, addrs=[0x0000], mutex_ids=[0])
    max_group = pl.make_tile_group(type=stats_type, addrs=[0x11000], mutex_ids=[1])
    sum_group = pl.make_tile_group(type=stats_type, addrs=[0x11100], mutex_ids=[2])
    ls_group = pl.make_tile_group(type=stats_type, addrs=[0x11200], mutex_ids=[3])
    acc_loss_group = pl.make_tile_group(type=stats_type, addrs=[0x11300], mutex_ids=[4])
    acc_w_group = pl.make_tile_group(type=stats_type, addrs=[0x11400], mutex_ids=[5])
    elem_group = pl.make_tile_group(type=stats_type, addrs=[0x11500], mutex_ids=[6])
    io_group = pl.make_tile_group(type=io_type, addrs=[0x11600], mutex_ids=[7])
    partial_group = pl.make_tile_group(type=stats_type, addrs=[0x11700], mutex_ids=[8])

    with pl.section_vector():
        data_tile = data_group.next()
        max_tile = max_group.next()
        sum_tile = sum_group.next()
        ls_tile = ls_group.next()
        acc_loss_tile = acc_loss_group.next()
        acc_w_tile = acc_w_group.next()
        elem_tile = elem_group.next()
        io_tile = io_group.next()
        partial_tile = partial_group.next()

        if Reduction != 0:  # noqa: F821  (injected by the tiling key)
            _init_lane0(acc_loss_tile, acc_w_tile)

        for row in pl.range(pl.get_block_idx(), n_rows, pl.get_block_num()):
            # ---- pass 1: streaming row max + rescaled exp sum ----
            _init_stats(max_tile, sum_tile)
            for chunk in pl.range(0, n_cols, CHUNK):
                valid_cols = pl.min(CHUNK, n_cols - chunk)
                pl.set_validshape(data_tile, [1, valid_cols])
                pl.load(data_tile, x_t, [row, chunk])
                if is_wide:
                    _update_stats_f32(data_tile, max_tile, sum_tile, valid_cols)
                else:
                    _update_stats_unpk(data_tile, max_tile, sum_tile, valid_cols)
            _write_log_sum(sum_tile, ls_tile)

            # ---- pass 2: log_prop = (x - max) - log(s) (always materialized) ----
            # Group loop in the driver: pl.load/pl.store accept runtime GM
            # coordinates, while every VF offset stays the constant 0 (this
            # pypto build drops runtime offsets in vf.store_align).
            if is_wide:
                group = VL
            else:
                group = 2 * VL
            for off in pl.range(0, n_cols, group):
                active = pl.min(group, n_cols - off)
                pl.set_validshape(data_tile, [1, active])
                pl.load(data_tile, x_t, [row, off])
                if is_wide:
                    _emit_logprob_f32(data_tile, max_tile, ls_tile, active)
                else:
                    _emit_logprob_unpk(data_tile, max_tile, ls_tile, active)
                pl.store(log_prob_t, data_tile, [row, off])

            # ---- per-sample loss ----
            label = pl.getval(labels_t, row)
            if label == ignore_index:
                if Reduction == 0:  # noqa: F821
                    if is_wide:
                        _store_zero_lane0_f32(io_tile)
                    else:
                        _store_zero_lane0(io_tile)
                    pl.set_validshape(io_tile, [1, 1])
                    pl.store(loss_t, io_tile, [row])
            else:
                if HasWeights == 1:  # noqa: F821
                    weight = pl.getval(weights_t, label)
                else:
                    weight = 1.0
                target = pl.getval(x_t, row * n_cols + label)
                if Reduction == 0:  # noqa: F821
                    if is_wide:
                        _row_loss_f32(elem_tile, max_tile, ls_tile, target, weight)
                        pl.set_validshape(elem_tile, [1, 1])
                        pl.store(loss_t, elem_tile, [row])
                    else:
                        _row_loss_narrow(io_tile, max_tile, ls_tile, target, weight)
                        pl.set_validshape(io_tile, [1, 1])
                        pl.store(loss_t, io_tile, [row])
                else:
                    _row_accumulate(
                        elem_tile,
                        max_tile,
                        ls_tile,
                        acc_loss_tile,
                        acc_w_tile,
                        target,
                        weight,
                    )

        # ---- cross-block reduction: owned partials + grid barrier + block-0 fold ----
        if Reduction != 0:  # noqa: F821
            # workspace 仅在 reduction!=none 时使用；reduction==none 时 tiling.ws_size==0，
            # 这里才创建 ws_t，避免对未分配的假 workspace 指针做 MTE 访问。
            ws_t = pl.make_tensor(
                workspace, [1, tiling.ws_size], [tiling.ws_size, 1], dtype=FP32
            )
            n_blocks = pl.get_block_num()
            block_idx = pl.get_block_idx()
            pl.set_validshape(acc_loss_tile, [1, 1])
            pl.store(ws_t, acc_loss_tile, [0, tiling.ws_loss_offset + block_idx])
            pl.set_validshape(acc_w_tile, [1, 1])
            pl.store(
                ws_t, acc_w_tile, [0, tiling.ws_loss_offset + n_blocks + block_idx]
            )

            pl.system.bar_all()
            pl.system.sync_all(core_type=pl.SyncCoreType.AIV_ONLY)

            if block_idx == 0:
                _init_lane0(acc_loss_tile, acc_w_tile)
                for base in pl.range(0, n_blocks, VL):
                    active = pl.min(VL, n_blocks - base)
                    pl.set_validshape(partial_tile, [1, active])
                    pl.load(partial_tile, ws_t, [0, tiling.ws_loss_offset + base])
                    _acc_partials(acc_loss_tile, partial_tile, active)
                    pl.load(
                        partial_tile, ws_t, [0, tiling.ws_loss_offset + n_blocks + base]
                    )
                    _acc_partials(acc_w_tile, partial_tile, active)
                if is_wide:
                    _finalize_f32(
                        acc_loss_tile,
                        acc_w_tile,
                        io_tile,
                        Reduction == 2,  # noqa: F821
                    )
                else:
                    _finalize(
                        acc_loss_tile,
                        acc_w_tile,
                        io_tile,
                        Reduction == 2,  # noqa: F821
                    )
                pl.set_validshape(io_tile, [1, 1])
                pl.store(loss_t, io_tile, [0])
