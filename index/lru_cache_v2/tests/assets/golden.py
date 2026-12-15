#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""LRUCacheV2 test assets: golden + pre_compare + tolerance (TTK TestSpec).

Registered: kernel + GEIR (GEIR reuses the kernel TestSpec). The operator is
GE IR graph mode only (aclnn_exclude), so no aclnn/e2e route is registered.

Reference implementation policy (GOLDEN.05): no qualified direct competitor
exists for this operator, so the reference is a composition of basic torch
operators; NumPy never takes part in the reference math. ``lru_cache_v2_golden``
only bridges the framework's numpy arrays to/from torch and does the
metadata checks. ``_torch_compute`` (the cross_check third_party) is an
independently structured torch implementation — flat pass + composite-key
argsort — so the three-way comparison stays meaningful.

Tolerance: float outputs (data / cache) use the standard three-way
``cross_check`` (level L0) so that TTK actually runs golden / NPU /
third_party against each other; ``level`` is a cross_check-only key and
``third_party`` is only consumed under cross_check. int outputs keep
binary_equal — cross_check supports fp16/bf16/fp32 only and the int outputs
carry exact semantics (a difference of 1 is a defect).

customize_inputs: TTK generates tags fully at random, which would place
stale values in foreign sets — their eviction write-backs race across lanes
on the NPU (undefined winner), so precision cases must start from the
well-formed cache state the hook builds (tags projected into their home
sets; see lru_cache_v2_customize_inputs). It is an input-generation hook, not
the reference, and may use NumPy.

Semantics (README.md, op_kernel/arch35/lru_cache_v2.h):
    layout:   way_num is fixed to 64, set_num = tag_num // 64,
              set = (index >> log2(pre_route_count)) % set_num
    recency:  one stamp per cache slot plus a call counter, kept in the
              kernel workspace ACROSS calls. Every call (flush included)
              takes the next counter value as its timestamp; a slot that is
              hit or loaded gets that timestamp. "Least recently used" is
              therefore measured across calls, not within one call.
    tag:      a tag value outside [0, N) is an EMPTY slot: it never matches
              an index (miss) and is never written back.
    index:    an index outside [0, N) is a miss that is neither exchanged
              nor counted as overflow (offset -1).
    The operator runs in TWO PHASES, which is what makes it differ from a
    plain sequential LRU walk:
    phase 1 (classify): every index is classified as hit/miss against the
              INITIAL tag state; no tag is modified in this phase, so a later
              access to an index that missed earlier in the same call is
              still a miss.
              hit:  index_offset_list[i] = (set*64 + way) * embedding_dim
                    (element offset into the flattened cache, -1 on miss),
                    the way is stamped with this call's timestamp and the
                    set's cache_count grows by one (hit OCCURRENCES, repeated
                    hits included — reference cache_cnt)
              miss: index_offset_list[i] = -1, the index is appended to its
                    set's miss list (in index_list order)
    phase 2 (exchange): each set independently replays its miss list. A set
              can take (way_num - cache_count) misses; the k-th of them
              evicts the k-th way in the set's victim order: ascending stamp,
              ties resolved to the HIGHEST way index. Ways hit in this call
              carry the largest stamp and
              so are never chosen.
              data[victim_tag] = cache[victim slot]   (write back; skipped
                    for an empty victim slot),
              cache[victim slot] = data[index]        (load, IN PLACE:
                    data and the data output alias the same storage, so a
                    row written back by an earlier exchange is what a later
                    exchange reads),
              tag[victim slot]  = index, stamp[victim slot] = call timestamp
              The misses a set could NOT take are its OVERFLOW and are what
              the operator reports: not_in_cache_index_list holds them (in
              index_list order here; the kernel allocates slots with a
              cross-set atomic, so only the multiset is defined) and
              not_in_cache_number counts them. When a set is hit at least
              way_num times in one call, every miss of that set overflows.
    flush (is_last_call == 1, exactly 1 — any other value is an incremental
    call): data[tag[slot]] = cache[slot] for
              every non-empty slot (last slot wins on duplicate tags);
              the call counter still advances; index_offset_list,
              not_in_cache_index_list and not_in_cache_number are written
              as 0, which makes the outputs independent of the output
              buffer's initial content (TTK fills non-in-place outputs with
              1, for one).
              The golden returns all three zero-filled.

Implementation notes:
- data / cache / tag are in-place updated (input and output share the same
  name), the golden computes the post-update state directly.
- Cross-call state: a single case (no ``time_stamp`` argument) models the
  first call on a fresh, zero-initialised workspace, so its LRU order is
  "touched in this call" before "never touched". Tests chain calls by
  passing an int64 array of length tag_num + 1 (stamps, then the counter)
  which is updated in place. ``thread_num`` sets the lane count of the
  replay model (the kernel launches 512 threads).
- The kernel allocates not_in_cache slots with an atomic counter racing
  across sets, so the ORDER of the first not_in_cache_number entries of
  not_in_cache_index_list is not deterministic: pre_compare sorts that head
  on both sides and clears the tail (the kernel never writes it).
- Case CSV: tag_num must be a multiple of 64 and pre_route_count a power
  of 2 (the tiling rejects invalid cases upstream). index values outside
  [0, N) are accepted by the golden and the kernel alike (miss, no exchange,
  no overflow), so cases may exercise that branch.
- Dtypes follow the operator prototype (op_graph/lru_cache_v2_proto.h):
  index_list / tag / is_last_call accept int32|int64; data / cache accept
  any floating dtype — float16/float32 by the prototype, and float64 when
  TTK promotes the golden (mix_tolerance and cross_check both do; precision
  is supplied by TTK; the operator only moves data, so any float width is
  exact).
"""

import numpy

# Registration notes (mirrors quant/wts_arq/tests/assets/golden.py):
# - Two registries: "__spec__" feeds the new TestSpec loader (class form,
#   carries golden/pre_compare/tolerance as a whole); "__golden__" feeds
#   the legacy CustomPluginManager compat layer — the geir golden generation
#   still scans it ("Scanning custom golden for type: kernel" in ttk logs),
#   so both tables are needed for full pathway coverage.
# - Two op-name keys in each table: the kernel route addresses the operator
#   by its lowercase kernel name "lru_cache_v2" (the ops-info / kernel
#   name), while the GEIR route builds the graph from the operator IR, so
#   the CSV op_name there must be the REG_OP type name "LRUCacheV2"
#   (ProtoLoader resolves REG_OP names only).
__golden__ = {
    "kernel": {
        "lru_cache_v2": "lru_cache_v2_golden",
        "LRUCacheV2": "lru_cache_v2_golden",
    },
}

__spec__ = {
    "lru_cache_v2": "LruCacheV2TestSpec",
    "LRUCacheV2": "LruCacheV2TestSpec",
}

WAY_NUM = 64

_INT32_MAX = int(numpy.iinfo(numpy.int32).max)


def _check_offset_fits_int32(is_int32, tag_num, emb):
    """index_offset_list is a flattened-cache element offset up to
    (tag_num - 1) * emb, cast to the index dtype on output. On the int32 path
    a larger product would wrap silently (a cast does not raise) and the
    golden would then AGREE with a wrapping kernel, hiding the defect —
    refuse the shape exactly as the tiling does."""
    if is_int32 and (tag_num - 1) * emb > _INT32_MAX:
        raise ValueError(
            f"index_offset_list would overflow int32: (tag_num - 1) * embedding_dim = {(tag_num - 1) * emb} "
            f"exceeds INT32_MAX; the tiling rejects this shape on the int32 path (use int64 indices)"
        )


_TOL_KERNEL = {
    # float outputs (data / cache): standard three-way cross_check at level
    # L0 — the loosest preset. `level` is read by cross_check only and the
    # declared third_party is consumed under cross_check only, so this is the
    # configuration that actually runs golden / NPU / third_party together.
    "float16": {"standard": "cross_check", "level": "L0"},
    "float32": {"standard": "cross_check", "level": "L0"},
    # int outputs carry exact semantics (a difference of 1 is a defect) and
    # cross_check supports fp16/bf16/fp32 only.
    "int32": {"standard": "binary_equal"},
    "int64": {"standard": "binary_equal"},
}


def _check_meta(idx_dtype, data, cache, tag, last_dtype, pre_route_count):
    """Metadata checks (no reference math): dtype contract of the prototype,
    index range, tag_num multiple of way_num, pre_route_count a power of 2."""
    import torch

    if idx_dtype not in (torch.int32, torch.int64) or tag.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError(
            f"index_list / tag dtype must be int32 or int64 (operator prototype); "
            f"got index_list={idx_dtype}, tag={tag.dtype}"
        )
    if tag.dtype != idx_dtype or last_dtype != idx_dtype:
        raise ValueError(
            f"tag / is_last_call dtype must equal index_list dtype {idx_dtype} "
            f"(got tag={tag.dtype}, is_last_call={last_dtype})"
        )
    if not data.is_floating_point():
        raise ValueError(f"data dtype {data.dtype} must be a floating type")
    tag_num = int(tag.numel())
    if tag_num <= 0 or tag_num % WAY_NUM != 0:
        raise ValueError(
            f"tag size {tag_num} must be a positive multiple of way_num {WAY_NUM}"
        )
    emb = int(data.shape[-1])
    if emb <= 0:
        raise ValueError(f"data embedding_dim must be positive, got {emb}")
    pre_route_count = int(pre_route_count)
    if pre_route_count < 1 or (pre_route_count & (pre_route_count - 1)) != 0:
        raise ValueError(f"pre_route_count {pre_route_count} must be a power of 2")
    return tag_num, emb, pre_route_count


def _lru_cache_v2_torch(
    index_t,
    data_t,
    cache_t,
    tag_t,
    last_t,
    pre_route_count,
    time_stamp_t=None,
    thread_num=512,
):
    """Reference implementation: basic torch operators only (GOLDEN.05).

    Control flow is Python (the per-set exchange is sequential by nature);
    every value is produced by a torch op. Structure: vectorised
    classification of index_list (chunked [n, way_num] tag compare against
    each index's own set), stable argsort grouping of the misses, per-set
    torch argsort of a composite key for the victim order.
    """
    import torch

    tag_num, emb, pre_route_count = _check_meta(
        index_t.dtype, data_t, cache_t, tag_t, last_t.dtype, pre_route_count
    )
    idx = index_t.detach().reshape(-1).to(torch.int64)
    rows = int(data_t.shape[0])
    set_num = tag_num // WAY_NUM
    shift = pre_route_count.bit_length() - 1
    n = int(idx.numel())
    _check_offset_fits_int32(index_t.dtype == torch.int32, tag_num, emb)
    if int(cache_t.numel()) != tag_num * emb:
        raise ValueError(
            f"cache size {int(cache_t.numel())} must equal tag_num * embedding_dim = {tag_num * emb}"
        )

    # An index outside [0, rows) is a MISS that is neither exchanged nor
    # counted as overflow (the kernel skips it the same way); its offset
    # stays -1. Keep it out of the set arithmetic: a negative index would
    # index the wrong set.
    in_range = (idx >= 0) & (idx < rows)
    safe_idx = torch.where(in_range, idx, torch.zeros_like(idx))

    # Cross-call state: stamps[0..tag_num) + counter. A fresh workspace is
    # zero-initialised (verified on device); every call, flush included,
    # takes the next counter value as its timestamp.
    if time_stamp_t is None:
        state = torch.zeros(tag_num + 1, dtype=torch.int64)
    else:
        if time_stamp_t.dtype != torch.int64 or time_stamp_t.numel() != tag_num + 1:
            raise ValueError("time_stamp must be an int64 tensor of length tag_num + 1")
        state = time_stamp_t
    state[tag_num] = state[tag_num] + 1
    iterate_ts = int(state[tag_num])

    out_data = data_t.clone()
    out_cache = cache_t.reshape(tag_num, emb).clone()
    # clone: for an int64 tag input .to(int64) is a no-op that would alias
    # the caller's array, and phase 2 writes into out_tag in place
    out_tag = tag_t.detach().reshape(-1).to(torch.int64).clone()
    idx_dtype = index_t.dtype
    tag_dtype = tag_t.dtype

    if int(last_t.detach().reshape(-1)[0]) == 1:
        # flush: data[tag[slot]] = cache[slot]; empty slots are skipped
        valid = ((out_tag >= 0) & (out_tag < rows)).nonzero().flatten().tolist()
        for slot in valid:
            out_data[int(out_tag[slot])] = out_cache[slot]
        return [
            out_data,
            out_cache.reshape(cache_t.shape),
            out_tag.to(tag_dtype),
            torch.zeros(n, dtype=idx_dtype),
            torch.zeros(n, dtype=idx_dtype),
            torch.zeros(1, dtype=idx_dtype),
        ]

    # Phase 1: classify against the INITIAL tags. An index can only hit
    # inside its own set; the first matching way wins (vcmpvs/vreduce).
    sets = (safe_idx >> shift) % set_num
    tag_sets = out_tag.reshape(set_num, WAY_NUM)  # view, read-only here
    is_hit = torch.zeros(n, dtype=torch.bool)
    hit_way = torch.zeros(n, dtype=torch.int64)
    chunk = 1 << 20
    for start in range(0, n, chunk):
        sl = slice(start, min(n, start + chunk))
        eq = tag_sets.index_select(0, sets[sl]) == safe_idx[sl].unsqueeze(1)
        is_hit[sl] = eq.any(dim=1)
        hit_way[sl] = eq.to(torch.int64).argmax(dim=1)
    is_hit = is_hit & in_range
    offsets = torch.where(
        is_hit,
        (sets * WAY_NUM + hit_way) * emb,
        torch.full((n,), -1, dtype=torch.int64),
    )
    hit_cnt = torch.bincount(sets[is_hit], minlength=set_num)  # hit occurrences per set
    hit_stamps = torch.zeros(set_num, WAY_NUM, dtype=torch.int64)
    hit_stamps[sets[is_hit], hit_way[is_hit]] = iterate_ts

    # Miss list per set in index_list order: stable argsort of the miss positions
    # by their set, then bincount for the per-set counts / starts.
    miss_pos = (
        ((~is_hit) & in_range).nonzero().flatten()
    )  # out-of-range: not exchanged, not overflow
    miss_sets = sets[miss_pos]
    order = torch.argsort(miss_sets, stable=True)
    miss_pos = miss_pos[order]
    miss_cnt = torch.bincount(miss_sets, minlength=set_num)
    miss_start = torch.cumsum(miss_cnt, 0) - miss_cnt

    # Phase 2: per set. Victim order = ascending stamp, ties -> highest way,
    # encoded as the composite key stamp * way_num + (way_num - 1 - way).
    stamps = state[:tag_num].reshape(set_num, WAY_NUM).clone()
    stamps = torch.where(hit_stamps > 0, hit_stamps, stamps)
    way_desc = WAY_NUM - 1 - torch.arange(WAY_NUM, dtype=torch.int64)
    events = [[] for _ in range(set_num)]  # (victim_tag, victim_slot, miss_index)
    overflow_pos = []
    hit_cnt_l = hit_cnt.tolist()
    miss_cnt_l = miss_cnt.tolist()
    miss_start_l = miss_start.tolist()
    miss_pos_l = miss_pos.tolist()
    for s in range(set_num):
        total = miss_cnt_l[s]
        if total == 0:
            continue
        base = s * WAY_NUM
        quota = max(0, WAY_NUM - hit_cnt_l[s])
        processed = min(total, quota)
        pos_list = miss_pos_l[miss_start_l[s] : miss_start_l[s] + total]
        overflow_pos.extend(pos_list[processed:])
        if processed == 0:
            continue
        victims = torch.argsort(stamps[s] * WAY_NUM + way_desc)[:processed].tolist()
        for k, vw in enumerate(victims):
            victim_tag = int(out_tag[base + vw])
            x = int(idx[pos_list[k]])
            events[s].append((victim_tag, base + vw, x))
            out_tag[base + vw] = x
            stamps[s, vw] = iterate_ts
    state[:tag_num] = stamps.reshape(-1)

    # Replay the exchanges in the kernel's execution model: set s is owned by
    # lane s % thread_num, a lane runs its sets one after another, lanes run
    # concurrently. With well-formed tags no two sets touch the same data
    # row, so only the per-lane order matters. An empty victim slot (tag out
    # of range) is never written back.
    for tid in range(min(thread_num, set_num)):
        for s in range(set_num):
            if s % thread_num != tid:
                continue
            for victim_tag, victim_slot, x in events[s]:
                if 0 <= victim_tag < rows:
                    out_data[victim_tag] = out_cache[victim_slot]
                out_cache[victim_slot] = out_data[x]

    overflow_count = len(overflow_pos)
    overflow_list = torch.zeros(n, dtype=idx_dtype)
    if overflow_count:
        pos = torch.tensor(sorted(overflow_pos), dtype=torch.int64)
        overflow_list[:overflow_count] = idx.index_select(0, pos).to(idx_dtype)
    return [
        out_data,
        out_cache.reshape(cache_t.shape),
        out_tag.to(tag_dtype),
        offsets.to(idx_dtype),
        overflow_list,
        torch.tensor([overflow_count], dtype=idx_dtype),
    ]


def lru_cache_v2_golden(
    index_list, data, cache, tag, is_last_call, pre_route_count=1, **kwargs
):
    """TTK golden for lru_cache_v2 (kernel/GEIR route): numpy in/out.

    Pure bridging (GOLDEN.05): the inputs are moved to torch, the reference
    is computed by _lru_cache_v2_torch, the outputs are moved back. ``time_stamp``
    (int64 array of length tag_num + 1: stamps, then the counter) chains
    calls and is updated in place; without it the first call on a fresh,
    zero-initialised workspace is modelled. ``thread_num`` sets the lane
    count of the replay model (the kernel launches 512 threads).
    """
    import torch

    time_stamp = kwargs.get("time_stamp")
    thread_num = int(kwargs.get("thread_num", 512))
    outs = _lru_cache_v2_torch(
        torch.as_tensor(numpy.ascontiguousarray(index_list)),
        torch.as_tensor(numpy.ascontiguousarray(data)),
        torch.as_tensor(numpy.ascontiguousarray(cache)),
        torch.as_tensor(numpy.ascontiguousarray(tag)),
        torch.as_tensor(numpy.ascontiguousarray(is_last_call)),
        pre_route_count,
        None
        if time_stamp is None
        else torch.as_tensor(numpy.ascontiguousarray(time_stamp)),
        thread_num,
    )
    return [o.numpy() if isinstance(o, torch.Tensor) else o for o in outs]


def lru_cache_v2_pre_compare(*outputs, **kwargs):
    """Order-agnostic normalization for not_in_cache_index_list.

    TTK invoke_pre_compare passes ALL device outputs first, then ALL goldens
    (ttk/core_modules/common/comparison/comparison.py: func(*outputs, *goldens)).
    For this six-output operator the 12 positional args are:
        outputs[0..5]  = NPU data, cache, tag, index_offset_list,
                        not_in_cache_index_list, not_in_cache_number
        outputs[6..11] = golden data, cache, tag, index_offset_list,
                        not_in_cache_index_list, not_in_cache_number
    The kernel allocates not_in_cache slots (the OVERFLOW report) with a
    cross-set atomic counter, so only the first not_in_cache_number entries
    are meaningful and their order is not deterministic: sort that head on
    both sides and clear the tail. None / suppressed slots never reach this
    hook; skipped anyway.

    Device outputs arrive as read-only numpy views, so normalize on copies
    and return the transformed sequence (TTK uses the return value).
    """
    del kwargs
    if len(outputs) < 12:
        return
    npu_miss_list = outputs[4]
    npu_miss_num = outputs[5]
    gold_miss_list = outputs[10]
    if npu_miss_list is None or gold_miss_list is None or npu_miss_num is None:
        return
    if npu_miss_list.size == 0 or gold_miss_list.size == 0:
        return
    count = int(numpy.asarray(npu_miss_num).reshape(-1)[0])
    count = max(0, min(count, npu_miss_list.size, gold_miss_list.size))
    npu_norm = numpy.array(npu_miss_list, copy=True)
    gold_norm = numpy.array(gold_miss_list, copy=True)
    npu_norm[:count] = numpy.sort(npu_norm[:count])
    gold_norm[:count] = numpy.sort(gold_norm[:count])
    npu_norm[count:] = 0
    gold_norm[count:] = 0
    transformed = list(outputs)
    transformed[4] = npu_norm
    transformed[10] = gold_norm
    return transformed


def _torch_compute(index_list, data, cache, tag, is_last_call, pre_route_count):
    """Independent torch reference used as the cross_check third_party.

    Deliberately structured differently from the golden: a single flat pass
    builds the per-set miss lists (no argsort grouping), the per-set recency
    lives in a [set_num, way_num] tensor, and the victim order is obtained
    with one composite-key argsort over all sets instead of a per-set loop.
    Semantics are those of the golden: classification against the initial
    tag state, then per-set exchange of the first
    (way_num - hit occurrences) misses with the set's ways in (ascending
    stamp, ties -> highest way) order; the remaining misses are the overflow
    reported through not_in_cache. The third_party receives tensors only,
    so it models the first call on a fresh workspace (stamps 0, call 1).
    """
    import torch

    idx_dtype = index_list.dtype
    last_dtype = torch.as_tensor(is_last_call).dtype
    tag_num, emb, pre_route_count = _check_meta(
        idx_dtype, data, cache, tag, last_dtype, pre_route_count
    )
    idx = index_list.detach().cpu().to(torch.int64).reshape(-1)
    data_t = data.detach().cpu()
    cache_t = cache.detach().cpu()
    tag_t = tag.detach().cpu()
    tag_dtype = tag_t.dtype
    tag_flat = tag_t.reshape(-1).to(torch.int64)
    rows = int(data_t.shape[0])
    set_num = tag_num // WAY_NUM
    shift = pre_route_count.bit_length() - 1
    n_idx = int(idx.numel())
    _check_offset_fits_int32(idx_dtype == torch.int32, tag_num, emb)
    if int(cache_t.numel()) != tag_num * emb:
        raise ValueError(
            f"cache size {int(cache_t.numel())} must equal tag_num * embedding_dim = {tag_num * emb}"
        )
    is_last = int(torch.as_tensor(is_last_call).detach().cpu().reshape(-1)[0]) == 1

    out_data = data_t.clone()
    out_cache_rows = cache_t.reshape(tag_num, emb).clone()
    out_tag = tag_flat.clone()
    if is_last:
        # flush; empty slots (tag out of range) are skipped
        for slot in range(tag_num):
            t = int(out_tag[slot])
            if 0 <= t < rows:
                out_data[t] = out_cache_rows[slot]
        return [
            out_data,
            out_cache_rows.reshape(cache_t.shape),
            out_tag.to(tag_dtype),
            torch.zeros(n_idx, dtype=idx_dtype),
            torch.zeros(n_idx, dtype=idx_dtype),
            torch.zeros(1, dtype=idx_dtype),
        ]

    # Cross-call recency lives in the kernel workspace; the third_party
    # receives tensors only, so it models the first call on a fresh
    # workspace: every stamp starts at 0 and this call's number is 1.
    iterate_ts = 1

    # Phase 1: classify every index against the initial tag state.
    tag_of_slot = out_tag.reshape(set_num, WAY_NUM)  # view, read-only here
    sets_of_idx = (idx >> shift) % set_num
    offsets = torch.full((n_idx,), -1, dtype=torch.int64)
    stamps = torch.zeros(set_num, WAY_NUM, dtype=torch.int64)  # fresh workspace: all 0
    hit_cnt = [0] * set_num  # hit OCCURRENCES per set (reference cache_cnt)
    miss_pos = []  # per set: list of (global_pos, miss_index), index_list order
    for _ in range(set_num):
        miss_pos.append([])
    idx_list = idx.tolist()
    set_list = sets_of_idx.tolist()
    tag_rows = tag_of_slot.tolist()
    for i in range(n_idx):
        index = idx_list[i]
        if not 0 <= index < rows:
            continue  # out of range: a miss that is neither exchanged nor overflow
        s = set_list[i]
        row = tag_rows[s]
        try:
            w = row.index(index)  # first matching way; an empty slot can never match
        except ValueError:
            miss_pos[s].append((i, index))
            continue
        stamps[s, w] = iterate_ts
        hit_cnt[s] += 1
        offsets[i] = (s * WAY_NUM + w) * emb

    # Phase 2: exchange bound = way_num - hit occurrences. Victim order:
    # ascending stamp, ties -> HIGHEST way. Encoded as one composite key
    # (stamp * WAY_NUM + (WAY_NUM-1-way)): stamps are non-negative so the key
    # is monotone in that order and unique per way. Misses at or beyond the
    # bound are the set's overflow -> not_in_cache outputs.
    events = [
        [] for _ in range(set_num)
    ]  # per set: (victim_tag, victim_slot, miss_index)
    overflow = []
    tags_work = out_tag.reshape(set_num, WAY_NUM).clone()
    key = stamps * WAY_NUM + (WAY_NUM - 1 - torch.arange(WAY_NUM, dtype=torch.int64))
    order_v = torch.argsort(key, dim=1).tolist()
    for s in range(set_num):
        quota = max(0, WAY_NUM - hit_cnt[s])
        processed = min(len(miss_pos[s]), quota)
        for (i, index), vw in zip(miss_pos[s][:processed], order_v[s][:processed]):
            victim_tag = int(tags_work[s, vw])
            events[s].append((victim_tag, s * WAY_NUM + vw, index))
            tags_work[s, vw] = index
        overflow.extend(miss_pos[s][processed:])
    out_tag = tags_work.reshape(-1)

    # Replay per lane (set s is owned by lane s % thread_num, lanes run
    # concurrently); an empty victim slot is never written back; loads read
    # the in-place data output.
    thread_num = 512
    for tid in range(min(thread_num, set_num)):
        for s in range(set_num):
            if s % thread_num == tid:
                for victim_tag, victim_slot, index in events[s]:
                    if 0 <= victim_tag < rows:
                        out_data[victim_tag] = out_cache_rows[victim_slot]
                    out_cache_rows[victim_slot] = out_data[index]

    # canonical form to match the pre_compare-normalized NPU/golden sides:
    # sorted head (the kernel's slot order is a cross-set atomic) + zero tail
    miss_out = torch.zeros(n_idx, dtype=torch.int64)
    if overflow:
        miss_out[: len(overflow)] = torch.tensor(
            sorted(index for _, index in overflow), dtype=torch.int64
        )
    return [
        out_data,
        out_cache_rows.reshape(cache_t.shape),
        out_tag.to(tag_dtype),
        offsets.to(idx_dtype),
        miss_out.to(idx_dtype),
        torch.tensor([len(overflow)], dtype=idx_dtype),
    ]


class _LruCacheV2Compose:
    """third_party entry: framework passes inputs by name (torch tensors for
    the kernel/GEIR route, converted from numpy) and attrs to __init__."""

    def __init__(self, pre_route_count=1, **kwargs):
        self.pre_route_count = int(pre_route_count)

    def __call__(self, index_list, data, cache, tag, is_last_call, **kwargs):
        return _torch_compute(
            index_list, data, cache, tag, is_last_call, self.pre_route_count
        )


def lru_cache_v2_customize_inputs(
    index_list, data, cache, tag, is_last_call, pre_route_count=1, **kwargs
):
    """Project random tag values into their home sets (well-formed cache state).

    The kernel searches for hits inside the index's own set only and
    serializes each set on one lane, so a well-formed cache (every tag
    sitting in the set it hashes to) is fully deterministic. Fully random
    tags place stale values in foreign sets; their eviction write-backs then
    race across lanes on the NPU (undefined winner) and no golden can match
    them bit-exactly. This hook keeps values in [0, rows), derives them from
    the original random tags (diversity preserved) and only rewrites the set
    bits. Sets with no reachable row (rows / shift do not cover every set)
    are filled with -1, i.e. EMPTY slots: no index < rows maps to them, and
    a flush call skips them instead of writing random rows back.
    """
    del kwargs
    # Dtype guard: the TTK input pipeline may hand float64 data / cache (e.g.
    # numpy.random.uniform without a final cast). The operator prototype only
    # supports float16 and float32, so keep the inputs in the widest prototype
    # dtype; precision promotion for cross_check is TTK's own step.
    if isinstance(data, numpy.ndarray) and data.dtype == numpy.float64:
        data = data.astype(numpy.float32)
    if isinstance(cache, numpy.ndarray) and cache.dtype == numpy.float64:
        cache = cache.astype(numpy.float32)

    tag_np = numpy.asarray(tag)
    data_np = numpy.asarray(data)
    rows = int(data_np.shape[0])
    tag_num = int(tag_np.size)
    pre_route_count = int(pre_route_count)
    if rows <= 0 or tag_num == 0 or tag_num % WAY_NUM != 0:
        return (index_list, data, cache, tag, is_last_call)
    if pre_route_count < 1 or (pre_route_count & (pre_route_count - 1)) != 0:
        return (index_list, data, cache, tag, is_last_call)
    set_num = tag_num // WAY_NUM
    shift = pre_route_count.bit_length() - 1
    values = numpy.arange(rows, dtype=numpy.int64)
    homes = (values >> shift) % set_num
    new_tag = tag_np.reshape(-1).astype(numpy.int64, copy=True)
    for s in range(set_num):
        valid = values[homes == s]
        if valid.size == 0:
            # Unreachable set (no row hashes to it): mark every slot as an
            # EMPTY slot. Random tags here would still be written back by a
            # flush call — concurrently with the home set's lane writing the
            # same data row, with an undefined winner on device.
            new_tag[s * WAY_NUM : (s + 1) * WAY_NUM] = -1
            continue
        slots = slice(s * WAY_NUM, (s + 1) * WAY_NUM)
        new_tag[slots] = valid[new_tag[slots] % valid.size]
    new_tag = new_tag.reshape(tag_np.shape).astype(tag_np.dtype, copy=False)
    return (index_list, data, cache, new_tag, is_last_call)


class LruCacheV2TestSpec:
    """lru_cache_v2 kernel/GEIR TestSpec (GEIR reuses the kernel registration)."""

    golden = lru_cache_v2_golden
    pre_compare = lru_cache_v2_pre_compare
    customize_inputs = lru_cache_v2_customize_inputs
    third_party = {"torch": _LruCacheV2Compose}
    tolerance = _TOL_KERNEL
