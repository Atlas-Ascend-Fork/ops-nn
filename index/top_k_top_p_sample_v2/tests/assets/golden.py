#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""TTK golden for TopKTopPSampleV2 (kernel/GEIR path, Ascend 950 / arch35).

The reference mirrors the AICore kernel contract of @top_k_top_p_sample_v2_def.cpp:

* logits are cast to fp32 and sorted descending; ``top_k`` enables TopK when
  1 <= top_k <= min(ks_max, vocab_size).
* TopP keeps the shortest descending prefix whose cumulative probability
  (reaching) ``top_p``; ``top_p <= 0`` keeps only the max token, ``top_p >= 1``
  skips TopP.
* MinP keeps values >= ``min_p * max``; ``min_p <= 0`` skips MinP and
  ``min_p >= 1`` keeps the max token only.
* When TopK, TopP and MinP are all skipped (min_p < 1) the row keeps original
  input order (softmax / probabilities are not sorted).
* QSample divides selected probabilities by ``abs(q[:n]) + eps`` and takes the
  argmax; otherwise argmax of the selected probabilities is gathered back to
  the original logits index.

Outputs (declaration order):
  logits_select_idx  : [batch] int64, valid when is_need_sample_result is False.
  logits_top_kp_select: [batch, vocab] float32, valid when is_need_logits is True.
  logits_idx         : [batch, vocab] int64, valid when is_need_sample_result is True.
  logits_sort_masked : [batch, vocab] float32, valid when is_need_sample_result is True.

Disabled outputs are unwritten by the kernel; returning ``None`` lets TTK mark
them SUPPRESSED. The kernel initializes logits_sort_masked with zeros before
writing the compact prefix, while logits_idx only writes the prefix and leaves
the TTK output buffer's initial value (ones) in the tail.
"""

import numpy as np

__spec__ = {"top_k_top_p_sample_v2": "TopKTopPSampleV2Spec"}
__golden__ = {"kernel": {"top_k_top_p_sample_v2": "top_k_top_p_sample_v2_golden"}}


def _to_float32(value):
    if value is None:
        return None
    array = np.asarray(value)
    if array.dtype.name == "bfloat16":
        return array.astype(np.float32)
    return array.astype(np.float32, copy=False)


def _softmax_1d(values):
    values = values.astype(np.float32, copy=False)
    shifted = values - np.max(values)
    exps = np.exp(shifted).astype(np.float32)
    return (exps / np.sum(exps, dtype=np.float32)).astype(np.float32)


def _set_tensor(tensor, value):
    if tensor is not None:
        tensor[...] = value


def top_k_top_p_sample_v2_input(logits, top_k, top_p, q, min_ps, **kwargs):
    """Deterministic parameter/pattern setup keyed by testcase_name."""
    name = str(kwargs.get("testcase_name", ""))
    vocab = int(np.asarray(logits).shape[-1])
    ks_max = int(kwargs.get("ks_max", 1024))
    # Longer/more specific tags must be checked before their prefixes.
    if "edge_topk_negative" in name:
        _set_tensor(top_k, -3)
        _set_tensor(top_p, 0.8)
        _set_tensor(min_ps, 0.0)
    elif "edge_minp1" in name:
        _set_tensor(top_k, 0)
        _set_tensor(top_p, 1.0)
        _set_tensor(min_ps, 1.0)
    elif "edge_p0" in name:
        _set_tensor(top_k, 4)
        _set_tensor(top_p, 0.0)
        _set_tensor(min_ps, 0.0)
    elif "edge_p1" in name:
        _set_tensor(top_k, 0)
        _set_tensor(top_p, 1.0)
        _set_tensor(min_ps, 0.0)
    elif "invalid_topk_topp" in name:
        _set_tensor(top_k, ks_max + 5)
        _set_tensor(top_p, 0.8)
        _set_tensor(min_ps, 0.0)
    elif "invalid_topk" in name:
        _set_tensor(top_k, vocab + 7)
        _set_tensor(top_p, 1.0)
        _set_tensor(min_ps, 0.0)
    elif "topk_topp_minp" in name:
        _set_tensor(top_k, min(vocab, 8))
        _set_tensor(top_p, 0.85)
        _set_tensor(min_ps, 0.3)
    elif "topk_exact" in name:
        _set_tensor(top_k, min(vocab, ks_max))
        _set_tensor(top_p, 1.0)
        _set_tensor(min_ps, 0.0)
    elif "topk_minp" in name:
        _set_tensor(top_k, min(vocab, 8))
        _set_tensor(top_p, 1.0)
        _set_tensor(min_ps, 0.5)
    elif "topk_topp" in name:
        _set_tensor(top_k, min(vocab, 8))
        _set_tensor(top_p, 0.8)
        _set_tensor(min_ps, 0.0)
    elif "topk_only" in name:
        _set_tensor(top_k, min(vocab, 4))
        _set_tensor(top_p, 1.0)
        _set_tensor(min_ps, 0.0)
    elif "topp_only" in name:
        _set_tensor(top_k, 0)
        _set_tensor(top_p, 0.75)
        _set_tensor(min_ps, 0.0)
    elif "minp_only" in name:
        _set_tensor(top_k, 0)
        _set_tensor(top_p, 1.0)
        _set_tensor(min_ps, 0.5)
    elif "qsample_direct" in name:
        _set_tensor(top_k, 0)
        _set_tensor(top_p, 1.0)
        _set_tensor(min_ps, 0.0)
    elif "qsample" in name:
        _set_tensor(top_k, min(vocab, 6))
        _set_tensor(top_p, 0.9)
        _set_tensor(min_ps, 0.2)
    elif "sample_full" in name:
        _set_tensor(top_k, vocab)
        _set_tensor(top_p, 1.0)
        _set_tensor(min_ps, 0.0)
    elif "sample_result_minp" in name:
        _set_tensor(top_k, min(vocab, 8))
        _set_tensor(top_p, 0.9)
        _set_tensor(min_ps, 0.3)
    elif "sample_result" in name:
        _set_tensor(top_k, min(vocab, 6))
        _set_tensor(top_p, 0.8)
        _set_tensor(min_ps, 0.0)

    if q is not None and "qsample" in name:
        q[...] = np.abs(np.asarray(q, dtype=np.float32)) + 0.1
    return [logits, top_k, top_p, q, min_ps]


def _sample_row(
    orig, k_val, p_val, min_p_val, ks_max, eps, input_is_logits, q_row, need_index
):
    vocab = orig.shape[0]
    order = np.argsort(-orig, kind="stable").astype(np.int64)
    sorted_vals = orig[order]

    use_top_k = 1 <= k_val <= min(ks_max, vocab)
    if use_top_k:
        cand_vals = sorted_vals[:k_val]
        cand_idx = order[:k_val]
    else:
        cand_vals = sorted_vals
        cand_idx = order

    if input_is_logits:
        probs = _softmax_1d(cand_vals)
    else:
        probs = cand_vals.astype(np.float32, copy=False)

    if p_val < 1.0:
        if p_val > 0.0:
            cumsum = np.cumsum(probs, dtype=np.float32)
            keep = (cumsum - probs) < p_val
        else:
            keep = np.zeros(probs.shape, dtype=bool)
            keep[0] = True
        probs = probs[keep]
        cand_idx = cand_idx[keep]
    elif (not use_top_k) and min_p_val < 1.0:
        # Kernel skips sorting when TopK/TopP are both bypassed.
        cand_idx = np.arange(vocab, dtype=np.int64)
        if input_is_logits:
            probs = _softmax_1d(orig)
        else:
            probs = orig.astype(np.float32, copy=False)

    if min_p_val <= 0.0:
        pass
    elif min_p_val < 1.0:
        threshold = np.float32(np.max(probs)) * np.float32(min_p_val)
        mask = probs >= threshold
        probs = probs[mask]
        cand_idx = cand_idx[mask]
    else:
        probs = probs[:1]
        cand_idx = cand_idx[:1]

    if not need_index:
        return probs, cand_idx, None

    if q_row is not None:
        q_vals = np.asarray(q_row, dtype=np.float32)[: probs.shape[0]]
        ratio = probs / (np.abs(q_vals) + np.float32(eps))
        best = int(np.argmax(ratio))
    else:
        best = int(np.argmax(probs))
    return probs, cand_idx, int(cand_idx[best])


def top_k_top_p_sample_v2_golden(logits, top_k, top_p, q=None, min_ps=None, **kwargs):
    """Reference for kernel TopKTopPSampleV2 (numpy inputs/outputs)."""
    eps = float(kwargs.get("eps", 1e-8))
    is_need_logits = bool(kwargs.get("is_need_logits", False))
    ks_max = int(kwargs.get("ks_max", 1024))
    input_is_logits = bool(kwargs.get("input_is_logits", True))
    is_need_sample_result = bool(kwargs.get("is_need_sample_result", False))

    logits_f = _to_float32(logits)
    if logits_f.ndim != 2:
        # The operator contract is 2-D [batch, vocab]; flatten leading dims if needed.
        logits_f = logits_f.reshape(-1, logits_f.shape[-1])
    batch, vocab = logits_f.shape
    top_k_arr = np.asarray(top_k).astype(np.int64).reshape(-1)
    top_p_arr = _to_float32(top_p).reshape(-1)
    q_arr = None if q is None else np.asarray(q, dtype=np.float32)
    min_p_arr = None if min_ps is None else _to_float32(min_ps).reshape(-1)

    out_select_idx = None if is_need_sample_result else np.zeros(batch, dtype=np.int64)
    out_topkp = None
    if is_need_logits:
        def_val = np.float32(-np.inf) if input_is_logits else np.float32(0.0)
        out_topkp = np.full((batch, vocab), def_val, dtype=np.float32)
    out_logits_idx = (
        np.ones((batch, vocab), dtype=np.int64) if is_need_sample_result else None
    )
    out_sort_masked = (
        np.zeros((batch, vocab), dtype=np.float32) if is_need_sample_result else None
    )

    for row in range(batch):
        orig = logits_f[row].astype(np.float32, copy=False)
        min_p_val = -1.0 if min_p_arr is None else float(min_p_arr[row])
        q_row = None if q_arr is None else q_arr[row]
        probs, indices, best = _sample_row(
            orig,
            int(top_k_arr[row]),
            float(top_p_arr[row]),
            min_p_val,
            ks_max,
            eps,
            input_is_logits,
            q_row,
            not is_need_sample_result,
        )
        if out_select_idx is not None:
            out_select_idx[row] = best
        if out_topkp is not None:
            out_topkp[row, indices] = orig[indices]
        if is_need_sample_result:
            valid = int(indices.shape[0])
            out_sort_masked[row, :valid] = probs
            out_logits_idx[row, :valid] = indices

    return [out_select_idx, out_topkp, out_logits_idx, out_sort_masked]


class TopKTopPSampleV2Spec:
    golden = staticmethod(top_k_top_p_sample_v2_golden)
    customize_inputs = staticmethod(top_k_top_p_sample_v2_input)
    tolerance = {"float32": {"standard": "mix_tolerance"}}
