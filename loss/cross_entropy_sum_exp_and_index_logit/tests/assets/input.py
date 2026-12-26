#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See License in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""TTK input generator for CrossEntropySumExpAndIndexLogit.

TTK's default random generator creates the three inputs independently.  That is
not valid: ``global_logits_max`` must be >= max_j(logits[i,j]) per row to
prevent exp overflow in the golden and kernel.  This generator corrects
``global_logits_max`` per row.
"""

import numpy as np

__input__ = {
    "kernel": {
        "cross_entropy_sum_exp_and_index_logit": "cross_entropy_sum_exp_and_index_logit_inputs",
    },
    "aclnn": {
        "aclnnCrossEntropySumExpAndIndexLogit": "aclnn_cross_entropy_sum_exp_and_index_logit_inputs",
    },
    "e2e": {
        "torch.ops.cann_ops_nn.cross_entropy_sum_exp_and_index_logit": "e2e_cross_entropy_sum_exp_and_index_logit_inputs",
    },
}


def _fix_global_logits_max_numpy(logits, gmax):
    """numpy in-place: gmax[i] = max(gmax[i], max_j(logits[i,j]))"""
    if logits.size == 0 or gmax.size == 0:
        return gmax
    per_row_max = logits.max(axis=-1, keepdims=False)
    np.maximum(gmax, per_row_max, out=gmax)
    return gmax


def _fix_global_logits_max_torch(logits, gmax):
    """torch in-place: gmax[i] = max(gmax[i], max_j(logits[i,j]))"""
    import torch

    if logits.numel() == 0 or gmax.numel() == 0:
        return gmax
    local_max = torch.max(logits, dim=-1, keepdim=False).values
    bcast_dims = [
        i for i, (s, n) in enumerate(zip(gmax.stride(), gmax.shape)) if s == 0 and n > 1
    ]
    if bcast_dims:
        reduced = local_max
        for d in bcast_dims:
            reduced = torch.max(reduced, dim=d, keepdim=True).values
        idx = tuple(
            slice(0, 1) if i in bcast_dims else slice(None) for i in range(gmax.ndim)
        )
        target_slice = gmax[idx]
        torch.max(target_slice, reduced, out=target_slice)
        return gmax
    try:
        torch.max(gmax, local_max, out=gmax)
    except RuntimeError:
        max_val = torch.maximum(gmax.max(), local_max.max())
        gmax.fill_(max_val.item())
    return gmax


def cross_entropy_sum_exp_and_index_logit_inputs(
    vocab_parallel_logits,
    target,
    global_logits_max,
    *,
    vocab_start_index=0,
    vocab_end_index=0,
    **kwargs,
):
    """Kernel 模式 input 插件：确保 global_logits_max >= max_j(logits[i,j]) 每行。

    参数名与顺序对齐 cross_entropy_sum_exp_and_index_logit_def.cpp 输入（不含输出）。
    """
    _fix_global_logits_max_numpy(vocab_parallel_logits, global_logits_max)
    return (vocab_parallel_logits, target, global_logits_max)


def aclnn_cross_entropy_sum_exp_and_index_logit_inputs(
    vocabParallelLogits,
    target,
    globalLogitsMax,
    vocabStartIndex,
    vocabEndIndex,
    predictedLogitsOut,
    sumExpLogitsOut,
    expLogitsOut,
    targetOffsetOut,
    targetMaskOut,
    **kwargs,
):
    """ACLNN 模式 input 插件：就地修正 globalLogitsMax，返回 None 表示原地修改。"""
    _fix_global_logits_max_torch(vocabParallelLogits, globalLogitsMax)
    return None


def e2e_cross_entropy_sum_exp_and_index_logit_inputs(
    vocab_parallel_logits,
    target,
    global_logits_max,
    vocab_start_index,
    vocab_end_index,
    **kwargs,
):
    """E2E 模式 input 插件：就地修正 global_logits_max，返回 None 表示原地修改。"""
    _fix_global_logits_max_torch(vocab_parallel_logits, global_logits_max)
    return None
