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

import numpy as np
import torch


__golden__ = {
    "kernel": {"apply_top_k_top_p_with_sorted": "apply_top_k_top_p_with_sorted_golden"}
}
__input__ = {
    "kernel": {"apply_top_k_top_p_with_sorted": "apply_top_k_top_p_with_sorted_input"}
}

_LOW_PRECISION = {"fp16", "bf16", "float16", "bfloat16"}
_DTYPE_TOKENS = {"fp32", "fp16", "bf16", "float16", "bfloat16", "float32"}


def _declared_dtype(testcase_name):
    """按 testcase_name 还原用例声明的输出 dtype 名（fp16 / bf16 / float32）。

    TTK 对走 mix_tolerance 的浮点用例启用 golden_mode=Promote：fp16/bf16 输入
    会被抬到 fp32 再交给 golden，入参数组本身已无法还原声明 dtype，只能从
    testcase_name 兜底解析（用例命名规范为 *_{fp16|bf16|float32}_*）。
    """
    resolved = None
    for seg in str(testcase_name).split("_"):
        if seg in _DTYPE_TOKENS:
            resolved = seg
            break
    if resolved is None:
        resolved = "float32"
    return resolved


def apply_top_k_top_p_with_sorted_golden(
    sorted_value, sorted_indices, p=None, k=None, logits=None, **kwargs
):
    """
    Golden function for apply_top_k_top_p_with_sorted.
    All the parameters (names and order) follow @apply_top_k_top_p_with_sorted_def.cpp without outputs.
    All the input Tensors are numpy.ndarray.

    Formula (参考 docs/aclnnApplyTopKTopP.md，输入为已按最后一维升序排好的
    sortedValue / sortedIndices):
        1. top-k 阈值: topKValue[b] = sortedValue[b][V - k[b]]；
           k <= 0 或 k >= V 时视为不进行 top-k 过滤（阈值取最小值）。
        2. topKMask = sortedValue < topKValue，命中位置置 -Inf。
        3. probs = softmax(sortedValue, dim=-1)（fp32 计算域，-Inf 项贡献 0），
           probsSum = cumsum(probs, dim=-1)。
        4. topPMask = probsSum <= 1 - p[b]，命中位置置 -Inf；
           每行最后一列（最大值）强制保留。
        5. 按 sortedIndices 将结果 scatter 回原始位置。

    Args:
        sorted_value: numpy.ndarray (float32/float16/bfloat16)，已升序排序的值。
        sorted_indices: numpy.ndarray (int32)，排序前位置。
        p: numpy.ndarray or None，top-p 阈值，None 表示不做 top-p 过滤。
        k: numpy.ndarray or None，top-k 阈值，None 表示不做 top-k 过滤。
        logits: numpy.ndarray or None，原始输入（仅 opt 分支使用，golden 不依赖）。
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name

    Returns:
        Output tensor (numpy.ndarray)，shape/dtype 与 sorted_value 一致。
    """
    sv_np = np.asarray(sorted_value)
    input_dtype_name = str(sv_np.dtype)
    if input_dtype_name in ("float16", "bfloat16"):
        dtype_name = input_dtype_name
    else:
        dtype_name = _declared_dtype(kwargs.get("testcase_name"))

    sv_t = torch.from_numpy(sv_np.astype(np.float32))
    idx_t = torch.from_numpy(np.asarray(sorted_indices)).to(torch.int64)
    vocab_size = sv_t.size(-1)

    res = sv_t.clone()

    if k is not None:
        k_t = torch.from_numpy(np.asarray(k)).to(torch.int64)
        kth_idx = vocab_size - k_t
        invalid = (k_t <= 0) | (k_t >= vocab_size)
        kth_idx[invalid] = 0
        kth_value = sv_t.gather(-1, kth_idx.unsqueeze(dim=1))
        res = res.masked_fill(sv_t < kth_value, -float("inf"))

    if p is not None:
        p_t = torch.from_numpy(np.asarray(p).astype(np.float32))
        probs = res.softmax(dim=-1)
        cumsum_res = probs.cumsum(dim=-1)
        top_p_mask = cumsum_res <= (1.0 - p_t).unsqueeze(dim=1)
        top_p_mask[:, -1] = False
        res = res.masked_fill(top_p_mask, -float("inf"))

    out = torch.empty_like(res).scatter_(dim=-1, index=idx_t, src=res)

    with np.errstate(over="ignore"):
        if dtype_name in ("bf16", "bfloat16"):
            from ml_dtypes import bfloat16

            result_np = out.numpy().astype(bfloat16)
        elif dtype_name in ("fp16", "float16"):
            result_np = out.numpy().astype(np.float16)
        else:
            result_np = out.numpy().astype(np.float32)
    return result_np


def apply_top_k_top_p_with_sorted_input(
    sorted_value, sorted_indices, p=None, k=None, logits=None, **kwargs
):
    """
    Custom input generator for TTK kernel mode.

    TTK 只能按 input_data_ranges 独立随机生成各输入，无法产出本算子要求的
    关联输入（sorted_value 按最后一维升序、sorted_indices 为对应的排列、
    logits 为排序前的原始数据）。本函数在 TTK 随机生成后重建一致的三元组：
    以 logits（未声明时用 sorted_value）为源做稳定升序排序，产出互相对应
    的 sorted_value / sorted_indices；p、k 独立有效（声明范围内），原样返回；
    未声明的可选输入保持 None。

    Args 与 golden 相同：按 @apply_top_k_top_p_with_sorted_def.cpp 的参数
    顺序接收 TTK 随机生成的 numpy.ndarray（未声明的可选输入为 None）。

    Returns:
        与输入同构的 5 元组 list（None 位置保留）。
    """
    source = logits if logits is not None else sorted_value
    src_np = np.asarray(source)
    src_f32 = src_np.astype(np.float32)

    order = np.argsort(src_f32, axis=-1, kind="stable")
    new_sorted_value = np.take_along_axis(src_f32, order, axis=-1).astype(
        np.asarray(sorted_value).dtype, copy=False
    )
    new_sorted_indices = order.astype(np.int32)

    new_logits = np.array(src_np, copy=True) if logits is not None else None
    return [new_sorted_value, new_sorted_indices, p, k, new_logits]
