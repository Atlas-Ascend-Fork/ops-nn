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
"""inplace_cross_entropy_sum_exp_and_index_logit golden.

inplace 与 base CE 的计算逻辑一致，差异：
1. aclnn 接口少一个输出占位（无 expLogitsOut），但 golden 仍返回 5 个值
   （第 0 个 exp_logits 用于与 in-place 写回后的 vocab_parallel_logits 比对）
2. E2E torch 接口返回 4 个值（无 exp_logits），golden 返回 5 个值
   （exp_logits 放最后，对应 inplace_input_indexes=(0,) 的原地回读位）

cross_check（三方交叉校验）说明：
- golden_mode == "Promote" 时，golden 按提升后的高精度（float64）计算并输出；
- third_party（torch）按算子计算精度（float32）用 torch 小算子组合计算，并按各通路槽位顺序返回。
"""

import numpy as np


def _to_numpy(t):
    """兼容 torch.Tensor / numpy 数组输入。"""
    if t is None:
        return t
    if hasattr(t, "detach"):
        import torch

        t = t.detach().cpu()
        if t.dtype in (torch.bfloat16, torch.float16):
            t = t.float()
        return t.numpy()
    return np.asarray(t)


def _as_cpu_tensor(t):
    """转成 CPU torch.Tensor：兼容 numpy / torch.Tensor（任意设备）。"""
    import torch

    if isinstance(t, torch.Tensor):
        if t.is_floating_point() and t.dtype in (torch.bfloat16, torch.float16):
            t = t.float()
        return t.detach().cpu()
    return torch.as_tensor(np.asarray(t))


def _as_python_int(value):
    """标量（python int / torch 标量 tensor）统一转 int。"""
    if hasattr(value, "item"):
        return int(value.item())
    return int(value)


def _cross_entropy_numpy_golden(logits, tgt, gmax, s, e, out_float_dtype=np.float32):
    """numpy 核心计算，返回 5 元素 list（规范顺序）。"""
    target_shape = tgt.shape
    logits_shape = logits.shape

    v_local = logits.shape[-1]
    n = logits.size // v_local
    if e == 0:
        e = v_local

    logits_2d = logits.reshape(n, v_local)
    target_1d = tgt.reshape(n)
    gmax_1d = gmax.reshape(n)

    shifted = logits_2d - gmax_1d[:, None]

    target_mask_1d = ((target_1d < s) | (target_1d >= e)).astype(np.int32)

    target_offset_1d = np.where(target_mask_1d.astype(bool), 0, target_1d - s).astype(
        np.int32
    )

    gathered = logits_2d[np.arange(n), target_offset_1d.astype(np.int64)]
    predicted_1d = np.where(
        target_mask_1d.astype(bool), out_float_dtype(0.0), gathered - gmax_1d
    )

    exp_logits = np.exp(shifted)
    sum_exp_1d = exp_logits.sum(axis=-1)
    return [
        predicted_1d.reshape(target_shape).astype(out_float_dtype),
        sum_exp_1d.reshape(target_shape).astype(out_float_dtype),
        exp_logits.reshape(logits_shape).astype(out_float_dtype),
        target_offset_1d.reshape(target_shape).astype(np.int32),
        target_mask_1d.reshape(target_shape).astype(np.int32),
    ]


def _cross_entropy_torch_golden(logits, tgt, gmax, s, e, out_float_dtype=None):
    """torch float64 高精度核心计算，返回 5 元素 list（规范顺序）。"""
    import torch

    if out_float_dtype is None:
        out_float_dtype = torch.float32

    target_shape = tgt.shape
    logits_shape = logits.shape

    v_local = logits.shape[-1]
    n = logits.numel() // v_local
    if e == 0:
        e = v_local

    logits_2d = logits.reshape(n, v_local)
    target_1d = tgt.reshape(n)
    gmax_1d = gmax.reshape(n)

    shifted = logits_2d - gmax_1d.unsqueeze(-1)

    target_mask_1d = ((target_1d < s) | (target_1d >= e)).to(torch.int32)

    target_offset_1d = torch.where(
        target_mask_1d.bool(),
        torch.zeros_like(target_1d, dtype=torch.int32),
        (target_1d - s).to(torch.int32),
    )

    gathered = logits_2d[
        torch.arange(n, device=logits_2d.device), target_offset_1d.long()
    ]
    predicted_1d = torch.where(
        target_mask_1d.bool(), torch.zeros_like(gathered), gathered - gmax_1d
    )

    exp_logits = torch.exp(shifted)
    sum_exp_1d = exp_logits.sum(dim=-1)

    return [
        predicted_1d.reshape(target_shape).to(out_float_dtype),
        sum_exp_1d.reshape(target_shape).to(out_float_dtype),
        exp_logits.reshape(logits_shape).to(out_float_dtype),
        target_offset_1d.reshape(target_shape).int(),
        target_mask_1d.reshape(target_shape).int(),
    ]


def _cross_entropy_torch_fp32(logits, tgt, gmax, s, e):
    """third_party torch float32 小算子组合参考实现，返回 5 元素 list（规范顺序）。"""
    import torch

    logits_f = logits.to(torch.float32)
    tgt_i = tgt.to(torch.int64)
    gmax_f = gmax.to(torch.float32)

    target_shape = tgt_i.shape
    logits_shape = logits_f.shape

    v_local = logits_f.shape[-1]
    n = logits_f.numel() // v_local
    if e == 0:
        e = v_local

    logits_2d = logits_f.reshape(n, v_local)
    target_1d = tgt_i.reshape(n)
    gmax_1d = gmax_f.reshape(n)

    shifted = logits_2d - gmax_1d.unsqueeze(-1)

    target_mask_1d = ((target_1d < s) | (target_1d >= e)).to(torch.int32)
    target_offset_1d = torch.where(
        target_mask_1d.bool(),
        torch.zeros_like(target_1d, dtype=torch.int32),
        (target_1d - s).to(torch.int32),
    )

    gathered = logits_2d[
        torch.arange(n, device=logits_2d.device), target_offset_1d.long()
    ]
    predicted_1d = torch.where(
        target_mask_1d.bool(), torch.zeros_like(gathered), gathered - gmax_1d
    )

    exp_logits = torch.exp(shifted)
    sum_exp_1d = exp_logits.sum(dim=-1)

    return [
        predicted_1d.reshape(target_shape).to(torch.float32),
        sum_exp_1d.reshape(target_shape).to(torch.float32),
        exp_logits.reshape(logits_shape).to(torch.float32),
        target_offset_1d.reshape(target_shape).to(torch.int32),
        target_mask_1d.reshape(target_shape).to(torch.int32),
    ]


class _KernelThirdParty:
    """Kernel 通路三方：输出 [predicted, sum_exp, exp_logits, offset, mask]。"""

    def __init__(self, *, vocab_start_index=0, vocab_end_index=0, **kwargs):
        del kwargs
        self.s = int(vocab_start_index)
        self.e = int(vocab_end_index)

    def __call__(self, vocab_parallel_logits, target, global_logits_max, **kwargs):
        del kwargs
        return _cross_entropy_torch_fp32(
            vocab_parallel_logits, target, global_logits_max, self.s, self.e
        )


class _AclnnThirdParty:
    """ACLNN 通路三方：输出 [exp_logits, predicted, sum_exp, offset, mask]。"""

    def __init__(self, *, vocabStartIndex=0, vocabEndIndex=0, **kwargs):
        del kwargs
        self.s = int(vocabStartIndex)
        self.e = int(vocabEndIndex)

    def __call__(self, vocabParallelLogits, target, globalLogitsMax, **kwargs):
        del kwargs
        predicted, sum_exp, exp_logits, offset, mask = _cross_entropy_torch_fp32(
            vocabParallelLogits, target, globalLogitsMax, self.s, self.e
        )
        return [exp_logits, predicted, sum_exp, offset, mask]


class _TorchThirdParty:
    """E2E 通路三方：输出 [predicted, sum_exp, offset, mask, exp_logits]。"""

    def __init__(self, *, vocab_start_index=0, vocab_end_index=0, **kwargs):
        del kwargs
        self.s = int(vocab_start_index)
        self.e = int(vocab_end_index)

    def __call__(self, vocab_parallel_logits, target, global_logits_max, **kwargs):
        del kwargs
        predicted, sum_exp, exp_logits, offset, mask = _cross_entropy_torch_fp32(
            vocab_parallel_logits, target, global_logits_max, self.s, self.e
        )
        return [predicted, sum_exp, offset, mask, exp_logits]


_TOLERANCE = {
    "float32": {"standard": "cross_check", "level": "L2"},
    "bfloat16": {"standard": "cross_check", "level": "L2"},
    "int32": {"standard": "binary_equal"},
}


class InplaceCrossEntropySumExpAndIndexLogitKernelSpec:
    """Kernel / GEIR 流程 — golden 收到 numpy.ndarray，返回 5 元素 list。"""

    @staticmethod
    def golden(
        vocab_parallel_logits,
        target,
        global_logits_max,
        *,
        vocab_start_index=0,
        vocab_end_index=0,
        **kwargs,
    ):
        promoted = kwargs.get("golden_mode") == "Promote"
        fp_dtype = np.float64 if promoted else np.float32
        logits = vocab_parallel_logits.astype(fp_dtype)
        tgt = target.astype(np.int64)
        gmax = global_logits_max.astype(fp_dtype)
        s = int(vocab_start_index)
        e = int(vocab_end_index)
        return _cross_entropy_numpy_golden(
            logits, tgt, gmax, s, e, out_float_dtype=fp_dtype
        )

    third_party = {"torch": _KernelThirdParty}
    tolerance = _TOLERANCE


class AclnnInplaceCrossEntropySumExpAndIndexLogitSpec:
    """ACLNN 流程 — golden 收到 torch.Tensor。

    参数顺序对齐 aclnnInplaceCrossEntropySumExpAndIndexLogitGetWorkspaceSize
    （不含 workspaceSize/executor）：
        (vocabParallelLogits, target, globalLogitsMax,
         vocabStartIndex, vocabEndIndex,
         predictedLogitsOut, sumExpLogitsOut, targetOffsetOut, targetMaskOut)

    返回值顺序必须与 CSV 的 ``output_tensor_indexes`` 一致。本算子用例声明
    ``output_tensor_indexes = (0, 3, 4, 5, 6)``、``output_inplace_indexes = (0,)``
    （张量 0 即 vocabParallelLogits，exp_logits 原地写回），因此返回
        [exp_logits, predicted_logits, sum_exp_logits, target_offset, target_mask]
    """

    @staticmethod
    def golden(
        vocabParallelLogits,
        target,
        globalLogitsMax,
        vocabStartIndex,
        vocabEndIndex,
        predictedLogitsOut,
        sumExpLogitsOut,
        targetOffsetOut,
        targetMaskOut,
        **kwargs,
    ):
        promoted = kwargs.get("golden_mode") == "Promote"
        fp_dtype = np.float64 if promoted else np.float32
        logits = _to_numpy(vocabParallelLogits).astype(fp_dtype)
        tgt = _to_numpy(target)
        if tgt.dtype != np.int64:
            tgt = tgt.astype(np.int64)
        gmax = _to_numpy(globalLogitsMax).astype(fp_dtype)
        s = int(vocabStartIndex)
        e = int(vocabEndIndex)
        predicted, sum_exp, exp_logits, offset, mask = _cross_entropy_numpy_golden(
            logits, tgt, gmax, s, e, out_float_dtype=fp_dtype
        )
        return [exp_logits, predicted, sum_exp, offset, mask]

    third_party = {"torch": _AclnnThirdParty}
    tolerance = _TOLERANCE


class TorchInplaceCrossEntropySumExpAndIndexLogitSpec:
    """torch（E2E）流程 — golden 收到 torch.Tensor，返回 5 元素 list。

    接口对齐 torch.ops.cann_ops_nn.inplace_cross_entropy_sum_exp_and_index_logit：
        (vocab_parallel_logits, target, global_logits_max,
         vocab_start_index, vocab_end_index)
        -> (predicted_logits, sum_exp_logits, target_offset, target_mask)

    inplace 版 torch 接口只返回 4 个非原地输出（exp_logits 写回
    vocab_parallel_logits）。CSV 声明 ``inplace_input_indexes=(0,)`` 后，TTK 会把
    被改写的输入追加到输出尾部（execute.py 先收返回值、再 append 原地回读），
    因此 golden 的返回顺序必须是
        [predicted_logits, sum_exp_logits, target_offset, target_mask, exp_logits]
    """

    @staticmethod
    def golden(
        vocab_parallel_logits,
        target,
        global_logits_max,
        vocab_start_index,
        vocab_end_index,
        **kwargs,
    ):
        import torch

        promoted = kwargs.get("golden_mode") == "Promote"
        out_float_dtype = torch.float64 if promoted else torch.float32
        logits = _as_cpu_tensor(vocab_parallel_logits).double()
        tgt = _as_cpu_tensor(target).long()
        gmax = _as_cpu_tensor(global_logits_max).double()
        s = _as_python_int(vocab_start_index)
        e = _as_python_int(vocab_end_index)
        predicted, sum_exp, exp_logits, offset, mask = _cross_entropy_torch_golden(
            logits, tgt, gmax, s, e, out_float_dtype=out_float_dtype
        )
        # exp_logits 放最后：对应 inplace_input_indexes=(0,) 的原地回读位
        return [predicted, sum_exp, offset, mask, exp_logits]

    third_party = {"torch": _TorchThirdParty}
    tolerance = _TOLERANCE


__spec__ = {
    "inplace_cross_entropy_sum_exp_and_index_logit": "InplaceCrossEntropySumExpAndIndexLogitKernelSpec",
    "aclnnInplaceCrossEntropySumExpAndIndexLogit": "AclnnInplaceCrossEntropySumExpAndIndexLogitSpec",
    "torch.ops.cann_ops_nn.inplace_cross_entropy_sum_exp_and_index_logit": "TorchInplaceCrossEntropySumExpAndIndexLogitSpec",
}
