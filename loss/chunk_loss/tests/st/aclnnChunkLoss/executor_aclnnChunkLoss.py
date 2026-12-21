#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""ChunkLoss ST: golden (by device) + pyaclnn DUT."""

from __future__ import annotations

import json

import numpy as np
import torch

from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.api_execute.base_api import BaseApi


def _mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """
    Matmul via bmm，保持输入 dtype 做乘加。

    - CPU：同 dtype 直算（fp16→fp16，fp32→fp32）
    - NPU：非 fp32 输入时 ``out_dtype=fp32``（fp16 matmul，累加到 fp32 供后续 vector）
    """
    a = a.contiguous()
    b = b.contiguous()
    a3, b3 = a.unsqueeze(0), b.unsqueeze(0)
    if a.device.type != "cpu" and a.dtype != torch.float32:
        return torch.bmm(a3, b3, out_dtype=torch.float32).squeeze(0)
    return torch.bmm(a3, b3).squeeze(0)


def _vector_dtype(mm_dtype: torch.dtype, device_type: str) -> torch.dtype:
    """Vector 相对 matmul 升一级：fp16/bf16→fp32；CPU 上 fp32→fp64；NPU 上 fp32 仍 fp32。"""
    if mm_dtype in (torch.float16, torch.bfloat16):
        return torch.float32
    if mm_dtype == torch.float32:
        return torch.float64 if device_type == "cpu" else torch.float32
    return mm_dtype


def _make_labels(
    m: int, v: int, ignore_index: int, seed: int, ignore_frac: float = 0.05
) -> torch.Tensor:
    rng = torch.Generator(device="cpu")
    rng.manual_seed(int(seed) + 17)
    labels = torch.randint(0, max(1, v), (m,), dtype=torch.int64, generator=rng)
    if ignore_frac > 0.0 and m > 0:
        labels = labels.clone()
        labels[torch.rand((m,), generator=rng) < ignore_frac] = ignore_index
    return labels


@torch.no_grad()
def golden_chunk_loss(hidden, weight, labels, alpha, ignore_index):
    """
    Return (loss, max, sum, dH). dH follows the input dtype. The first three
    outputs are FP64 for FP32 inputs and FP32 otherwise. FP32 inputs on NPU
    return CPU tensors because the device cannot store FP64 statistics.

    Matmul 用输入 dtype；vector 在 matmul 结果 dtype 上再升一级：
      - 输入 fp16/bf16：matmul=fp16/bf16（NPU 累加到 fp32），vector=fp32
      - 输入 fp32 且 CPU：matmul=fp32，vector=fp64
      - 输入 fp32 且 NPU：matmul=fp32，vector=fp32
    """
    device = hidden.device
    mm_dtype = hidden.dtype
    vec_dtype = _vector_dtype(mm_dtype, device.type)

    x = hidden.detach().to(device=device, dtype=mm_dtype).contiguous()
    w = weight.detach().to(device=device, dtype=mm_dtype).contiguous()
    y = labels.detach().to(device=device, dtype=torch.int64).reshape(-1).contiguous()
    m, h = x.shape
    v = int(w.shape[0])
    # ACLNN 约定：alpha 为乘子（mean 常取 1/N，sum 取 1）
    #   loss = alpha * sum(nll);  dZ = alpha * (softmax - onehot)
    alpha = float(alpha)
    with np.errstate(over="ignore", under="ignore"):
        alpha32 = np.float32(alpha)
    if not np.isfinite(alpha32) or alpha32 <= 0:
        raise ValueError(f"alpha must stay finite and positive in float32, got {alpha}")
    w_t = w.transpose(0, 1).contiguous()

    # Matmul：保持 mm_dtype（NPU 上 _mm 可能直接给出 fp32 累加结果）
    z = _mm(x, w_t).to(vec_dtype)
    row_max = z.max(dim=1).values
    valid = (y != int(ignore_index)) & (y >= 0) & (y < v)
    safe_y = y.clamp(0, max(0, v - 1))
    tgt = z.gather(1, safe_y.view(-1, 1)).squeeze(1)

    # Vector：softmax / nll / dZ 在 vec_dtype
    z = (z - row_max.unsqueeze(1)).exp()
    row_sum = z.sum(dim=1)
    nll = row_max + torch.log(row_sum) - tgt
    nll = torch.where(valid, nll, torch.zeros_like(nll))
    loss = nll.sum() * alpha

    d_z = z / row_sum.unsqueeze(1) * alpha
    if valid.any():
        d_z[torch.arange(m, device=device)[valid], safe_y[valid]] -= alpha
    d_z = torch.where(valid.view(-1, 1), d_z, torch.zeros_like(d_z))

    # 第二次 matmul 回到 mm_dtype
    d_h = _mm(d_z.to(mm_dtype), w).to(mm_dtype)
    if mm_dtype == torch.float32:
        # Convert on the host before requesting FP64 on NPUs without double support.
        if device.type == "npu":
            loss, row_max, row_sum, d_h = (
                t.cpu() for t in (loss, row_max, row_sum, d_h)
            )
        return loss.double(), row_max.double(), row_sum.double(), d_h
    return loss.float(), row_max.float(), row_sum.float(), d_h


def _load_case(input_data: InputDataset, case_config, case_id: int):
    """Align shapes / labels / attrs from case JSON (+ optional save_name meta)."""
    hidden, weight = input_data.kwargs["hidden"], input_data.kwargs["weight"]
    m, h = int(hidden.shape[0]), int(hidden.shape[1])
    v = int(weight.shape[0])
    alpha = float(input_data.kwargs.get("alpha", 1.0 / max(m, 1)))
    ignore_index = int(input_data.kwargs.get("ignore_index", -100))
    ignore_frac, seed = 0.05, int(case_id)

    labels = input_data.kwargs.get("labels")
    raw = getattr(case_config, "save_name", None)
    if isinstance(raw, str) and raw.startswith("{"):
        try:
            meta = json.loads(raw)
            m, h, v = int(meta["m"]), int(meta["h"]), int(meta["v"])
            alpha = float(input_data.kwargs.get("alpha", meta.get("alpha", alpha)))
            ignore_index = int(
                input_data.kwargs.get(
                    "ignore_index", meta.get("ignore_index", ignore_index)
                )
            )
            ignore_frac = float(meta.get("ignore_frac", 0.05))
            seed = int(meta.get("seed", case_id))
            labels = None
        except (TypeError, ValueError, KeyError, json.JSONDecodeError):
            pass

    # ATK promotes the CPU reference inputs. Do not downcast them to the DUT dtype.
    dtype = hidden.dtype
    hidden = hidden.detach().cpu().reshape(m, h).contiguous().to(dtype)
    weight = weight.detach().cpu().reshape(v, h).contiguous().to(dtype)
    if labels is None:
        labels = _make_labels(m, v, ignore_index, seed, ignore_frac)
    else:
        labels = labels.detach().cpu().reshape(m).to(torch.int64).contiguous()
    return hidden, weight, labels, alpha, ignore_index, dtype, m, h


@register("function_ChunkLoss")
class ChunkLossApi(BaseApi):
    """cpu_bm / npu golden：按 ``self.device`` 走不同精度路径。"""

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        case_id = self.task_result.case_config.id
        hidden, weight, labels, alpha, ignore_index, _, _, _ = _load_case(
            input_data, self.task_result.case_config, case_id
        )
        if self.device in ("npu", "gpu"):
            torch_dev = torch.device(self.device)
            hidden = hidden.to(torch_dev)
            weight = weight.to(torch_dev)
            labels = labels.to(torch_dev)

        outputs = golden_chunk_loss(hidden, weight, labels, alpha, ignore_index)
        return tuple(output.detach().cpu() for output in outputs)


@register("aclnn_ChunkLoss")
class AclnnChunkLossApi(AclnnBaseApi):
    def get_cpp_func_signature_type(self):
        return (
            "aclnnStatus aclnnChunkLossGetWorkspaceSize("
            "const aclTensor* hidden, const aclTensor* weight, const aclTensor* labels, "
            "double alpha, int64_t ignoreIndex, "
            "aclTensor* loss, aclTensor* maxOut, aclTensor* sumOut, aclTensor* dH, "
            "uint64_t* workspaceSize, aclOpExecutor** executor)"
        )

    def init_by_input_data(self, input_data: InputDataset):
        case_id = self.task_result.case_config.id
        hidden, weight, labels, alpha, ignore_index, dtype, m, h = _load_case(
            input_data, self.task_result.case_config, case_id
        )
        input_data.kwargs.update(
            hidden=hidden,
            weight=weight,
            labels=labels,
            alpha=float(alpha),
            ignore_index=int(ignore_index),
        )

        args = []
        args.extend(self.backend.convert_input_data(hidden, name="hidden"))
        args.extend(self.backend.convert_input_data(weight, name="weight"))
        args.extend(self.backend.convert_input_data(labels, name="labels"))
        args.extend(self.backend.convert_input_data(np.float64(alpha), name="alpha"))
        args.extend(
            self.backend.convert_input_data(np.int64(ignore_index), name="ignore_index")
        )

        outs = getattr(self.task_result, "output_info_list", None) or []
        packages = []
        if len(outs) >= 4:
            for i, o in enumerate(outs[:4]):
                packages.extend(self.backend.convert_output_data(o, i))
        else:
            for name, t in (
                ("loss", torch.zeros((), dtype=torch.float32)),
                ("maxOut", torch.zeros((m,), dtype=torch.float32)),
                ("sumOut", torch.zeros((m,), dtype=torch.float32)),
                ("dH", torch.zeros((m, h), dtype=dtype)),
            ):
                packages.extend(self.backend.convert_input_data(t, name=name))
        args.extend(packages)
        return args, packages

    def after_call(self, output_packages):
        outs = super().after_call(output_packages)
        loss, row_max, row_sum, d_h = outs[0], outs[1], outs[2], outs[3]
        return (
            loss.detach().float().cpu(),
            row_max.detach().float().cpu(),
            row_sum.detach().float().cpu(),
            d_h.detach().cpu(),
        )
