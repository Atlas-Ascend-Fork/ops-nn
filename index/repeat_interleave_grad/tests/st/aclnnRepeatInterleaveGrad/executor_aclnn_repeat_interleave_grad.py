#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import logging

import torch
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi


def prepare(args):
    repeats = args["repeats"]
    size = repeats.numel()
    if size == 1:
        return
    # A random vector need not sum to the input axis length. Install the
    # same zero/nonzero repeat pattern on both sides before conversion.
    if size in (3, 4):
        pattern = [0, 3, 1, 4] if size == 4 else [2, 0, 5]
    else:
        pattern = ([0, 2] if size == 1024 else [2, 0]) * (size // 2)
    repeats.copy_(repeats.new_tensor(pattern))
    if repeats.sum().item() != args["yGrad"].size(args["axis"]):
        raise ValueError("Invalid repeat vector")


def reduce_grad(args, dtype):
    axis = args["axis"]
    grad = args["yGrad"].to(dtype).movedim(axis, 0)
    repeats = args["repeats"].long()
    if repeats.numel() == 1:
        count = repeats.item()
        result = grad.unflatten(0, (grad.size(0) // count, count)).sum(1)
    else:
        indices = torch.arange(repeats.numel()).repeat_interleave(repeats)
        result = grad.new_zeros((repeats.numel(), *grad.shape[1:]))
        result.index_add_(0, indices, grad)
    return result.movedim(0, axis).contiguous()


def errors(value, golden):
    delta = (value.to(golden.dtype) - golden).abs()
    relative = delta / (golden.abs() + 1e-7)
    return torch.stack((relative.max(), relative.mean(), delta.square().mean().sqrt()))


def check_l1(actual, golden, benchmark, case_id):
    if actual.shape != golden.shape or actual.dtype != benchmark.dtype:
        raise AssertionError(f"Unexpected output {actual.shape}, {actual.dtype}")
    if not all(torch.isfinite(x).all() for x in (actual, golden, benchmark)):
        raise AssertionError("Non-finite output in L1 comparison")
    npu = errors(actual, golden)
    cpu = errors(benchmark, golden)
    # An exact CPU benchmark permits only an exact device result.
    ratio = torch.where((npu == 0) & (cpu == 0), 1.0, npu / cpu)
    if not torch.all(ratio <= ratio.new_tensor([5, 1.5, 1.5])):
        raise AssertionError(f"L1 MARE/MERE/RMSE ratios: {ratio.tolist()}")
    logging.info("ATK_PRECISION id=%s L1 ratios=%s", case_id, ratio.tolist())


@register("function_repeat_interleave_grad")
class RepeatGradReference(BaseApi):
    def __call__(self, input_data: InputDataset, with_output=False):
        args = input_data.kwargs
        prepare(args)
        return reduce_grad(args, torch.float64).to(args["yGrad"].dtype)


@register("aclnn_repeat_interleave_grad")
class RepeatGradAclnn(AclnnBaseApi):
    def init_by_input_data(self, input_data):
        args = input_data.kwargs
        prepare(args)
        args = {k: v.cpu() if torch.is_tensor(v) else v for k, v in args.items()}
        self.golden = reduce_grad(args, torch.float64)
        self.benchmark = reduce_grad(args, torch.float32).to(args["yGrad"].dtype)
        return super().init_by_input_data(input_data)

    def after_call(self, output_packages):
        actual = output_packages[0].pytensor.cpu()
        check_l1(actual, self.golden, self.benchmark, self.task_result.case_config.id)
        return [actual]
