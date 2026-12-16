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

import logging

import torch
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi


def put(args, dtype=None):
    result = args["selfRef"].to(dtype=dtype or args["selfRef"].dtype, copy=True)
    index = args["index"].reshape(-1).long()
    result.put_(
        index,
        args["source"].to(result.dtype).reshape(-1),
        accumulate=args["accumulate"],
    )
    return result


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


@register("function_inplace_put")
class InplacePutReference(BaseApi):
    def __call__(self, input_data: InputDataset, with_output=False):
        args = input_data.kwargs
        dst = args["selfRef"]
        if args["accumulate"] and (dst.is_floating_point() or dst.is_complex()):
            high = torch.complex128 if dst.is_complex() else torch.float64
            return put(args, high).to(dst.dtype)
        return put(args)


@register("aclnn_inplace_put")
class InplacePutAclnn(AclnnBaseApi):
    def init_by_input_data(self, input_data):
        # Compute on the original values before the in-place write.
        cpu_args = {
            k: v.detach().cpu() if torch.is_tensor(v) else v
            for k, v in input_data.kwargs.items()
        }
        dst = cpu_args["selfRef"]
        self.benchmark = None
        if cpu_args["accumulate"] and (dst.is_floating_point() or dst.is_complex()):
            high, low = (
                (torch.complex128, torch.complex64)
                if dst.is_complex()
                else (torch.float64, torch.float32)
            )
            self.golden = put(cpu_args, high)
            self.benchmark = put(cpu_args, low).to(dst.dtype)
        else:
            self.golden = put(cpu_args)
        args, outputs = super().init_by_input_data(input_data)
        # The first input is updated in place. No separate output is passed.
        return args[: -len(outputs)], [args[0]]

    def after_call(self, output_packages):
        actual = output_packages[0].pytensor.detach().cpu()
        if self.benchmark is None:
            if (
                actual.shape != self.golden.shape
                or actual.dtype != self.golden.dtype
                or not torch.equal(
                    actual.contiguous().view(torch.uint8),
                    self.golden.contiguous().view(torch.uint8),
                )
            ):
                raise AssertionError("InplacePut output differs from the CPU update")
            logging.info("ATK_PRECISION id=%s exact", self.task_result.case_config.id)
        else:
            check_l1(
                actual, self.golden, self.benchmark, self.task_result.case_config.id
            )
        return [actual]
