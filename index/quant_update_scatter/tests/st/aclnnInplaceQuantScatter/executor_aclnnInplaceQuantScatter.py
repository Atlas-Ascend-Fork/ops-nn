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


def quant_scatter(args, dtype):
    dst = args["selfRef"]
    if (
        dst.dtype != torch.int8
        or dst.ndim != 3
        or args["indices"].ndim != 1
        or args["axis"] != -2
        or args["quantAxis"] not in (-1, 2)
        or args["reduction"] != 1
    ):
        raise ValueError(
            "Expected 3D int8, 1D indices, axis=-2 and last-axis quantization"
        )
    quant = args["updates"].to(dtype) / args["quantScales"].to(dtype)
    if args.get("quantZeroPoints") is not None:
        quant += args["quantZeroPoints"].to(dtype)
    if not torch.isfinite(quant).all():
        raise AssertionError("Non-finite value before INT8 quantization")
    quant = quant.round().clamp(-128, 127)
    result = dst.clone()
    quant = quant.to(dst.dtype)
    # Each 1D index selects the first row to update in its own batch.
    width = quant.size(1)
    for batch, start in enumerate(args["indices"].tolist()):
        end = start + width
        result[batch, start:end, :].copy_(quant[batch])
    return result


@register("function_inplace_quant_scatter")
class QuantScatterReference(BaseApi):
    def __call__(self, input_data: InputDataset, with_output=False):
        return quant_scatter(input_data.kwargs, torch.float64)


@register("aclnn_inplace_quant_scatter")
class QuantScatterAclnn(AclnnBaseApi):
    def init_by_input_data(self, input_data):
        # Compute both references before the in-place ACLNN write.
        cpu_args = {
            k: v.detach().cpu() if torch.is_tensor(v) else v
            for k, v in input_data.kwargs.items()
        }
        self.golden = quant_scatter(cpu_args, torch.float64)
        self.benchmark = quant_scatter(cpu_args, torch.float32)
        args, outputs = super().init_by_input_data(input_data)
        args = args[: -len(outputs)]
        if "quantZeroPoints" not in input_data.kwargs:
            # ATK caches the argument types from the first case on a worker.
            # Use the same aclTensor pointer type with and without zero points.
            args.insert(4, type(args[0].tensor)())
        return args, [args[0]]

    def after_call(self, output_packages):
        actual = output_packages[0].pytensor.detach().cpu()
        if actual.dtype != torch.int8 or actual.shape != self.golden.shape:
            raise AssertionError(
                f"Unexpected quantized output {actual.shape}, {actual.dtype}"
            )
        if not torch.equal(actual, self.golden):
            raise AssertionError("INT8 output differs from CPU FP64 quantization")
        if not torch.equal(actual, self.benchmark):
            raise AssertionError("INT8 output differs from CPU FP32 quantization")
        logging.info("ATK_PRECISION id=%s int8_dual", self.task_result.case_config.id)
        return [actual]
