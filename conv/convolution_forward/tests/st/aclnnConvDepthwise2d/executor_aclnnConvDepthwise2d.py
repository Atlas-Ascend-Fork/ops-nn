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
import torch
from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.dataset.base_dataset import OpsDataset
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi


@register("golden_conv_depthwise_2d")
class ConvDepthwise2dGolden(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(ConvDepthwise2dGolden, self).__init__(task_result)
        OpsDataset.seed_everything()
        self.original = {
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "fp32": torch.float32,
        }[task_result.case_config.inputs[0].dtype]
        self.is_bm = task_result.is_benchmark_task

    def check_role(self):
        if self.is_bm or self.name not in ("same_precision", "high_precision"):
            raise ValueError(f"Expected independent CPU nodes, got {self.name}")

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        self.check_role()
        kw = input_data.kwargs
        dtype = self.original
        if self.name == "high_precision":
            dtype = torch.float64 if dtype == torch.float32 else torch.float32

        def cast(t):
            return t.to(device="cpu", dtype=dtype)

        x, w = cast(kw["self"]), cast(kw["weight"])
        bias = kw.get("bias")
        bias = cast(bias) if bias is not None and bias.numel() else None
        if tuple(w.shape[2:]) != tuple(kw["kernelSize"]):
            raise ValueError("kernelSize disagrees with weight")
        # CPU reference uses native torch dtype. cubeMathType controls ACLNN only.
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            y = torch.nn.functional.conv2d(
                x,
                w,
                bias,
                stride=kw["stride"],
                padding=kw["padding"],
                dilation=kw.get("dilation") or 1,
                groups=x.shape[1],
            )
        print(
            f"[CPU] node=cpu_{self.name} output={y.dtype} shape={tuple(y.shape)}",
            flush=True,
        )
        return y


@register("aclnn_conv_depthwise_2d")
class exec_convDepthwise2d(AclnnBaseApi):
    def get_format(self, input_data: InputDataset, index=None, name=None):
        return AclFormat.ACL_FORMAT_NCHW

    def init_by_input_data(self, input_data):
        input_args, output_packages = super().init_by_input_data(input_data)
        input_args[7], input_args[8] = input_args[8], input_args[7]
        output_packages[:] = [input_args[7]]
        return input_args, output_packages
