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
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat, TensorPtr
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi


def HNC_2_NCH(tensor):
    tensor = tensor.transpose(0, 1)
    tensor = tensor.transpose(1, 2)
    return tensor


def KCiCo_2_CoCiK(tensor):
    tensor = tensor.transpose(0, 2)
    return tensor


def NCH_2_HNC(tensor):
    tensor = tensor.transpose(0, 2)
    tensor = tensor.transpose(1, 2)
    return tensor


@register("golden_convtbc")
class ConvTbcGolden(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(ConvTbcGolden, self).__init__(task_result)
        OpsDataset.seed_everything()
        self.original = {
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "fp32": torch.float32,
        }[task_result.case_config.inputs[0].dtype]
        self.is_bm = task_result.is_benchmark_task

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        if self.is_bm or self.name not in ("same_precision", "high_precision"):
            raise ValueError(f"Expected independent CPU nodes, got {self.name}")
        dtype = self.original
        if self.name == "high_precision":
            dtype = torch.float64 if dtype == torch.float32 else torch.float32
        kw = input_data.kwargs
        # Keep the original TBC tensors intact for the other nodes.
        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            x = HNC_2_NCH(kw["self"]).to(device="cpu", dtype=dtype)
            w = KCiCo_2_CoCiK(kw["weight"]).to(device="cpu", dtype=dtype)
            bias = kw["bias"].to(device="cpu", dtype=dtype)
            y = torch.nn.functional.conv1d(x, w, bias, padding=kw["pad"])
            return NCH_2_HNC(y).contiguous()


@register("aclnn_convTbc")
class exec_convTbc(AclnnBaseApi):
    def get_format(self, input_data: InputDataset, index=None, name=None):
        return AclFormat.ACL_FORMAT_NCL

    def init_by_input_data(self, input_data):
        input_args, output_packages = super().init_by_input_data(input_data)
        if sum(input_args[2].pytensor.shape) == 0:
            input_args[2] = TensorPtr()
        input_args[4], input_args[5] = input_args[5], input_args[4]
        output_packages[:] = [input_args[4]]
        return input_args, output_packages
