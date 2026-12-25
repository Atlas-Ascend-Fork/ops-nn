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
# CPU golden without NPU cube-numerics emulation:
# no hf32 mantissa truncation and no cubeMathType-driven fp16/hf32 input
# down-conversion. Everything else (dtype promotion, fp64 high-precision path,
# padding/conv mapping, node guards) is unchanged.
import torch
from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.dataset.base_dataset import OpsDataset
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import TensorPtr

input_promote_type_dict = {
    torch.float32: {
        torch.float32: torch.float32,
        torch.float16: torch.float32,
        torch.bfloat16: torch.float32,
    },
    torch.float16: {
        torch.float32: torch.float32,
        torch.float16: torch.float16,
        torch.bfloat16: torch.float32,
    },
    torch.bfloat16: {
        torch.float32: torch.float32,
        torch.float16: torch.float32,
        torch.bfloat16: torch.bfloat16,
    },
}

cube_math_type_dict = {
    "KEEP_DTYPE": 0,
    "ALLOW_FP32_DOWN_PRECISION": 1,
    "USE_FP16": 2,
    "USE_HF32": 3,
}


@register("golden_conv")
class ConvGolden(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(ConvGolden, self).__init__(task_result)
        OpsDataset.seed_everything()
        self.task = task_result

    def init_by_input_data(self, input_data):
        self.ndim = {"NCL": 1, "NCHW": 2, "NCDHW": 3}[input_data.kwargs["format"]]

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        if self.device != "cpu":
            raise ValueError(f"Unsupported reference backend: {self.device}")
        kw = input_data.kwargs
        if kw["transposed"]:
            raise ValueError("This design covers forward convolution only")
        x, w, b = kw["input"], kw["weight"], kw.get("bias")
        if b is not None and not b.numel():
            b = None
        types = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
        first, second = self.task.case_config.inputs[:2]
        original = input_promote_type_dict[types[first.dtype]][types[second.dtype]]
        if (
            str(self.name) not in ("same_precision", "high_precision")
            or self.task.is_benchmark_task
        ):
            raise ValueError(
                f"Expected cpu_same_precision or cpu_high_precision, got {self.name}"
            )
        golden = str(self.name) == "high_precision"
        if golden:
            dtype = torch.float64 if original == torch.float32 else torch.float32
        else:
            # Reference runs directly on the promoted dtype, no NPU emulation.
            dtype = original
        x = x.to(device="cpu", dtype=dtype)
        w = w.to(device="cpu", dtype=dtype)
        b = None if b is None else b.to(device="cpu", dtype=dtype)
        pads = tuple(kw["padding"])
        if len(pads) == 2 * self.ndim:
            pairs = list(zip(pads[::2], pads[1::2]))
            x = torch.nn.functional.pad(
                x, tuple(v for pair in reversed(pairs) for v in pair)
            )
            pads = 0
        conv = (torch.conv1d, torch.conv2d, torch.conv3d)[self.ndim - 1]
        y = conv(x, w, b, kw["stride"], pads, kw["dilation"], kw["groups"])
        print(
            f"[CPU] node=cpu_{self.name} id={self.task.case_config.id} cube={kw['cubeMathType']} "
            f"golden={golden} compute={x.dtype} output={dtype}",
            flush=True,
        )
        return y.to(dtype)


@register("aclnn_conv")
class exec_conv(AclnnBaseApi):
    def get_format(self, input_data: InputDataset, index=None, name=None):
        self.format_map = {
            "NCL": AclFormat.ACL_FORMAT_NCL,
            "NCHW": AclFormat.ACL_FORMAT_NCHW,
            "NCDHW": AclFormat.ACL_FORMAT_NCDHW,
        }
        return self.format_map[input_data.kwargs["format"]]

    def init_by_input_data(self, input_data):
        input_args, output_packages = super().init_by_input_data(input_data)
        if sum(input_args[2].pytensor.shape) == 0:
            input_args[2] = TensorPtr()
        input_args[9], input_args[10] = input_args[10], input_args[9]
        output_packages[:] = [input_args[9]]
        return input_args, output_packages
