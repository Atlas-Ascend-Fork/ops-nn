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


def _resolve_api(api_name: str):
    if not isinstance(api_name, str) or not api_name:
        raise ValueError(f"Invalid api_name: {api_name!r}")
    parts = api_name.split(".")
    if any(not part.isidentifier() for part in parts):
        raise ValueError(f"Unsafe api_name: {api_name!r}")
    if parts[0] != "torch":
        raise ValueError(f"Unsupported api_name root: {parts[0]!r}")
    obj = torch
    for attr in parts[1:]:
        if attr.startswith("__"):
            raise ValueError(f"Disallowed dunder attribute in api_name: {api_name!r}")
        obj = getattr(obj, attr)
    if not callable(obj):
        raise ValueError(f"Resolved api_name is not callable: {api_name!r}")
    return obj


@register("function_aclnn_linalg_vector_norm")
class FunctionTorchLinalgVectorNorm(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(FunctionTorchLinalgVectorNorm, self).__init__(task_result)
        self.session = None

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        if self.device == "npu":
            torch.npu.set_compile_mode(jit_compile=False)

        func = _resolve_api(self.api_name)

        if with_output:
            output = func(
                input_data.kwargs["self"],
                input_data.kwargs["ord"],
                input_data.kwargs["dim"],
                input_data.kwargs["keepdim"],
            )
            return output
        else:
            func(
                input_data.kwargs["self"],
                input_data.kwargs["ord"],
                input_data.kwargs["dim"],
                input_data.kwargs["keepdim"],
            )
            return
