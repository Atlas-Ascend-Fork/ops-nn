#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
import torch

from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi


@register("function_inplace_hard_swish")
class InplaceHardswishApi(BaseApi):
    """InplaceHardswish标杆执行器: hardswish(x) 原地接口, 标杆侧直接返回hardswish结果."""

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        input_x = input_data.kwargs["x"]

        output = torch.nn.functional.hardswish(input_x)
        # Use the exact outer branches even if the reference overflows in x * 6.
        output = torch.where(input_x >= 3, input_x, output)
        return torch.where(input_x <= -3, 0.0, output)


@register("aclnn_inplace_hard_swish")
class AclnnInplaceHardswish(AclnnBaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        input_args, output_packages = super().init_by_input_data(input_data)
        for _ in range(len(output_packages)):
            input_args.pop()
        output_packages[:] = [input_args[0]]
        return input_args, output_packages

    def get_cpp_func_signature_type(self):
        return (
            "aclnnStatus aclnnInplaceHardswishGetWorkspaceSize(const aclTensor* self, "
            "uint64_t* workspaceSize, aclOpExecutor** executor)"
        )
