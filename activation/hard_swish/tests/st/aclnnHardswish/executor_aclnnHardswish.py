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
import torch

from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi


@register("hard_swish_function")
class HardswishApi(BaseApi):
    """Hardswish标杆执行器: x>3取x, x<=-3取0, 中段x*(x+3)/6."""

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        input_self = input_data.kwargs["self"]

        output = torch.nn.functional.hardswish(input_self)
        # Use the exact outer branches even if the reference overflows in x * 6.
        output = torch.where(input_self >= 3, input_self, output)
        return torch.where(input_self <= -3, 0.0, output)


@register("aclnn_function")
class AclnnHardswish(AclnnBaseApi):
    def get_cpp_func_signature_type(self):
        return (
            "aclnnStatus aclnnHardswishGetWorkspaceSize(const aclTensor* self, "
            "const aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor)"
        )
