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


@register("celu_function")
class AclnnCelu(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        input_self = (
            input_data.kwargs["self"]
            if "self" in input_data.kwargs
            else list(input_data.kwargs.values())[0]
        )
        alpha = input_data.kwargs["alpha"] if "alpha" in input_data.kwargs else 1.0
        output = torch.nn.functional.celu(input_self, alpha=alpha)
        return output
