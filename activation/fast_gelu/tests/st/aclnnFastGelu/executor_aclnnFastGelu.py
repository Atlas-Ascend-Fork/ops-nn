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
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi


def fast_gelu(input_x: torch.Tensor):
    muls_const_value = -1.702
    exp_x = torch.exp(muls_const_value * input_x)  # 用 torch.exp
    div_down = 1 + exp_x
    res = input_x / div_down

    return res


@register("aclnn_fast_gelu")
class FastGeluDisApi(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        input_tensor = input_data.kwargs["self"]
        y = fast_gelu(input_tensor)
        return y
