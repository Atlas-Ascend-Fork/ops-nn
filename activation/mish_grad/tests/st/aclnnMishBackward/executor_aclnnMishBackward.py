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

"""ATK reference for aclnnMishBackward."""

import torch
import torch.nn.functional as F
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi


@register("gdd_exec_aclnnMishBackward")
class MishBackwardReference(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        grad = input_data.kwargs["gradOutput"]
        x = input_data.kwargs["x"]
        out_dtype = torch.promote_types(grad.dtype, x.dtype)
        # The derivative terms nearly cancel around the minimum of Mish.
        x = x.double()
        t = F.softplus(x).tanh()
        derivative = t + x * x.sigmoid() * (1 - t.square())
        # Multiplication broadcasts grad and the local derivative to the ACL output shape.
        return (grad.double() * derivative).to(out_dtype)
