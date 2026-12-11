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
import math

import torch

from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi


@register("hard_shrink_backward")
class HardshrinkBackwardApi(BaseApi):
    """HardshrinkBackward标杆执行器: |self| > lambd 处梯度直通, 否则置0."""

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        grad_output = input_data.kwargs["gradOutput"]
        input_self = input_data.kwargs["self"]
        lambd = input_data.kwargs["lambd"]

        # 文档语义: 数值标量内部转换为FLOAT参与计算, 阈值比较在fp32进行
        # 文档特殊值: x为NaN→输出grad; grad为NaN且|x|>λ→输出NaN; λ为+inf→非NaN元素输出0; λ为NaN→梯度全部透传
        x = input_self.float()
        mask = (x > lambd) | (x < -lambd) | torch.isnan(x)
        if math.isnan(lambd):
            mask = torch.ones_like(mask)
        output = torch.where(mask, grad_output, torch.zeros_like(grad_output))
        return output


@register("aclnn_function")
class AclnnHardshrinkBackward(AclnnBaseApi):
    def get_cpp_func_signature_type(self):
        return (
            "aclnnStatus aclnnHardshrinkBackwardGetWorkspaceSize(const aclTensor* gradOutput, "
            "const aclTensor* self, const aclScalar* lambd, aclTensor* gradInput, "
            "uint64_t* workspaceSize, aclOpExecutor** executor)"
        )
