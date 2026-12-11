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


@register("function_hardtanhBackward")
class HardtanhBackwardApi(BaseApi):
    """HardtanhBackward标杆执行器: 区间内梯度直通, 区间外置0, 复用aten参考实现."""

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        grad_output = input_data.kwargs["gradOutput"]
        input_self = input_data.kwargs["self"]
        min_val = input_data.kwargs["min_val"]
        max_val = input_data.kwargs["max_val"]

        # 文档公式: x>=max 或 x<=min → 0, 否则梯度直通; NaN 落 otherwise → 梯度直通(与kernel OpCompareNaN一致)。
        # 不直接复用 aten.hardtanh_backward: 其向量化路径对 NaN 输出 0、标量尾路径输出 grad, 语义自相矛盾。
        x = input_self.float()
        mask = (x <= min_val) | (x >= max_val)
        output = torch.where(mask, torch.zeros_like(grad_output), grad_output)
        return output


@register("aclnn_function")
class AclnnHardtanhBackward(AclnnBaseApi):
    def get_cpp_func_signature_type(self):
        return (
            "aclnnStatus aclnnHardtanhBackwardGetWorkspaceSize(const aclTensor* gradOutput, "
            "const aclTensor* self, const aclScalar* min, const aclScalar* max, aclTensor* out, "
            "uint64_t* workspaceSize, aclOpExecutor** executor)"
        )
