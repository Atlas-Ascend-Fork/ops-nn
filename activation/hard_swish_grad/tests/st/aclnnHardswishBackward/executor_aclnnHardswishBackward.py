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


@register("gdd_function_Hard_swish_Backward")
class HardswishBackwardApi(BaseApi):
    """HardswishBackward标杆执行器: 按分段梯度公式计算.

    计算公式(与aclnnHardswishBackward文档一致):
        gradSelf = 0              , self < -3
        gradSelf = self / 3 + 0.5 , -3 <= self <= 3
        gradSelf = 1              , self > 3
        out = gradOutput * gradSelf
    """

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        grad_output = input_data.kwargs["gradOutput"]
        input_self = input_data.kwargs["self"]

        # 与算子内核一致: fp32 中间计算, 单次舍入回原 dtype (文档: x<-3→0, -3<=x<=3→线性, x>3→grad)
        output = ((input_self.float() / 3 + 0.5) * grad_output.float()).to(
            input_self.dtype
        )
        output = torch.where(input_self < -3.0, torch.zeros_like(output), output)
        output = torch.where(input_self > 3.0, grad_output.to(output.dtype), output)
        return output


@register("aclnn_function")
class AclnnHardswishBackward(AclnnBaseApi):
    def get_cpp_func_signature_type(self):
        return (
            "aclnnStatus aclnnHardswishBackwardGetWorkspaceSize(const aclTensor* gradOutput, "
            "const aclTensor* self, aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor)"
        )
