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
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat


@register("function_aclnnBatchNormReduce")
class aclnnBatchNormReduceExecutor(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        x = input_data.kwargs["x"]
        x64 = x.to(torch.float32).to(torch.float64)
        sumOut = torch.sum(x64, dim=(0, 2, 3)).to(torch.float32)
        squareSumOut = torch.sum(x64 * x64, dim=(0, 2, 3)).to(torch.float32)
        return sumOut, squareSumOut


@register("aclnnBatchNormReduce_aclnn_api")
class aclnnBatchNormReduceAclnnApi(AclnnBaseApi):
    def get_format(self, input_data: InputDataset, index=None, name=None):
        if name == "x":
            return AclFormat.ACL_FORMAT_NCHW
        return AclFormat.ACL_FORMAT_ND
