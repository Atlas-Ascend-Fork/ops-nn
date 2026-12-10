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

"""ATK reference and device adapter for aclnnLogSigmoidForward."""

import torch
import torch.nn.functional as F
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import TensorPtr


@register("ascend_method_log_sigmoid_forward")
class LogSigmoidForwardReference(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        x = input_data.kwargs["selfx"]
        work = x.float() if x.dtype in (torch.float16, torch.bfloat16) else x
        return F.logsigmoid(work).to(x.dtype)


@register("log_sigmoid_forward")
class LogSigmoidForwardDevice(AclnnBaseApi):
    def get_cpp_func_signature_type(self):
        return (
            "aclnnStatus aclnnLogSigmoidForwardGetWorkspaceSize("
            "const aclTensor *self, aclTensor *out, aclTensor *buffer, "
            "uint64_t *workspaceSize, aclOpExecutor **executor)"
        )

    def init_by_input_data(self, input_data: InputDataset):
        input_args, output_packages = super().init_by_input_data(input_data)
        # The ABI accepts a null buffer after out. Only out is a numerical result.
        input_args.append(TensorPtr())
        return input_args, output_packages
