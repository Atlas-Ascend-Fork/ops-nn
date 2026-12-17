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
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi


@register("execute_mat_mul_acc_fp32")
class matMulAccFp32Api(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(matMulAccFp32Api, self).__init__(task_result)

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        # Golden: fp16 inputs upcast to fp32, matmul in fp32 -> fp32 accumulator.
        a = input_data.kwargs["a"]
        b = input_data.kwargs["b"]
        acc = torch.matmul(a.to(torch.float32), b.to(torch.float32))
        return acc


@register("execute_aclnn_mat_mul_acc_fp32")
class matMulAccFp32AclnnApi(AclnnBaseApi):
    def __call__(self):
        return super(matMulAccFp32AclnnApi, self).__call__()
