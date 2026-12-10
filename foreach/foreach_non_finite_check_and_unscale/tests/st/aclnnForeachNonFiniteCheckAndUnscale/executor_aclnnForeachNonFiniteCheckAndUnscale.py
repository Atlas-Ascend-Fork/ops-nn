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


@register("function_aclnnForeachNonFiniteCheckAndUnscale")
class aclnnForeachNonFiniteCheckAndUnscaleExecutor(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        scaled_grads = [t.clone() for t in input_data.kwargs["scaledGrads"]]
        found_inf = input_data.kwargs["foundInf"].clone()
        inv_scale = input_data.kwargs["invScale"]
        torch._amp_foreach_non_finite_check_and_unscale_(
            scaled_grads, found_inf, inv_scale
        )
        return scaled_grads


@register("aclnnfunction_aclnnForeachNonFiniteCheckAndUnscale")
class aclnnfunctionExecutor(AclnnBaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        self.task_result.output_info_list = [self.task_result.output_info_list]
        input_args, output_packages = super().init_by_input_data(input_data)
        input_args.pop()
        output_packages = input_args
        return input_args, output_packages
