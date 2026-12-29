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

import logging

import torch
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi


def scatter_nd(args):
    result = args["data"].clone()
    # aclnnScatterNd writes into a copy of data. All updates targeting
    # the same position have the same value in these cases.
    result[tuple(args["indices"].long().unbind(-1))] = args["updates"]
    return result


@register("function_scatter_nd")
class ScatterNdReference(BaseApi):
    def __call__(self, input_data: InputDataset, with_output=False):
        return scatter_nd(input_data.kwargs)


@register("aclnn_scatter_nd")
class ScatterNdAclnn(AclnnBaseApi):
    @classmethod
    def get_cpp_func_signature_type(cls):
        return (
            "aclnnScatterNdGetWorkspaceSize(const aclTensor* data, const aclTensor* indices, "
            "const aclTensor* updates, aclTensor* out, uint64_t* workspaceSize, aclOpExecutor** executor)"
        )

    def init_by_input_data(self, input_data):
        cpu_args = {
            k: v.detach().cpu() if torch.is_tensor(v) else v
            for k, v in input_data.kwargs.items()
        }
        self.expected = scatter_nd(cpu_args)
        return super().init_by_input_data(input_data)

    def after_call(self, output_packages):
        actual = output_packages[0].pytensor.detach().cpu()
        if (
            actual.shape != self.expected.shape
            or actual.dtype != self.expected.dtype
            or not torch.equal(
                actual.contiguous().view(torch.uint8),
                self.expected.contiguous().view(torch.uint8),
            )
        ):
            raise AssertionError("ScatterNd output differs from the CPU scatter")
        logging.info("ATK_PRECISION id=%s exact", self.task_result.case_config.id)
        return [actual]
