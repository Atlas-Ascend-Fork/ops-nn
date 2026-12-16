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


def index_copy(args):
    result = args["selfRef"].clone()
    dim = args["dim"] % result.ndim
    # Repeated destinations receive identical slices.
    result.index_copy_(dim, args["index"].long(), args["source"])
    return result


@register("function_index_copy")
class IndexCopyReference(BaseApi):
    def __call__(self, input_data: InputDataset, with_output=False):
        return index_copy(input_data.kwargs)


@register("aclnn_index_copy")
class IndexCopyAclnn(AclnnBaseApi):
    def init_by_input_data(self, input_data):
        cpu_args = {
            k: v.detach().cpu() if torch.is_tensor(v) else v
            for k, v in input_data.kwargs.items()
        }
        self.expected = index_copy(cpu_args)
        args, outputs = super().init_by_input_data(input_data)
        # aclnnIndexCopy takes a separate outRef after source.
        self.input_tensor = args[0].pytensor
        if self.input_tensor.data_ptr() == outputs[0].pytensor.data_ptr():
            raise AssertionError("outRef must not alias selfRef")
        self.original = self.input_tensor.detach().cpu().clone()
        return args, outputs

    def after_call(self, output_packages):
        current = self.input_tensor.detach().cpu()
        if not torch.equal(
            current.contiguous().view(torch.uint8),
            self.original.contiguous().view(torch.uint8),
        ):
            raise AssertionError("aclnnIndexCopy modified selfRef")
        actual = output_packages[0].pytensor.detach().cpu()
        if (
            actual.shape != self.expected.shape
            or actual.dtype != self.expected.dtype
            or not torch.equal(
                actual.contiguous().view(torch.uint8),
                self.expected.contiguous().view(torch.uint8),
            )
        ):
            raise AssertionError("IndexCopy output differs from the CPU copy")
        logging.info("ATK_PRECISION id=%s exact", self.task_result.case_config.id)
        return [actual]
