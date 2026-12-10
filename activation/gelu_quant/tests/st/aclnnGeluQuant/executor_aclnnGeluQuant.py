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

import numpy as np
import torch

from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import TensorPtr

MX = 127.0


def _gelu_np(x, approximate):
    x = x.astype(np.float32)
    if approximate == "tanh":
        c = math.sqrt(2.0 / math.pi)
        return (0.5 * x * (1.0 + np.tanh(c * (x + 0.044715 * x * x * x)))).astype(
            np.float32
        )
    return (0.5 * x * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))).astype(
        np.float32
    )


@register("function_GeluQuant")
class TorchGeluQuant(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        kw = input_data.kwargs
        x = kw["self"]
        if 0 in x.shape:
            return []
        g = _gelu_np(x.detach().to(torch.float32).cpu().numpy(), kw["approximate"])
        if kw["quantMode"] == "static":
            y = np.clip(np.round(g), -128.0, 127.0).astype(np.int8)
            return torch.from_numpy(y)
        m = np.max(np.abs(g), axis=-1, keepdims=True)
        scale = np.where(
            m == 0, np.float32(1.0), (m / np.float32(MX)).astype(np.float32)
        )
        y = np.clip(g / scale, -MX, MX)
        y = np.round(y).astype(np.int8)
        return torch.from_numpy(y), torch.from_numpy(
            scale.astype(np.float32).reshape(x.shape[:-1])
        )


@register("aclnn_gelu_quant_v1")
class AclnnGeluQuant(AclnnBaseApi):
    def get_cpp_func_signature_type(self):
        return (
            "aclnnStatus aclnnGeluQuantGetWorkspaceSize(const aclTensor *self,"
            " const aclTensor *inputScaleOptional, const aclTensor *inputOffsetOptional,"
            " const char *approximate, const char *quantMode, const char *roundMode,"
            " int64_t dstType, const aclTensor *y, const aclTensor *outScaleOptional,"
            " uint64_t *workspaceSize, aclOpExecutor **executor)"
        )

    def init_by_input_data(self, input_data: InputDataset):
        input_args, output_packages = super().init_by_input_data(input_data)
        if input_data.kwargs["quantMode"] == "static":
            input_args[1] = TensorPtr()
            input_args[2] = TensorPtr()
            input_args[8] = TensorPtr()
            output_packages[:] = output_packages[0:1]
        else:
            if not isinstance(
                input_data.kwargs.get("inputScaleOptional"), torch.Tensor
            ):
                input_args[1] = TensorPtr()
                input_args[2] = TensorPtr()
        return input_args, output_packages

    def after_call(self, output_packages):
        y = self.acl_tensor_to_torch(output_packages[0])
        if len(output_packages) < 2:
            return [y]
        return [y, self.acl_tensor_to_torch(output_packages[1])]
