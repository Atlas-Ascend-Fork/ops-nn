#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

import torch
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import TensorPtr

# 与 op_host/op_api/aclnn_layer_norm.h 中声明保持一致
ACLNN_FAST_LAYER_NORM_SIGNATURE = (
    "aclnnStatus aclnnFastLayerNormGetWorkspaceSize("
    "const aclTensor* input, const aclIntArray* normalizedShape, "
    "const aclTensor* weightOptional, const aclTensor* biasOptional, double eps, "
    "aclTensor* out, aclTensor* meanOutOptional, aclTensor* rstdOutOptional, "
    "uint64_t* workspaceSize, aclOpExecutor** executor)"
)


@register("aclnn_fast_layer_norm")
class FastLayerNorm(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        origin_dtype = input_data.kwargs["input"].dtype
        normalized_shape = input_data.kwargs["normalizedShape"]
        weight = input_data.kwargs["weightOptional"]
        bias = input_data.kwargs["biasOptional"]
        eps = input_data.kwargs["eps"]

        # weight/bias 以空 tensor 表示缺省(接口按 1/0 处理)
        if weight is not None and weight.numel() == 0:
            weight = None
        if bias is not None and bias.numel() == 0:
            bias = None

        # 统一升 FP32 计算: 兼容 fp16/bf16 输入 + fp32 weight/bias 的混合 dtype, 并作为高精度标杆
        out, mean, rstd = torch.native_layer_norm(
            input_data.kwargs["input"].to(torch.float32),
            normalized_shape,
            None if weight is None else weight.to(torch.float32),
            None if bias is None else bias.to(torch.float32),
            eps,
        )
        return out.to(origin_dtype), mean, rstd


@register("aclnn_fast_layer_norm_aclnn")
class AclnnFastLayerNorm(AclnnBaseApi):
    def get_cpp_func_signature_type(self):
        return ACLNN_FAST_LAYER_NORM_SIGNATURE

    def init_by_input_data(self, input_data):
        input_args, output_packages = [], []
        for i, arg in enumerate(input_data.args):
            input_args.extend(self.backend.convert_input_data(arg, index=i))
        for name, kwarg in input_data.kwargs.items():
            input_args.extend(self.backend.convert_input_data(kwarg, name=name))

        # 标杆返回 3 个输出: out 随 input dtype, mean/rstd 为 FP32
        assert len(self.task_result.output_info_list) == 3, (
            "FastLayerNorm 标杆须返回 out/mean/rstd 三个输出"
        )
        for index, output_data in enumerate(self.task_result.output_info_list):
            output_data.dtype = (
                str(input_data.kwargs["input"].dtype)
                if index == 0
                else str(torch.float32)
            )
            output_packages.extend(self.backend.convert_output_data(output_data, index))
        input_args.extend(output_packages)

        # 参数顺序: input, normalizedShape, weight, bias, eps, out, mean, rstd
        assert len(input_args) == 8, (
            f"input_args 长度 {len(input_args)} != 8, normalizedShape 可能被展开, 需核对下标"
        )
        if getattr(input_args[2], "addr", None) in (None, 0):
            input_args[2] = TensorPtr()
        if getattr(input_args[3], "addr", None) in (None, 0):
            input_args[3] = TensorPtr()

        self.input_args = input_args
        return input_args, output_packages

    def after_call(self, output_packages):
        return [
            self.acl_tensor_to_torch(p)
            for p in self.input_args[-len(output_packages) :]
        ]
