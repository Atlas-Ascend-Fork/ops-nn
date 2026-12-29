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


import torch
import torch_npu  # noqa: F401  # Register the NPU device backend.

from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat, nnopbase


@register("aclnn_softmax_cross_entropy_empty_class_golden")
class EmptyClassLossGolden(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        features = input_data.kwargs["features"]
        return features.new_zeros((features.shape[0],)), torch.empty_like(features)


@register("aclnn_softmax_cross_entropy_empty_class_npu")
class EmptyClassLossExecutor(AclnnBaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        features, labels = (input_data.kwargs[name] for name in ("features", "labels"))
        batch = features.shape[0]
        self.loss_storage = torch.full(
            (2 * batch + 2,), 8, dtype=features.dtype, device="npu"
        )
        loss = self.loss_storage[1 : 2 * batch : 2]
        backprop = torch.empty_like(features, device="npu")
        # ATK passes the view's data pointer as the ACL storage base with offset zero.
        # Describe the storage from that pointer to the end of the backing buffer.
        loss_package = nnopbase.create_acl_tensor(
            loss, AclFormat.ACL_FORMAT_ND, (2 * batch + 1,)
        )
        backprop_package = self.torch_tensor_to_acl(backprop)
        outputs = [loss_package, backprop_package]
        return [
            self.torch_tensor_to_acl(features),
            self.torch_tensor_to_acl(labels),
            *outputs,
        ], outputs

    def after_call(self, output_packages):
        loss, backprop = (pack.pytensor for pack in output_packages)
        storage = self.loss_storage.cpu()
        if not (torch.all(storage[::2] == 8) and storage[-1] == 8):
            raise AssertionError("aclnn wrote outside the strided loss view")
        return loss.cpu(), backprop.cpu()


@register("aclnn_softmax_cross_entropy_with_logits")
class SoftmaxCrossEntropyWithLogitsApi(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        input_features = input_data.kwargs["features"]
        input_labels = input_data.kwargs["labels"]

        data_max = input_features.max(dim=-1, keepdim=True).values
        data_sub = input_features - data_max
        data_exp = torch.exp(data_sub)
        data_sum = data_exp.sum(dim=-1, keepdim=True)
        data_div = data_exp / data_sum  # softmax输出

        # log_softmax
        data_log = data_sub - torch.log(data_sum)

        # 交叉熵损失
        data_mul = data_log * input_labels
        data_muls = data_mul * (-1)
        loss = data_muls.sum(dim=-1, keepdim=True).reshape(-1)

        # 反向传播梯度
        backprop = data_div - input_labels

        return loss, backprop
