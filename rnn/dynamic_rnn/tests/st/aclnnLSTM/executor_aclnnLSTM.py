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
import torch_npu
from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.dataset.base_dataset import OpsDataset
from atk.configs.results_config import OutputData


def get_output_data_from_tensor(t):
    data = OutputData()
    data.dtype = str(t.dtype)
    data.shape = list(t.shape)
    data.stride = list(t.stride())
    return data


def peek(tensor, n=20):
    print(tensor.cpu().ravel()[:n])


@register("lstm_data_pyaclnn")
class LstmDataPyaclnnApi(AclnnBaseApi):
    def init_by_input_data(self, input_data):
        """
        作用：将InputDataset处理为input_args（convert_input_data）、构造output_packages（convert_output_data）
            input_args包含除了workspace和executor以外的aclnn参数，其中对象为封装的acl结构，其中输出的部分slice即为output_packages
        时机：调用标杆，并获取参考输出后
        """
        # 信息提取
        self.T = input_data.kwargs["batchSizes"].shape[0]
        self.B = input_data.kwargs["batchSizes"][0]
        self.I = input_data.kwargs["input"].shape[1]
        self.H = int(input_data.kwargs["params"][0].shape[0] / 4)
        self.D = 2 if input_data.kwargs["bidirectional"] else 1
        self.L = input_data.kwargs["numLayers"]
        self.dtype = input_data.kwargs["input"].dtype
        self.batchSizes = input_data.kwargs["batchSizes"]

        input_args, output_packages = super().init_by_input_data(input_data)
        # 推理
        output_data = [
            get_output_data_from_tensor(
                torch.empty([self.T, self.B, self.D * self.H], dtype=self.dtype)
            ),
            get_output_data_from_tensor(
                torch.empty([self.L * self.D, self.B, self.H], dtype=self.dtype)
            ),
            get_output_data_from_tensor(
                torch.empty([self.L * self.D, self.B, self.H], dtype=self.dtype)
            ),
            [get_output_data_from_tensor(torch.empty([], dtype=self.dtype))],
            [get_output_data_from_tensor(torch.empty([], dtype=self.dtype))],
            [get_output_data_from_tensor(torch.empty([], dtype=self.dtype))],
            [get_output_data_from_tensor(torch.empty([], dtype=self.dtype))],
            [get_output_data_from_tensor(torch.empty([], dtype=self.dtype))],
            [get_output_data_from_tensor(torch.empty([], dtype=self.dtype))],
            [get_output_data_from_tensor(torch.empty([], dtype=self.dtype))],
        ]

        output_packages = [
            self.backend.convert_output_data(data, i)[0]
            for i, data in enumerate(output_data)
        ]
        input_args = input_args[:10] + output_packages

        return input_args, output_packages

    def after_call(self, output_packages):
        """
        作用：将acl类型转成torch类型
        时机：调用pyaclnn后
        """
        outputs = super().after_call(
            output_packages
        )  # 调用父类方法把acl类型转成torch类型
        y, h, c = outputs[0], outputs[1], outputs[2]
        # 将y做成packed
        y = torch.cat(
            [y[t, : self.batchSizes[t]] for t in range(len(self.batchSizes))], dim=0
        )

        return (y, h, c)


@register("lstm_data")
class LstmDataApi(BaseApi):
    def __init__(self, task_result: TaskResult):
        super().__init__(task_result)
        OpsDataset.seed_everything()

    def init_by_input_data(self, input_data: InputDataset):
        """
        该接口可实现部门场景下api的初始化需要依赖于当前的输入数据，且不希望计入耗时，
        可以在此接口实现
        :param input_data:
        :return:
        """
        # 信息提取
        self.T = input_data.kwargs["input"].shape[0]
        self.B = input_data.kwargs["input"].shape[1]
        self.I = input_data.kwargs["input"].shape[2]
        self.H = int(input_data.kwargs["params"][0].shape[0] / 4)
        self.D = 2 if input_data.kwargs["bidirectional"] else 1
        self.L = input_data.kwargs["numLayers"]
        self.dtype = input_data.kwargs["input"].dtype

        # batchSizes元素值合法化
        batchSizes = input_data.kwargs["batchSizes"]
        batchSizes, _ = batchSizes.sort(descending=True)
        assert batchSizes[0] <= self.B, "✨generate data 异常"
        batchSizes[0] = self.B
        input_data.kwargs["batchSizes"] = batchSizes

        if self.device == "pyaclnn" or self.device == "npu":
            # input降维到2d
            input_data.kwargs["input"] = input_data.kwargs["input"].reshape(-1, self.I)
        else:
            # input进行压缩
            input = input_data.kwargs["input"]
            input = torch.cat(
                [input[t, : batchSizes[t]] for t in range(len(batchSizes))], dim=0
            )
            input_data.kwargs["input"] = input

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        func = torch.ops.aten.lstm.data

        if self.device == "npu":
            torch_npu.npu.set_compile_mode(jit_compile=True)  # aclop模式。

        output = func(
            input_data.kwargs["input"],
            input_data.kwargs["batchSizes"],
            input_data.kwargs["hx"],
            input_data.kwargs["params"],
            input_data.kwargs["has_biases"],
            input_data.kwargs["numLayers"],
            input_data.kwargs["dropout"],
            input_data.kwargs["train"],
            input_data.kwargs["bidirectional"],
        )

        return output
