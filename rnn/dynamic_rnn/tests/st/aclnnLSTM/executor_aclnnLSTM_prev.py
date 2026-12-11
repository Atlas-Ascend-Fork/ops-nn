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
import torch.nn as nn
from atk.tasks.backends.lib_interface.acl_wrapper import nnopbase
from atk.tasks.backends.lib_interface.acl_wrapper import TensorPtr

# 设置随机种子（可选）
torch.manual_seed(42)


class CustomInitBiLSTM(nn.Module):
    def __init__(
        self,
        input_size,
        hidden_size,
        num_layers,
        bidirectional=True,
        batch_first=False,
        has_biases=True,
        #  自定义初始化参数：传入张量（可选）
        custom_weight_ih=None,
        custom_weight_hh=None,
        custom_bias_ih=None,
        custom_bias_hh=None,
    ):
        super(CustomInitBiLSTM, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional

        # 创建标准 LSTM 层（参数会自动创建）
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=batch_first,
            bidirectional=bidirectional,
            bias=has_biases,
        )

        #  自定义初始化：如果提供了自定义张量，则替换默认参数
        if custom_weight_ih is not None:
            self._set_custom_weights("weight_ih", custom_weight_ih)
        if custom_weight_hh is not None:
            self._set_custom_weights("weight_hh", custom_weight_hh)
        if custom_bias_ih is not None and len(custom_bias_ih):
            self._set_custom_weights("bias_ih", custom_bias_ih)
        if custom_bias_hh is not None and len(custom_bias_hh):
            self._set_custom_weights("bias_hh", custom_bias_hh)

    def _set_custom_weights(self, param_type, custom_tensor):
        """
        手动替换 LSTM 层中的某个参数（如 weight_ih）
        参数名格式：`weight_ih_l0`, `weight_hh_l1`, `bias_ih_l0`
        """
        dscale = 2 if self.bidirectional else 1
        for layer in range(self.num_layers):
            for direction in range(dscale):
                # 构造参数名
                layer_name = f"l{layer}"
                param_name = f"{param_type}_{layer_name}"
                if self.bidirectional and direction == 1:
                    param_name = f"{param_type}_{layer_name}_reverse"
                # 获取原始参数
                param = getattr(self.lstm, param_name)

                # 检查形状是否匹配
                if param.shape != custom_tensor[layer * dscale + direction].shape:
                    raise ValueError(
                        f"Shape mismatch for {param_name}: "
                        f"expected {param.shape}, got {custom_tensor[layer * dscale + direction].shape}"
                    )

                # 替换为自定义值
                param.data.copy_(custom_tensor[layer * dscale + direction])

    def forward(self, x, hidden=None):
        """
        前向传播（与普通 LSTM 一致）
        """
        if hidden is None:
            batch_size = x.size(1)
            num_directions = 2 if self.bidirectional else 1
            h0 = torch.zeros(
                self.num_layers * num_directions,
                batch_size,
                self.hidden_size,
                device=x.device,
            )
            c0 = torch.zeros(
                self.num_layers * num_directions,
                batch_size,
                self.hidden_size,
                device=x.device,
            )
            hidden = (h0, c0)

        output, hidden = self.lstm(x, hidden)
        return output, hidden


@register("executor_lstm_input")
class rnnApi(BaseApi):
    def __init__(self, task_result: TaskResult):
        super(rnnApi, self).__init__(task_result)

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        # 标杆计算
        # 参数设置
        device = "cpu"
        if self.device == "npu":
            torch_npu.npu.set_compile_mode(jit_compile=True)  # aclop模式。
            device = f"{self.device}:{self.device_id}"
        else:
            device = "cpu"

        hidden_size = input_data.kwargs["params"][0].shape[0] // 4
        num_layers = input_data.kwargs["numLayers"]
        bidirectional = input_data.kwargs["bidirectional"]
        has_biases = input_data.kwargs["has_biases"]
        batch_first = input_data.kwargs["batch_first"]
        dscale = 2 if bidirectional else 1

        time_step, batch_size, input_size = (
            input_data.kwargs["input"].shape[0],
            input_data.kwargs["input"].shape[1],
            input_data.kwargs["input"].shape[2],
        )
        # ✅ 自定义初始化值（你可以改成任意数值！）
        # 例如：我们设 weight_ih 为 0.1，weight_hh 为 0.2，bias 为 0.0
        # 特殊用例和异常用例  若传入有效batchSizes：<br>shape应为(time_step, batch_size, dscale * hidden_size)
        # 若batchSizes传入空指针：<br>当batch_first=False时shape支持三维（time_step, batch_size, D * hidden_size），否则支持三维（batch_size, time_step, D * hidden_size）
        case_expected_error_msg = self.task_result.case_config.expected_error_msg
        if case_expected_error_msg in ["561002", "161002"] or (
            2147483649 in input_data.kwargs["input"].shape
        ):
            dtype = input_data.kwargs["input"].dtype
            out_shape = (
                [time_step, batch_size, dscale * hidden_size]
                if not batch_first
                else [batch_size, time_step, dscale * hidden_size]
            )
            hy_shape = [dscale * num_layers, batch_size, hidden_size]
            cy_shape = [dscale * num_layers, batch_size, hidden_size]

            out = torch.zeros(out_shape, dtype=dtype, device="cpu")
            hy = torch.zeros(hy_shape, dtype=dtype, device="cpu")
            cy = torch.zeros(cy_shape, dtype=dtype, device="cpu")

            if 0 in input_data.kwargs["input"].shape:
                out = torch.zeros([0], dtype=dtype, device="cpu")
                hy = torch.zeros([0], dtype=dtype, device="cpu")
                cy = torch.zeros([0], dtype=dtype, device="cpu")

            return out, hy, cy

        custom_weight_ih = []
        custom_weight_hh = []
        custom_bias_ih = []
        custom_bias_hh = []

        one_layer_params = 4 if bidirectional else 2
        one_layer_params = one_layer_params * 2 if has_biases else one_layer_params
        for i in range(num_layers):
            for j in range(dscale):
                start_offset = one_layer_params * i + j * (one_layer_params // 2)
                _custom_weight_ih_init = input_data.kwargs["params"][start_offset]
                _custom_weight_hh_init = input_data.kwargs["params"][start_offset + 1]
                custom_weight_ih.append(_custom_weight_ih_init)
                custom_weight_hh.append(_custom_weight_hh_init)
                if has_biases:
                    _custom_bias_ih_init = input_data.kwargs["params"][start_offset + 2]
                    _custom_bias_hh_init = input_data.kwargs["params"][start_offset + 3]
                    custom_bias_ih.append(_custom_bias_ih_init)
                    custom_bias_hh.append(_custom_bias_hh_init)

        # 注意：每个 `weight_ih_l0` 的形状是 [4 * hidden_size, input_size]
        # 因为双向 + 4 个门（i,f,g,o）

        # 创建模型（传入自定义值）
        dtype = input_data.kwargs["input"].dtype
        model = (
            CustomInitBiLSTM(
                input_size=input_size,
                hidden_size=hidden_size,
                num_layers=num_layers,
                bidirectional=bidirectional,
                batch_first=batch_first,
                has_biases=has_biases,
                custom_weight_ih=custom_weight_ih,
                custom_weight_hh=custom_weight_hh,
                custom_bias_ih=custom_bias_ih,
                custom_bias_hh=custom_bias_hh,
            )
            .to(device)
            .to(dtype)
        )

        x = input_data.kwargs["input"].to(device)
        init_h = input_data.kwargs["hx"][0].to(device)
        init_c = input_data.kwargs["hx"][1].to(device)
        if self.device == "cpu" and dtype in [torch.float16, torch.bfloat16]:
            x = x.to(torch.float32)
            init_h = init_h.to(torch.float32)
            init_c = init_c.to(torch.float32)
            model = model.to(torch.float32)
        output, hidden = model(x, (init_h, init_c))

        return output.to(dtype), hidden[0].to(dtype), hidden[1].to(dtype)


@register("executor_aclnn_lstm_input")
class aclnnRnnApi(AclnnBaseApi):
    def __init__(self, task_result: TaskResult, backend):
        super(aclnnRnnApi, self).__init__(task_result, backend)
        self.bidirectional = False
        self.num_layers = 0
        self.dscale = 0
        self.isTraining = True

    def init_by_input_data(self, input_data: InputDataset):
        input_args, output_packages = super().init_by_input_data(input_data)
        input_args = input_args[:-3]
        # 获取输入的tensor
        self.input_shape = self.acl_tensor_to_torch(input_args[0]).size()

        input_args[3] = TensorPtr()
        batch_first = input_data.kwargs["batch_first"]
        time_step, batch_size, _ = (
            input_data.kwargs["input"].shape[0],
            input_data.kwargs["input"].shape[1],
            input_data.kwargs["input"].shape[2],
        )
        if batch_first:
            time_step, batch_size = batch_size, time_step
        dtype = input_data.kwargs["input"].dtype
        hidden_size = input_data.kwargs["params"][0].shape[0] // 4
        num_layers = input_data.kwargs["numLayers"]
        bidirectional = input_data.kwargs["bidirectional"]
        isTraining = input_data.kwargs["train"]
        dscale = 2 if bidirectional else 1

        self.dscale = dscale
        self.bidirectional = bidirectional
        self.num_layers = num_layers
        self.isTraining = isTraining

        output_i_list = []
        output_j_list = []
        output_f_list = []
        output_o_list = []
        output_h_list = []
        output_c_list = []
        output_tanhc_list = []
        output_packages = []

        if not batch_first:
            output_y = self.backend.torch_tensor_to_acl(
                torch.zeros(
                    [time_step, batch_size, dscale * hidden_size],
                    dtype=dtype,
                    device="npu",
                )
            )
            output_packages.append(output_y)
        else:
            output_y = self.backend.torch_tensor_to_acl(
                torch.zeros(
                    [batch_size, time_step, dscale * hidden_size],
                    dtype=dtype,
                    device="npu",
                )
            )
            output_packages.append(output_y)

        output_h = self.backend.torch_tensor_to_acl(
            torch.ones(
                [dscale * num_layers, batch_size, hidden_size],
                dtype=dtype,
                device="npu",
            )
        )
        output_packages.append(output_h)

        output_c = self.backend.torch_tensor_to_acl(
            torch.ones(
                [dscale * num_layers, batch_size, hidden_size],
                dtype=dtype,
                device="npu",
            )
        )
        output_packages.append(output_c)

        for i in range(num_layers):
            for j in range(dscale):
                output_i_list.append(
                    self.backend.torch_tensor_to_acl(
                        torch.zeros(
                            [time_step, batch_size, hidden_size],
                            dtype=dtype,
                            device="npu",
                        )
                    )
                )
                output_j_list.append(
                    self.backend.torch_tensor_to_acl(
                        torch.zeros(
                            [time_step, batch_size, hidden_size],
                            dtype=dtype,
                            device="npu",
                        )
                    )
                )
                output_f_list.append(
                    self.backend.torch_tensor_to_acl(
                        torch.zeros(
                            [time_step, batch_size, hidden_size],
                            dtype=dtype,
                            device="npu",
                        )
                    )
                )
                output_o_list.append(
                    self.backend.torch_tensor_to_acl(
                        torch.zeros(
                            [time_step, batch_size, hidden_size],
                            dtype=dtype,
                            device="npu",
                        )
                    )
                )
                output_h_list.append(
                    self.backend.torch_tensor_to_acl(
                        torch.zeros(
                            [time_step, batch_size, hidden_size],
                            dtype=dtype,
                            device="npu",
                        )
                    )
                )
                output_c_list.append(
                    self.backend.torch_tensor_to_acl(
                        torch.zeros(
                            [time_step, batch_size, hidden_size],
                            dtype=dtype,
                            device="npu",
                        )
                    )
                )
                output_tanhc_list.append(
                    self.backend.torch_tensor_to_acl(
                        torch.zeros(
                            [time_step, batch_size, hidden_size],
                            dtype=dtype,
                            device="npu",
                        )
                    )
                )

        output_i_list_acl = nnopbase.create_x_list(output_i_list)
        output_j_list_acl = nnopbase.create_x_list(output_j_list)
        output_f_list_acl = nnopbase.create_x_list(output_f_list)
        output_o_list_acl = nnopbase.create_x_list(output_o_list)
        output_h_list_acl = nnopbase.create_x_list(output_h_list)
        output_c_list_acl = nnopbase.create_x_list(output_c_list)
        output_tanhc_list_acl = nnopbase.create_x_list(output_tanhc_list)

        output_packages.append(output_i_list_acl)
        output_packages.append(output_j_list_acl)
        output_packages.append(output_f_list_acl)
        output_packages.append(output_o_list_acl)
        output_packages.append(output_h_list_acl)
        output_packages.append(output_c_list_acl)
        output_packages.append(output_tanhc_list_acl)

        input_args.extend(output_packages)

        return input_args, output_packages

    def after_call(self, output_packages):
        output = []
        output_y = self.acl_tensor_to_torch(output_packages[0])
        output_h = self.acl_tensor_to_torch(output_packages[1])
        output_c = self.acl_tensor_to_torch(output_packages[2])
        if 2147483649 in self.input_shape or 0 in self.input_shape:
            output_y.zero_()
            output_h.zero_()
            output_c.zero_()

        output.append(output_y)
        output.append(output_h)
        output.append(output_c)
        return output

    def get_cpp_func_signature_type(self):
        # 校验函数
        return "aclnnStatus aclnnLSTMGetWorkspaceSize(const aclTensor *input, const aclTensorList *params, const aclTensorList *hx, const aclTensor *batchSize, bool has_biases, int64_t numLayers, \
                                            double droupout, bool train, bool bidirectional, bool batch_first, aclTensor *output, aclTensor *outputH, aclTensor *outputC, aclTensorList *iOut, aclTensorList *jOut, aclTensorList *fOut, aclTensorList *oOut,\
                                            aclTensorList *hOut, aclTensorList *cOut, aclTensorList *tanhCOut, uint64_t *workspaceSize,aclOpExecutor **executor)"
