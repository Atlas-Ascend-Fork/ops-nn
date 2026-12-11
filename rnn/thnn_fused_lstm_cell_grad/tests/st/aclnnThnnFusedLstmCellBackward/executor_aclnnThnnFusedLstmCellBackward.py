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
import torch_npu
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat


def lstm_cell_backward_reference(grad_hy, grad_c, cx, cy, workspace, has_bias):
    # 模拟 C++ 逻辑：如果输入为空的处理
    if grad_hy is None and grad_c is None:
        return None, None, None

    # 1. 准备中间变量
    # 假设 workspace 布局是 [batch, 4 * hidden_size]
    # 顺序通常是 i, f, g, o
    i, f, g, o = workspace.chunk(4, dim=-1)

    # 2. 核心梯度计算 (使用 FP32 模拟 accscalar_t 的计算过程)
    # 将输入转为 FP32 进行计算以模拟 kernel 内部行为
    ghy = grad_hy.to(torch.float64)
    gcy = grad_c.to(torch.float64)
    _cx = cx.to(torch.float64)
    _cy = cy.to(torch.float64)
    _i, _f, _g, _o = (
        i.to(torch.float64),
        f.to(torch.float64),
        g.to(torch.float64),
        o.to(torch.float64),
    )
    # 这里的数学逻辑对应 kernel::lstm_cell_backward
    tanh_cy = torch.tanh(_cy)
    do = ghy * tanh_cy
    dcy_total = gcy + ghy * _o * (1 - tanh_cy * tanh_cy)

    di = dcy_total * _g * (1 - _i) * _i
    df = dcy_total * _cx * (1 - _f) * _f
    dg = dcy_total * _i * (1 - _g * _g)
    do = do * (1 - _o) * _o

    # 3. 拼接 grad_gates 并模拟写回低精度的精度损失
    # 顺序必须严格匹配：i, f, g, o
    grad_gates_f32 = torch.cat([di, df, dg, do], dim=-1)

    # 【关键】模拟 C++ 这里的写回行为：grad_gates 是以 scalar_t 存储的
    grad_gates = grad_gates_f32.to(workspace.dtype)

    # grad_cx 的计算
    grad_cx_f32 = dcy_total * _f
    grad_cx = grad_cx_f32.to(cx.dtype)

    # 4. 计算 Bias 梯度
    # 这里的 sum(0) 会在 grad_gates 已经是低精度的情况下执行
    grad_bias = grad_gates_f32.to(torch.float64).sum(0).to(workspace.dtype)
    if not has_bias:
        # grad_bias = TensorPtr()
        grad_bias = grad_bias.new_empty(0)

    return grad_gates, grad_cx, grad_bias


@register("function_aclnnThnnFusedLstmCellBackward")
class AclnnLstmBackward(BaseApi):
    def init_by_input_data(self, input_data: InputDataset, with_output: bool = False):
        # if input_data.kwargs["hasBias"] == False and self.device == "pyaclnn":
        #     input_data.kwargs['gradHy'] = TensorPtr()
        pass

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        output = []
        grad_hy = input_data.kwargs["gradHy"]
        grad_c = input_data.kwargs["gradC"]
        cx = input_data.kwargs["cx"]
        cy = input_data.kwargs["cy"]
        gates = input_data.kwargs["gates"]
        has_bias = input_data.kwargs["hasBias"]

        if self.device == "npu":
            torch_npu.npu.set_compile_mode(jit_compile=True)  # aclop模式。
            with torch.no_grad():
                temp_res = torch.ops.aten._thnn_fused_lstm_cell_backward_impl(
                    grad_hy, grad_c, cx, cy, gates, has_bias
                )
                temp_res = list(temp_res)  # aten返回tuple, 后续需按index覆写
                if not has_bias:
                    temp_res[2] = grad_hy.new_empty(0)
                output = [temp_res[0], temp_res[1], temp_res[2]]
        else:
            # 异常用例，跳过标杆
            case_expected_error_msg = self.task_result.case_config.expected_error_msg
            if (
                0 in grad_hy.shape
                or case_expected_error_msg in ["561002", "161002"]
                or 2147483649 in grad_hy.shape
            ):
                output = []
                gradGatesOut = torch.zeros_like(gates)
                gradCxOut = torch.zeros_like(grad_hy)
                gradBiasOut = grad_hy.new_empty(0)
                output.append(gradGatesOut)
                output.append(gradCxOut)
                output.append(gradBiasOut)

                return tuple(output)
            output = lstm_cell_backward_reference(
                grad_hy, grad_c, cx, cy, gates, has_bias
            )
        return tuple(output)

    def get_cpp_func_signature_type(self):
        # 校验函数
        return (
            "aclnnStatus aclnnThnnFusedLstmCellBackwardGetWorkspaceSize(const aclTensor  *gradHyOptional,  \
        const aclTensor *gradCOptional,\
        const aclTensor *cx, \
        const aclTensor *cy, \
        const aclTensor *storage,\
        bool            hasBias, \
        aclTensor       *gradGatesOut, \
        aclTensor       *gradCxOut, \
        aclTensor       *gradBiasOut, \
        uint64_t *workspaceSize, \
        aclOpExecutor **executor)"
        )

    def get_format(self, input_data: InputDataset, index=None, name=None):
        case_id = self.task_result.case_config.id
        case_expected_error_msg = self.task_result.case_config.expected_error_msg
        if case_id == 9 and case_expected_error_msg in ["561002", "161002"]:
            if name == "gradHy":  # self为json中的name字段，此时处理self输入的format
                return AclFormat.ACL_FORMAT_FRACTAL_NZ

        return AclFormat.ACL_FORMAT_ND


@register("pyaclnn_aclnnThnnFusedLstmCellBackward")
class aclnnfunctionExecutor(AclnnBaseApi):
    def __init__(self, task_result: TaskResult, backend):
        super().__init__(task_result, backend)
        self.input_args = None
        self.self_shape = None

    def init_by_input_data(self, input_data):
        self.input_args, tmp = super().init_by_input_data(input_data)
        self_tensor = self.acl_tensor_to_torch(self.input_args[0])
        self.self_shape = self_tensor.size()

        return super().init_by_input_data(input_data)

    def after_call(self, output_packages):
        output = []

        for output_pack in output_packages:
            output.append(self.acl_tensor_to_torch(output_pack))

        if 2147483649 in self.self_shape:
            for output_tensor in output:
                output_tensor.zero_()

        return output
