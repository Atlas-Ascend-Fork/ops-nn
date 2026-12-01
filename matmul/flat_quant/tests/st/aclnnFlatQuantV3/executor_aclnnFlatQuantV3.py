#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import ctypes
import torch
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi

_STR_TO_DTYPE = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def _optional(v):
    # shape 为 [] 的占位张量表示该可选输入未传入
    return None if v is None or v.shape == torch.Size([]) else v


def _declared_dtype(task_result, name):
    # single_bm 标杆侧的 fp16/bf16 输入会被 ATK 升精度为 fp32，
    # 此处读取用例声明的 dtype 用于中间结果舍入，保证与 NPU 侧取值一致
    try:
        for item in task_result.case_config.inputs:
            if isinstance(item, (list, tuple)):
                continue
            if isinstance(item, dict):
                item_name, item_dtype = item.get("name"), item.get("dtype")
            else:
                item_name = getattr(item, "name", None)
                item_dtype = getattr(item, "dtype", None)
            if item_name == name:
                return _STR_TO_DTYPE.get(str(item_dtype), torch.float32)
    except Exception:
        pass
    return torch.float32


@register("function_aclnnFlatQuantV3")
class FunctionaclnnFlatQuantV3(BaseApi):
    # 精度对比标杆（groupList 统一传空：A2 上仅支持 INT4 量化，
    # dstTypeMax 传 0.0 不生效，groupListType 传任意值不影响计算结果）
    def get_golden(self, x, p1, p2, clipRatio):
        x = x.to(torch.float)
        p1 = p1.to(torch.float)
        p2 = p2.to(torch.float)
        if clipRatio is None:
            clipRatio = 1.0

        x1 = torch.matmul(x, p2)
        # 第一次矩阵乘的中间结果按入参声明的 dtype 舍入（对齐算子侧 T 类型
        # workspace 的存储精度）；第二次矩阵乘与量化因子的求解全程 fp32
        x1 = x1.to(_declared_dtype(self.task_result, "x")).to(torch.float)
        x2 = torch.matmul(p1, x1)
        x2 = x2.flatten(-2, -1)
        qscale = torch.abs(x2).max(dim=-1, keepdim=True)[0].to(torch.float)
        ratio = torch.ones_like(qscale) * 7 / clipRatio
        return torch.flatten(qscale / ratio)

    def init_by_input_data(self, input_data: InputDataset):
        # groupList 统一传空，不参与标杆计算
        if _optional(input_data.kwargs["groupListOptional"]) is None:
            input_data.kwargs["groupListOptional"] = None
        if self.device == "pyaclnn":
            input_data.kwargs["clipRatio"] = ctypes.c_double(
                input_data.kwargs["clipRatio"]
            )
            input_data.kwargs["dstTypeMax"] = ctypes.c_double(
                input_data.kwargs["dstTypeMax"]
            )

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        x = input_data.kwargs["x"]
        kroneckerP1 = input_data.kwargs["kroneckerP1"]
        kroneckerP2 = input_data.kwargs["kroneckerP2"]
        clipRatio = input_data.kwargs["clipRatio"]

        return self.get_golden(x, kroneckerP1, kroneckerP2, clipRatio)

    # 函数入参签名校验
    def get_cpp_func_signature_type(self):
        return (
            "aclnnStatus aclnnFlatQuantV3GetWorkspaceSize(const aclTensor *x, const aclTensor *kroneckerP1, \
                const aclTensor *kroneckerP2, const aclTensor *groupListOptional, double clipRatio, \
                double dstTypeMax, int64_t groupListType, aclTensor *out, aclTensor *quantScale, \
                uint64_t *workspaceSize, aclOpExecutor **executor)"
        )


@register("function_aclnnFlatQuantV3_pgacl")
class FunctionaclnnFlatQuantV3_pgacl(AclnnBaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        # super() 组装顺序与 C 接口一致：x/kroneckerP1/kroneckerP2/groupListOptional/clipRatio/
        # dstTypeMax/groupListType，标杆仅返回 quantScale，out 需手动构造（INT32 打包的 INT4 输出，
        # 最后一维为 N2/8）后插入；groupList 未传时置 nullptr
        input_args, output_packages = super().init_by_input_data(input_data)

        from atk.tasks.backends.lib_interface.acl_wrapper import TensorPtr

        if _optional(input_data.kwargs["groupListOptional"]) is None:
            input_args[3] = TensorPtr()

        x = input_data.kwargs["x"]
        input_args.extend([input_args[7]])
        out = torch.zeros(
            x.shape[0], x.shape[1], x.shape[2] // 8, dtype=torch.int32
        ).npu()
        input_args[7] = self.backend.convert_input_data(out, name="out")[0]
        return input_args, output_packages
