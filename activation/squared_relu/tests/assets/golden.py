#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""SquaredRelu golden：y = square(relu(x))，判据 cross_check（L2）。

kernel 对 fp16/bf16 先 Cast 到 fp32 计算再回转原 dtype，golden 保持同样语义。
"""

import numpy as np

__spec__ = {
    "squared_relu": "SquaredReluSpec",
    "SquaredRelu": "SquaredReluSpec",
    "aclnnSquaredRelu": "SquaredReluSpec",
}


def squared_relu_golden(input, out=None, **kwargs):
    """参数名跟随 squared_relu_def.cpp / aclnnSquaredReluGetWorkspaceSize（输入名为 input）。
    kernel 通路 input 为 numpy.ndarray，aclnn 通路为 torch.Tensor；统一用 torch 计算。"""
    import torch

    if isinstance(input, torch.Tensor):
        orig_dtype = input.dtype
        if orig_dtype in (torch.float16, torch.bfloat16):
            return torch.square(torch.relu(input.to(torch.float32))).to(orig_dtype)
        return torch.square(torch.relu(input))
    a = np.asarray(input)
    t = (
        torch.from_numpy(a)
        if a.dtype in (np.float32, np.float64)
        else torch.from_numpy(a.astype(np.float32))
    )
    return torch.square(torch.relu(t)).numpy().astype(a.dtype, copy=False)


class TorchImpl:
    """third_party（torch）：原生 dtype 计算，在远端 XPU（torch）执行。
    服务端按名绑定：参数名必须 ⊆ 输入名∪属性名（kernel 与 aclnn 通路的输入名均为 input）。"""

    def __call__(self, input, **kwargs):
        return [squared_relu_golden(input)]


class SquaredReluSpec:
    golden = staticmethod(squared_relu_golden)
    third_party = {"torch": TorchImpl}
    tolerance = {
        d: {"standard": "cross_check", "level": "L2"}
        for d in ("float32", "float16", "bfloat16")
    }
