#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO, NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""thnn_gru_bwd_ref — ThnnFusedGruCellGrad 竞品标杆（third_party oracle）远端包装。

对照正向算子参考 golden（thnn_fused_gru_cell.py v2，2026-11-13 用户裁定）的
third_party 字符串声明模式：golden 插件文件内零竞品调用，竞品标杆只经
``third_party = {"torch": "thnn_gru_bwd_ref.gru_cell_backward"}`` 声明，由 TTK
在独立子进程 / 远端 XPU 隔离执行（本模块按模块路径 __import__ 解析）。

本模块需部署在 XPU 服务器可 import 路径（如服务进程 cwd）；
golden 仓库副本与本文件同目录（tests/assets/）作为部署源。

名字适配：本算子公开接口名（IR: grad_hy/storage/has_bias；C header:
gradHy/storage/hasBias）与竞品 aten 形参名（grad_hy/workspace/has_bias）在
workspace 一名上有意差异（workspace→storage 需求裁定），且 TTK 远端 bind_params
严格按名绑定，故需要本包装做两套名归一（与被替换的类形式 TorchRefImpl 同语义）。
"""

import torch


def gru_cell_backward(
    gradHy=None, storage=None, hasBias=None, grad_hy=None, has_bias=None, **kwargs
):
    """竞品标杆入口：名字归一后委托 CUDA 融合反向 kernel。

    aclnn 通路按 C header 名（gradHy/storage/hasBias）绑定，kernel/GEIR 通路按
    IR 名（grad_hy/storage/has_bias）绑定——两套名都收；**kwargs 吞掉框架注入
    的 input_formats 等伪属性。
    """
    grad = gradHy if gradHy is not None else grad_hy
    bias = hasBias if hasBias is not None else has_bias
    if bias is None:
        bias = has_bias if has_bias is not None else False
    if grad is None or storage is None:
        raise ValueError(
            f"thnn_gru_bwd_ref: missing inputs gradHy/grad_hy={grad} storage={storage}"
        )
    if isinstance(bias, str):
        bias = bias.strip().lower() in ("true", "1", "yes")
    out = torch.ops.aten._thnn_fused_gru_cell_backward(
        grad, workspace=storage, has_bias=bool(bias)
    )
    if not bool(bias):
        # 表示对齐：竞品 aten 对 has_bias=false 的两路 bias 输出返回 undefined（None）；
        # 按本算子 (0,) 空形态契约（OpDef 持有、black-box golden 返回 zeros(0,)）对齐三方
        # 空表示，使 cross_check 的空张量比对短路正常成立（缺三方输出会被记 GOLDEN_FAILURE）。
        # 仅表示归一，不改变任何数值语义。
        empty = torch.zeros(0, dtype=grad.dtype, device=grad.device)
        out = (
            out[0],
            out[1],
            out[2],
            empty,
            torch.zeros(0, dtype=grad.dtype, device=grad.device),
        )
    return out
