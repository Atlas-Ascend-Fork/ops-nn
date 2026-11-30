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
"""MultiScaleDeformableAttnFunction — ATK executor（Ascend910B / arch22）.

用例集: atk_aclnnMultiScaleDeformableAttnFunction.json（200 条，910B 上该算子仅支持 fp32）

运行:
    atk aclnn atk_aclnnMultiScaleDeformableAttnFunction.json \\
        --plugin executor_aclnnMultiScaleDeformableAttnFunction.py \\
        --devices 0,1,2,3 --task accuracy

aclnn C API 参数顺序 (aclnnMultiScaleDeformableAttnFunctionGetWorkspaceSize):
    inputs : value, spatialShape, levelStartIndex, location, attnWeight
    output : output   # [bs, num_queries, num_heads * channels]

spatialShape / levelStartIndex 是算子的真实输入（int32 tensor），用例 json 只给出形状占位，
真实取值由本 executor 按「每层特征图 h==w、各层均分 num_keys」派生并就地覆写，
CPU 标杆与 NPU 算子使用同一份派生结果。

覆盖范围: num_levels∈{1,2,4,8,16}、num_points∈{1,2,4,8}、num_heads∈{1,2,4,8,16}、
channels∈{8,16,32,64,128,256}、num_queries∈{32,64,128,256}、batch∈{1,2,3}。
精度标准: standard.acc = default（fp32 双线性采样 + 加权求和，fp32 累加）。
注意：本文件仅表达"命令正常结束"，精度是否通过需看 atk aclnn 输出中的
cpu_0_精度通过 与 new_benchmark_indicate 指标。
"""

import math

import torch
from atk.configs.dataset_config import InputDataset
from atk.configs.results_config import TaskResult
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi


def _derive_shapes(num_keys, num_levels, dtype=torch.int32):
    """按均分 + 正方形特征图派生 spatialShape / levelStartIndex。

    约定: num_keys 能被 num_levels 整除，且每层特征图边长 side = sqrt(num_keys / num_levels) 为整数，
    levelStartIndex[l] = l * (num_keys / num_levels)。
    """
    num_keys = int(num_keys)
    num_levels = int(num_levels)
    if num_levels <= 0 or num_keys % num_levels != 0:
        raise ValueError(
            "num_keys({}) must be divisible by num_levels({})".format(
                num_keys, num_levels
            )
        )
    per_level = num_keys // num_levels
    side = int(round(math.sqrt(per_level)))
    if side * side != per_level:
        raise ValueError(
            "each level must be square, got per-level num_keys={}".format(per_level)
        )
    spatial_shape = torch.tensor([[side, side]] * num_levels, dtype=dtype)
    level_start_index = torch.tensor(
        [level * per_level for level in range(num_levels)], dtype=dtype
    )
    return spatial_shape, level_start_index


def multi_scale_deformable_attn_function_golden(
    value, spatial_shape, level_start_index, location, attn_weight
):
    """CPU 高精度 golden（fp32 累加）。

    output[b, q, h*C+c] = sum_l sum_p attnWeight[b,q,h,l,p]
                          * bilinear(value[b, key(l, x, y), h, c])
    双线性采样按 (x, y) = loc * (W, H) - 0.5 取整后 4 邻点加权，越界邻点置 0。
    """
    dtype = value.dtype
    v = value.to(torch.float32)
    loc = location.to(torch.float32)
    aw = attn_weight.to(torch.float32)

    ss = spatial_shape.to(torch.int64).cpu().reshape(-1, 2)
    lsi = level_start_index.to(torch.int64).cpu().reshape(-1)

    batch, num_keys, num_heads, channels = v.shape
    num_queries = loc.shape[1]
    num_levels = loc.shape[3]
    num_points = loc.shape[4]

    out = torch.zeros(batch, num_queries, num_heads, channels)
    b_idx = torch.arange(batch).reshape(batch, 1, 1, 1)
    h_idx = torch.arange(num_heads).reshape(1, 1, num_heads, 1)

    for level in range(num_levels):
        height, width = int(ss[level, 0]), int(ss[level, 1])
        start = int(lsi[level])
        if height <= 0 or width <= 0:
            continue
        level_loc = loc[:, :, :, level]  # [b, nq, nh, np, 2]
        level_aw = aw[:, :, :, level]  # [b, nq, nh, np]
        x = level_loc[..., 0] * width - 0.5
        y = level_loc[..., 1] * height - 0.5
        x0 = torch.floor(x)
        y0 = torch.floor(y)
        ax = x - x0
        ay = y - y0
        x0i = x0.to(torch.int64)
        y0i = y0.to(torch.int64)

        neighbors = (
            ((0, 0), (1 - ay) * (1 - ax)),
            ((0, 1), (1 - ay) * ax),
            ((1, 0), ay * (1 - ax)),
            ((1, 1), ay * ax),
        )

        sampled = torch.zeros(batch, num_queries, num_heads, num_points, channels)
        for (dy, dx), weight in neighbors:
            xi = x0i + dx
            yi = y0i + dy
            valid = (xi >= 0) & (xi < width) & (yi >= 0) & (yi < height)
            key_idx = (start + yi * width + xi).clamp_(min=0, max=num_keys - 1)
            gathered = v[b_idx, key_idx, h_idx, :] * valid.unsqueeze(-1).to(v.dtype)
            sampled = sampled + weight.unsqueeze(-1) * gathered

        out = out + (level_aw.unsqueeze(-1) * sampled).sum(dim=3)

    return out.reshape(batch, num_queries, num_heads * channels).to(dtype)


def _prepare_inputs(input_data):
    """就地覆写 spatialShape / levelStartIndex，使其与 value.numKeys 自洽。"""
    value = input_data.kwargs["value"]
    spatial_shape = input_data.kwargs["spatialShape"]
    level_start_index = input_data.kwargs["levelStartIndex"]
    num_levels = input_data.kwargs["location"].shape[3]

    derived_ss, derived_lsi = _derive_shapes(
        value.shape[1], num_levels, dtype=spatial_shape.dtype
    )
    input_data.kwargs["spatialShape"] = derived_ss.to(spatial_shape.device).contiguous()
    input_data.kwargs["levelStartIndex"] = derived_lsi.to(
        level_start_index.device
    ).contiguous()


@register("executor_multi_scale_deformable_attn_function")
class MultiScaleDeformableAttnFunctionApi(BaseApi):
    """CPU 高精度 golden。"""

    def __init__(self, task_result: TaskResult):
        super(MultiScaleDeformableAttnFunctionApi, self).__init__(task_result)

    def init_by_input_data(self, input_data: InputDataset):
        _prepare_inputs(input_data)

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        return multi_scale_deformable_attn_function_golden(
            input_data.kwargs["value"].detach().cpu(),
            input_data.kwargs["spatialShape"].detach().cpu(),
            input_data.kwargs["levelStartIndex"].detach().cpu(),
            input_data.kwargs["location"].detach().cpu(),
            input_data.kwargs["attnWeight"].detach().cpu(),
        )


@register("aclnn_multi_scale_deformable_attn_function")
class AclnnMultiScaleDeformableAttnFunctionApi(AclnnBaseApi):
    """NPU aclnn 执行：5 个输入全部必传，output 由框架按算子原型创建。"""

    def __call__(self):
        super().__call__()

    def init_by_input_data(self, input_data: InputDataset):
        _prepare_inputs(input_data)
        return super().init_by_input_data(input_data)

    def after_call(self, output_packages):
        return super().after_call(output_packages)
