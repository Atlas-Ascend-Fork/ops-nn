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

import ctypes

import torch
import torch_npu
from atk.tasks.api_execute import register
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import TensorPtr, nnopbase


def group_block_matmul(x1, x2, x1_scale, x2_scale):
    # G-B uses one scale per row and K group, and one per 128 x 128 weight block.
    out = torch.zeros(x1.size(0), x2.size(1), dtype=torch.float32)
    for i, (lhs, rhs) in enumerate(zip(x1.split(128, dim=1), x2.split(128, dim=0))):
        block_scale = x2_scale[:, i].repeat_interleave(128)
        out += (lhs @ rhs) * x1_scale[:, i : i + 1] * block_scale
    return out


def a8w4_matmul(x1, x2, x1_scale, x2_scale):
    # MSD splits each activation into signed high and centered low nibbles.
    # Each dequantized partial product and the running sum use FP16 storage.
    high = torch.floor(x1 / 16)
    low = x1 - high * 16 - 8
    parts = torch.cat((high, low))
    scales = x2_scale.half().float().reshape(-1, x2.size(1))
    result = torch.zeros(parts.size(0), x2.size(1), dtype=torch.float16)
    correction = torch.zeros(x2.size(1))
    for lhs, rhs, scale in zip(
        parts.chunk(len(scales), dim=1), x2.chunk(len(scales)), scales
    ):
        result += ((lhs @ rhs) * scale).half()
        correction += rhs.sum(dim=0) * scale * 8
    upper, lower = result.float().chunk(2)
    return (upper * 16 + lower + correction) * x1_scale.reshape(-1, 1)


def prepare_a8w4(args):
    # The MSD kernel subtracts 8 from the low nibble of x1. Restore its
    # contribution with the offline correction 8 * sum_k(weight * scale).
    weight = args["x2"].t() if args["transposeX2"] else args["x2"]
    # Use FP16-representable scales so the packed scale and correction agree.
    scale = args["x2Scale"].half().float()
    groups = scale.numel() // weight.size(1)
    sums = weight.float().reshape(groups, -1, weight.size(1)).sum(dim=1)
    args["yOffset"] = (sums * scale).sum(dim=0) * 8
    args["x2Scale"] = torch_npu.npu_trans_quant_param(scale.flatten()).view_as(scale)
    args["x2"] = torch_npu.npu_convert_weight_to_int4pack(args["x2"])


@register("execute_quant_matmul_v5")
class QuantMatmulV5(BaseApi):
    def __call__(self, input_data, with_output=False):
        args = input_data.kwargs
        x1 = args["x1"].float()
        x2 = args["x2"].float()
        if args["transposeX1"]:
            x1 = x1.transpose(-2, -1)
        if args["transposeX2"]:
            x2 = x2.transpose(-2, -1)

        bias = args["bias"]
        dtype = args["out"].dtype
        if args["x2"].dtype == torch.int32:
            return a8w4_matmul(x1, x2, args["x1Scale"], args["x2Scale"]).to(dtype)
        if args["x2Offset"].ndim:
            offset = args["x2Offset"].float().repeat_interleave(256, dim=0)
            scale = args["x2Scale"].repeat_interleave(256, dim=0)
            return ((x1 @ ((x2 - offset) * scale)) * args["x1Scale"]).to(dtype)
        if args["groupSize"]:
            out = group_block_matmul(x1, x2, args["x1Scale"], args["x2Scale"])
        else:
            out = x1 @ x2
            if bias.dtype == torch.int32:
                out += bias
            if dtype == torch.int32:
                return out.int()
            out *= args["x2Scale"]
            if args["x1Scale"].ndim:
                out *= args["x1Scale"].unsqueeze(-1)

        if bias.ndim and bias.is_floating_point():
            out += bias
        return out.to(dtype)


@register("execute_aclnn_quant_matmul_v5")
class PyAclnnQuantMatmulV5(AclnnBaseApi):
    def init_by_input_data(self, input_data):
        args = input_data.kwargs
        if args["x2"].dtype == torch.int32:
            prepare_a8w4(args)
        inputs = []
        for name in (
            "x1",
            "x2",
            "x1Scale",
            "x2Scale",
            "yScale",
            "x1Offset",
            "x2Offset",
            "yOffset",
            "bias",
        ):
            if name in ("x1", "x2") and args["x2Offset"].ndim:
                # ATK generates signed INT8 values for the logical INT4 tensors.
                inputs.append(
                    nnopbase.create_int4_acl_tensor(
                        args[name], self.backend.get_format(name=name)
                    )
                )
            elif args[name].ndim == 0:
                # Rank-zero placeholders represent absent optional tensors.
                inputs.append(TensorPtr())
            else:
                inputs.extend(self.backend.convert_input_data(args[name], name=name))
        inputs.extend(
            [
                ctypes.c_bool(args["transposeX1"]),
                ctypes.c_bool(args["transposeX2"]),
                ctypes.c_int64(args["groupSize"]),
            ]
        )
        outputs = []
        for index, info in enumerate(self.task_result.output_info_list):
            outputs.extend(self.backend.convert_output_data(info, index))
        return inputs + outputs, outputs
