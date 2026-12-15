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
import torch.nn.functional as F
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat, nnopbase


OUTPUT_DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}


def pack_nz(weight):
    rows, cols = weight.shape
    row_block = 16
    col_block = 8 if weight.dtype == torch.float32 else 16
    row_tiles = (rows + row_block - 1) // row_block
    col_tiles = (cols + col_block - 1) // col_block
    padded = F.pad(
        weight, (0, col_tiles * col_block - cols, 0, row_tiles * row_block - rows)
    )
    return (
        padded.reshape(row_tiles, row_block, col_tiles, col_block)
        .permute(2, 0, 1, 3)
        .contiguous()
    )


@register("execute_matmul_weight_nz")
class MatmulReference(BaseApi):
    def __call__(self, input_data: InputDataset, with_output: bool = False):
        args = input_data.kwargs
        case = self.task_result.case_config
        if case.expected_error_msg:
            return torch.zeros_like(args["out"])

        left, right = args["self"], args["mat2"]
        if args["transposeSelf"]:
            left = left.T
        if args["transposeMat2"]:
            right = right.T
        out_dtype = OUTPUT_DTYPES[case.get_input_data_config(name="out").dtype]
        result = left.double() @ right.double()
        # ATK can promote CPU tensors. Round to the configured output dtype before comparing in FP32.
        return result.to(out_dtype).float()


@register("execute_aclnn_matmul_weight_nz")
class MatmulWeightNzExecutor(AclnnBaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        args = input_data.kwargs
        physical_left = args["self"].contiguous().npu()
        left = physical_left.T if args["transposeSelf"] else physical_left
        left_acl = nnopbase.create_acl_tensor(
            left, AclFormat.ACL_FORMAT_ND, physical_left.shape
        )

        # Pack the physical [K,N] or [N,K] matrix before constructing the logical [K,N] view.
        right = args["mat2"]
        packed_right = pack_nz(right).npu()
        rows, cols = right.shape
        view_shape, view_strides = (
            ((cols, rows), (1, cols))
            if args["transposeMat2"]
            else ((rows, cols), (cols, 1))
        )
        right_view = packed_right.as_strided(view_shape, view_strides)
        right_acl = nnopbase.create_acl_tensor(
            right_view, AclFormat.ACL_FORMAT_FRACTAL_NZ, packed_right.shape
        )

        out_acl = nnopbase.create_acl_tensor(
            args["out"].contiguous().npu(), AclFormat.ACL_FORMAT_ND
        )
        return [left_acl, right_acl, out_acl, ctypes.c_int8(args["cubeMathType"])], [
            out_acl
        ]

    def after_call(self, output_packages):
        return [output.pytensor.cpu() for output in output_packages]

    def get_cpp_func_signature_type(self):
        return (
            "aclnnMatmulWeightNzGetWorkspaceSize(const aclTensor* self, const aclTensor* mat2, "
            "aclTensor* out, int8_t cubeMathType, uint64_t* workspaceSize, aclOpExecutor** executor)"
        )
