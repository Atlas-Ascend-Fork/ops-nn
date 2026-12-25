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
import ctypes
import numpy as np
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import (
    AclnnStatus,
    OpExecutor,
    Uint64,
    Int64,
    nnopbase,
    ascendcl,
    AclFormat,
    TensorPtr,
    AclTensorStruct,
    TORCH_TO_ACLTYPE,
)
import atk.tasks.backends.lib_interface.acl_wrapper as acl_wrapper
from atk.common.log import Logger
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi

logging = Logger().get_logger()


def to_fractal_z_3d(data: np.ndarray, ori_format: str, groups=1):
    BLOCK_SIZE = 16
    data_shape = data.shape
    n, c = data_shape[ori_format.index("N")], data_shape[ori_format.index("C")]
    h, w = data_shape[ori_format.index("H")], data_shape[ori_format.index("W")]
    d = data_shape[ori_format.index("D")]
    fmap_c = c * groups
    out_c = n
    c0 = 32
    group_dict = _calculate_group(fmap_c, out_c, groups, c0)
    real_g = group_dict.get("real_g")
    cin1_g = group_dict.get("cin1_g")
    cout_g = group_dict.get("cout_g")
    mag_factor = group_dict.get("mag_factor")
    cout1_g = group_dict.get("cout1_g")
    weight_group = np.zeros((real_g, d, cin1_g, h, w, cout_g, c0), dtype=data.dtype)
    data = data.transpose(
        [
            ori_format.index("N"),
            ori_format.index("C"),
            ori_format.index("D"),
            ori_format.index("H"),
            ori_format.index("W"),
        ]
    )
    for g in range(groups):
        for ci in range(c):
            for co in range(n // groups):
                e = g % mag_factor
                dst_cin = e * c + ci
                dst_cout = e * (n // groups) + co
                src_cout = g * (n // groups) + co
                weight_group[
                    g // mag_factor, :, dst_cin // c0, :, :, dst_cout, dst_cin % c0
                ] = data[src_cout, ci, :, :, :]
    weight_group = weight_group.reshape(
        [real_g * d * cin1_g * h * w, cout1_g, BLOCK_SIZE, c0]
    )
    return weight_group


def _calculate_group(cin, cout, groups, c0):
    BLOCK_SIZE = 16
    cin_ori, cout_ori = cin // groups, cout // groups
    mag_factor0 = lcm(cin_ori, c0) // cin_ori
    mag_factor1 = lcm(cout_ori, BLOCK_SIZE) // cout_ori
    mag_factor = min(lcm(mag_factor0, mag_factor1), groups)

    cin_g = align(mag_factor * cin_ori, c0)
    cout_g = align(mag_factor * cout_ori, BLOCK_SIZE)

    group_dict = {
        "real_g": ceil_div(groups, mag_factor),
        "mag_factor": mag_factor,
        "cin_g": cin_g,
        "cin1_g": cin_g // c0,
        "cout_g": cout_g,
        "cout1_g": cout_g // BLOCK_SIZE,
        "groups": groups,
        "cin_ori": cin_ori,
        "cout_ori": cout_ori,
    }
    return group_dict


def lcm(a, b):
    return np.lcm(a, b)


def align(a, b):
    return ceil_div(a, b) * b


def ceil_div(a, b):
    return (a + b - 1) // b


@register("pyaclnn_aclnn_quant_convolution_weight_nz")
class QuantAclnnApi(AclnnBaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        import ctypes

        weight = input_data.kwargs["weight"]
        input_args, output_packages = super().init_by_input_data(input_data)
        input_args[11] = ctypes.c_int32(input_args[11].value)

        weightTensor = input_args[1]
        weight_fz3d = torch.tensor(to_fractal_z_3d(weight.cpu().numpy(), "NCDHW")).npu()
        self._packed_weight = weight_fz3d  # Keep storage alive through ACLNN execution.
        aclTensor_dest, device_addr_dest = self.create_acl_tensor(
            weight_fz3d, AclFormat.ACL_FRACTAL_Z_3D, weight_fz3d.shape
        )
        workspaceSize = Uint64(0)
        executor = acl_wrapper.pointer(OpExecutor)()
        acl_wrapper.aclnn.bind_function(
            "aclnnNpuFormatCastGetWorkspaceSize",
            [
                TensorPtr,
                TensorPtr,
                acl_wrapper.pointer(Uint64),
                acl_wrapper.pointer(acl_wrapper.pointer(OpExecutor)),
            ],
            AclnnStatus,
        )
        acl_wrapper.aclnn.aclnnNpuFormatCastGetWorkspaceSize(
            weightTensor.tensor,
            aclTensor_dest,
            ctypes.byref(workspaceSize),
            ctypes.byref(executor),
        )
        dstTensorStruct = AclTensorStruct(
            aclTensor_dest,
            device_addr_dest,
            [weight_fz3d.numel()],
            TORCH_TO_ACLTYPE[str(weight.dtype)],
        )
        input_args[1] = dstTensorStruct

        return input_args, output_packages

    def get_format(self, input_data: InputDataset, index=None, name=None):
        if name == "bias" or name == "scale":
            return AclFormat.ACL_FORMAT_ND
        return AclFormat.ACL_FORMAT_NCDHW

    def create_acl_tensor(self, tensor, fmt, storage_shape=None):
        if tensor.device.type != "npu":
            logging.warning("The tensor is not on NPU!")
            tensor = tensor.npu().clone()

        dtype = TORCH_TO_ACLTYPE[str(tensor.dtype)]
        dtype_size = ascendcl.aclDataTypeSize(dtype)
        data_size = 1
        for dim in tensor.shape:
            data_size *= dim
        data_size *= dtype_size

        device_addr = ctypes.c_void_p(tensor.data_ptr())

        strides = (Int64 * len(tensor.shape))(*[1] * len(tensor.shape))
        for i, item in enumerate(tensor.stride()):
            strides[i] = item

        if not storage_shape:
            storage_shape = tensor.shape

        acl_tensor = nnopbase.aclCreateTensor(
            (Int64 * len(tensor.shape))(*tensor.shape),
            len(tensor.shape),
            dtype,
            strides,
            0,
            fmt,
            (Int64 * len(storage_shape))(*storage_shape),
            len(storage_shape),
            device_addr,
        )
        return acl_tensor, device_addr


@register("function_aclnn_quant_convolution_weight_nz")
class AclnnConvolutionApi(BaseApi):
    def __init__(self, task_result):
        super().__init__(task_result)
        self.is_bm = task_result.is_benchmark_task

    def cpu_reference(self, kw):
        if self.is_bm or self.name not in ("same_precision", "high_precision"):
            raise ValueError(f"Expected independent CPU nodes, got {self.name}")
        if kw.get("transposed") or kw.get("offsetx", 0) or kw["groups"] != 1:
            raise ValueError("Expected forward convolution with groups=1 and offsetx=0")
        high = self.name == "high_precision"
        dtype = torch.float64 if high else torch.float32
        bias_dtype = kw["bias"].dtype

        def cast(key):
            return kw[key].to(device="cpu", dtype=dtype)

        with torch.no_grad(), torch.autocast("cpu", enabled=False):
            # The generator bounds each INT8 dot product to 32 * 3**3 terms.
            acc = torch.nn.functional.conv3d(
                cast("input"),
                cast("weight"),
                stride=tuple(kw["stride"]),
                padding=tuple(kw["padding"]),
                dilation=tuple(kw["dilation"]),
            )
            scale = cast("scale").reshape(1, -1, 1, 1, 1)
            bias = cast("bias").reshape(1, -1, 1, 1, 1)
            out = acc * scale + bias
            if high:
                return out
            # ACLNN accepts output FLOAT16 only for bias FLOAT/FLOAT16; a BFLOAT16 bias
            # requires output FLOAT or BFLOAT16, otherwise the device call fails with 161002.
            out_dtype = (
                torch.bfloat16 if bias_dtype == torch.bfloat16 else torch.float16
            )
            return out.to(out_dtype)

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        if self.device != "cpu":
            raise ValueError(f"Unsupported reference backend: {self.device}")
        return self.cpu_reference(input_data.kwargs)
