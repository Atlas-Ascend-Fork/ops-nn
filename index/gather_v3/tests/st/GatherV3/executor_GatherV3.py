#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

import torch
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.function_api import KernelFunctionApi


OUTPUT_DTYPES = {
    "int32": torch.int32,
    "int64": torch.int64,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


def output_shape(x, indices, axis, batch_dims):
    if not -x.ndim <= axis < x.ndim:
        raise ValueError("axis is outside the input rank")
    axis %= x.ndim
    if not 0 <= batch_dims <= min(axis, indices.ndim):
        raise ValueError("batchDims must not exceed axis or the indices rank")
    if x.shape[:batch_dims] != indices.shape[:batch_dims]:
        raise ValueError("input and indices batch dimensions must match")
    return (
        tuple(x.shape[:axis])
        + tuple(indices.shape[batch_dims:])
        + tuple(x.shape[axis + 1 :])
    )


def gather_reference(x, indices, axis, batch_dims=0):
    shape = output_shape(x, indices, axis, batch_dims)
    axis %= x.ndim
    if batch_dims == 0:
        return torch.index_select(x, axis, indices.reshape(-1).to(torch.int64)).reshape(
            shape
        )
    values = x.reshape((-1,) + tuple(x.shape[batch_dims:]))
    batch_indices = indices.reshape(
        (values.shape[0],) + tuple(indices.shape[batch_dims:])
    )
    local_axis = axis - batch_dims
    outputs = [
        torch.index_select(value, local_axis, index.reshape(-1).to(torch.int64))
        for value, index in zip(values, batch_indices)
    ]
    return torch.stack(outputs).reshape(shape)


@register("gather_v3_optype")
class GatherV3(BaseApi):
    def __call__(self, input_data, with_output=False):
        values = input_data.kwargs
        x, indices = values["x"], values["indices"]
        if x.device.type != "cpu":
            raise ValueError(
                "This API provides CPU benchmarks; execute GatherV3 with the ATK kernel backend"
            )
        axis, batch_dims = values["axis"], values.get("batchDims", 0)
        source_config = next(
            item for item in self.task_result.case_config.inputs if item.name == "x"
        )
        source_dtype = OUTPUT_DTYPES[source_config.dtype]
        # Omitted dtype preserves integer outputs. An explicit fp32 dtype is
        # accepted for fp32 input, consistent with the L0 output allocation.
        dtype = (
            OUTPUT_DTYPES[values["dtype"]]
            if values.get("dtype") is not None
            else source_dtype
        )
        if dtype != source_dtype:
            raise ValueError("GatherV3 output dtype must equal the input dtype")
        # Do not round the high-precision benchmark back to the requested dtype,
        # and never convert INT64 values through a floating-point representation.
        if self.task_result.is_benchmark_task and x.is_floating_point():
            x = x.to(torch.float64)
        else:
            x = x.to(dtype)
        return gather_reference(x, indices, axis, batch_dims)


@register("gather_v3_kernel")
class GatherV3Kernel(KernelFunctionApi):
    def init_by_input_data(self, input_data):
        values = input_data.kwargs
        # Match the L0 input contract: normalized axis as a one-element INT64
        # tensor. Output dtype is a benchmark declaration, not a kernel attr.
        input_data.kwargs = {
            "x": values["x"],
            "indices": values["indices"],
            "axis": torch.tensor(
                [values["axis"] % values["x"].ndim], dtype=torch.int64
            ),
        }
        if "batchDims" in values:
            input_data.kwargs["batch_dims"] = values["batchDims"]
