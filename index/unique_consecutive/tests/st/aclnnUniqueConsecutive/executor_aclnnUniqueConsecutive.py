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

import ctypes
import logging

import torch
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi


def unique_consecutive(args):
    if args["dim"] != 1000:
        raise ValueError("These cases use flattened input")
    x = args["self"].flatten()
    # Compare adjacent values directly, including complex and unsigned
    # types that torch.unique_consecutive does not implement on CPU.
    starts = torch.ones_like(x, dtype=torch.bool)
    starts[1:] = x[1:] != x[:-1]
    positions = starts.nonzero().flatten()
    dtype = {
        torch.uint16: torch.int16,
        torch.uint32: torch.int32,
        torch.uint64: torch.int64,
    }.get(x.dtype, x.dtype)
    values = x.view(dtype)[positions].view(x.dtype)
    empty = positions.new_empty(0)
    inverse = starts.cumsum(0) - 1 if args["returnInverse"] else empty
    counts = (
        torch.diff(positions, append=positions.new_tensor([x.numel()]))
        if args["returnCounts"]
        else empty
    )
    return values, inverse, counts


@register("function_unique_consecutive")
class UniqueReference(BaseApi):
    def __call__(self, input_data: InputDataset, with_output=False):
        return unique_consecutive(input_data.kwargs)


@register("aclnn_unique_consecutive")
class UniqueAclnn(AclnnBaseApi):
    def init_by_input_data(self, input_data):
        self.expected = unique_consecutive(
            {**input_data.kwargs, "self": input_data.kwargs["self"].detach().cpu()}
        )
        self.enabled = (
            True,
            input_data.kwargs["returnInverse"],
            input_data.kwargs["returnCounts"],
        )
        # Allocate the full upper bound. The actual size is only known after execution.
        self.capacity = input_data.kwargs["self"].numel()
        args = []
        for name, value in input_data.kwargs.items():
            args.extend(self.backend.convert_input_data(value, name=name))
        outputs = [
            self.torch_tensor_to_acl(
                torch.empty(
                    self.capacity, dtype=dtype, device=input_data.kwargs["self"].device
                )
            )
            for dtype in (input_data.kwargs["self"].dtype, torch.int64, torch.int64)
        ]
        return args + outputs, outputs

    def after_call(self, output_packages):
        from atk.tasks.backends.lib_interface.acl_wrapper import nnopbase

        outputs = []
        if len(output_packages) != len(self.enabled):
            raise AssertionError("Expected three UniqueConsecutive output buffers")
        for enabled, package in zip(self.enabled, output_packages):
            if not enabled:
                outputs.append(torch.empty(0, dtype=torch.int64))
                continue
            dims = ctypes.POINTER(ctypes.c_int64)()
            rank = ctypes.c_uint64()
            status = nnopbase.aclGetViewShape(
                package.tensor, ctypes.byref(dims), ctypes.byref(rank)
            )
            if status or rank.value != 1 or not 0 < dims[0] <= self.capacity:
                raise RuntimeError("Invalid UniqueConsecutive output shape")
            outputs.append(package.pytensor[: dims[0]].cpu())
        for name, actual, expected in zip(
            ("values", "inverse", "counts"), outputs, self.expected
        ):
            if (
                actual.shape != expected.shape
                or actual.dtype != expected.dtype
                or not torch.equal(
                    actual.contiguous().view(torch.uint8),
                    expected.contiguous().view(torch.uint8),
                )
            ):
                raise AssertionError(f"UniqueConsecutive {name} differs from CPU")
        logging.info("ATK_PRECISION id=%s exact", self.task_result.case_config.id)
        return outputs
