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
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi
from atk.tasks.backends.lib_interface.acl_wrapper import TensorPtr
import numpy as np


@register("aclnn_add_rms_norm")
class FunctionRmsNormGradApi(BaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        input_data.kwargs["epsilon"] = 0.000001

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        input_x1 = input_data.kwargs["x1"]
        input_x2 = input_data.kwargs["x2"]
        input_gamma = input_data.kwargs["gamma"]
        epsilon = input_data.kwargs["epsilon"]
        kernelType = input_data.kwargs["kernelType"]
        if self.device == "cpu":
            output1, output2, output3 = self.npu_add_rms_norm_golden(
                input_x1, input_x2, input_gamma, kernelType, epsilon
            )
        mode = input_data.kwargs.get("outputMode")
        if mode == "pre":
            return output1, output3
        if mode == "post":
            return (output1,)
        return output1, output2, output3

    def npu_add_rms_norm_golden(
        self, input_x1, input_x2, input_gamma, kernelType, epsilon=0.000001
    ):
        ori_x_shape = input_x1.shape
        ori_gamma_shape = input_gamma.shape
        xlength = len(ori_x_shape)
        gammaLength = len(ori_gamma_shape)
        torchType32 = torch.float32
        rstdShape = []

        for i in range(xlength):
            if i < (xlength - gammaLength):
                rstdShape.append(ori_x_shape[i])
            else:
                rstdShape.append(1)
        n = xlength - gammaLength
        input_gamma = input_gamma.reshape(np.multiply.reduce(np.array(ori_gamma_shape)))
        x1_shape = ori_x_shape[0:n] + input_gamma.shape
        input_x1 = input_x1.reshape(x1_shape)
        input_x2 = input_x2.reshape(x1_shape)

        if kernelType == 1:
            oriType = torch.float16
            xOut = input_x1.to(oriType) + input_x2.to(oriType)
        elif kernelType == 2:
            oriType = torch.bfloat16
            x_fp32 = input_x1.to(torchType32) + input_x2.to(torchType32)
            xOut = x_fp32.to(oriType)
        else:
            oriType = torch.float32
            xOut = input_x1.to(torchType32) + input_x2.to(torchType32)
        x_fp32 = xOut.to(torchType32)
        # rmsNorm
        variance = torch.mean(torch.pow(x_fp32, 2), axis=-1, keepdims=True)
        std = torch.sqrt(variance + epsilon)

        rstd = 1 / std
        result_mid = x_fp32 * rstd
        if kernelType == 1:
            result_mid_ori = result_mid.to(oriType)
            y_array = result_mid_ori.to(torchType32) * input_gamma.to(torchType32)
        elif kernelType == 2:
            result_mid_ori = result_mid.to(oriType)
            y_array = result_mid_ori * input_gamma.to(oriType)
        else:
            y_array = result_mid.to(torchType32) * input_gamma.to(torchType32)
        rstdOut = rstd.reshape(rstdShape).to(torchType32)
        yOut = y_array.reshape(ori_x_shape).to(oriType)
        xOut = x_fp32.reshape(ori_x_shape).to(oriType)
        return yOut, rstdOut, xOut


_REGBASE_SOC_TOKENS = ("950", "960", "350", "630", "mc62", "5162")


def _is_regbase_soc(soc: str) -> bool:
    name = (soc or "").lower()
    return any(token in name for token in _REGBASE_SOC_TOKENS)


@register("sample_aclnn_api")
class SampleAclnnApi(AclnnBaseApi):  # SampleApi类型仅需设置唯一即可。
    def init_by_input_data(self, input_data: InputDataset):
        del input_data.kwargs["kernelType"]
        mode = input_data.kwargs.pop("outputMode", None)
        x1 = input_data.kwargs["x1"]
        gamma = input_data.kwargs["gamma"]
        is_regbase = _is_regbase_soc(torch.npu.get_device_name())
        norm_dims = gamma.ndim
        rstd_shape = (
            x1.shape[:-norm_dims] + (1,) * norm_dims if 0 < norm_dims <= x1.ndim else ()
        )
        rstd_empty = 0 in rstd_shape
        # Match aclnn_add_rms_norm.cpp: early-return iff empty input and not Regbase reduce-empty.
        is_regbase_reduce_empty = is_regbase and gamma.numel() == 0 and not rstd_empty
        self._empty_skip = x1.numel() == 0 and not is_regbase_reduce_empty
        self._placeholder_tensors = []
        input_args, output_packages = super().init_by_input_data(input_data)
        if mode in ("pre", "post"):
            # ATK builds output_packages from the CPU golden outputs (2 for pre, 1 for post).
            # Reassemble the fixed 7-arg ACLNN signature: (x1, x2, gamma, epsilon, yOut, rstdOut, xOut).
            expected_outputs = 2 if mode == "pre" else 1
            if len(output_packages) != expected_outputs:
                raise AssertionError(
                    f"AddRmsNorm {mode} mode expects {expected_outputs} output packages, got {len(output_packages)}"
                )
            expected_input_args = 4 + expected_outputs
            if len(input_args) != expected_input_args:
                raise AssertionError(
                    f"AddRmsNorm {mode} mode expects {expected_input_args} input args before reassembly, got {len(input_args)}"
                )
            rstd_out = TensorPtr()
            x_out = TensorPtr()
            if is_regbase:
                # Regbase rejects nullptr for rstdOut/xOut (161001, verified in host UT).
                # PreSmoke_ATK_A2 requires 0 expected-error cases in tests/st/*.json, so pass
                # NPU placeholders kept alive on self for cross-arch runs of this file.
                device = x1.device if x1.device.type == "npu" else "npu"
                rstd_tensor = torch.empty(
                    rstd_shape, dtype=torch.float32, device=device
                )
                self._placeholder_tensors.append(rstd_tensor)
                rstd_out = self.torch_tensor_to_acl(rstd_tensor)
                if mode == "post":
                    x_tensor = torch.empty(x1.shape, dtype=x1.dtype, device=device)
                    self._placeholder_tensors.append(x_tensor)
                    x_out = self.torch_tensor_to_acl(x_tensor)
            input_args.insert(5, rstd_out)
            if mode == "post":
                input_args.append(x_out)
            if len(input_args) != 7:
                raise AssertionError(
                    f"AddRmsNorm {mode} mode expects 7 ACLNN args after reassembly, got {len(input_args)}"
                )
        return input_args, output_packages

    def __call__(self):
        if not getattr(self, "_empty_skip", False):
            return super().__call__()
        # Pre-seed nonzero workspace so a missing write on the empty-input early-return path is caught.
        prev_ws = self.backend.workspace_size.value
        self.backend.workspace_size.value = 1
        succeeded = False
        try:
            result = super().__call__()
            succeeded = True
        finally:
            if not succeeded:
                self.backend.workspace_size.value = prev_ws
        if self.backend.workspace_size.value != 0:
            raise AssertionError(
                f"Empty early-return input requires zero workspace, got {self.backend.workspace_size.value}"
            )
        return result

    # pyaclnn的自定义api
    def after_call(self, output_packages):
        return tuple(super().after_call(output_packages))
