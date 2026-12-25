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


from atk.common.log import Logger
from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.function_api import FunctionApi
from atk.tasks.backends.lib_interface.acl_wrapper import AclFormat

logging = Logger().get_logger()

try:
    import torch_npu
except Exception:
    logging.warning("import torch_npu failed!!!")


@register("aclnn_rms_norm_grad")
class FunctionSegsumApi(FunctionApi):
    def get_format(self, input_data: InputDataset, index=None, name=None):
        return AclFormat.ACL_FORMAT_ND

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        input_dy = input_data.kwargs["dy"]
        input_x = input_data.kwargs["input"]
        rstd = input_data.kwargs["rstd"]
        gamma = input_data.kwargs["gamma"]
        if self.device in ["cpu", "gpu"]:
            # Reference in float32 like tests/assets/golden.py: reduce over the whole gamma
            # block for multi-dim gamma, keep dgamma in gamma's shape, no mid-way rounding.
            dyCalc = input_dy.float()
            xCalc = input_x.float()
            gammaCalc = gamma.float()
            rows = 1
            for dim in rstd.shape:
                rows *= dim
            cols = 1
            for dim in gamma.shape:
                cols *= dim
            xRows = xCalc.reshape(rows, cols)
            gammaRow = gammaCalc.reshape(1, cols)
            dyRows = dyCalc.reshape(rows, cols)
            rstdRows = rstd.reshape(rows, 1)
            dgamma = (dyRows * (xRows * rstdRows)).sum(0)
            dx = (
                (
                    dyRows * gammaRow
                    - xRows
                    * rstdRows
                    * (dyRows * gammaRow * (xRows * rstdRows)).mean(-1, keepdim=True)
                )
                * rstdRows
            ).reshape(input_x.shape)
            output = dx.to(input_dy.dtype)
            output1 = dgamma.reshape(gamma.shape)
        elif self.device == "npu":
            output, output1 = torch_npu.npu_rms_norm_backward(
                input_dy, input_x, gamma, rstd
            )
        else:
            raise ValueError(
                f"Unsupported device '{self.device}' for aclnn_rms_norm_grad executor, expected 'cpu', 'gpu' or 'npu'"
            )
        return output, output1.float()
