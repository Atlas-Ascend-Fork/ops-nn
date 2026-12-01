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
#

import torch
import numpy as np

from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi


@register("function_transquantparamV3")
class TransQuantParamV3Api(BaseApi):
    def float32_to_int9(self, fp32_offset):
        fp32_offset = np.clip(fp32_offset, -256, 255)
        int_value = np.round(fp32_offset).astype(int)
        int9_value = np.clip(int_value, -256, 255)
        return int9_value

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        scale = input_data.kwargs["scale"]
        scale_shape = list(scale.shape)
        fp32_deq_scale = scale.cpu().numpy()
        uint32_deq_scale = np.frombuffer(fp32_deq_scale, np.uint32)
        max_int9 = 255
        fp19_sign_shift = 18
        fp19_exp_shift = 10
        fp19_tail_shift = 13
        sign = (uint32_deq_scale >> 31) & 0x1
        exponent = (uint32_deq_scale >> 23) & max_int9
        mantissa = uint32_deq_scale & 0x7FFFFF
        fp19Mantissa = mantissa >> fp19_tail_shift
        roundBit = (mantissa >> (fp19_tail_shift - 1)) & 0x1
        stickyBits = mantissa & 0xFFF

        fp19Scale = np.zeros_like(uint32_deq_scale)
        for i in range(fp19Scale.size):
            if exponent[i] == 0:
                fp19Scale[i] = sign[i] << fp19_sign_shift
            elif exponent[i] == max_int9:
                fp19Scale[i] = (
                    (sign[i] << fp19_sign_shift)
                    | (exponent[i] << fp19_exp_shift)
                    | fp19Mantissa[i]
                )
            else:
                if (roundBit[i] != 0) and (
                    (stickyBits[i] != 0) or ((fp19Mantissa[i] & 0x1) != 0)
                ):
                    fp19Mantissa[i] += 1
                    if fp19Mantissa[i] >= (1 << fp19_exp_shift):
                        fp19Mantissa[i] = 0
                        exponent[i] += 1
                if exponent[i] > max_int9:
                    fp19Scale[i] = (sign[i] << fp19_sign_shift) | (
                        max_int9 << fp19_exp_shift
                    )
                else:
                    fp19Scale[i] = (
                        (sign[i] << fp19_sign_shift)
                        | (exponent[i] << fp19_exp_shift)
                        | fp19Mantissa[i]
                    )
            quantPre = fp19Scale[i] << fp19_tail_shift
            fp19Scale[i] = quantPre
        uint32_deq_scale = fp19Scale
        uint32_deq_scale = uint32_deq_scale.reshape(scale_shape)
        uint64_deq_scale = np.zeros(scale_shape, np.uint64)
        uint64_deq_scale |= np.uint64(uint32_deq_scale)
        uint64_deq_scale |= np.uint64(1 << 46)

        offset = input_data.kwargs["offset"]
        fp32_offset = offset.cpu().numpy()
        int9_value = self.float32_to_int9(fp32_offset)
        uint64_int9_value = (int9_value & 0x1FF) << 37
        uint64_deq_scale &= np.uint64(0x4000FFFFFFFF)
        uint64_deq_scale |= np.uint64(uint64_int9_value)

        int64_deq_scale = uint64_deq_scale.astype("int64")
        result = torch.from_numpy(int64_deq_scale)
        return result
