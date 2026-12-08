#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""High precision CPU golden and CUDA reference for the issue 83 regressions."""

import numpy as np
import torch

__spec__ = {"foreach_addcmul_scalar_list": "ForeachAddcmulScalarListPrecisionSpec"}


def _scalar_list(scalars):
    if isinstance(scalars, (np.ndarray, torch.Tensor)):
        return scalars.reshape(-1).tolist()
    return list(scalars)


class TorchForeachAddcmulScalarList:
    def __init__(self, scalars, **kwargs):
        self.scalars = _scalar_list(scalars)

    def __call__(self, x1, x2, x3, **kwargs):
        if any(t.device.type != "cuda" for tensors in (x1, x2, x3) for t in tensors):
            raise RuntimeError("The third-party reference requires CUDA tensors")
        return list(torch._foreach_addcmul(x1, x2, x3, self.scalars))


class ForeachAddcmulScalarListPrecisionSpec:
    @staticmethod
    def golden(x1, x2, x3, scalars, **kwargs):
        inputs = [
            [torch.from_numpy(np.ascontiguousarray(t)) for t in tensors]
            for tensors in (x1, x2, x3)
        ]
        outputs = torch._foreach_addcmul(*inputs, _scalar_list(scalars))
        return [t.numpy() for t in outputs]

    third_party = {"torch": TorchForeachAddcmulScalarList}
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
        "int32": {"standard": "binary_equal"},
    }
