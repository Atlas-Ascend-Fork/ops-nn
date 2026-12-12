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
"""foreach_sinh 三方 Golden — 双曲正弦。

- golden（参考基准）：float64 计算后回写 dtype，无中间溢出。
- third_party（三方）：使用真实框架实现 ``torch._foreach_sinh``，不再用与算子同构的
  ``e^(|x|-ln2)`` 公式做模拟。这样 cross_check 才是真正的三方交叉校验：NPU /
  float64 参考 / 独立框架实现 各自独立。
"""

__spec__ = {
    "foreach_sinh": "ForeachSinhKernelSpec",
    "aclnnForeachSinh": "AclnnForeachSinhSpec",
    "torch._foreach_sinh": "TorchForeachSinhSpec",
}

import numpy as np
import torch
from ttk.utilities.dtypes import numpy_to_torch_tensor, torch_to_numpy_tensor


def _sinh_high_precision(tensors):
    # float64 reference: torch CPU float32 sinh may evaluate exp(x) before the
    # subtraction and overflow earlier than sinh itself; float64 has no such
    # intermediate overflow, so cast back afterwards to keep the dtype boundary.
    return [torch.sinh(t.to(torch.float64)).to(t.dtype) for t in tensors]


def _as_torch_list(x):
    """Accepts either torch.Tensor or numpy.ndarray inputs (kernel vs aclnn/e2e)."""
    return [
        t
        if isinstance(t, torch.Tensor)
        else numpy_to_torch_tensor(np.ascontiguousarray(t))
        for t in x
    ]


def _remote_third_party(x, **kwargs):
    # Real independent implementation: the framework's own foreach_sinh.
    return list(torch._foreach_sinh(_as_torch_list(x)))


class _TorchForeachSinhE2EImpl:
    def __call__(self, *args, **kwargs):
        return _remote_third_party(*args, **kwargs)


_THIRD_PARTY = {"torch": _remote_third_party}
_E2E_THIRD_PARTY = {"torch": _TorchForeachSinhE2EImpl}


_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L0"},
    "float32": {"standard": "cross_check", "level": "L0"},
    "bfloat16": {"standard": "cross_check", "level": "L0"},
}


class ForeachSinhKernelSpec:
    """Kernel 路径 — list[np.ndarray] -> list[np.ndarray]。"""

    def golden(x, **kwargs):
        x_list = [numpy_to_torch_tensor(np.ascontiguousarray(t)) for t in x]
        result = _sinh_high_precision(x_list)
        return [torch_to_numpy_tensor(t) for t in result]

    third_party = _THIRD_PARTY
    tolerance = _TOLERANCE


class AclnnForeachSinhSpec:
    """ACLNN 路径 — list[torch.Tensor] -> list[torch.Tensor]。

    aclnn 签名: AclnnForeachSinhGetWorkspaceSize(x, out, workspaceSize, executor)
    """

    def golden(x, out=None, **kwargs):
        result = _sinh_high_precision(x)
        if out is not None:
            for o, r in zip(out, result):
                o.copy_(r)
            return list(out)
        return list(result)

    third_party = _THIRD_PARTY
    tolerance = _TOLERANCE


class TorchForeachSinhSpec:
    """E2E 路径 — list[torch.Tensor] -> list[torch.Tensor]。"""

    def golden(x, **kwargs):
        return _sinh_high_precision(x)

    third_party = _E2E_THIRD_PARTY
    tolerance = _TOLERANCE
