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
"""
foreach_div_list 两方 Golden（无 GPU 版）

由用户 golden 适配而来，用于"NPU vs CPU golden"两方精度比对：
来源: /data/w50064389/SIMT-LongTails/ForeachDivList/deliverables/thirdparty_golden/golden.py

适配内容（相对原文件）：
1. tolerance: 浮点 cross_check/L1（生态统一口径，需三方参考）
2. kernel golden 增加 bf16 (ml_dtypes 载体 / numpy 'V' dtype) 处理：
   view 还原 → fp32 计算 → 输出转回用例输出 dtype；修复原版 bf16 TypeError
3. third_party 保留并按名绑定类形式声明（Kernel/ACLNN/E2E 三通路均有 torch 三方参考；
   cross_check 轮次消费三方输出，需具备 XPU endpoint）
"""

__spec__ = {
    "foreach_div_list": "ForeachDivListKernelSpec",
    # kernel CaseSet 的 op_name 使用 GE 算子名（ForeachDivList），与 opInterface 名（foreach_div_list）并存注册
    "ForeachDivList": "ForeachDivListKernelSpec",
    "aclnnForeachDivList": "AclnnForeachDivListSpec",
    "torch._foreach_div": "TorchForeachDivListSpec",
}

import numpy as np
import torch

try:
    from ml_dtypes import bfloat16 as _bf16
except ImportError:  # pragma: no cover
    _bf16 = None

_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
    "bfloat16": {"standard": "cross_check", "level": "L1"},
}


def _per_tensor_dtypes(output_dtypes):
    if output_dtypes is None:
        return None
    flat = []
    for entry in output_dtypes:
        if isinstance(entry, (tuple, list)):
            flat.extend(entry)
        else:
            flat.append(entry)
    return flat


def _to_torch_tensor(value):
    array = np.asarray(value)
    if array.dtype.kind == "V" and _bf16 is not None:
        array = array.view(_bf16)
    if _bf16 is not None and array.dtype == _bf16:
        return torch.from_numpy(array.astype(np.float32))
    return torch.from_numpy(np.ascontiguousarray(array))


def _target_dtype(entry):
    if entry is None:
        return None
    return entry[0] if isinstance(entry, (tuple, list)) else str(entry)


def _cast_out(tensor, target):
    if target == "bfloat16":
        return tensor.numpy().astype(_bf16) if _bf16 is not None else tensor.numpy()
    return tensor.numpy().astype(target)


def _to_torch_tp(value):
    """third_party 入参桥接：numpy → torch（bf16 位保持）；已是 Tensor 直通。

    Kernel/GEIR 通路的 third_party 输入可能以 list[np.ndarray] 到达（与 golden
    一致），bf16 以 ml_dtypes / numpy 'V' 载体传入；torch.from_numpy 不认该载体，
    按 uint16 位视图转入 torch.bfloat16，值逐位保持。ACLNN/E2E 已是 Tensor。
    """
    if isinstance(value, torch.Tensor):
        return value
    array = np.asarray(value)
    if array.dtype.kind == "V" and _bf16 is not None:
        array = array.view(_bf16)
    if _bf16 is not None and array.dtype == _bf16:
        return (
            torch.from_numpy(np.ascontiguousarray(array).view(np.uint16))
            .view(torch.bfloat16)
            .reshape(array.shape)
        )
    return torch.from_numpy(np.ascontiguousarray(array))


def _third_party_foreach_div(x1, x2, **kwargs):
    """Kernel/ACLNN 三方实现：先做 numpy→torch 桥接，再调竞品 API。"""
    return list(
        torch._foreach_div(
            [_to_torch_tp(t) for t in x1],
            [_to_torch_tp(t) for t in x2],
        )
    )


class ForeachDivListKernelSpec:
    """Kernel 路径 — list[np.ndarray] -> list[np.ndarray]。y[i] = x1[i] / x2[i]"""

    def golden(x1, x2, **kwargs):
        output_dtypes = _per_tensor_dtypes(kwargs.get("output_dtypes"))
        results = []
        for index, (a, b) in enumerate(zip(x1, x2)):
            ta = _to_torch_tensor(a)
            tb = _to_torch_tensor(b)
            out = torch._foreach_div([ta], [tb])[0]
            target = None
            if output_dtypes is not None and index < len(output_dtypes):
                target = _target_dtype(output_dtypes[index])
            if target is None:
                target = str(np.asarray(a).dtype)
            results.append(_cast_out(out, target))
        return results

    class _TorchForeachDivListImpl:
        """third_party 性能对比实现"""

        def __init__(self, **kwargs):
            pass

        def __call__(self, x1, x2, **kwargs):
            return _third_party_foreach_div(x1, x2)

    third_party = {"torch": _TorchForeachDivListImpl}
    tolerance = _TOLERANCE


class AclnnForeachDivListSpec:
    """ACLNN 路径 — list[torch.Tensor] -> list[torch.Tensor]。"""

    def golden(x1, x2, out=None, **kwargs):
        result = list(torch._foreach_div(x1, x2))
        if out is not None:
            for o, r in zip(out, result):
                o.copy_(r)
            return list(out)
        return result

    class _TorchAclnnForeachDivListImpl:
        """third_party 性能对比实现"""

        def __init__(self, **kwargs):
            pass

        def __call__(self, x1, x2, **kwargs):
            return _third_party_foreach_div(x1, x2)

    third_party = {"torch": _TorchAclnnForeachDivListImpl}
    tolerance = _TOLERANCE


class TorchForeachDivListSpec:
    """E2E 路径 — list[torch.Tensor] -> list[torch.Tensor]。"""

    def golden(x1, x2, **kwargs):
        return list(torch._foreach_div(x1, x2))

    class _TorchForeachDivListE2EImpl:
        """E2E 三方实现。

        E2E pool 的 key 取自 torch aten schema（self/other），与 Kernel/ACLNN 的
        x1/x2 不同；TTK 按 __call__ 签名绑定输入，故用 *args/**kwargs 接收后按名
        兜底，再按位置转发到竞品实现（E2E 用例为 List.List 重载）；两路未凑齐时
        显式抛 TypeError，避免裸下标 IndexError。
        """

        def __init__(self, **kwargs):
            pass

        def __call__(self, *args, **kwargs):
            vals = list(args)
            if not vals:
                for name in ("self", "x1"):
                    if name in kwargs:
                        vals.append(kwargs.pop(name))
                        break
            if len(vals) < 2:
                for name in ("other", "x2"):
                    if name in kwargs:
                        vals.append(kwargs.pop(name))
                        break
            if len(vals) < 2:
                raise TypeError(
                    "foreach_div_list E2E third_party expects two inputs "
                    f"(self/other or x1/x2), got args={len(args)} kwargs={sorted(kwargs)}"
                )
            return _third_party_foreach_div(vals[0], vals[1])

    third_party = {"torch": _TorchForeachDivListE2EImpl}
    tolerance = _TOLERANCE
