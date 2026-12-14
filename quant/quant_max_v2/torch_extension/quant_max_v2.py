# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""PyTorch binding for aclnnQuantMaxV2, exposed as quant_max.

原生 PTA 绑定：PrivateUse1（NPU）与 Meta kernel 由 ``csrc/quant_max_v2.cpp`` 内的
``TORCH_LIBRARY_IMPL`` 直接注册在 C++，Python 侧只 DEFINE schema。导出两个入口：

* ``quant_max``：eager 快路径，经 pybind 直调已编译扩展（不经 Python kernel，也不经
  ``torch.ops`` 的 OpOverloadPacket 参数处理）。扩展在首次调用时惰性加载，因此 import
  本模块不依赖 ninja / CANN 工具链。
* ``quant_max_dispatch``：dispatcher 入口，供 ``torch.compile`` / FakeTensor / 图捕获使用；
  调用前会确保扩展已加载。直接写 ``torch.ops.cann_ops_nn.quant_max`` 的代码需先调用
  ``ensure_loaded()``，否则 PrivateUse1 kernel 尚未注册。
"""

import torch

from cann_ops_nn.op_builder import OpBuilder


class QuantMaxV2OpBuilder(OpBuilder):
    def __init__(self):
        super().__init__("quant_max_v2")

    def sources(self):
        return [self.resolve_source("quant_max_v2.cpp")]

    def schema(self):
        # 参数语义（详见 docs/torchapi_quant_max.md）：
        #   scale      每组乘性系数 [num_groups] float32；不传即动态量化
        #   group_list 每组累计结束行 [num_groups] int64；不传即 Per-Tensor
        #   round_mode HIFLOAT8(34) 取 round/hybrid，FP8(35/36) 取 rint
        #   dst_type   34=HIFLOAT8，35=FLOAT8_E5M2，36=FLOAT8_E4M3FN
        #   dst_type_max 满量程值 [0, 32768]，仅 HIFLOAT8 生效
        # 返回 (y, y_scale, amax)：y 形状同 x、dtype 由 dst_type 决定（HiF8 为 uint8 位模式）；
        # amax 恒为 [num_groups]；y_scale 动态为 [num_groups] float32，静态为 [0] 占位张量。
        return (
            "quant_max(Tensor x, Tensor? scale=None, "
            "Tensor? group_list=None, *, "
            "str round_mode, int dst_type, "
            "float dst_type_max=15.0) -> (Tensor y, Tensor? y_scale, Tensor amax)"
        )

    def register_meta(self):
        # Meta / PrivateUse1 实现都在 csrc 的 TORCH_LIBRARY_IMPL 中注册（原生 PTA 绑定），
        # Python 侧只定义 schema。
        pass


_builder = QuantMaxV2OpBuilder()
_builder._ensure_initialized()  # 只定义 schema；不触发 JIT 编译
_module = None


def ensure_loaded():
    """按需加载 JIT 扩展（首次调用时编译一次），完成后 C++ kernel 注册生效。"""
    global _module
    if _module is None:
        _module = _builder.load()
    return _module


def quant_max(
    x, scale=None, group_list=None, *, round_mode, dst_type, dst_type_max=15.0
):
    """Quantize per tensor or per group; None scale selects dynamic mode.

    Args:
        x: 2..8-D NPU tensor, float32/float16/bfloat16.
        scale: per-group float32 multiplier (= inverse of the conventional
            quantization scale). Omit for dynamic mode, where y_scale is
            derived from amax as amax / dst_type_max.
        group_list: int64 [num_groups] of cumulative end rows along dim 0
            (adjacent equal entries mean empty groups; monotonic, last entry
            equals x.shape[0] -- caller-guaranteed, consistent with V1).
            Omit for per-tensor mode (equivalent to G=1).
        round_mode: "round"/"hybrid" for dst_type=34 (HIFLOAT8), "rint" only
            for FP8 targets.
        dst_type: 34=HIFLOAT8, 35=FLOAT8_E5M2, 36=FLOAT8_E4M3FN.
        dst_type_max: full-scale value in [0, 32768]; effective only for
            HIFLOAT8 (FP8 targets override it with the type maximum).

    Returns:
        (y, y_scale, amax): y has x's shape with dst_type's dtype (uint8 bit
        patterns for HIFLOAT8); amax is always [num_groups]; y_scale is
        [num_groups] float32 in dynamic mode and a [0] placeholder otherwise.
    """
    return ensure_loaded().quant_max(
        x, scale, group_list, round_mode, dst_type, dst_type_max
    )


def quant_max_dispatch(*args, **kwargs):
    """Dispatcher entry (PrivateUse1 / Meta registered in C++).

    Use this entry when the call must be visible to ``torch.compile`` /
    FakeTensor / graph capture; it ensures the extension is loaded before
    delegating to ``torch.ops.cann_ops_nn.quant_max``.
    """
    ensure_loaded()
    return torch.ops.cann_ops_nn.quant_max(*args, **kwargs)


# Entry-point compatibility: setup.py derives the distribution entry point and
# staged module name from the operator directory name.
quant_max_v2 = quant_max
