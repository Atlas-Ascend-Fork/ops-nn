# -----------------------------------------------------------------------------------------------------------
# coding=utf-8
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""PyTorch binding for DynamicBlockQuant (quant_mode=0 -> DynamicBlockMxQuant, aclnn V1/V2).

一个 schema 同时覆盖两套 aclnn 接口：
- 未传 max_low_bound：走 aclnnDynamicBlockMxQuant（V1），兼容旧版 CANN；
- 传入 max_low_bound：走 aclnnDynamicBlockMxQuantV2，支持块级最大绝对值下界钳位。
"""

import math
from typing import Optional, Tuple

import torch
from torch.library import impl

from cann_ops_nn.op_builder import OpBuilder, get_as_library

# 量化基本块固定为 32*32
BLOCK_SIZE = 32
# 输出末尾追加的长度 2 的 scale 对齐维
MX_SCALE_ALIGN = 2
# FLOAT4_E2M1 / FLOAT4_E1M2 每字节打包 2 个元素
FP4_PACK_FACTOR = 2
# 与 tiling 校验保持一致：x 仅支持 2 维或 3 维
SUPPORTED_INPUT_DIMS = (2, 3)
# 量化类型：0=DynamicBlockMxQuant（MX）；当前仅支持 0
QUANT_MODE_MX = 0
SUPPORTED_QUANT_MODES = (QUANT_MODE_MX,)

# 支持的量化舍入模式
SUPPORTED_ROUND_MODES = ("rint", "round", "floor")
# scale 计算算法：0-OCP 指数算法，1-cuBLAS ceil，2-DynamicDtypeRange
SCALE_ALG_OCP = 0
SCALE_ALG_CEIL = 1
SCALE_ALG_DYNAMIC = 2
SUPPORTED_SCALE_ALGS = (SCALE_ALG_OCP, SCALE_ALG_CEIL, SCALE_ALG_DYNAMIC)
# dst_type 取值与 torch_npu 的 dtype 枚举一致（= aclDataType + 256）
DST_TYPE_E5M2 = 291
DST_TYPE_E4M3FN = 292
DST_TYPE_E2M1 = 296
DST_TYPE_E1M2 = 297
FP8_DST_TYPES = (DST_TYPE_E5M2, DST_TYPE_E4M3FN)
FP4_DST_TYPES = (DST_TYPE_E2M1, DST_TYPE_E1M2)
SUPPORTED_DST_TYPES = FP8_DST_TYPES + FP4_DST_TYPES
# FLOAT4 输出以 uint8 承载（每字节 2 个元素）
DST_TYPE_TO_TORCH_DTYPE = {
    DST_TYPE_E5M2: torch.float8_e5m2,
    DST_TYPE_E4M3FN: torch.float8_e4m3fn,
    DST_TYPE_E2M1: torch.uint8,
    DST_TYPE_E1M2: torch.uint8,
}
# dst_type_max 仅在 scale_alg=2 时生效，支持 0.0 或 [6.0, 12.0]
DST_TYPE_MAX_MIN = 6.0
DST_TYPE_MAX_MAX = 12.0


def _ceil_div(value: int, factor: int) -> int:
    return (value + factor - 1) // factor


def _y_shape(x: torch.Tensor, dst_type: int) -> list:
    shape = list(x.shape)
    if dst_type in FP4_DST_TYPES:
        shape[-1] = x.shape[-1] // FP4_PACK_FACTOR
    return shape


def _scale1_shape(x: torch.Tensor) -> list:
    # -1 轴 scale：每个 32 元素块一个 E8M0，成对存放（末维 2）
    shape = list(x.shape)
    shape[-1] = _ceil_div(_ceil_div(x.shape[-1], BLOCK_SIZE), MX_SCALE_ALIGN)
    shape.append(MX_SCALE_ALIGN)
    return shape


def _scale2_shape(x: torch.Tensor) -> list:
    # -2 轴 scale：每个 32 元素块一个 E8M0，成对存放（末维 2）
    shape = list(x.shape)
    shape[-2] = _ceil_div(_ceil_div(x.shape[-2], BLOCK_SIZE), MX_SCALE_ALIGN)
    shape.append(MX_SCALE_ALIGN)
    return shape


def _validate_quant_mode_and_input(quant_mode: int, x: torch.Tensor) -> None:
    torch._check(
        quant_mode in SUPPORTED_QUANT_MODES,
        lambda: f"quant_mode must be one of {SUPPORTED_QUANT_MODES}, but got {quant_mode}",
    )
    torch._check(
        x.numel() > 0,
        lambda: "x must not be an empty tensor",
    )
    torch._check(
        x.dim() in SUPPORTED_INPUT_DIMS,
        lambda: f"x must be 2 or 3-dimensional, but got {x.dim()}-d",
    )
    torch._check(
        x.dtype in (torch.float16, torch.bfloat16, torch.float32),
        lambda: f"x dtype must be float16, bfloat16 or float32, but got {x.dtype}",
    )


def _validate_dtype_and_round_mode(
    x: torch.Tensor, round_mode: str, dst_type: int
) -> None:
    torch._check(
        dst_type in SUPPORTED_DST_TYPES,
        lambda: f"dst_type must be one of {SUPPORTED_DST_TYPES}, but got {dst_type}",
    )
    torch._check(
        round_mode in SUPPORTED_ROUND_MODES,
        lambda: f"round_mode must be one of {SUPPORTED_ROUND_MODES}, but got {round_mode}",
    )
    if dst_type in FP8_DST_TYPES:
        torch._check(
            round_mode == "rint",
            lambda: f'round_mode only supports "rint" when dst_type is FP8, but got {round_mode}',
        )
    if dst_type in FP4_DST_TYPES:
        torch._check(
            x.shape[-1] % FP4_PACK_FACTOR == 0,
            lambda: (
                "x last dim must be even when dst_type is FLOAT4, "
                f"but got {x.shape[-1]}"
            ),
        )


def _validate_scale_alg(dst_type: int, scale_alg: int) -> None:
    torch._check(
        scale_alg in SUPPORTED_SCALE_ALGS,
        lambda: f"scale_alg must be one of {SUPPORTED_SCALE_ALGS}, but got {scale_alg}",
    )
    if scale_alg == SCALE_ALG_CEIL:
        torch._check(
            dst_type in FP8_DST_TYPES,
            lambda: (
                "dst_type must be FLOAT8_E5M2 or FLOAT8_E4M3FN when scale_alg=1, "
                f"but got {dst_type}"
            ),
        )
    if scale_alg == SCALE_ALG_DYNAMIC:
        torch._check(
            dst_type == DST_TYPE_E2M1,
            lambda: f"dst_type must be FLOAT4_E2M1 when scale_alg=2, but got {dst_type}",
        )


def _validate_dst_type_max(scale_alg: int, dst_type_max: float) -> None:
    if scale_alg == SCALE_ALG_DYNAMIC:
        torch._check(
            dst_type_max == 0.0
            or (
                math.isfinite(dst_type_max)
                and DST_TYPE_MAX_MIN <= dst_type_max <= DST_TYPE_MAX_MAX
            ),
            lambda: (
                f"dst_type_max must be 0.0 or within [{DST_TYPE_MAX_MIN}, "
                f"{DST_TYPE_MAX_MAX}] when scale_alg=2, but got {dst_type_max}"
            ),
        )
    else:
        torch._check(
            dst_type_max == 0.0,
            lambda: (
                f"dst_type_max must be 0.0 when scale_alg is not {SCALE_ALG_DYNAMIC}, "
                f"but got {dst_type_max}"
            ),
        )


def _validate_max_low_bound(max_low_bound: Optional[float], scale_alg: int) -> None:
    if max_low_bound is None:
        return
    # max_low_bound 仅 V2 接口支持，且只对 scale_alg=1 生效
    torch._check(
        not math.isnan(max_low_bound) and not math.isinf(max_low_bound),
        lambda: f"max_low_bound must be a finite number, but got {max_low_bound}",
    )
    torch._check(
        max_low_bound >= 0.0,
        lambda: f"max_low_bound must be non-negative, but got {max_low_bound}",
    )
    torch._check(
        scale_alg == SCALE_ALG_CEIL,
        lambda: (
            f"max_low_bound is only supported when scale_alg is {SCALE_ALG_CEIL}, "
            f"but got scale_alg={scale_alg}"
        ),
    )


def _validate(
    quant_mode: int,
    x: torch.Tensor,
    round_mode: str,
    dst_type: int,
    scale_alg: int,
    dst_type_max: float,
    max_low_bound: Optional[float],
) -> None:
    _validate_quant_mode_and_input(quant_mode, x)
    _validate_dtype_and_round_mode(x, round_mode, dst_type)
    _validate_scale_alg(dst_type, scale_alg)
    _validate_dst_type_max(scale_alg, dst_type_max)
    _validate_max_low_bound(max_low_bound, scale_alg)


class DynamicBlockQuantOpBuilder(OpBuilder):
    """
    DynamicBlockMxQuant 算子的构建器

    以 32*32 数据块为基本块做 MX 量化，输出量化结果 y 与 -1 轴 / -2 轴两路 E8M0 scale。
    传入 max_low_bound 时走 aclnnDynamicBlockMxQuantV2（块级最大绝对值下界钳位），
    否则走 aclnnDynamicBlockMxQuant（V1，兼容旧版 CANN）。
    """

    def __init__(self):
        super().__init__("dynamic_block_quant")

    def sources(self):
        return [self.resolve_source("dynamic_block_quant.cpp")]

    def schema(self):
        return (
            "dynamic_block_quant("
            "Tensor x, "
            "int quant_mode=0, "
            "*, "
            "str round_mode='rint', "
            "int dst_type=296, "
            "int scale_alg=0, "
            "float dst_type_max=0.0, "
            "float? max_low_bound=None"
            ") -> (Tensor y, Tensor scale1, Tensor scale2)"
        )

    def register_meta(self):
        @impl(get_as_library(), self.name, "Meta")
        def dynamic_block_quant_meta(
            x: torch.Tensor,
            quant_mode: int = QUANT_MODE_MX,
            *,
            round_mode: str = "rint",
            dst_type: int = DST_TYPE_E2M1,
            scale_alg: int = SCALE_ALG_OCP,
            dst_type_max: float = 0.0,
            max_low_bound: Optional[float] = None,
        ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            _validate(
                quant_mode,
                x,
                round_mode,
                dst_type,
                scale_alg,
                dst_type_max,
                max_low_bound,
            )
            y = x.new_empty(
                _y_shape(x, dst_type), dtype=DST_TYPE_TO_TORCH_DTYPE[dst_type]
            )
            scale1 = x.new_empty(_scale1_shape(x), dtype=torch.float8_e8m0fnu)
            scale2 = x.new_empty(_scale2_shape(x), dtype=torch.float8_e8m0fnu)
            return y, scale1, scale2


builder = DynamicBlockQuantOpBuilder()
builder._ensure_initialized()


def _dynamic_block_mx_quant_npu(
    x: torch.Tensor,
    *,
    round_mode: str = "rint",
    dst_type: int = DST_TYPE_E2M1,
    scale_alg: int = SCALE_ALG_OCP,
    dst_type_max: float = 0.0,
    max_low_bound: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    outputs = builder.load().dynamic_block_mx_quant(
        x, round_mode, dst_type, scale_alg, dst_type_max, max_low_bound
    )
    return tuple(output.detach() for output in outputs)


# quant_mode -> backend implementation.
# 目前只有 MX 一种模式；后续新增模式在这里注册，而不是继续往 C++/aclnn 里塞未使用参数。
_QUANT_MODE_IMPL = {
    QUANT_MODE_MX: _dynamic_block_mx_quant_npu,
}


@impl(get_as_library(), builder.name, "PrivateUse1")
def _dynamic_block_quant_npu(
    x: torch.Tensor,
    quant_mode: int = QUANT_MODE_MX,
    *,
    round_mode: str = "rint",
    dst_type: int = DST_TYPE_E2M1,
    scale_alg: int = SCALE_ALG_OCP,
    dst_type_max: float = 0.0,
    max_low_bound: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _validate(
        quant_mode,
        x,
        round_mode,
        dst_type,
        scale_alg,
        dst_type_max,
        max_low_bound,
    )
    quant_impl = _QUANT_MODE_IMPL.get(quant_mode)
    if quant_impl is None:
        raise ValueError(f"unsupported quant_mode: {quant_mode}")
    return quant_impl(
        x,
        round_mode=round_mode,
        dst_type=dst_type,
        scale_alg=scale_alg,
        dst_type_max=dst_type_max,
        max_low_bound=max_low_bound,
    )


def dynamic_block_quant(
    x: torch.Tensor,
    quant_mode: int = QUANT_MODE_MX,
    *,
    round_mode: str = "rint",
    dst_type: int = DST_TYPE_E2M1,
    scale_alg: int = SCALE_ALG_OCP,
    dst_type_max: float = 0.0,
    max_low_bound: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    NPU 上的 DynamicBlockMxQuant —— 以 32*32 数据块为基本块的 MX 量化

    对输入的每个 32*32 数据块计算一个量化参数 scale，并把该 scale 广播为
    -1 轴与 -2 轴两路 scale 输出；块内元素除以 scale 后按 round_mode 转换为 dst_type。

    `max_low_bound` 用于选择 aclnn 接口版本：

    - 不传（默认 None）：调用 `aclnnDynamicBlockMxQuant`（V1 接口，兼容旧版 CANN）；
    - 传入数值：调用 `aclnnDynamicBlockMxQuantV2`，块内最大绝对值按
      `Amax = max(Amax, max_low_bound)` 钳位（块内元素全为 0 时不钳位），
      且仅在 scale_alg=1 时允许传入。

    Args:
        quant_mode (int, optional): 量化类型；当前仅支持 0（DynamicBlockMxQuant，MX 量化）。默认 0。
        x (torch.Tensor): 必选，输入 Tensor。dtype 为 float16/bfloat16/float32，
            shape 为 2 维或 3 维；需位于 NPU 上。
        round_mode (str, optional): 元素转换的舍入模式，取值为
            "rint"/"round"/"floor"。FP8 输出仅支持 "rint"。默认 "rint"。
        dst_type (int, optional): 输出 y 的数据类型，取值与 torch_npu dtype 枚举一致：
            291-FLOAT8_E5M2，292-FLOAT8_E4M3FN，296-FLOAT4_E2M1，297-FLOAT4_E1M2。
            默认 296（FLOAT4_E2M1）。
        scale_alg (int, optional): scale 计算算法。0-OCP 指数算法（默认），
            1-cuBLAS ceil（仅 FP8），2-DynamicDtypeRange（仅 FLOAT4_E2M1）。
        dst_type_max (float, optional): 目标数据类型最大值，仅在 scale_alg=2 时生效；
            取 0.0 表示使用目标类型最大值，或取 [6.0, 12.0] 内的自定义值。默认 0.0。
        max_low_bound (float, optional): 块内最大绝对值的下界钳位值，仅 scale_alg=1
            时有效；传入即使用 V2 接口。默认 None（使用 V1 接口）。

    Returns:
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            - y: 量化结果。FLOAT4 输出以 uint8 承载（每字节 2 个元素，最后一维减半）；
              FP8 输出与 x 同 shape，dtype 为对应 FP8 类型。
            - scale1: -1 轴 scale，dtype 为 float8_e8m0fnu，
              shape 为 (..., ceil(ceil(N / 32) / 2), 2)。
            - scale2: -2 轴 scale，dtype 为 float8_e8m0fnu，
              shape 为 (..., ceil(ceil(M / 32) / 2), N, 2)。
    """
    return torch.ops.cann_ops_nn.dynamic_block_quant.default(
        x,
        quant_mode=quant_mode,
        round_mode=round_mode,
        dst_type=dst_type,
        scale_alg=scale_alg,
        dst_type_max=dst_type_max,
        max_low_bound=max_low_bound,
    )
