#!/usr/bin/env python3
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

"""GroupQuant 独立 Golden：torch 小算子拼接。

分组量化：对输入 x 按 group_index 切分，每组乘以对应的 scale（可选加
offset），round 后 clamp 到目标整数范围，输出 int8 或 int4。

    y_rows = x[start:end] * scale[row] + offset   (offset 可选)
    y      = round(y_rows)
    y      = clamp(y, min, max).to(dst_type)

fp16/bf16 输入升 fp32 计算（对齐 kernel fp32 累加器）；无单一 torch API
对应，用 torch 原生小算子链式拼接作独立参考实现。

group_index 输入契约化（customize_inputs）：TTK 默认对整型输入按 data_range
无序随机生成，而 kernel 要求 group_index 单调非递减、值域 [0, S] 且末位为
S（S 为 x 首维行数，见 nn 仓 ST executor 的校验），未定制时非递减校验必挂。
参照 nn 仓精度脚本（situ_glu_group 系列 golden 的 _fill_group_index）：将 S
行按组数均分（余数并入最后一组）后写前缀和 —— 天然升序、值域 [0, S]、
gi[-1] = S，且 n <= S 时每组非空，全部 scale 行均被覆盖。

int32 输出（dst_type=3，仅 aclnn 通路）：按 int4 量化([-8,7])后 8 值拼 1 个
int32（小端 nibble：int32[j] = Σ_{i<8} (v[8j+i] & 0xF) << 4i，负值为补码
nibble），y 尾维 = x 尾维 / 8，x 尾维须被 8 整除；对齐 aclnn 侧
Int42Int32PackedTensor 的 int4 内存重解释语义。

int32 输出的比对（pre_compare）：TTK 的 quant 标准只接受 int4/int8/uint8
输出，int32 输出固定走 binary_equal。aclnn 通路用 pre_compare 先把 int32 解包
成 int4，将相差不超过 1 的位置视为一致，再交给默认比对，使判定尺度与
dst_type=29 一致（见 _int32_packed_int4_pre_compare）。
"""

import numpy as np
import torch

__spec__ = {
    "group_quant": "GroupQuantTestSpec",
    "aclnnGroupQuant": "AclnnGroupQuantSpec",
    "torch_npu.npu_group_quant": "TorchGroupQuantSpec",
}


def _to_torch(arr):
    """numpy -> torch，bf16 经 uint16 位桥保真。"""
    arr = np.ascontiguousarray(arr)
    if arr.dtype.name == "bfloat16":
        return torch.from_numpy(arr.view(np.uint16)).view(torch.bfloat16)
    return torch.from_numpy(arr)


def _pack_int4_as_int32(y4):
    """8 个 int4 逻辑值按小端序拼成 1 个 int32（aclnn dst_type=3 出参语义）。

    对齐 aclnnGroupQuant 的 Int42Int32PackedTensor：kernel 按 int4 写出
    (S, H)，该内存直接重解释为 int32 (S, H/8)，即
    int32[j] = Σ_{i<8} (v[8j+i] & 0xF) << 4i，负值为 nibble 补码
    （-8 → 0x8，-1 → 0xF）。第 8 个 nibble 可使值为负，先在 int64 域累加
    再转 int32 避免中途溢出。
    """
    h = y4.shape[-1]
    nib = (y4.to(torch.int64) & 0xF).reshape(-1, 8)
    weights = torch.tensor(
        [16**i for i in range(8)], dtype=torch.int64, device=nib.device
    )
    packed = (nib * weights).sum(dim=-1).to(torch.int32)
    return packed.reshape(tuple(y4.shape[:-1]) + (h // 8,))


def _compute_torch(x_c, scale_c, group_index, offset_c, dst_type):
    """torch.Tensor 入参计算，返回 torch.Tensor。

    x_c / scale_c / offset_c 已完成 dtype 升精度（fp16/bf16 → fp32）。
    """
    dim_h = x_c.shape[1]
    dim_e = scale_c.shape[0]
    if dst_type == 29:
        assert dim_h % 2 == 0, (
            "For output y, if datatype is int4, dim of last axis should be even number"
        )
    if dst_type == 3:
        assert dim_h % 8 == 0, (
            "For output y, if datatype is int32, dim of last axis should be multiples of 8"
        )
    assert dim_e > 0, "the first dim of scale shape should be greater than 0"

    y_parts = []
    for row_scale in range(dim_e):
        x_start_row = 0 if row_scale == 0 else int(group_index[row_scale - 1])
        x_end_row = int(group_index[row_scale])
        if x_start_row < x_end_row:
            y_rows = x_c[x_start_row:x_end_row] * scale_c[row_scale]
            if offset_c is not None and offset_c.numel() > 0:
                y_rows = y_rows + offset_c
            y_parts.append(y_rows)
    if y_parts:
        y_acc = torch.cat(y_parts, dim=0)
    else:
        y_acc = torch.empty((0, dim_h), dtype=x_c.dtype, device=x_c.device)
    y_round = torch.round(y_acc)

    if dst_type == 2:
        return torch.clamp(y_round, -128, 127).to(torch.int8)
    elif dst_type == 29:
        return torch.clamp(y_round, -8, 7).to(torch.int8)
    elif dst_type == 3:
        return _pack_int4_as_int32(torch.clamp(y_round, -8, 7).to(torch.int8))
    raise ValueError("attr dst_type only support 2(int8), 3(int32) or 29(int4)")


def _resolve_calc_dtype(t):
    return torch.float32 if t.dtype in (torch.float16, torch.bfloat16) else t.dtype


def _fill_group_index(x, group_index):
    """group_index 定制生成：升序、值域 [0, S]、gi[-1] = S（S = x 首维行数）。

    参照 nn 仓精度脚本（situ_glu_group 系列的 _fill_group_index）：S 行按组数
    均分（余数并入最后一组）后取前缀和，结果即 kernel 要求的组边界（组 i 覆盖
    行 [gi[i-1], gi[i])）。升序 / 值域 / 末位约束天然满足，且 n <= S 时每组
    非空，全部 scale 行均被覆盖。

    入参可为 torch.Tensor（aclnn 通路）或 numpy.ndarray（kernel / geir 通路，
    可能为非连续视图），均原地写回；返回修补后的 group_index。
    group_index 为广播视图时（多个元素共用同一存储位置），无法写入各不相同
    的组边界，此时不改写，保留 TTK 生成的值。
    """
    if group_index is None or x is None:
        return group_index
    s = int(x.shape[0])
    if hasattr(group_index, "detach"):  # torch.Tensor
        n = group_index.numel()
        if n == 0:
            return group_index
        if any(
            size > 1 and stride == 0
            for size, stride in zip(group_index.shape, group_index.stride())
        ):
            return group_index
        base = s // n
        counts = [base] * n
        counts[-1] += s - base * n
        ends = torch.cumsum(torch.tensor(counts, dtype=group_index.dtype), dim=0)
        group_index.copy_(ends.reshape(group_index.shape))
        return group_index
    arr = np.asarray(group_index)
    n = arr.size
    if n == 0:
        return group_index
    if any(size > 1 and stride == 0 for size, stride in zip(arr.shape, arr.strides)):
        return group_index
    base = s // n
    counts = [base] * n
    counts[-1] += s - base * n
    arr[...] = np.cumsum(counts, dtype=np.int64).astype(arr.dtype).reshape(arr.shape)
    return arr


def _require_ml_dtypes():
    """dst_type=29 的输出用 ml_dtypes.int4 表示；缺少该依赖时直接报错，不做静默降级。"""
    try:
        import ml_dtypes
    except ImportError as exc:
        raise ImportError(
            "group_quant golden 需要 ml_dtypes 才能表示 int4 输出，请先安装 ml-dtypes"
        ) from exc
    return ml_dtypes


def _compute(x, scale, group_index, offset, dst_type):
    """Kernel/GEIR 流程：numpy 入参转 torch 计算，返回 numpy list。"""
    try:
        x_t = _to_torch(x)
        calc_dtype = _resolve_calc_dtype(x_t)

        x_c = x_t.to(calc_dtype)
        scale_c = _to_torch(scale).to(calc_dtype)
        offset_c = _to_torch(offset).to(calc_dtype) if offset is not None else None

        result_t = _compute_torch(x_c, scale_c, group_index, offset_c, dst_type)
        out = result_t.numpy()
        if dst_type == 29:
            ml_dtypes = _require_ml_dtypes()
            return [np.clip(out, -8, 7).astype(np.int8).astype(ml_dtypes.int4)]
        return [out]
    except Exception as exc:
        raise RuntimeError(f"group_quant golden compute failed: {exc!r}") from exc


def group_quant_golden(x, scale, group_index, offset=None, **kwargs):
    dst_type = kwargs.get("dst_type", 2)
    return _compute(x, scale, group_index, offset, dst_type)


def group_quant_customize_inputs(x, scale, group_index, offset=None, **kwargs):
    """TTK 输入修补钩子（kernel / geir 通路，numpy.ndarray 入参）。

    group_index 契约化重生成（升序、值域 [0, S]、gi[-1] = S），其余输入原样
    透传；返回值被框架消费，元组长度须与输入个数一致。
    """
    return (x, scale, _fill_group_index(x, group_index), offset)


class _TorchGroupQuant:
    """竞品 API 隔离入口（cross_check 子进程调用，与被测 kernel 隔离）。

    所有通路下 third_party 均收到 torch.Tensor（Kernel/GEIR 由框架将
    numpy 转 torch 后调用），不升精度改由 _compute_torch 内部统一处理。
    """

    def __call__(self, x, scale, groupIndex, offsetOptional=None, **kwargs):
        dst_type = kwargs.get("dst_type", kwargs.get("dstType", 2))
        x = _ensure_torch(x)
        scale = _ensure_torch(scale)
        offsetOptional = _ensure_torch(offsetOptional)
        calc_dtype = _resolve_calc_dtype(x)
        x_c = x.to(calc_dtype)
        scale_c = scale.to(calc_dtype)
        offset_c = (
            offsetOptional.to(calc_dtype)
            if offsetOptional is not None and offsetOptional.numel() > 0
            else None
        )
        result = _compute_torch(x_c, scale_c, groupIndex, offset_c, dst_type)
        if dst_type == 29:
            result_np = result.detach().cpu().numpy()
            vals = np.clip(result_np, -8, 7).astype(np.int8) & 0xF
            flat = vals.flatten()
            packed = (
                flat[0::2].astype(np.uint8) | (flat[1::2].astype(np.uint8) << 4)
            ).astype(np.int8)
            n_packed = len(packed)
            total_bytes = result_np.size
            out = np.zeros(total_bytes, dtype=np.uint8)
            out[:n_packed] = packed
            return [out.reshape(result_np.shape)]
        return [result]


def _ensure_torch(t):
    """numpy -> torch（TTK 可能在 int4 输出场景传入 numpy.ndarray）"""
    if t is not None and isinstance(t, np.ndarray):
        arr = np.ascontiguousarray(t)
        if arr.dtype.name == "bfloat16":
            return torch.from_numpy(arr.view(np.uint16)).view(torch.bfloat16)
        return torch.from_numpy(arr)
    return t


def aclnn_group_quant_golden(
    x, scale, groupIndex, offsetOptional=None, dstType=None, y=None, **kwargs
):
    """ACLNN 流程：torch.Tensor 入参，直接 torch 计算。"""
    dst_type = (
        dstType
        if dstType is not None
        else kwargs.get("dst_type", kwargs.get("dstType", 2))
    )
    x = _ensure_torch(x)
    scale = _ensure_torch(scale)
    offsetOptional = _ensure_torch(offsetOptional)
    calc_dtype = _resolve_calc_dtype(x)
    x_c = x.to(calc_dtype)
    scale_c = scale.to(calc_dtype)
    offset_c = (
        offsetOptional.to(calc_dtype)
        if offsetOptional is not None and offsetOptional.numel() > 0
        else None
    )
    result = _compute_torch(x_c, scale_c, groupIndex, offset_c, dst_type)
    if dst_type == 29:
        ml_dtypes = _require_ml_dtypes()
        result_np = result.detach().cpu().numpy()
        return [np.clip(result_np, -8, 7).astype(np.int8).astype(ml_dtypes.int4)]
    if y is not None and hasattr(y, "copy_"):
        y.copy_(result)
        return [y]
    return [result]


class GroupQuantTestSpec:
    """Kernel / GEIR 流程 — golden 收到 numpy.ndarray。"""

    golden = staticmethod(group_quant_golden)
    customize_inputs = staticmethod(group_quant_customize_inputs)
    third_party = {"torch": _TorchGroupQuant}
    tolerance = {
        "int8": {"standard": "quant"},
        "int4": {"standard": "quant"},
    }


def aclnn_group_quant_customize_inputs(
    x, scale, groupIndex, offsetOptional=None, dstType=None, y=None, **kwargs
):
    """TTK 输入修补钩子（aclnn 通路，torch.Tensor 入参，参数序与 aclnn 头一致）。"""
    _fill_group_index(x, groupIndex)
    return None


def _unpack_int4_words(words):
    """int32 打包的 int4（每个字 8 个值，低 nibble 在前）-> 形状 [..., 8] 的带符号 int8。"""
    raw = np.asarray(words).astype(np.uint32)
    nibbles = np.stack([(raw >> s) & 0xF for s in range(0, 32, 4)], axis=-1)
    signed = nibbles.astype(np.int8)
    return np.where(nibbles >= 8, signed - 16, signed).astype(np.int8)


def _int32_packed_int4_pre_compare(*arrays):
    """dstType=3 输出（int32 打包的 int4）的比对前处理：解包后按 1 LSB 容差比对。

    处理逻辑：
    1. 入参顺序为 NPU 输出在前、golden 在后，两部分长度相同。
    2. 只处理 NPU 输出与 golden 都是 int32 的输出槽（即 dstType=3）；int8 /
       int4 的输出槽原样返回，继续由 tolerance 中声明的 quant 标准判定。
    3. 对 int32 输出槽，把每个 int32 字按低 nibble 在前的顺序拆成 8 个带符号
       int4，NPU 输出和 golden 各拆一份。
    4. 拆开后逐个位置比较：相差不超过 1 的位置，把 NPU 值替换成 golden 值；
       相差 2 及以上的位置保持不变。
    5. 返回处理后的 [NPU 输出..., golden...]，交给 TTK 的默认比对。int32 输出
       对应的默认标准是 binary_equal，所以全部位置相差不超过 1 时比对通过，
       存在相差 2 及以上的位置时比对失败——与 quant 标准的默认判据
       （逐元素绝对误差 <= 1，ptol=0）一致。

    之所以这样做，是因为 TTK 的 quant 标准只接受 int4 / int8 / uint8 输出，
    dstType=3 的输出 dtype 是 int32，不能在 tolerance 里为它声明 quant；而
    自定义 compare 会接管该算子全部输出的比对，且不能返回 None 交回默认比对，
    无法做到只特殊处理 int32 输出。
    """
    half = len(arrays) // 2
    outputs = list(arrays[:half])
    goldens = list(arrays[half:])
    for idx, (out, gold) in enumerate(zip(outputs, goldens)):
        if out is None or gold is None:
            continue
        if np.asarray(out).dtype != np.int32 or np.asarray(gold).dtype != np.int32:
            continue
        unpacked_out = _unpack_int4_words(out)
        unpacked_gold = _unpack_int4_words(gold)
        if unpacked_out.shape != unpacked_gold.shape:
            continue
        diff = np.abs(unpacked_out.astype(np.int16) - unpacked_gold.astype(np.int16))
        outputs[idx] = np.where(diff <= 1, unpacked_gold, unpacked_out)
        goldens[idx] = unpacked_gold
    return outputs + goldens


class AclnnGroupQuantSpec:
    """ACLNN 流程 — golden / third_party 均收到 torch.Tensor。

    参数名和顺序与 aclnnGroupQuantGetWorkspaceSize 一致（不含
    workspaceSize 和 executor）。
    """

    golden = staticmethod(aclnn_group_quant_golden)
    customize_inputs = staticmethod(aclnn_group_quant_customize_inputs)
    pre_compare = staticmethod(_int32_packed_int4_pre_compare)
    third_party = {"torch": _TorchGroupQuant}
    tolerance = {
        "int8": {"standard": "quant"},
        "int4": {"standard": "quant"},
    }


def _resolve_torch_dst_type(dst_dtype):
    if dst_dtype is None:
        return 2
    if isinstance(dst_dtype, int):
        return dst_dtype
    s = str(dst_dtype).lower()
    if "int32" in s:
        return 3
    if "quint4" in s or "int4" in s:
        return 29
    return 2


def torch_group_quant_customize_inputs(
    x, scale, group_index, offset=None, dst_dtype=None, **kwargs
):
    _fill_group_index(x, group_index)
    return None


def torch_group_quant_golden(
    x, scale, group_index, offset=None, dst_dtype=None, **kwargs
):
    dst_type = _resolve_torch_dst_type(dst_dtype)
    return aclnn_group_quant_golden(
        x, scale, group_index, offsetOptional=offset, dstType=dst_type, **kwargs
    )


class TorchGroupQuantSpec:
    """E2E 通路 — torch_npu.npu_group_quant(x, scale, group_index, *, offset=None, dst_dtype=None)。"""

    golden = staticmethod(torch_group_quant_golden)
    customize_inputs = staticmethod(torch_group_quant_customize_inputs)
    pre_compare = staticmethod(_int32_packed_int4_pre_compare)
    tolerance = {
        "int8": {"standard": "quant"},
        "int4": {"standard": "quant"},
    }
