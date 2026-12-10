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
"""ACLNN-level golden for TransposeQuantBatchMatMul.

Delegates core computation to ``tqbmm_kernel_golden.TransposeQuantBatchMatMulTestSpec``.
Handles torch -> numpy conversion, FRACTAL_NZ -> ND conversion for the WeightNz
variant, aclnn camelCase parameter mapping and output dtype inference.

Quantization semantics (MXFP8 layout, e8m0 NaN passthrough, uint64 decode)
all live in the kernel-level golden - no input data is regenerated here so
that the golden always consumes exactly what the NPU received.
"""

import os
import sys

import numpy as np


sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "../../../common/tests/st/arch35")
)

import matmul_golden_util as _util
import tqbmm_kernel_golden as _kernel

# FRACTAL_NZ storage 行宽约定（v003 C2，按 dtype 分流）：
# - 1 字节 dtype（hifloat8/e4m3 等）：n0=32 值 = 32 字节/行（元素级与字节级约定重合）
# - fp4x2（float4_e2m1 拼包，ACL 40）：op 立方按字节级约定消费，块行 32 字节
#   = 64 个 fp4 值（n0=64 值单位）；CSV storage 值单位 (B, K_b/32, N/16, 16, 64)
_NZ_ROW_ELEMS_1BYTE = 32
_NZ_ROW_ELEMS_FP4X2 = 64


def _is_full_storage_buffer(buf, storage_total, dtype):
    """base 链节点是否为覆盖整个 NZ storage 的目标缓冲（逐条件短路，顺序即判定序）。"""
    if not isinstance(buf, np.ndarray):
        return False
    if buf.size != storage_total:
        return False
    if buf.dtype != dtype:
        return False
    return bool(buf.flags["C_CONTIGUOUS"])


def _recover_linear_storage(x2, storage_total):
    """从 TTK 的 as_strided 线性 view 沿 base 链还原覆盖整个 NZ storage 的连续缓冲。

    aclnn 模式下非 torch 原生 dtype 的输入是 make_storage_view 产出的 C 连续
    线性 view（非对齐场景仅覆盖 storage 前缀）；块序还原需要完整 storage。
    base 链上第一个元素数恰为 storage_total 且 C 连续的 ndarray 即目标缓冲
    （对齐场景即 view 本身，非对齐场景为 ravel 后的 storage）。找不到可确证
    的缓冲时报错，不静默按错误排布计算 golden。
    """
    buf = x2
    while buf is not None:
        if _is_full_storage_buffer(buf, storage_total, x2.dtype):
            return buf.reshape(-1)
        buf = getattr(buf, "base", None)
    raise ValueError(
        "cannot recover the full FRACTAL_NZ storage from the numpy view: "
        f"view shape={tuple(x2.shape)}, expected storage elements={storage_total}"
    )


def _packed_nz_storage_to_nd(x2, n0=_NZ_ROW_ELEMS_FP4X2):
    """numpy 载体的 FRACTAL_NZ storage → 逻辑 ND 块解码，服务 fp4 与 hifp8 两条路径。

    TTK 对非 torch 原生 dtype（float4_e2m1 / hifloat8）生成 C 连续线性 view 覆盖
    op 立方消费的 NZ 块布局 storage。golden 须把线性元素还原为
    (batch, K/n0, N/16, 16, n0) 块布局后按 nd_to_nz 逆变换解码并裁剪零填充。
    n0 按 dtype 分流（v003 C2）：
    - fp4x2（float4_e2m1，DEFECT-001 修复）：按字节级约定，块行 32 字节 = 64 个
      fp4 值，n0=64；storage 形如 (B, K_bytes/32, N/16, 16 行[N], 32 字节)，
      pack_4bits 线性打包保序、相邻 K 值成对。
    - hifloat8：1 字节 dtype，元素级与字节级约定重合，n0=32（32 字节/行 =
      32 值/行）。torch 原生 dtype（fp8 等）不经过本函数，由共享 util 的
      torch 路径处理。
    不可确证恢复或超容量时显式 ValueError，不静默错算 golden。
    """
    view_shape = tuple(x2.shape)
    if len(view_shape) < 2:
        raise ValueError(f"FRACTAL_NZ decode expects >= 2D view, got {view_shape}")
    batch = view_shape[:-2]
    m, n = view_shape[-2:]
    m1 = (m + 15) // 16
    n1 = (n + n0 - 1) // n0
    storage_shape = batch + (n1, m1, 16, n0)
    storage_total = m1 * 16 * n1 * n0 * (int(np.prod(batch)) if batch else 1)
    if x2.size > storage_total:
        raise ValueError(
            f"view size {x2.size} exceeds NZ capacity {storage_total} "
            f"(view shape={view_shape}, n0={n0})"
        )
    flat = _recover_linear_storage(x2, storage_total)
    arr = flat.reshape(storage_shape)
    return _util.nz_to_nd(arr, view_shape)


def _nz_input_to_nd(x2, tensor_formats, tensor_idx=1, n0=_NZ_ROW_ELEMS_1BYTE):
    """x2 FRACTAL_NZ → ND 统一入口：torch 张量走共享 util，numpy 载体按 dtype 分流。

    n0 按 dtype 分流（v003 C2，R-004-002）：fp4x2 numpy 载体走字节级解码
    n0=64 值（32 字节/行，op 立方消费约定——DEFECT-001 修复）；n0 形参仅作
    1 字节/torch 委托分支的约定（=32，元素级与字节级约定重合，历史口径不
    变）。hifloat8 的 numpy 载体同法走 n0=32 块解码（见 is_hifp8_nz_carrier）。
    """
    if isinstance(x2, np.ndarray):
        fmt = tensor_formats[tensor_idx] if len(tensor_formats) > tensor_idx else None
        dtype_str = _util.dtype_to_str(x2.dtype)
        is_fp4_nz_carrier = fmt == "FRACTAL_NZ" and dtype_str == "float4_e2m1"
        if is_fp4_nz_carrier:
            return _packed_nz_storage_to_nd(x2, n0=_NZ_ROW_ELEMS_FP4X2)
        # hifloat8：aclnn 通路 x2 是 NZ storage 上的 numpy view，与 fp4 同法
        # 走块解码；1 字节 dtype 元素级与字节级约定重合，n0=32。
        is_hifp8_nz_carrier = fmt == "FRACTAL_NZ" and dtype_str == "hifloat8"
        if is_hifp8_nz_carrier:
            return _packed_nz_storage_to_nd(x2, n0=_NZ_ROW_ELEMS_1BYTE)
        return x2
    return _util.nz_input_to_nd(x2, tensor_formats, tensor_idx, n0=n0)


class AclnnTransposeQuantBatchMatMulTestSpec:
    compare = _util.isclose_compare

    @staticmethod
    def golden(
        x1,
        x2,
        bias=None,
        x1Scale=None,
        x2Scale=None,
        dtype=0,
        groupSize=0,
        permX1=None,
        permX2=None,
        permY=None,
        batchSplitFactor=1,
        out=None,
        **kwargs,
    ):
        x2_nd = _nz_input_to_nd(x2, kwargs.get("tensor_formats", ()), 1, n0=32)
        x1_np, x2_np, bias_np, s1_np, s2_np = _util.to_numpy(
            x1, x2_nd, bias, x1Scale, x2Scale
        )

        out_dtype = _util.dtype_to_str(out)

        perm_x1 = tuple(permX1) if permX1 is not None else (1, 0, 2)
        perm_x2 = tuple(permX2) if permX2 is not None else (0, 1, 2)
        perm_y = tuple(permY) if permY is not None else (1, 0, 2)

        temp_kwargs = dict(kwargs)
        if out_dtype:
            temp_kwargs["output_dtypes"] = [out_dtype]

        return _kernel.TransposeQuantBatchMatMulTestSpec.golden(
            x1_np,
            x2_np,
            bias_np,
            s1_np,
            s2_np,
            dtype=dtype,
            group_size=groupSize,
            perm_x1=perm_x1,
            perm_x2=perm_x2,
            perm_y=perm_y,
            batch_split_factor=batchSplitFactor,
            **temp_kwargs,
        )


class AclnnTransposeQuantBatchMatMulWeightNzTestSpec:
    compare = _util.isclose_compare

    @staticmethod
    def customize_inputs(
        x1,
        x2,
        bias=None,
        x1Scale=None,
        x2Scale=None,
        dtype=0,
        groupSize=0,
        permX1=None,
        permX2=None,
        permY=None,
        batchSplitFactor=1,
        out=None,
        **kwargs,
    ):
        """aclnn 输入定制：NZ x2 规范化（in-place 覆写 storage，框架不捕获返回值）。"""
        _util.prepare_nz_input(x2, kwargs.get("tensor_formats", ()), 1, n0=32)

    @staticmethod
    def golden(
        x1,
        x2,
        bias=None,
        x1Scale=None,
        x2Scale=None,
        dtype=0,
        groupSize=0,
        permX1=None,
        permX2=None,
        permY=None,
        batchSplitFactor=1,
        out=None,
        **kwargs,
    ):
        return AclnnTransposeQuantBatchMatMulTestSpec.golden(
            x1,
            x2,
            bias=bias,
            x1Scale=x1Scale,
            x2Scale=x2Scale,
            dtype=dtype,
            groupSize=groupSize,
            permX1=permX1,
            permX2=permX2,
            permY=permY,
            batchSplitFactor=batchSplitFactor,
            out=out,
            **kwargs,
        )


__spec__ = {
    "aclnnTransposeQuantBatchMatMul": "AclnnTransposeQuantBatchMatMulTestSpec",
    "aclnnTransposeQuantBatchMatMulWeightNz": "AclnnTransposeQuantBatchMatMulWeightNzTestSpec",
}
