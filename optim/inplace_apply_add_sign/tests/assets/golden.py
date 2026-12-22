#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------
"""InplaceApplyAddSign golden — 乘加融合(单次舍入)参考模型。

公式:
    m_out   = beta * m + (1 - beta) * grad
    var_out = var - lr * (alpha + sign_decay * sign(grad) * sign(m_out)) * grad

参考实现(oracle): 数学定义的逐位模型, 纯 numpy + Python 精确有理数, 不读取被测
kernel 的输出, 不依赖宿主 FMA / float64 双重舍入 / 任何三方框架。

舍入结构(float32 域; float16 / bfloat16 输入先精确提升到 float32, 结果按 RNE 回舍入):
    omb     = fl32(1 - beta)
    g_term  = fl32(omb * grad)                   # 梯度项先独立舍入
    m_out   = fma32(beta, m, g_term)             # beta*m 与梯度项相加只舍入一次
    u       = fl32(alpha + sign_decay * sign(grad) * sign(m_out))
    var_out = fma32(fl32(-lr * u), grad, var)    # 先舍入 lr*u, 再乘 grad 并入 var, 只舍入一次

其中 fl32(x) 是 x 的最近偶数舍入 float32 值; fma32(a, b, c) 是 a*b + c 的正确舍入
(IEEE 754 fusedMultiplyAdd, 仅一次舍入) float32 值。

为什么用 binary_equal: 乘加融合修复针对的是相消点(|var_out| 或 |m_out| 接近 0)处的末位
误差, 差异量级远小于混合容差; 只有与"单次舍入"模型逐位比较, 才能判定 kernel 是否仍为
融合乘加(退回"两个乘积各自舍入再相加 / 相减"时相消点用例 FAIL)。
"""

from fractions import Fraction

import numpy as np


# TestSpec 注册表: 查找名 → 类名
__spec__ = {
    "inplace_apply_add_sign": "InplaceApplyAddSignSpec",
    "InplaceApplyAddSign": "InplaceApplyAddSignSpec",  # GE 类型名变体
}

_F32 = np.float32
_TWO = Fraction(2)
_BF16 = "bfloat16"


# ============================================================================
# fma32: a*b + c 的正确舍入 float32 结果(精确有理数计算, 单次舍入)
# ============================================================================


def _floor_log2(mag):
    """e 使 2^e <= mag < 2^(e+1)(mag 为正 Fraction)。"""
    e = mag.numerator.bit_length() - mag.denominator.bit_length()
    if mag < _TWO**e:
        e -= 1
    elif mag >= _TWO ** (e + 1):
        e += 1
    return e


def _round_int(q):
    """非负 Fraction → 最近偶数舍入的整数。"""
    n = q.numerator // q.denominator
    twice = 2 * (q - n)
    if twice > 1 or (twice == 1 and (n & 1)):
        n += 1
    return n


def round_fraction_to_f32(v):
    """精确值 v(Fraction)→ 最近偶数舍入的 float32(含次正规与溢出为 Inf)。"""
    if v == 0:
        return _F32(0.0)
    negative = v < 0
    mag = -v if negative else v
    exponent = _floor_log2(mag)
    if exponent < -126:
        # 次正规域: 固定量子 2^-149; 进位到 2^23 时恰为最小正规数(指数域 1、尾数 0)
        bits = _round_int(mag * (_TWO**149))
    else:
        n = _round_int(mag / (_TWO ** (exponent - 23)))  # n ∈ [2^23, 2^24]
        if n == 1 << 24:
            n >>= 1
            exponent += 1
        if exponent > 127:
            return _F32("-inf" if negative else "inf")
        bits = ((exponent + 127) << 23) | (n - (1 << 23))
    if negative:
        bits |= 1 << 31
    return np.array(bits, dtype=np.uint32).view(_F32)[()]


def fma32(a, b, c):
    """逐元素 fl32(a*b + c), 正确舍入(单次舍入)。a / b / c 为同形状 float32 数组或标量。"""
    a = np.asarray(a, dtype=_F32)
    b = np.asarray(b, dtype=_F32)
    c = np.asarray(c, dtype=_F32)
    shape = np.broadcast(a, b, c).shape
    a1, b1, c1 = (np.broadcast_to(x, shape).reshape(-1).tolist() for x in (a, b, c))
    out = np.empty(len(a1), dtype=_F32)
    for i, (x, y, z) in enumerate(zip(a1, b1, c1)):
        if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(z)):
            raise ValueError(
                f"fma32: 非有限输入 a={x!r} b={y!r} c={z!r}(用例应全部有限)"
            )
        out[i] = round_fraction_to_f32(Fraction(x) * Fraction(y) + Fraction(z))
    return out.reshape(shape)


# ============================================================================
# 输入提升 / 结果回舍入
# ============================================================================


def to_f32(x):
    """float32 / float16 / bfloat16 数组 → 精确的 float32 数组。"""
    arr = np.asarray(x)
    name = arr.dtype.name
    if name == "float32":
        return np.ascontiguousarray(arr, dtype=_F32)
    if name == "float16":
        return arr.astype(_F32)
    if name == _BF16:
        # bf16 的高 16 位即 fp32 位型(按位展宽, 不借道 float 运算)
        bits = np.ascontiguousarray(arr).reshape(-1).view(np.uint16).astype(
            np.uint32
        ) << np.uint32(16)
        return bits.view(_F32).reshape(arr.shape)
    raise TypeError(f"不支持的输入 dtype: {arr.dtype!r}")


def scalar_f32(x):
    """标量输入(shape () 或 (1,) 的数组)→ float32 标量。"""
    return _F32(to_f32(np.asarray(x)).reshape(-1)[0])


def round_to_f16(x):
    """float32 → float16(最近偶数舍入)。"""
    return np.asarray(x, dtype=_F32).astype(np.float16)


def round_to_bf16(x):
    """float32 → bfloat16(对高 16 位做最近偶数舍入, 按位构造, 不经 float64)。"""
    import ml_dtypes  # noqa: PLC0415 - 仅 bf16 用例需要

    u = np.ascontiguousarray(x, dtype=_F32).reshape(-1).view(np.uint32)
    rounded = (
        u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    ) >> np.uint32(16)
    return rounded.astype(np.uint16).view(ml_dtypes.bfloat16).reshape(np.shape(x))


def _require_finite(name, arr):
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"golden 要求输入/中间量全部有限, {name} 含非有限值")


# ============================================================================
# 单次舍入模型
# ============================================================================


def model_single_rounding_f32(var, m, grad, lr, alpha, sign_decay, beta):
    """fp32 域单次舍入模型, 返回 (var_out, m_out) 两个 float32 数组。"""
    for name, arr in (("var", var), ("m", m), ("grad", grad)):
        _require_finite(name, arr)
    omb = _F32(1.0) - beta  # fl32(1 - beta)
    g_term = np.multiply(omb, grad, dtype=_F32)  # fl32((1 - beta) * grad)
    beta_vec = np.full(m.shape, beta, dtype=_F32)
    m_out = fma32(beta_vec, m, g_term)  # fl32(beta * m + g_term), 单次舍入
    sign_term = np.multiply(np.sign(grad), np.sign(m_out), dtype=_F32)  # 精确: ±1 或 0
    scaled = np.multiply(sign_term, sign_decay, dtype=_F32)  # 精确: ±sign_decay 或 0
    u = np.add(
        scaled, alpha, dtype=_F32
    )  # fl32(alpha + sign_decay * sign(grad) * sign(m_out))
    coeff = np.multiply(u, _F32(-lr), dtype=_F32)  # fl32(-lr * u)
    var_out = fma32(coeff, grad, var)  # fl32(fl32(-lr*u) * grad + var), 单次舍入
    _require_finite("m_out", m_out)
    _require_finite("var_out", var_out)
    return var_out, m_out


def _flatten(values):
    if values is None:
        return []
    if isinstance(values, (str, bytes)) or not hasattr(values, "__iter__"):
        return [values]
    out = []
    for item in values:
        out.extend(_flatten(item))
    return out


def _inplace_apply_add_sign_golden(var, m, lr, alpha, sign_decay, beta, grad, **kwargs):
    """InplaceApplyAddSign golden。

    kernel/geir 模式: args = (var, m, lr, alpha, sign_decay, beta, grad), 7 个 numpy
    数组按位置传入; lr / alpha / sign_decay / beta 为 rank=0 或 (1,) 的标量张量,
    按用例 dtype 取值后精确提升到 fp32(kernel 的标量计算同样在 fp32 域)。

    Returns:
        list of 2 numpy arrays: [var_out, m_out](与输出 dtype 同精度, RNE 回舍入)
    """
    var32, m32, grad32 = to_f32(var), to_f32(m), to_f32(grad)
    lr32, alpha32, sd32, beta32 = (scalar_f32(x) for x in (lr, alpha, sign_decay, beta))
    var_out, m_out = model_single_rounding_f32(
        var32, m32, grad32, lr32, alpha32, sd32, beta32
    )

    declared = [str(d) for d in _flatten(kwargs.get("output_dtypes"))]
    fallback = np.asarray(var).dtype.name
    out_dtypes = (declared + [fallback, fallback])[:2]
    cast = {
        "float32": lambda x: np.asarray(x, dtype=_F32),
        "float16": round_to_f16,
        _BF16: round_to_bf16,
    }
    return [cast[out_dtypes[0]](var_out), cast[out_dtypes[1]](m_out)]


class InplaceApplyAddSignSpec:
    """算子原生参数序(var, m, lr, alpha, sign_decay, beta, grad)的测试规范。

    三种输出 dtype 均声明 binary_equal: 与单次舍入模型逐位比较。
    """

    golden = staticmethod(_inplace_apply_add_sign_golden)
    tolerance = {
        dtype: {"standard": "binary_equal"} for dtype in ("float32", "float16", _BF16)
    }
