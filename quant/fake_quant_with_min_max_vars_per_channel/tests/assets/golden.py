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

"""TTK 多通路 golden + third_party for fake_quant_with_min_max_vars_per_channel.

两条通路（geir/kernel + tf E2E）各含独立 golden + third_party + tolerance。
本算子 CMakeLists 标注 ACLNNTYPE aclnn_exclude（无 aclnn API），故无 aclnn 通路。

与 per-tensor 版（fake_quant_with_min_max_vars）的区别：
  - min/max 是 1-D tensor（长度 = channel 数 C），每通道独立 Nudge。
  - 公式多了 +nudgedMin[c] 偏移（DESIGN §5: out = floored*scale[c] + nudged_min[c]）。

实现与算子 kernel（op_kernel/arch35）计算链逐行对齐：

  Nudge:  scale = (max - min) / (qMax - qMin)   [fp32 单步除法]
          inv_scale = (qMax - qMin) / (max - min)
          zp = qMin - min / scale（除法，非乘 inv_scale）
          nudged_zp = clamp(round_half_away(zp), qMin, qMax)
  退化:   0 <= scale < FLT_MIN_NORMAL(≈1.17549435e-38) 即退化通道，输出全零
          （min==max 时 scale 必为 0；次正规区 0<scale<FLT_MIN 存在设备侧 FTZ
          与参考侧次正规运算分歧及倒数上溢，统一并入退化——与 kernel keep
          判定一致）。负 scale（min>max 反向区间，README 不支持域）不判退化。
  主公式: out = floor((clamped - nudgedMin) * inv_scale + 0.5) * scale + nudgedMin
  clamp:  clamped = max(min(x, nudgedMax), nudgedMin) —— 先 Min 后 Max，
          与 kernel 的 Min/Max 指令链及 TF 竞品一致：min>max 的反向通道
          （README 列为不支持）三条实现一致回退到 nudgedMin，避免域外
          输入产生虚假精度分歧（torch.clamp 反向时取 max_bound 会与
          kernel/TF 相反）。
  NaN:    x 为 NaN 时经 min/max 传播，y 为 NaN（README 功能说明）；
          min==max!=0 相等通道输出 NaN（对齐 TF oracle 的 0×inf 语义，
          显式注入以防退化清零链吞掉 NaN）；退化通道的 NaN 车道同样保持
          NaN（NaN*0 = NaN）。
  精度:   统一 float32 计算（含 TTK Promote 升精度输入）——golden 镜像 kernel
          的 fp32 舍入链，升 fp64 会在 zp 半整数边界翻转 1 个量化级。

竞品与精度策略：
  - 唯一真实竞品为 TensorFlow ``tf.quantization.fake_quant_with_min_max_vars_per_channel``
    （REQUIREMENTS §3 / DESIGN §10.1 / spec.yaml framework: tensorflow）。
  - TF per-channel API 的 min/max 即为 1-D tensor，与本算子接口一致，third_party 直接调用。
  - DESIGN §6 明确记录精度分歧：元素级量化用 round-half-up（floor(x+0.5)），TF 用
    round-half-away-from-zero；负数 0.5 边界处 1 量化级别偏移。故 golden 用 torch 小算子
    拼接，与 kernel 计算链逐行对齐，不用 TF 作精度 golden。
  - dtype 仅 float32（spec.yaml supported_combinations）。
  - 精度标准: cross_check L1（mare≤5 / mere≤1.5 / rmse≤1.5）。

同步登记（operator-artifacts golden 修复，provenance）：
  同步来源: cann/ops-nn PR #13097（quant/fake_quant_with_min_max_vars_per_channel/
  tests/assets/golden.py，sha256
  d05e1d9a7e17ee529797ddf0541b47052b0926dccf7e7c60ac5926d7bd5e4858）。
  相对本仓原 golden（sha256
  0d8f1f2a0033e0aa7d341bc9571180b91ade3046c6c39611e8e248f270868143）
  的三处语义修复（配套上游 issue cann/ops-nn#7791）：
    1. clamp 序对齐 TF/kernel：torch.clamp(x, n_min, n_max) 改为
       torch.maximum(torch.minimum(x, n_max), n_min)。原版在 min>max 倒置
       通道回退 nudged_max 侧，与 TF oracle（先 cwiseMin(nMax) 后
       cwiseMax(nMin)）及 kernel Min/Max 指令链相反；正常通道两种顺序 bit 一致。
    2. inv_scale fp32 单步除法：分子改 torch.tensor(q_range, dtype=fp32)。
       原版 python 标量除法经 torch reciprocal-mul 两步舍入，与 IEEE fp32
       单步除法差 1 ULP，在 0.5 舍入边界翻转 floor ±1 级。
    3. 相等域 NaN：min==max!=0 通道显式注入 NaN 对齐 TF oracle（原版依赖
       0×inf 自然传播；引入退化清零链后必须显式注入，否则相等通道会被清零；
       min==max==0 退化通道维持清零）。
  同时同步 kernel 全链对齐的防御语义（量程溢出分解、次正规退化与双侧重建），
  并保留本仓 __spec__ 登记面（snake_case/CamelCase/tf-e2e 三键，只增不删）、
  third_party 与 tolerance 配置。
"""

# 注意：torch 必须延迟导入——xpu-server 的 tf 端点（跑 _TfCompetitor）无 torch，
# 模块级 import 会让整个 spec 模块加载失败；torch 仅在 golden 腿（kernel/E2E golden）
# 执行时需要，均在函数内导入。

from typing import Tuple

import numpy as np

__spec__ = {
    # geir / kernel 通路：ttk kernel | GEIR，CSV op_name 查找，golden 收 numpy
    "fake_quant_with_min_max_vars_per_channel": "FakeQuantWithMinMaxVarsPerChannelKernelSpec",
    # GE 类型名变体（CSV op_type / GE OpType，双注册，兼容两种 TTK 查找路径）
    "FakeQuantWithMinMaxVarsPerChannel": "FakeQuantWithMinMaxVarsPerChannelKernelSpec",
    # E2E 通路：ttk e2e，CSV api_name = tf 竞品 API 全路径，golden 收 torch.Tensor
    "tf.quantization.fake_quant_with_min_max_vars_per_channel": "TfFakeQuantWithMinMaxVarsPerChannelSpec",
}

# TTK 外部插件注册：级别 -> {op_name -> 入口函数名}（绝对 import only，勿加相对 import）
# kernel 级双注册：GE 类型名（投影后 CSV）+ 设计接口名（Host 准备的隔离用例）
__golden__ = {
    "kernel": {
        "FakeQuantWithMinMaxVarsPerChannel": "fake_quant_with_min_max_vars_per_channel_golden",
        "fake_quant_with_min_max_vars_per_channel": "fake_quant_with_min_max_vars_per_channel_golden",
    },
    "e2e": {
        "tf.quantization.fake_quant_with_min_max_vars_per_channel": "fake_quant_with_min_max_vars_per_channel_e2e_golden",
    },
}

# fp32 最小正常数：次正规区（0 < |值| < FLT_MIN）按退化处理（与 kernel keep 判定一致）
_FLT_MIN_NORMAL = 1.1754943508222875e-38
# fp32 最大有限数：量程 (max-min) 超过它即溢出为 +inf，启用防溢出分解（与 kernel 2.1b 一致）
_FLT_MAX = 3.4028234663852886e38
# 倒数次正规判定界（P1-01）：scale > 1/FLT_MIN ⟺ 对应倒数落入次正规区（与 kernel 一致）
_INV_SUB_SCALE_BOUND = 8.507059173023462e37


def _as_float_tensor(value):
    """统一按 float32 计算。

    golden 的定位是 kernel fp32 舍入链的逐行镜像（DESIGN §6）；TTK 在
    mix_tolerance 下会以 Promote 升精度（float64 输入）调用 golden，此处
    必须降回 fp32——fp64 下 zp 半整数边界（如 127.5）的舍入方向与 fp32
    kernel 相差 1 个量化级，保留高精度反而引入虚假精度分歧。
    """
    import torch

    if isinstance(value, torch.Tensor):
        return value.float() if value.dtype != torch.float32 else value
    return torch.as_tensor(np.asarray(value), dtype=torch.float32)


def _nudge_per_channel(min_vec, max_vec, num_bits, narrow_range):
    """Per-channel Nudge 预计算（与 kernel 阶段 2 对齐）。

    返回 (nudged_min, nudged_max, scale, inv_scale, keep)，均 shape (C,)；
    keep = 1 为正常通道，0 为退化通道（输出清零）。
    """
    import torch

    q_min = 1.0 if narrow_range else 0.0
    q_max = float(2**num_bits - 1)
    q_range = q_max - q_min
    # 量程溢出判定（P2-01 统一：全链仅此一种判据形式，不经过 (max-min) 溢出点）：
    # max > FLT_MAX + min（min<0 时 = FLT_MAX-|min|，max>它 ⟺ max-min>FLT_MAX）
    overflow = max_vec > (_FLT_MAX + min_vec)
    q_range_t0 = torch.tensor(q_range, dtype=min_vec.dtype)
    scale = torch.where(
        overflow,
        max_vec / q_range_t0 - min_vec / q_range_t0,
        (max_vec - min_vec) / q_range_t0,
    )
    # 退化检测（P1-01 补充：双侧次正规）：|scale| < FLT_MIN_NORMAL 即退化。
    # 正侧涵盖 min==max（scale==0）与正次正规带；负侧涵盖反向区间×次正规量程
    # （min>max 且 |max-min| 次正规：倒数溢出 ∓inf、设备 FTZ 清零，反向回退链
    # 的 int32 转换越界 UB——统一按退化清零，kernel 同步）
    degenerate = (scale < _FLT_MIN_NORMAL) & (scale > -_FLT_MIN_NORMAL)
    keep = (~degenerate).float().to(min_vec.dtype)
    # K1：min==max!=0 相等通道输出 NaN（对齐 TF oracle）
    eq_nan = (min_vec == max_vec) & (min_vec != 0)
    # 避免除零/NaN：退化通道的 min/max 置安全值（结果会被 keep 清零）
    safe_min = torch.where(degenerate, torch.zeros_like(min_vec), min_vec)
    safe_max = torch.where(degenerate, torch.ones_like(max_vec), max_vec)
    # safe 值上以同一判据形式重判（退化通道替换后量程有限，仅正常溢出通道命中）
    ovf2 = safe_max > (_FLT_MAX + safe_min)
    # 注意：q_range 是 python float，q_range/tensor 会先提升到 fp64 再舍入（与设备
    # fp32 单步除法差 1 ULP，在整数边界翻转 floor 一级）——统一改为 fp32 tensor 除法
    q_range_t = torch.tensor(q_range, dtype=min_vec.dtype)
    scale = torch.where(
        ovf2,
        safe_max / q_range_t - safe_min / q_range_t,
        (safe_max - safe_min) / q_range_t,
    )
    inv_scale = torch.where(
        ovf2,
        torch.tensor(1.0, dtype=min_vec.dtype) / scale,
        q_range_t / (safe_max - safe_min),
    )
    zp = q_min - safe_min / scale
    # round-half-away then clamp（kernel 阶段 2.5：clamp(round_half_away(zp), qMin, qMax)）
    rounded_zp = torch.sign(zp) * torch.floor(torch.abs(zp) + 0.5)
    nudged_zp = torch.clamp(rounded_zp, q_min, q_max)
    nudged_min = (q_min - nudged_zp) * scale
    nudged_max = (q_max - nudged_zp) * scale
    # P1-02：仅当计算值越过 ±FLT_MAX（∓inf）时按原 min/max 收边；有限值保持原值
    # （zp 舍入可使有限 nudgedMin 低于 min 达 0.5 步长，无条件收边会平移量化网格）
    nudged_min = torch.where(nudged_min < -_FLT_MAX, safe_min, nudged_min)
    nudged_max = torch.where(nudged_max > _FLT_MAX, safe_max, nudged_max)
    # P1-01：scale > 1/FLT_MIN ⟺ 对应倒数落入次正规区（设备 FTZ 清零），此类通道
    # 改用除法先行并纳入双侧重建（与 kernel maskInvSub/maskRecon 一致）
    inv_sub = scale > _INV_SUB_SCALE_BOUND
    # P1-03：双侧重建分界取索引区间半程 qRange/2
    half = (q_max - q_min) / 2.0
    recon = overflow | inv_sub
    return nudged_min, nudged_max, scale, inv_scale, keep, overflow, recon, half, eq_nan


def _forward(x_t, min_t, max_t, num_bits, narrow_range):
    """公共前向：clamp 链与 kernel Min/Max 指令及 TF 一致（先 Min 后 Max）。"""
    import torch

    C = min_t.shape[-1]
    nudged_min, nudged_max, scale, inv_scale, keep, ovf, recon, half, eq_nan = (
        _nudge_per_channel(min_t, max_t, num_bits, narrow_range)
    )

    # 将 (C,) 广播到 x 的 shape（最后一维对齐 channel）
    broadcast_shape = [1] * (x_t.dim())
    broadcast_shape[-1] = C
    n_min = nudged_min.reshape(broadcast_shape)
    n_max = nudged_max.reshape(broadcast_shape)
    sc = scale.reshape(broadcast_shape)
    inv_sc = inv_scale.reshape(broadcast_shape)
    kp = keep.reshape(broadcast_shape)
    ob = ovf.reshape(broadcast_shape)
    rb = recon.reshape(broadcast_shape)

    # clamp：先 min(x, nudgedMax) 再 max(·, nudgedMin)，与 kernel Min/Max 链及 TF 一致
    # （torch.clamp 在 min>max 反向通道取 max_bound，与 kernel/TF 相反，故不用 clamp）
    clamped = torch.maximum(torch.minimum(x_t, n_max), n_min)
    # round-half-up: floor((clamped - n_min) * inv_scale + 0.5)
    shift = clamped - n_min
    scaled = shift * inv_sc + 0.5
    # CODE.11 ③溢出通道 scaled 分解（乘 invScale 形式，与 kernel 阶段 3 一致）
    scaled_alt = clamped * inv_sc - n_min * inv_sc + 0.5
    scaled = torch.where(ob, scaled_alt, scaled)
    # P1-01 倒数次正规通道：scaled 改用除法先行（scale 为正常数，无次正规参与，
    # 覆盖设备 FTZ 清零倒数的情形；对溢出通道的次正规 1/scaleAlt 同样生效）
    inv_sub_b = sc > _INV_SUB_SCALE_BOUND
    scaled_div = clamped / sc - n_min / sc + 0.5
    scaled = torch.where(inv_sub_b, scaled_div, scaled)
    floored = torch.floor(scaled)
    out = floored * sc + n_min
    # CODE.11 ④双侧重建（P1-03 分界 qRange/2；适用通道=溢出∪倒数次正规）：
    # i<=half 用 nMin+i*sc、i>half 用 nMax-(qRange-i)*sc（P1-02：高侧距离用
    # qRange-floored，narrow 时 qMax-floored 会多 qMin 步）
    q_max = float(2**num_bits - 1)
    q_min_v = 1.0 if narrow_range else 0.0
    q_range_v = q_max - q_min_v
    out_lo = n_min + floored * sc
    out_hi = n_max - (q_range_v - floored) * sc
    out_alt = torch.where(floored > half, out_hi, out_lo)
    out = torch.where(rb, out_alt, out)
    # P1-06 兜底 1：|out|>FLT_MAX（±inf）→ 取另一分支；兜底 2：仍越界（对称中点
    # 角落两分支同时越界）→ 取 clamped（与真值差 ≤1 个量化步长，好于 ±inf）
    other = torch.where(floored > half, out_lo, out_hi)
    bad = (out - _FLT_MAX > 0) | (out + _FLT_MAX < 0)
    out = torch.where(bad, other, out)
    bad = (out - _FLT_MAX > 0) | (out + _FLT_MAX < 0)
    out = torch.where(bad, clamped, out)
    # 退化兜底：keep=0 通道清零（NaN 车道 NaN*0=NaN，保持 NaN 透传语义）
    out = out * kp
    # K1：min==max!=0 相等通道注入 NaN（对齐 TF oracle），
    # min==max==0 全零通道保持上方清零结果
    en_b = eq_nan.reshape(broadcast_shape)
    out = torch.where(en_b, torch.full_like(out, float("nan")), out)
    return out


def fake_quant_with_min_max_vars_per_channel_golden(
    inputs: "np.ndarray",
    min: "np.ndarray",
    max: "np.ndarray",
    num_bits: int = 8,
    narrow_range: bool = False,
    **kwargs,
) -> Tuple["np.ndarray"]:
    """kernel/geir 通路 golden（输入为 numpy 数组，属性经 kwargs 传入）。

    Args:
        inputs: 输入 Tensor，最后一轴为 channel C
        min: per-channel 量化下界，1-D（长度 C）
        max: per-channel 量化上界，1-D（长度 C）
        num_bits: 量化位宽，[2, 16]，默认 8
        narrow_range: 窄量化范围（qMin=1），默认 False

    Returns:
        Tuple[np.ndarray]: 单输出 y（shape 与 inputs 一致）
    """
    num_bits = int(num_bits)
    narrow_range = bool(narrow_range)
    x_t = _as_float_tensor(inputs)
    min_t = _as_float_tensor(min).reshape(-1)
    max_t = _as_float_tensor(max).reshape(-1)
    out = _forward(x_t, min_t, max_t, num_bits, narrow_range)
    return (out.numpy(),)


def fake_quant_with_min_max_vars_per_channel_e2e_golden(
    inputs, min, max, num_bits: int = 8, narrow_range: bool = False, **kwargs
) -> Tuple["np.ndarray"]:
    """e2e（TF）通路 golden：输入为 torch.Tensor / numpy 均可，按输入精度计算。

    竞品为 tf.quantization.fake_quant_with_min_max_vars_per_channel；本 golden
    与 kernel 计算链对齐（round-half-up），TF 仅作三方比对参考（DESIGN §6）。
    """
    num_bits = int(num_bits)
    narrow_range = bool(narrow_range)
    x_t = _as_float_tensor(inputs)
    min_t = _as_float_tensor(min).reshape(-1)
    max_t = _as_float_tensor(max).reshape(-1)
    out = _forward(x_t, min_t, max_t, num_bits, narrow_range)
    return (out.numpy(),)


# ─── third_party TF 竞品（class form）──────────────────────────────
# 唯一竞品为 TensorFlow tf.quantization.fake_quant_with_min_max_vars_per_channel
# （REQUIREMENTS §3 / DESIGN §10.1）。TF per-channel API 的 min/max 即为
# 1-D tensor，与本算子接口一致，直接调用。server 侧 import tensorflow（standalone）。


class _TfCompetitor:
    """third_party tf — 调用 tf.quantization.fake_quant_with_min_max_vars_per_channel.

    __init__ 收属性，__call__ 收 x/min/max tensor，min/max 为 1-D tensor（长度 = C），
    直接传入 TF API（TF per-channel 要求 min/max 为 1-D）。
    """

    def __init__(self, *, num_bits=8, narrow_range=False, **kwargs):
        self.num_bits = int(num_bits)
        self.narrow_range = bool(narrow_range)

    def __call__(self, inputs=None, min=None, max=None, x=None, **kwargs):
        if inputs is None:
            inputs = x
        import tensorflow as tf

        return [
            tf.quantization.fake_quant_with_min_max_vars_per_channel(
                inputs, min, max, num_bits=self.num_bits, narrow_range=self.narrow_range
            )
        ]


# ─── 通路 1: geir / kernel (GEIR) ─────────────────────────────────
# golden 收 numpy.ndarray，third_party 收 torch.Tensor
# GEIR 复用 kernel 的 spec。


class FakeQuantWithMinMaxVarsPerChannelKernelSpec:
    """geir / kernel 通路 — golden 收 numpy.ndarray."""

    def golden(inputs, min, max, num_bits=8, narrow_range=False, **kwargs):
        return fake_quant_with_min_max_vars_per_channel_golden(
            inputs, min, max, num_bits, narrow_range
        )

    third_party = {
        "tf": _TfCompetitor,
    }
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
    }


# ─── 通路 2: torch/tf (E2E) ────────────────────────────────────────
# golden / third_party 收 torch.Tensor
# 本算子无 aclnn API（CMakeLists ACLNNTYPE aclnn_exclude），故无 aclnn 通路 spec。


class TfFakeQuantWithMinMaxVarsPerChannelSpec:
    """E2E (TF) 通路 — golden 收 torch.Tensor."""

    def golden(inputs, min, max, num_bits=8, narrow_range=False, **kwargs):
        return fake_quant_with_min_max_vars_per_channel_e2e_golden(
            inputs, min, max, num_bits, narrow_range
        )

    third_party = {
        "tf": _TfCompetitor,
    }
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
    }
