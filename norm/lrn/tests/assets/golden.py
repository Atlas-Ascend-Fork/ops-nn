#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

"""lrn 算子 golden（双通路单文件）：Kernel/GEIR（op_name "lrn"）+ TF/E2E（api_name "tf.nn.lrn"）。

Kernel/GEIR（LRNKernelSpec）的 golden 收到 numpy.ndarray，转 tf tensor、做 NCHW→NHWC 布局
转置后调 tf.nn.local_response_normalization（即 tf.raw_ops.LRN），结果 NHWC→NCHW 转回并转回
numpy；third_party 的 tf vendor 收到 tf.Tensor（框架按 vendor 自动转换），走同一计算核心。
E2E/TF（TfLrnSpec）按 api_name 查找：TF 通路用例生成时已逐条做 (N,C,H,W)→(N,H,W,C) 转置，
golden 收到的张量本身即 channels-last，直接调 TF LRN、不做任何转置——对同一份数据与
LRNKernelSpec 的 NCHW 往返结果逐位一致。tf.nn.lrn 与 tf.nn.local_response_normalization
为同一函数对象、tf.raw_ops.LRN 签名相同，三个 api_name 共用 TfLrnSpec；其形参名与顺序严格
对齐 tf.nn.lrn 签名（input 在前、name 由框架按位置传入需显式接收）。

以 TF tf.nn.local_response_normalization 作为三方标杆。

三方标杆语义说明（与 CANN GEIR LRN 完全一致，AutoMappingFn 零转换）：
  - TF LRN 公式: y = x / (bias + alpha * Σ_{j∈win(c)} x_j²)^beta，
    其中 win(c) = [max(0, c-depth_radius), min(C-1, c+depth_radius)]（跨通道窗口，边界截断）；
  - alpha 不除窗口宽（TF/GEIR 语义）。注意 PyTorch F.local_response_norm 会把 alpha 除以
    窗口宽（size 归一），语义不同，故不选 PyTorch 作为三方标杆；
  - norm_region 固定为 "ACROSS_CHANNELS"（本算子唯一取值），与 TF LRN 的跨通道归一化一致，
    不作为参数传入（用例 attributes 仅含 4 个数值属性）。

布局适配说明：
  - 本算子输入/输出为 4-D，布局由属性 data_format 指定（默认 "NCHW"，C 在第 1 维；
    "NHWC" 时 C 在最后一维）；TF LRN 要求 NHWC 布局（C 在最后一维）；
  - Kernel/GEIR 通路（LRNKernelSpec）：data_format=NCHW 时 golden / ThirdPartyImpl 内部做
    NCHW→NHWC（tf.transpose perm=[0,2,3,1]）→ TF LRN → NHWC→NCHW（tf.transpose perm=[0,3,1,2]）
    的布局往返，纯转置不改变数值；data_format=NHWC 时零转置，直接调 TF LRN；
  - E2E/TF 通路（TfLrnSpec）：用例侧 shape 已是 NHWC，核心 _tf_lrn_nhwc 零转置，
    C 在最后一维即 TF LRN 的归一化轴。

属性规整说明（两条通路共用 _attr）：
  - CSV/框架可能以单元素 list 传入属性（如 [2]），tf.nn.lrn 拒绝 list（TypeError）；
  - 调用方（如 GPU 侧对接框架）可能以 None 填充未指定的属性，float(None) 会 TypeError，
    统一回落 TF/GEIR 一致默认值（depth_radius=5, bias=1.0, alpha=1.0, beta=0.5）。

dtype / 值域说明：
  - fp32 输入：TF 以 float 全链计算；
  - fp16 输入（两条通路的 golden：LRNKernelSpec / TfLrnSpec）：先把输入提升为 float32 再交给 TF 计算，结果最后
    舍入回 fp16。TF LRN 若直接用 half 计算，|x| > 255 时 x² 就溢出 half 上限 65504，
    中间量的 half 舍入误差也会把算子误判为精度超阈；提升后的 golden 与算子「float32 计算、
    舍入到 fp16」的实现一致。Promote 模式下框架已提前把输入升为 float32，结果按 float32 返回；
  - 空 tensor（shape 含 0 维）TF LRN 原生支持，无需特判。
"""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

__spec__ = {
    "lrn": "LRNKernelSpec",  # Kernel / GEIR 流程（按 op_name 查找）
    "tf.nn.lrn": "TfLrnSpec",  # E2E TF 流程（按 api_name 查找）
    "tf.nn.local_response_normalization": "TfLrnSpec",  # 同一函数对象的完整别名
    "tf.raw_ops.LRN": "TfLrnSpec",  # 签名相同的 raw op 形态
}

import numpy as np
import tensorflow as tf


def _scalar(v):
    """属性值规整：CSV/框架可能以单元素 list 传入（如 [2]），统一解包为标量。"""
    if isinstance(v, (list, tuple)) and len(v) == 1:
        return v[0]
    return v


def _attr(v, default):
    """属性规整：单元素 list 解包；None（调用方未指定）回落默认值；按默认值类型转换。"""
    v = _scalar(v)
    if v is None:
        v = default
    return type(default)(v)


def _to_tf_input(x):
    """输入转 tf.Tensor；double 回落 float32（TF LRN 仅支持 half/bfloat16/float，
    Promote 模式下 fp32 用例的输入会以 float64 传入）。"""
    x_t = tf.convert_to_tensor(x if hasattr(x, "numpy") else np.asarray(x))
    return tf.cast(x_t, tf.float32) if x_t.dtype == tf.float64 else x_t


def _tf_lrn_nchw(x_t, depth_radius, bias, alpha, beta):
    """共享 TF 计算核心（NCHW tf.Tensor -> NCHW tf.Tensor）。

    NCHW→NHWC → tf.nn.local_response_normalization → NHWC→NCHW。
    golden wrapper 与 ThirdPartyImpl 共同调用此核心，确保两条路径数学逻辑完全一致。
    属性统一经 _attr 规整（list 解包 / None 回落默认值 / 类型转换）。

    Args:
        x_t: tf.Tensor, shape (N, C, H, W), dtype float16/float32
        depth_radius/bias/alpha/beta: 算子属性（原始值，内部 _attr 规整）

    Returns:
        tf.Tensor, shape (N, C, H, W), dtype 与输入一致
    """
    x_nhwc = tf.transpose(x_t, [0, 2, 3, 1])  # NCHW -> NHWC
    y_nhwc = tf.nn.local_response_normalization(
        x_nhwc,
        depth_radius=_attr(depth_radius, 5),
        bias=_attr(bias, 1.0),
        alpha=_attr(alpha, 1.0),
        beta=_attr(beta, 0.5),
    )
    return tf.transpose(y_nhwc, [0, 3, 1, 2])  # NHWC -> NCHW


def _tf_lrn(x_t, depth_radius, bias, alpha, beta, data_format):
    """按 data_format 选择布局通路：NHWC 零转置，其余按 NCHW 做布局往返。"""
    if data_format == "NHWC":
        return _tf_lrn_nhwc(x_t, depth_radius, bias, alpha, beta)
    return _tf_lrn_nchw(x_t, depth_radius, bias, alpha, beta)


def _lrn_golden(x_t, depth_radius, bias, alpha, beta, data_format="NHWC"):
    """golden 计算包装：fp16 先提升为 float32 再计算（half 域会溢出并引入舍入误差），结果最后舍回 fp16。"""
    out_dtype = x_t.dtype
    if out_dtype == tf.float16:
        x_t = tf.cast(x_t, tf.float32)
    y_t = _tf_lrn(x_t, depth_radius, bias, alpha, beta, data_format)
    if y_t.dtype != out_dtype:
        y_t = tf.cast(y_t, out_dtype)
    return y_t


class LRNKernelSpec:
    """Kernel / GEIR 流程 — golden 收到 numpy.ndarray，third_party 收到 tf.Tensor"""

    @staticmethod
    def golden(
        x,
        *,
        depth_radius=5,
        bias=1.0,
        alpha=1.0,
        beta=0.5,
        data_format="NCHW",
        **kwargs,
    ):
        """Golden function for lrn (Kernel/GEIR path).

        参数名和顺序遵循 lrn_def.cpp（不含 Output）：
          Input: x (REQUIRED, 4-D, fp16/fp32；布局由 data_format 指定)
          Attr:  depth_radius (OPTIONAL Int, 默认 5, 取值域 [0,48]),
                 bias (OPTIONAL Float, 默认 1.0, >0),
                 alpha (OPTIONAL Float, 默认 1.0, >0),
                 beta (OPTIONAL Float, 默认 0.5),
                 data_format (OPTIONAL String, 默认 "NCHW"，取值 "NCHW"/"NHWC")
                 （norm_region 为 String 固定值 "ACROSS_CHANNELS"，不进本函数参数，
                   若调用方传入则落入 **kwargs 被忽略——TF LRN 本身即跨通道语义）

        Args:
            x: numpy.ndarray（或 tf.Tensor），shape (N, C, H, W) 或 (N, H, W, C)，dtype float16/float32
            depth_radius/bias/alpha/beta: 算子属性
            data_format: 算子属性，"NCHW"（默认）或 "NHWC"
            **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                      full_soc_version, short_soc_version, testcase_name, golden_mode

        Returns:
            list[numpy.ndarray]: 单输出 y，shape/dtype 与输入 x 一致
        """
        # numpy / tf.Tensor -> tf tensor（兼容 tf.Tensor 直传；double 回落 float32）
        x_t = _to_tf_input(x)
        # 属性规整（list 解包 / None 回落默认值 / 类型转换）由 _attr 统一处理
        # NCHW: NCHW -> NHWC -> TF LRN -> NHWC -> NCHW；NHWC: 零转置。fp16 提升为 float32 计算后舍回 fp16
        y_t = _lrn_golden(
            x_t, depth_radius, bias, alpha, beta, _attr(data_format, "NCHW")
        )
        return [y_t.numpy()]

    class ThirdPartyImpl:
        """tf provider 三方实现。

        __init__ 接收输入与算子属性、仅缓存属性并完成类型规整；__call__ 按框架契约
        接收输入（必选位置参数，主流写法），调用与 golden 相同的 _tf_lrn 核心，
        接收/返回 tf.Tensor，不转 numpy。
        """

        def __init__(
            self,
            x,
            *,
            depth_radius=5,
            bias=1.0,
            alpha=1.0,
            beta=0.5,
            data_format="NCHW",
            **kwargs,
        ):
            self.depth_radius = _attr(depth_radius, 5)
            self.bias = _attr(bias, 1.0)
            self.alpha = _attr(alpha, 1.0)
            self.beta = _attr(beta, 0.5)
            self.data_format = _attr(data_format, "NCHW")

        def __call__(self, x, **kwargs):
            x_t = _to_tf_input(x)
            return [
                _tf_lrn(
                    x_t,
                    self.depth_radius,
                    self.bias,
                    self.alpha,
                    self.beta,
                    self.data_format,
                )
            ]

    third_party = {"tf": ThirdPartyImpl}
    # 三方比对依赖 GPU 上的 TF：cuDNN 的 LRN 只支持 depth_radius 在 [1, 7]，空张量还会使三方进程崩溃；
    # 这类用例三方给不出参考值（GOLDEN_FAILURE），需改用两方比对（以本 golden 为参考）：ttk geir ... --compare mixed
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"},
    }


def _tf_lrn_nhwc(x_t, depth_radius, bias, alpha, beta):
    """TF 通路计算核心（NHWC tf.Tensor -> NHWC tf.Tensor），无布局转置。

    与 _tf_lrn_nchw 唯一区别：不做 NCHW↔NHWC 往返——TF 通路用例的
    tensor_view_shapes 已是 NHWC，C 在最后一维即 TF LRN 的归一化轴。
    属性统一经 _attr 规整（list 解包 / None 回落默认值 / 类型转换）。
    """
    return tf.nn.local_response_normalization(
        x_t,
        depth_radius=_attr(depth_radius, 5),
        bias=_attr(bias, 1.0),
        alpha=_attr(alpha, 1.0),
        beta=_attr(beta, 0.5),
    )


class TfLrnSpec:
    """E2E TF 流程 — golden 收到 NHWC tensor（tf.Tensor 或 numpy），third_party 收发 tf.Tensor"""

    @staticmethod
    def golden(
        input, depth_radius=5, bias=1.0, alpha=1.0, beta=0.5, name=None, **kwargs
    ):
        """Golden function for lrn (E2E TF path).

        形参名与顺序严格按 tf.nn.lrn 签名（input 在前、name 由框架按位置传入）。

        Args:
            input: tf.Tensor（CPU 侧）或 numpy.ndarray，shape (N, H, W, C)，
                   dtype float16/float32（Promote 模式下框架已提前升 fp32；fp16 输入会先提升为
                   float32 计算，结果最后舍回 fp16）
            depth_radius/bias/alpha/beta: tf.nn.lrn 属性（可能为单元素 list 或 None）
            name: tf.nn.lrn 签名参数，框架按位置传入，接收后忽略
            **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                      full_soc_version, short_soc_version, testcase_name, golden_mode

        Returns:
            list[numpy.ndarray]: 单输出 y，shape/dtype 与输入一致
        """
        x_t = _to_tf_input(input)
        y_t = _lrn_golden(x_t, depth_radius, bias, alpha, beta)
        return [y_t.numpy()]

    class ThirdPartyImpl:
        """tf provider 三方实现（E2E TF 流程）。

        __init__ 接收 NHWC 输入与属性、仅缓存属性并完成类型规整；__call__ 按框架契约
        接收输入（必选位置参数，主流写法），调用与 golden 相同的 _tf_lrn_nhwc 核心，
        接收/返回 tf.Tensor，不做类型转换（B4 契约）。
        """

        def __init__(
            self,
            input,
            depth_radius=5,
            bias=1.0,
            alpha=1.0,
            beta=0.5,
            name=None,
            **kwargs,
        ):
            self.depth_radius = _attr(depth_radius, 5)
            self.bias = _attr(bias, 1.0)
            self.alpha = _attr(alpha, 1.0)
            self.beta = _attr(beta, 0.5)

        def __call__(self, input, **kwargs):
            x_t = _to_tf_input(input)
            return [
                _tf_lrn_nhwc(x_t, self.depth_radius, self.bias, self.alpha, self.beta)
            ]

    third_party = {"tf": ThirdPartyImpl}
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"},
    }
