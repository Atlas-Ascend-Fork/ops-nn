#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
# -----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software; you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""LayerNormQuant 的 golden 参考实现，同时是本算子的 TTK TestSpec（kernel / GEIR / aclnn 三通路）。

本文件是本算子**唯一的 golden 实现**，自包含、不依赖同目录以外的任何文件，
供下列 TTK 用例共用：

  - ``tests/st/arch35/ttk_kernel_layer_norm_quant_st.csv``：kernel 通路，按 CSV ``op_name``
    经 ``__spec__["layer_norm_quant"]`` 接入 ``LayerNormQuantKernelSpec``

    python3 -m ttk kernel -i <csv> --plugin <此文件>

  - ``tests/st/arch35/ttk_geir_layer_norm_quant_st.csv``：GEIR 通路，复用 kernel 的 spec。
    运行前需确认目标环境已注册对应的 GE 算子原型并支持双输出推导。

    python3 -m ttk geir -i <csv> --plugin <此文件>

  - ``tests/st/arch35/ttk_aclnn_layer_norm_quant_st.csv``：aclnn 通路，按 CSV ``api_name``
    经 ``__spec__["aclnnLayerNormQuant"]`` 接入 ``AclnnLayerNormQuantSpec``

    export LD_LIBRARY_PATH=$ASCEND_HOME_PATH/opp/vendors/custom_nn/op_api/lib:$LD_LIBRARY_PATH
    python3 -m ttk aclnn -i <csv> --plugin <此文件>

算子语义（aclnnLayerNormQuant，当前仅支持 quantMode=0 静态量化）：

    y   = LayerNorm(x, gamma, beta, eps)
    res = clamp(y / scale + zeroPointsOptional, -128, 127) -> INT8
    scaleOut 仅在 quantMode=1（动态量化，当前版本未支持）时有效；静态模式下 kernel 不写入，
    接口文档明确"无实际意义"。golden 返回全 0。kernel / GEIR /
    aclnn 三条通路的设备侧 scaleOut 为未写入的 buffer，判比前由 ``pre_compare`` 把设备侧与 golden 侧
    同置 0。

参考实现按 kernel 指令级口径复刻（op_kernel/arch35/layer_norm_quant_regbase_normal.h + utils.h）：

    ave  = float32(1.0 / H)                                tiling aveStr
    mean = ReduceSum(x_f32 * ave)                          ComputeNormalMean
    std  = sqrt(ReduceSum((x - mean)^2 * ave) + eps)       ComputeNormalVariance
    rstd = 1 / std                                         Div
    y    = (x - mean) * rstd * gamma_f32 + beta_f32        ComputeNormalLayerNorm
    inputScale  = 1 / float32(scale[0])（scale[0]==0 时取 1）   GetScaleAndOffset
    inputOffset = float32(zeroPointsOptional[0])
    z    = y * inputScale + inputOffset                    Muls / Adds（两次独立舍入）
    z16  = cast_f32_to_f16(z)                              CAST_NONE：有精度损失时即 CAST_RINT
    res = cast_f16_to_i8(clamp(z16, -128, 127))            CAST_NONE，同上 => 最近偶数舍入

已知限制：
  - ReduceSum 为硬件树形归约，与 torch 的求和顺序不同，均值/方差存在 ~1e-7 量级相对差；
    量化边界上可能造成 ±1 的 int8 翻转，由 ``quant`` 判据（绝对误差 <= 1）吸收。
  - 转换链按平台分属两个头文件：arch35 经 ``op_kernel/arch35/utils.h`` 的 ``CastFrom32To16`` /
    ``CastFromF16ToI8``，910B 经 ``op_kernel/layer_norm_quant_helper.h`` 的同名函数，舍入语义一致；
    本参考不区分平台。
  - NaN/Inf 输入不在用例值域内（CAST 对非有限值的行为未定义），不做特殊建模。

张量约定（aclnn 头文件形参序，kernel / GEIR 的 IR 输入序与之相同，仅可选输入名为 ``offset``）：
    x                  bf16 / fp16 / fp32 [..., H]，rank 1-8
    gamma / beta       与 x 同 dtype，shape [H] 或 [1, H]
    scale              与 x 同 dtype，shape [1]
    zeroPointsOptional int8 [1]（quantMode=0 时必填）
    quantMode          int，仅支持 0
    epsilon            double，LayerNorm 防除零项
    res         [out]  int8，shape 同 x
    scaleOut    [out]  float32，shape = x.shape[:-1]（静态模式未写入）

纯 CPU torch 实现，不依赖 NPU。
"""

import numpy as np
import torch

# TestSpec 注册：kernel / GEIR 用 CSV 的 op_name，aclnn 用 CSV 的 api_name。
# TTK 按名字精确查本表，不派生别名。
__spec__ = {
    "layer_norm_quant": "LayerNormQuantKernelSpec",
    "aclnnLayerNormQuant": "AclnnLayerNormQuantSpec",
}

__all__ = [
    "QUANT_MODE_STATIC",
    "DEFAULT_EPSILON",
    "golden_layer_norm_quant",
    "AclnnLayerNormQuantSpec",
    "LayerNormQuantKernelSpec",
    "LayerNormQuantXpuRef",
    "LayerNormQuantKernelXpuRef",
]

QUANT_MODE_STATIC = 0
DEFAULT_EPSILON = 1e-5  # layer_norm_quant_def.cpp: Attr("epsilon").Float(1e-5)
_INT8_MIN = -128.0
_INT8_MAX = 127.0


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def _as_torch(value):
    """numpy（bf16 由 ml_dtypes 承载）或 torch 张量 -> CPU torch 张量；None 透传。"""
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    array = np.asarray(value)
    if array.dtype.name == "bfloat16":
        return torch.from_numpy(array.view(np.int16)).view(torch.bfloat16)
    return torch.from_numpy(np.ascontiguousarray(array))


def _scalar_f32(value):
    """Python / numpy / 0 维张量标量 -> torch fp32 标量张量（对齐 kernel 的 float 标量口径）。"""
    return torch.tensor(float(np.float32(float(value))), dtype=torch.float32)


def _zeroed_like(value):
    """与 value 同 shape / dtype 的全 0 张量，torch / numpy 双路径。"""
    if isinstance(value, torch.Tensor):
        return torch.zeros_like(value)
    array = np.asarray(value)
    return np.zeros(array.shape, dtype=array.dtype)


# --------------------------------------------------------------------------- #
# 算子 golden 主入口
# --------------------------------------------------------------------------- #
def golden_layer_norm_quant(
    x,
    gamma,
    beta,
    scale,
    zero_point,
    epsilon=DEFAULT_EPSILON,
    quant_mode=QUANT_MODE_STATIC,
    scale_out_dtype=torch.float32,
):
    """返回 (res int8, scale_out)，shape 与 aclnn 输出一致；scale_out 默认 float32。

    x / gamma / beta / scale / zero_point 可为 torch 张量或 numpy 数组（bf16 经 ml_dtypes 承载）。
    scale_out 在静态量化下恒为 0（kernel 不写该输出，见模块 docstring）；scale_out_dtype 为其容器
    dtype（TTK Promote 会把 float32 抬成 float64，由调用方按 output_dtypes 传入）。
    """
    if int(quant_mode) != QUANT_MODE_STATIC:
        raise ValueError(
            f"quantMode only supports {QUANT_MODE_STATIC} (static) currently, but got {quant_mode}"
        )
    x_t = _as_torch(x)
    gamma_t = _as_torch(gamma).float().reshape(-1)
    beta_t = _as_torch(beta).float().reshape(-1)
    scale_t = _as_torch(scale).float().reshape(-1)
    zero_point_t = _as_torch(zero_point)
    if zero_point_t is None:
        raise ValueError("zeroPointsOptional is required when quantMode == 0")

    hidden = int(x_t.shape[-1])
    # x 末维为 0（空 Tensor）：aclnn 文档声明支持空 Tensor，kernel 不计算；直接返回空 res 与全 0 scale_out
    if hidden == 0:
        res = torch.empty(x_t.shape, dtype=torch.int8)
        scale_out = torch.zeros(x_t.shape[:-1], dtype=scale_out_dtype)
        return res, scale_out

    rows = x_t.float().reshape(-1, hidden)

    # LayerNorm：均值 / 标准差均以 sum(v * ave) 计算，rstd 用除法而非 rsqrt
    ave = _scalar_f32(1.0 / hidden)  # tiling: float(1.0 / numCol)
    eps = _scalar_f32(epsilon)
    mean = torch.sum(rows * ave, dim=-1, keepdim=True)
    diff = rows - mean
    var = torch.sum(diff * diff * ave, dim=-1, keepdim=True)
    rstd = 1.0 / torch.sqrt(var + eps)
    y = (diff * rstd) * gamma_t + beta_t

    # 静态量化：z = y * inputScale + inputOffset，inputScale = 1 / scale[0]（scale[0]==0 时取 1）
    scale_v = scale_t[0]
    input_scale = 1.0 / torch.where(scale_v == 0, torch.ones_like(scale_v), scale_v)
    input_offset = zero_point_t.float().reshape(-1)[0]

    z = y * input_scale + input_offset
    z16 = z.to(torch.float16)  # CAST_NONE => RINT
    z16 = torch.clamp(z16, _INT8_MIN, _INT8_MAX)
    res = torch.round(z16).to(
        torch.int8
    )  # CAST_NONE => RINT；torch.round 为最近偶数舍入

    res = res.reshape(x_t.shape)
    scale_out = torch.zeros(tuple(x_t.shape)[:-1], dtype=scale_out_dtype)
    return res, scale_out


# --------------------------------------------------------------------------- #
# 精度判据
# --------------------------------------------------------------------------- #
# res(int8)：量化输出走 quant（绝对误差 <= 1）——ReduceSum 归约顺序差异在 RNE 边界上
#   可能带来 ±1 翻转，与仓内 dynamic_quant 等 int8 量化算子判据一致。
# scaleOut(float32)：走 cross_check L1（仓内 float32 输出主流口径）；kernel / GEIR / aclnn 通路经
#   pre_compare 掩膜。
TOLERANCE = {
    "int8": {"standard": "quant"},
    "float32": {"standard": "cross_check", "level": "L1"},
}


def _mask_scale_out_pre_compare(res, scale_out, res_golden, scale_out_golden):
    """判比前把两侧 scaleOut 同置 0。

    静态量化下 kernel 不写 scaleOut（接口文档："无实际意义"），设备侧为未初始化 buffer，
    任何固定建模都只对单一 harness 成立；两侧同置 0 使判比与 buffer 初值解耦。
    契约：入参 (res, scaleOut, res_golden, scaleOut_golden)，返回同长度序列。
    """
    return [res, _zeroed_like(scale_out), res_golden, _zeroed_like(scale_out_golden)]


class _SpecBase:
    """kernel / GEIR / aclnn 三条通路共用的判据与掩膜。"""

    tolerance = TOLERANCE
    pre_compare = staticmethod(_mask_scale_out_pre_compare)


# --------------------------------------------------------------------------- #
# XPU（GPU）端 third_party 参考
# --------------------------------------------------------------------------- #
# TTK 的 class 形态三方参考由服务端按**形参名**从 {输入名 -> 张量} ∪ attributes 绑参：
#   - aclnn 通路的输入名是 aclnn 头文件形参名（zeroPointsOptional / quantMode）；
#   - kernel / GEIR 通路的输入名是 op-def（_def.cpp）名（offset / quant_mode）。
# 两套名字不能共用同一实现，故按通路分开写；不用 **kwargs 吞掉不认识的张量名，
# 仅显式声明 TTK 注入的元数据形参（input_formats / output_dtypes）。
class LayerNormQuantXpuRef:
    """aclnn 通路的 XPU 参考，形参名与 aclnn spec 入参一致。

    xpu-server 以 spec 模式解析 third_party 时直接实例化本类并调用 ``__call__``，
    入参为已下发到目标设备的 torch.Tensor。本算子在 GPU 上无对应 API，用 golden 主入口
    实现顶替，其内部计算与 device 无关，可直接执行。
    """

    def __call__(
        self,
        x,
        gamma,
        beta,
        scale,
        zeroPointsOptional=None,
        quantMode=QUANT_MODE_STATIC,
        epsilon=DEFAULT_EPSILON,
        input_formats=None,
        output_dtypes=None,
    ):
        return golden_layer_norm_quant(
            x,
            gamma,
            beta,
            scale,
            zeroPointsOptional,
            epsilon,
            quantMode,
            _scale_out_dtype(output_dtypes),
        )


class LayerNormQuantKernelXpuRef:
    """kernel / GEIR 通路的 XPU 参考，形参名为 op-def 口径（offset / epsilon / quant_mode）。"""

    def __call__(
        self,
        x,
        gamma,
        beta,
        scale,
        offset=None,
        epsilon=DEFAULT_EPSILON,
        quant_mode=QUANT_MODE_STATIC,
        input_formats=None,
        output_dtypes=None,
    ):
        return golden_layer_norm_quant(
            x,
            gamma,
            beta,
            scale,
            offset,
            epsilon,
            quant_mode,
            _scale_out_dtype(output_dtypes),
        )


def _scale_out_dtype(output_dtypes):
    """scale_out 容器 dtype：跟随 TTK 下发的 output_dtypes[1]（Promote 下为 float64），缺省 float32。"""
    declared = list(output_dtypes or [])
    if len(declared) > 1 and str(declared[1]).rsplit(".", 1)[-1].lower() == "float64":
        return torch.float64
    return torch.float32


# --------------------------------------------------------------------------- #
# TTK TestSpec：kernel 和 GEIR 复用一个 spec，aclnn 单独注册，二者共用以下辅助函数
# --------------------------------------------------------------------------- #
def _golden_pair(
    x, gamma, beta, scale, zero_point, epsilon, quant_mode, scale_out_dtype
):
    """三条通路共用的 golden 调用，返回 [res, scale_out]；容器 dtype 由调用方决定。"""
    return list(
        golden_layer_norm_quant(
            x, gamma, beta, scale, zero_point, epsilon, quant_mode, scale_out_dtype
        )
    )


def _numpy_pair(res, scale_out):
    """kernel / GEIR 通路返回 numpy：res 为 int8，scale_out 跟随容器 dtype。"""
    return [res.numpy().astype(np.int8, copy=False), scale_out.numpy()]


class LayerNormQuantKernelSpec(_SpecBase):
    """LayerNormQuant 的 kernel / GEIR 通路测试规范。

    参数序与 op_host/layer_norm_quant_def.cpp 的输入一致（不含输出）：
        x, gamma, beta, scale, offset(OPTIONAL int8)
    张量为 numpy.ndarray（bf16 由 ml_dtypes.bfloat16 承载），属性走 kwargs，
    属性名为 proto snake_case 口径（epsilon / quant_mode）。可选输入未提供时收到 None。
    golden 返回 numpy：res 为 int8，scale_out 为 float32（Promote 下 float64）。
    third_party 使用 op-def 形参名的 XpuRef，不与 aclnn 口径混用。
    """

    def golden(
        x,
        gamma,
        beta,
        scale,
        offset=None,
        epsilon=DEFAULT_EPSILON,
        quant_mode=QUANT_MODE_STATIC,
        **kwargs,
    ):
        """返回 [res, scale_out]（numpy），与 CSV output_tensor_indexes 声明序一致。"""
        res_t, scale_out_t = _golden_pair(
            x,
            gamma,
            beta,
            scale,
            offset,
            epsilon,
            quant_mode,
            _scale_out_dtype(kwargs.get("output_dtypes")),
        )
        return _numpy_pair(res_t, scale_out_t)

    third_party = {"torch": LayerNormQuantKernelXpuRef}


# --------------------------------------------------------------------------- #
# aclnn 通路
# --------------------------------------------------------------------------- #
class AclnnLayerNormQuantSpec(_SpecBase):
    """aclnnLayerNormQuant 的 aclnn 通路测试规范。

    形参与 aclnn_layer_norm_quant.h 一一对应（含两个输出占位张量），全部按位置下发；
    张量为 host 侧 torch.Tensor，属性（quantMode / epsilon）亦按位置混排在张量之间。
    golden 返回序与 CSV output_tensor_indexes=(5, 6) 即 (res, scaleOut) 对齐。
    """

    def golden(
        x,
        gamma,
        beta,
        scale,
        zeroPointsOptional,
        quantMode=QUANT_MODE_STATIC,
        epsilon=DEFAULT_EPSILON,
        res=None,
        scaleOut=None,
        **kwargs,
    ):
        """返回 [res, scale_out]；scale_out 容器 dtype 跟随占位张量 scaleOut。"""
        return _golden_pair(
            x,
            gamma,
            beta,
            scale,
            zeroPointsOptional,
            epsilon,
            quantMode,
            scaleOut.dtype
            if isinstance(scaleOut, torch.Tensor)
            else _scale_out_dtype(kwargs.get("output_dtypes")),
        )

    third_party = {"torch": LayerNormQuantXpuRef}
