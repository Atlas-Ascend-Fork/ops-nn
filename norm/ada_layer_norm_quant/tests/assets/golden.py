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
"""AdaLayerNormQuant 的 golden 参考实现，同时是本算子的 TTK TestSpec（kernel / GEIR / aclnn 三通路）。

本文件是本算子**唯一的 golden 实现**，自包含、不依赖同目录以外的任何文件，
供下列 TTK 用例共用：

  - ``tests/st/arch35/ttk_kernel_ada_layer_norm_quant_st.csv``：kernel 通路，按 CSV ``op_name``
    经 ``__spec__["ada_layer_norm_quant"]`` 接入 ``AdaLayerNormQuantKernelSpec``

    python3 -m ttk kernel -i <csv> --plugin <此文件>

  - ``tests/st/arch35/ttk_geir_ada_layer_norm_quant_st.csv``：GEIR 通路，复用 kernel 的 spec。
    运行前需确认目标环境已注册对应的 GE 算子原型并支持双输出推导。

    python3 -m ttk geir -i <csv> --plugin <此文件>

  - ``tests/st/arch35/ttk_aclnn_ada_layer_norm_quant_st.csv``：aclnn 通路，按 CSV ``api_name``
    经 ``__spec__["aclnnAdaLayerNormQuant"]`` 接入 ``AclnnAdaLayerNormQuantSpec``

    export LD_LIBRARY_PATH=$ASCEND_HOME_PATH/opp/vendors/custom_nn/op_api/lib:$LD_LIBRARY_PATH
    python3 -m ttk aclnn -i <csv> --plugin <此文件>

算子语义（aclnnAdaLayerNormQuant，仅支持 quantMode="dynamic"，quantOffsetOptional 必须为空）：

    ln  = LayerNorm(x, weight, bias, eps)
    y   = ln * (1 + scale) + shift                 # 自适应参数
    y   = y * smoothScalesOptional                 # 可选平滑
    quantScale = row_max(|y|) / dstTypeMax         # 每行一个，shape = x.shape[:-1]
    out = round(y / quantScale) -> dstType（int8 / fp8）

参考实现按 Ascend 950（arch35）kernel 指令级口径复刻
（norm/ada_layer_norm/op_kernel/arch35/{ada_layer_norm_common, full_load, welford}.h）：

    rRec = float32(1 / H)；mean = ReduceSum(x_f32 * rRec)；rstd = 1 / sqrt(var + eps)
    ln  = (x - mean) * rstd [* weight_f32] [+ bias_f32]
    scale' = scale + 1.0f                                      Adds
    y   = MulDstAdd(ln, scale', shift)                         单次舍入的 FMA
    y   = y * smooth_f32                                       Mul（仅 smoothScalesOptional 非空）
    rowMax = ReduceMAX(|y|)（累加器初值 0）                     AdaptionVF
    quantScale = rowMax * quantFactor                          Muls，factor = 1/{127, 32768, 57344, 448}
    q   = y / quantScale                                       Div（非倒数乘）
    int8：Cast f32->i16(RINT, NO_SAT) -> f16 -> i8(TRUNC)，已为整数故 TRUNC 精确 => 最近偶数舍入
    fp8 ：Cast f32->fp8（e4m3/e5m2: RINT；hif8: ROUND），NO_SAT；|q| <= dstTypeMax 天然不溢出

已知限制：
  - FMA 用 fp64 中间量模拟（fp32 乘积在 fp64 下精确，求和后一次舍入）；乘数与加数指数差极大时
    存在理论上的双舍入，对 int8 量化边界的影响由 ``quant`` 判据吸收。
  - 910B kernel（ada_layer_norm_base_v1.h）末级为 f16 ``CAST_ROUND``（远离零），且单行路径用
    ``Muls(127/max)`` 倒数乘；在 .5 边界上与 950 口径可能差 1。本参考以 950 为准，CSV 均为 arch35。
  - 全零行（rowMax=0）时 kernel 做 0/0，结果未定义；golden 将分母置 1 得 out=0，用例值域不含该情形。
  - hifloat8 输出无 torch / ml_dtypes 对应 dtype，显式报 NotImplementedError（未覆盖，待补）。
  - TTK Promote：判据含 cross_check / mix_tolerance 时框架自动升精度，下发的 output_dtypes 被改写
    （float8_* -> float32、float32 -> float64）。目标量化 dtype 三级解析（aclnn 占位张量 -> output_dtypes
    -> 用例名标记），**fp8 用例名须含 e4m3 / e5m2 标记**；Promote 下 fp8 先按目标 fp8 舍入再以 float32 容器
    返回，quantScale 以 float64 容器返回。参考算术仍按 kernel fp32 口径，不按 golden_mode 分支。

张量约定（aclnn 头文件形参序；kernel / GEIR 的 IR 输入序与之相同，可选输入名为
weight / bias / smooth_scales，属性仅 epsilon）：
    x                     fp16 / bf16 [..., S, H]，rank 2-8
    scale / shift         与 x 同 dtype，[B..., 1, H] 或 [B..., H]
    weightOptional        与 x 同 dtype，[H]，可为 None
    biasOptional          与 x 同 dtype，[H]，可为 None
    smoothScalesOptional  与 x 同 dtype，[H]，可为 None
    epsilon               double
    quantMode             const char*，仅 "dynamic"
    out             [out]  int8 / hifloat8 / float8_e5m2 / float8_e4m3fn，shape 同 x
    quantScale      [out]  float32，shape = x.shape[:-1]
    quantOffsetOptional [out] 必须为 nullptr

纯 CPU torch 实现，不依赖 NPU。
"""

import numpy as np
import torch

# TestSpec 注册：kernel / GEIR 用 CSV 的 op_name，aclnn 用 CSV 的 api_name。
# TTK 按名字精确查本表，不派生别名。
__spec__ = {
    "ada_layer_norm_quant": "AdaLayerNormQuantKernelSpec",
    "aclnnAdaLayerNormQuant": "AclnnAdaLayerNormQuantSpec",
}

__all__ = [
    "QUANT_MODE_DYNAMIC",
    "DEFAULT_EPSILON",
    "DST_INT8",
    "DST_HIFLOAT8",
    "DST_FLOAT8_E5M2",
    "DST_FLOAT8_E4M3FN",
    "golden_ada_layer_norm_quant",
    "AclnnAdaLayerNormQuantSpec",
    "AdaLayerNormQuantKernelSpec",
    "AdaLayerNormQuantXpuRef",
    "AdaLayerNormQuantKernelXpuRef",
]

QUANT_MODE_DYNAMIC = "dynamic"
DEFAULT_EPSILON = 1e-5  # ada_layer_norm_quant_def.cpp: Attr("epsilon").Float(1e-5)

# dstType 码表与仓内 dynamic_quant / situ_glu_group_quant golden 一致
DST_INT8 = 2
DST_HIFLOAT8 = 34
DST_FLOAT8_E5M2 = 35
DST_FLOAT8_E4M3FN = 36

# kernel GetQuantFactor：quantScale = rowMax * (1 / dstTypeMax)
_QUANT_FACTOR = {
    DST_INT8: 1.0 / 127.0,
    DST_HIFLOAT8: 1.0 / 32768.0,
    DST_FLOAT8_E5M2: 1.0 / 57344.0,
    DST_FLOAT8_E4M3FN: 1.0 / 448.0,
}
# TTK / numpy dtype 名 -> dstType 码
_DST_BY_NAME = {
    "int8": DST_INT8,
    "hifloat8": DST_HIFLOAT8,
    "float8_e5m2": DST_FLOAT8_E5M2,
    "float8_e4m3fn": DST_FLOAT8_E4M3FN,
}
_DST_TORCH_DTYPE = {
    DST_INT8: torch.int8,
    DST_FLOAT8_E5M2: torch.float8_e5m2,
    DST_FLOAT8_E4M3FN: torch.float8_e4m3fn,
}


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


def _dst_type_from_name(name):
    key = str(name).rsplit(".", 1)[-1].lower()
    if key not in _DST_BY_NAME:
        raise NotImplementedError(
            f"unsupported out dtype {name!r}; expected one of {sorted(_DST_BY_NAME)}"
        )
    return _DST_BY_NAME[key]


def _dtype_key(value):
    """torch dtype / numpy dtype / 字符串 -> 小写 dtype 名（如 'float8_e4m3fn'）。"""
    if isinstance(value, torch.Tensor):
        value = value.dtype
    return str(value).rsplit(".", 1)[-1].lower()


def _first_output_dtype(kwargs):
    declared = kwargs.get("output_dtypes") or ()
    if len(declared) == 0:
        return None
    first = declared[0]
    if isinstance(first, (list, tuple)):
        first = first[0] if first else None
    return None if first is None else _dtype_key(first)


# 用例名标记 -> dstType。Promote 会把 output_dtypes 升精度改写（float8_* -> float32），
# 用例名是逐例下发且不会被改写的信息，fp8 用例名须含 e4m3 / e5m2 标记。
_DST_NAME_MARKERS = (("e4m3", DST_FLOAT8_E4M3FN), ("e5m2", DST_FLOAT8_E5M2))


def _resolve_dst_type(out, kwargs):
    """目标量化 dtype 三级解析：aclnn 输出占位张量 dtype -> CSV 声明 output_dtypes[0] -> 用例名标记。

    TTK 在判据含 cross_check / mix_tolerance 时自动走 Promote，下发的 output_dtypes 被升精度改写
    （float8_* -> float32、float32 -> float64），前两级不再是量化目标类型，此时按用例名中的
    e4m3 / e5m2 标记恢复；均未给定时按 int8。
    """
    for candidate in (
        out if isinstance(out, torch.Tensor) else None,
        _first_output_dtype(kwargs),
    ):
        if candidate is None:
            continue
        key = _dtype_key(candidate)
        if key in _DST_BY_NAME:
            return _DST_BY_NAME[key]
    name = str(kwargs.get("testcase_name", "")).lower()
    for marker, code in _DST_NAME_MARKERS:
        if marker in name:
            return code
    return DST_INT8


_CONTAINER_DTYPES = {
    "int8": torch.int8,
    "float32": torch.float32,
    "float64": torch.float64,
    "float8_e4m3fn": torch.float8_e4m3fn,
    "float8_e5m2": torch.float8_e5m2,
}


def _container_dtype(name, fallback):
    """Promote 后的输出容器 dtype（output_dtypes 元素）；未知 / 未给定时用 fallback。"""
    return (
        _CONTAINER_DTYPES.get(_dtype_key(name), fallback)
        if name is not None
        else fallback
    )


def _to_numpy_like(tensor, dtype_name):
    """torch -> numpy；fp8 经 uint8 位视图 + ml_dtypes 承载，其余直出。"""
    name = _dtype_key(dtype_name)
    if name in ("float8_e4m3fn", "float8_e5m2"):
        import ml_dtypes

        return tensor.view(torch.uint8).numpy().view(getattr(ml_dtypes, name))
    return tensor.numpy()


def _broadcast_rows(param, param_name, x_shape):
    """scale / shift -> 与 x 同形状的 fp32 张量。

    契约（同 aclnn_ada_layer_norm_quant.cpp CheckShape）：只接受 [B..., 1, H]（与 x 同维，
    B... 为 x 去掉末两维）或 [B..., H]（比 x 少一维）；含 S 维或 2D x 配 3D 参数均非法，显式拒绝。
    """
    param_t = _as_torch(param).float()
    hidden = x_shape[-1]
    if param_t.dim() == len(x_shape):
        valid = param_t.shape[-2] == 1 and tuple(param_t.shape[:-2]) == tuple(
            x_shape[:-2]
        )
    else:
        valid = param_t.dim() == len(x_shape) - 1 and tuple(
            param_t.shape[:-1]
        ) == tuple(x_shape[:-2])
    valid = valid and param_t.shape[-1] == hidden
    if not valid:
        raise ValueError(
            f"{param_name} shape {tuple(param_t.shape)} must be [B..., 1, H] or [B..., H] for x {tuple(x_shape)}"
        )
    if param_t.dim() == len(x_shape) - 1:
        param_t = param_t.unsqueeze(-2)
    return param_t.expand(x_shape)


# --------------------------------------------------------------------------- #
# 算子 golden 主入口
# --------------------------------------------------------------------------- #
def golden_ada_layer_norm_quant(
    x,
    scale,
    shift,
    weight=None,
    bias=None,
    smooth_scales=None,
    epsilon=DEFAULT_EPSILON,
    quant_mode=QUANT_MODE_DYNAMIC,
    dst_type=DST_INT8,
    out_container=None,
    scale_container=torch.float32,
):
    """返回 (out, quant_scale)，shape 与 aclnn 输出一致；quant_scale 默认 float32。

    张量可为 torch 张量或 numpy 数组（bf16 经 ml_dtypes 承载）。可选输入传 None 表示未提供。
    dst_type 为 aclnn/ge dstType 码（见 ``_QUANT_FACTOR``），决定量化目标与 quantScale 的 max_val。
    out_container / scale_container 为返回张量的容器 dtype（TTK Promote 会把 float8_* 抬成 float32、
    float32 抬成 float64）：fp8 目标先按目标 fp8 舍入，再精确承载到容器 dtype。
    """
    if quant_mode is not None and str(quant_mode) != QUANT_MODE_DYNAMIC:
        raise ValueError(
            f'quantMode only supports "{QUANT_MODE_DYNAMIC}", but got {quant_mode!r}'
        )
    dst_type = int(dst_type)
    if dst_type not in _DST_TORCH_DTYPE:
        raise NotImplementedError(
            f"dst_type {dst_type} (hifloat8) has no torch dtype; use int8 / float8_e5m2 / float8_e4m3fn"
        )

    x_t = _as_torch(x).float()
    x_shape = tuple(x_t.shape)
    hidden = x_shape[-1]
    rows = x_t.reshape(-1, hidden)

    # LayerNorm：mean / var 均以 sum(v * rRec) 计算，rstd 用除法
    r_rec = _scalar_f32(1.0 / hidden)
    eps = _scalar_f32(epsilon)
    mean = torch.sum(rows * r_rec, dim=-1, keepdim=True)
    diff = rows - mean
    var = torch.sum(diff * diff * r_rec, dim=-1, keepdim=True)
    rstd = 1.0 / torch.sqrt(var + eps)
    ln = diff * rstd
    # 仿射阶段口径（asc-devkit normalize_3510_impl.h）：weight 与 bias 同时存在走 FusedMulDstAdd
    # （单次舍入的 FMA）；仅其一时分别为 Mul / Add
    if weight is not None and bias is not None:
        w_t = _as_torch(weight).float().reshape(-1)
        b_t = _as_torch(bias).float().reshape(-1)
        ln = (ln.double() * w_t.double() + b_t.double()).float()
    elif weight is not None:
        ln = ln * _as_torch(weight).float().reshape(-1)
    elif bias is not None:
        ln = ln + _as_torch(bias).float().reshape(-1)

    # 自适应：scale' = scale + 1；y = MulDstAdd(ln, scale', shift)（FMA）；再乘 smooth
    scale_b = _broadcast_rows(scale, "scale", x_shape).reshape(-1, hidden)
    shift_b = _broadcast_rows(shift, "shift", x_shape).reshape(-1, hidden)
    scale_add1 = scale_b + 1.0
    y = (ln.double() * scale_add1.double() + shift_b.double()).float()
    if smooth_scales is not None:
        y = y * _as_torch(smooth_scales).float().reshape(-1)

    # 动态量化：quantScale = rowMax * factor；q = y / quantScale
    row_max = y.abs().amax(dim=-1, keepdim=True)
    quant_scale = row_max * _scalar_f32(_QUANT_FACTOR[dst_type])
    denom = torch.where(quant_scale == 0, torch.ones_like(quant_scale), quant_scale)
    q = y / denom
    if dst_type == DST_INT8:
        out = (
            torch.round(q).clamp(-128, 127).to(torch.int8)
        )  # f32->i16 RINT 后精确转 i8
    else:
        out = q.to(
            _DST_TORCH_DTYPE[dst_type]
        )  # castTraitF32Tofp8：RINT，|q| <= dstTypeMax 不饱和
    if out_container is not None and out.dtype != out_container:
        out = out.to(out_container)  # Promote 容器：fp8 舍入值精确承载到 float32

    return out.reshape(x_shape), quant_scale.reshape(x_shape[:-1]).to(scale_container)


# --------------------------------------------------------------------------- #
# 精度判据
# --------------------------------------------------------------------------- #
# out(int8)：量化输出走 quant（绝对误差 <= 1）——归约顺序 / FMA 舍入差异在 RNE 边界上可能带来 ±1，
#   与仓内 dynamic_quant 等 int8 量化算子判据一致；fp8 输出走 mix_tolerance（TTK fp8 默认档，
#   max_abs_error_limit 取 1 个 fp8 ULP，见下）。
# quantScale(float32)：cross_check L1（仓内 float32 输出主流口径）。
# fp8：mix_tolerance 的 rtol/atol/matched_ratio 沿用 TTK fp8 默认档；max_abs_error_limit 显式取
# dstTypeMax 所在 binade 的 1 个 ULP（e4m3: [256,512) -> 2^(8-3)=32；e5m2: [32768,65536) -> 2^(15-2)=8192）。
# e5m2 大值区间内，y/scale 的微小差异可能使 RNE 舍入结果相差 1 ULP。
# 默认绝对误差上限可能将这种相邻值之差误判为失败。
TOLERANCE = {
    "int8": {"standard": "quant"},
    "float8_e4m3fn": {"standard": "mix_tolerance", "max_abs_error_limit": 32.0},
    "float8_e5m2": {"standard": "mix_tolerance", "max_abs_error_limit": 8192.0},
    "float32": {"standard": "cross_check", "level": "L1"},
}


class _SpecBase:
    """三条通路共用的判据。"""

    tolerance = TOLERANCE


# --------------------------------------------------------------------------- #
# XPU（GPU）端 third_party 参考
# --------------------------------------------------------------------------- #
# TTK 的 class 形态三方参考由服务端按**形参名**从 {输入名 -> 张量} ∪ attributes 绑参：
#   - aclnn 通路的输入名是 aclnn 头文件形参名（weightOptional / biasOptional / smoothScalesOptional）；
#   - kernel / GEIR 通路的输入名是 op-def（_def.cpp）名（weight / bias / smooth_scales）。
# 两套名字不能共用同一实现，故按通路分开写；不用 **kwargs 吞掉不认识的张量名，
# 仅显式声明 TTK 注入的元数据形参（input_formats / output_dtypes）。
class AdaLayerNormQuantXpuRef:
    """aclnn 通路的 XPU 参考，形参名与 aclnn spec 入参一致。

    xpu-server 以 spec 模式解析 third_party 时直接实例化本类并调用 ``__call__``，
    入参为已下发到目标设备的 torch.Tensor。本算子在 GPU 上无对应 API，用 golden 主入口
    实现顶替，其内部计算与 device 无关，可直接执行。目标量化 dtype 由 TTK 注入的
    output_dtypes 解析（fp8 用例否则会误走 int8、quantScale 按 127 计算）。
    """

    def __call__(
        self,
        x,
        scale,
        shift,
        weightOptional=None,
        biasOptional=None,
        smoothScalesOptional=None,
        epsilon=DEFAULT_EPSILON,
        quantMode=QUANT_MODE_DYNAMIC,
        input_formats=None,
        output_dtypes=None,
        testcase_name=None,
    ):
        dst_type = _resolve_dst_type(
            None, {"output_dtypes": output_dtypes, "testcase_name": testcase_name}
        )
        return golden_ada_layer_norm_quant(
            x,
            scale,
            shift,
            weightOptional,
            biasOptional,
            smoothScalesOptional,
            epsilon,
            quantMode,
            dst_type,
        )


class AdaLayerNormQuantKernelXpuRef:
    """kernel / GEIR 通路的 XPU 参考，形参名为 op-def 口径（weight / bias / smooth_scales）。"""

    def __call__(
        self,
        x,
        scale,
        shift,
        weight=None,
        bias=None,
        smooth_scales=None,
        epsilon=DEFAULT_EPSILON,
        input_formats=None,
        output_dtypes=None,
        testcase_name=None,
    ):
        dst_type = _resolve_dst_type(
            None, {"output_dtypes": output_dtypes, "testcase_name": testcase_name}
        )
        return golden_ada_layer_norm_quant(
            x,
            scale,
            shift,
            weight,
            bias,
            smooth_scales,
            epsilon,
            QUANT_MODE_DYNAMIC,
            dst_type,
        )


# --------------------------------------------------------------------------- #
# TTK TestSpec：kernel 和 GEIR 复用一个 spec，aclnn 单独注册，二者共用以下辅助函数
# --------------------------------------------------------------------------- #
def _golden_pair(
    x,
    scale,
    shift,
    weight,
    bias,
    smooth_scales,
    epsilon,
    quant_mode,
    dst_type,
    out_container=None,
    scale_container=torch.float32,
):
    """三条通路共用的 golden 调用，返回 [out, quant_scale]；容器 dtype 由调用方决定。"""
    return list(
        golden_ada_layer_norm_quant(
            x,
            scale,
            shift,
            weight,
            bias,
            smooth_scales,
            epsilon,
            quant_mode,
            dst_type,
            out_container=out_container,
            scale_container=scale_container,
        )
    )


class AdaLayerNormQuantKernelSpec(_SpecBase):
    """AdaLayerNormQuant 的 kernel / GEIR 通路测试规范。

    参数序与 op_host/ada_layer_norm_quant_def.cpp 的输入一致（不含输出）：
        x, scale, shift, weight(OPTIONAL), bias(OPTIONAL), smooth_scales(OPTIONAL)
    张量为 numpy.ndarray（bf16 由 ml_dtypes.bfloat16 承载），属性走 kwargs（仅 epsilon）。
    可选输入未提供时收到 None。out 的 dstType 由 CSV output_dtypes[0] 推断（Promote 抹除后
    按用例名标记恢复），返回 dtype 跟随（可能已升精度的）output_dtypes 容器。
    golden 返回 numpy。third_party 使用 op-def 形参名的 XpuRef，不与 aclnn 口径混用。
    """

    def golden(
        x,
        scale,
        shift,
        weight=None,
        bias=None,
        smooth_scales=None,
        epsilon=DEFAULT_EPSILON,
        **kwargs,
    ):
        """返回 [out, quant_scale]（numpy），序同 CSV output_tensor_indexes。"""
        dst_type = _resolve_dst_type(None, kwargs)
        declared = list(kwargs.get("output_dtypes") or [None, None])
        out_t, quant_scale_t = _golden_pair(
            x,
            scale,
            shift,
            weight,
            bias,
            smooth_scales,
            epsilon,
            QUANT_MODE_DYNAMIC,
            dst_type,
            out_container=_container_dtype(declared[0], None),
            scale_container=_container_dtype(
                declared[1] if len(declared) > 1 else None, torch.float32
            ),
        )
        return [_to_numpy_like(out_t, out_t.dtype), quant_scale_t.numpy()]

    third_party = {"torch": AdaLayerNormQuantKernelXpuRef}


# --------------------------------------------------------------------------- #
# aclnn 通路
# --------------------------------------------------------------------------- #
class AclnnAdaLayerNormQuantSpec(_SpecBase):
    """aclnnAdaLayerNormQuant 的 aclnn 通路测试规范。

    形参与 aclnn_ada_layer_norm_quant.h 一一对应（含三个输出占位张量），全部按位置下发；
    张量为 host 侧 torch.Tensor，属性（epsilon / quantMode）亦按位置混排在张量之间。
    out 的 dstType 由占位张量 dtype 推断（Promote 抹除后按用例名标记恢复）；quantOffsetOptional
    必须为 None。golden 返回序与 CSV output_tensor_indexes=(6, 7) 即 (out, quantScale) 对齐。
    """

    def golden(
        x,
        scale,
        shift,
        weightOptional,
        biasOptional,
        smoothScalesOptional,
        epsilon=DEFAULT_EPSILON,
        quantMode=QUANT_MODE_DYNAMIC,
        out=None,
        quantScale=None,
        quantOffsetOptional=None,
        **kwargs,
    ):
        """返回 [out, quant_scale]；容器 dtype 跟随占位张量 out / quantScale。"""
        if quantOffsetOptional is not None:
            raise ValueError("quantOffsetOptional is not supported and must be nullptr")
        return _golden_pair(
            x,
            scale,
            shift,
            weightOptional,
            biasOptional,
            smoothScalesOptional,
            epsilon,
            quantMode,
            _resolve_dst_type(out, kwargs),
            out_container=_container_dtype(out, None),
            scale_container=_container_dtype(quantScale, torch.float32),
        )

    third_party = {"torch": AdaLayerNormQuantXpuRef}
