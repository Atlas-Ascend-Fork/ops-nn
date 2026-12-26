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
"""non_zero 的 TTK 三方 Golden（Kernel / GEIR / ACLNN / TF / ONNX）。

真值来源：`ops-nn/index/non_zero/tests/assets/golden.py`（本文件由其移植），
语义为 NumPy/PyTorch `nonzero`：按行优先（C 序）返回全部非零元素的坐标。
零值判定与 numpy 一致：`-0.0` 为假，`NaN`/`±Inf`/次正规数（非零）为真。

各通路语义差异（不可互相投影）：
  - Kernel / GEIR（REG_OP `NonZero`）：`transpose=false` → `y=[N,D]`，
    `transpose=true` → `[D,N]`；输出 dtype 由属性 `dtype` 决定，
    GE `ge::DataType` 枚举 `DT_INT32=3` / `DT_INT64=9`（见 `graph/c_types.h`）。
  - ACLNN（`aclnnNonzero(self, out)`）：`out` 恒 int64、恒 `[N,D]`（V1 隐含
    transpose=false）；空输入时 op_api 直接返回成功（N=0）。
  - TF（`tf.nonzero`）：返回 `[N,D]`、int64；插件把属性 `output_type` 原样
    SetAttr 为 GE `dtype`（TF 与 GE 的 int32/int64 枚举同为 3/9），因此按
    `output_type` 决定 golden 输出 dtype。
  - ONNX（`onnx.NonZero`）：返回 `[D,N]`、int64（等价 transpose=true）。
    TTK 的 onnx 域默认用 ReferenceEvaluator 作参照；本 spec 注册后按其优先级
    接管，输出与 ReferenceEvaluator 同构。

注册名（= CSV 的 op_name / api_name）：
  Kernel/GEIR: `non_zero`（GEIR 兼容 `NonZero`）
  ACLNN      : `aclnnNonzero`
  E2E TF     : `tf.nonzero`
  E2E ONNX   : `onnx.NonZero`

映射到 CSV 实证：kernel/geir/tf/onnx 的 L0 各 52 条、aclnn L0 53 条，
坐标输出逐元素整数，精度标准为 `binary_equal`。

消费方式：
  python3 -m ttk kernel -i tests/non_zero/kernel/non_zero_l0_functional.csv --plugin tests/non_zero/golden.py
  python3 -m ttk geir   -i tests/non_zero/geir/non_zero_l0_functional.csv   --plugin tests/non_zero/golden.py
  python3 -m ttk aclnn  -i tests/non_zero/aclnn/aclnnNonzero_l0_functional.csv --plugin tests/non_zero/golden.py
  python3 -m ttk e2e    -i tests/non_zero/tf/non_zero_tf_l0.csv             --plugin tests/non_zero/golden.py
  python3 -m ttk e2e    -i tests/non_zero/onnx/non_zero_onnx_l0.csv         --plugin tests/non_zero/golden.py

ONNX 通路注意事项（TTK 能力边界，非本 golden 限制）：
  - TTK 支持 `onnx.<OpType>` 的 e2e：atc 编译 .om → aclmdl 执行，golden 由
    ReferenceEvaluator 或本 spec 提供；
  - onnx 域不支持 `--backend npusim`、不支持三方 XPU（`third_party`/`--dump xpu`），
    因为 onnx 域无框架 API 分发通道；
  - `--backend cpu` 仅用于 golden/输入生成，设备执行需要 NPU 后端与 atc。
"""

import numpy as np

__spec__ = {
    "non_zero": "NonZeroKernelTestSpec",
    # GEIR 可能用 REG_OP 驼峰名注册
    "NonZero": "NonZeroKernelTestSpec",
    "aclnnNonzero": "NonZeroAclnnTestSpec",
    "tf.nonzero": "NonZeroTfTestSpec",
    "onnx.NonZero": "NonZeroOnnxTestSpec",
}

# 旧插件系统（__golden__ 按通路 + 算子名注册）兼容；新系统 __spec__ 优先。
__golden__ = {
    "kernel": {"non_zero": "non_zero_golden"},
    "geir": {"non_zero": "non_zero_golden"},
    "aclnn": {"aclnnNonzero": "aclnn_nonzero_golden"},
    "e2e": {"tf.nonzero": "tf_nonzero_golden", "onnx.NonZero": "onnx_nonzero_golden"},
}

# 输出为整数坐标，必须逐 bit 相等。
_TOLERANCE = {
    "int32": {"standard": "binary_equal"},
    "int64": {"standard": "binary_equal"},
}

_GE_DTYPE_INT32 = 3
_GE_DTYPE_INT64 = 9
_GE_DTYPE_NAME = {_GE_DTYPE_INT32: "int32", _GE_DTYPE_INT64: "int64"}


# ---------------------------------------------------------------------------
# 通用工具
# ---------------------------------------------------------------------------
def _as_numpy(value):
    """torch / tf / numpy → numpy；bfloat16 无法直接 numpy 时按数值等价升 fp32。"""
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        arr = value
    elif hasattr(value, "detach"):  # torch.Tensor
        tensor = value.detach().cpu()
        try:
            arr = tensor.numpy()
        except TypeError:  # torch.bfloat16 无 numpy 视图
            arr = tensor.float().numpy()
    elif hasattr(value, "numpy"):  # tf.Tensor / tf.Variable
        arr = np.asarray(value.numpy())
    else:
        arr = np.asarray(value)
    if arr.dtype.name == "bfloat16":
        # ml_dtypes.bfloat16 → float32 是精确转换，零/非零语义不变。
        arr = arr.astype(np.float32)
    return arr


def _as_transpose(value, default=False):
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1")
    return bool(value)


def _attr(kwargs, name, direct=None):
    """读取属性：优先显式形参，其次 kwargs 直传，最后 kwargs['attributes']。"""
    if direct is not None:
        return direct
    if name in kwargs:
        return kwargs[name]
    attributes = kwargs.get("attributes")
    if isinstance(attributes, dict):
        return attributes.get(name)
    return None


def _dtype_from_enum(value):
    if value is None:
        return None
    try:
        key = int(value)
    except (TypeError, ValueError):
        name = str(value).strip().lower()
        return name if name in ("int32", "int64") else None
    return _GE_DTYPE_NAME.get(key)


def _declared_output_dtype(kwargs, direct_enum=None, default="int64"):
    """输出 dtype：几何元信息优先，其次 GE 枚举属性，最后 default。"""
    outs = kwargs.get("output_dtypes")
    if outs:
        name = str(outs[0]).strip().lower()
        if name in ("int32", "int64"):
            return name
    for attr_name in ("output_type", "dtype"):
        name = _dtype_from_enum(
            _attr(kwargs, attr_name, direct_enum if attr_name == "dtype" else None)
        )
        if name:
            return name
    dtypes = kwargs.get("tensor_dtypes")
    if dtypes:
        # aclnn/e2e：输出槽在张量列表末尾
        name = str(dtypes[-1]).strip().lower()
        if name in ("int32", "int64"):
            return name
    return default


def _nonzero(x, transpose):
    """按 numpy 语义取非零坐标；transpose=True → [D,N]，否则 [N,D]。

    0 维标量按 kernel `EnsureNotScalar`（视为 [1]）处理；np.nonzero 本身拒绝
    0 维输入，因此这里先 reshape。
    """
    arr = _as_numpy(x)
    if arr.ndim == 0:
        arr = arr.reshape(1)
    indices = np.nonzero(arr)
    if transpose:
        return (
            np.stack(indices, axis=0) if indices else np.zeros((0, 0), dtype=np.int64)
        )
    return (
        np.stack(indices, axis=1)
        if indices
        else np.zeros((0, arr.ndim), dtype=np.int64)
    )


def _cast(ret, dtype_name):
    return ret.astype(np.dtype(dtype_name), copy=False)


# ---------------------------------------------------------------------------
# 各通路 golden
# ---------------------------------------------------------------------------
def non_zero_golden(x, transpose=False, dtype=None, **kwargs):
    """Kernel / GEIR：REG_OP `NonZero`。

    `transpose` 为属性（bool）；`dtype` 为 GE 枚举属性（3=int32/9=int64）。
    框架元信息 `output_dtypes` 存在时以其为准（TTK 由用例解析）。
    """
    output_dtype = _declared_output_dtype(kwargs, dtype)
    ret = _nonzero(x, _as_transpose(transpose, default=False))
    return [_cast(ret, output_dtype)]


def aclnn_nonzero_golden(self, out=None, *args, **kwargs):
    """ACLNN：`aclnnNonzero(self, out)`（workspace/executor 不入 golden）。

    输出恒 int64、恒 [N,D]；`out` 占位仅用于 dtype 提示，真值按自身语义计算
    后返回（形状不一致由框架 compare 报出，golden 不掩蔽）。
    """
    output_dtype = _declared_output_dtype(kwargs, default="int64")
    ret = _nonzero(self, transpose=False)
    return [_cast(ret, output_dtype)]


def tf_nonzero_golden(x, output_type=None, **kwargs):
    """E2E TF：`tf.nonzero(x)` → [N,D]；dtype 由插件透传的 output_type 决定。"""
    output_dtype = _declared_output_dtype(kwargs, output_type, default="int64")
    ret = _nonzero(x, transpose=False)
    return [_cast(ret, output_dtype)]


def onnx_nonzero_golden(x, **kwargs):
    """E2E ONNX：`NonZero` → [D,N]、int64（插件固定 transpose=true）。"""
    del kwargs
    return [_cast(_nonzero(x, transpose=True), "int64")]


# ---------------------------------------------------------------------------
# 三方标杆（cross_check / XPU；onnx 域无三方通路）
# ---------------------------------------------------------------------------
class TorchNonZeroImpl:
    """torch.nonzero 三方实现：坐标顺序与 numpy 一致。"""

    def __init__(self, x, transpose=False, **kwargs):
        import torch

        del kwargs
        self.x = x if isinstance(x, torch.Tensor) else torch.as_tensor(_as_numpy(x))
        self.transpose = _as_transpose(transpose, default=False)

    def __call__(self, **kwargs):
        del kwargs
        indices = self.x.nonzero()
        return [indices.t() if self.transpose else indices]


class TfNonZeroImpl:
    """tf.nonzero 三方实现（TF 通路 cross_check 用）。"""

    def __init__(self, x, **kwargs):
        import tensorflow as tf

        del kwargs
        self.x = tf.convert_to_tensor(_as_numpy(x))

    def __call__(self, **kwargs):
        import tensorflow as tf

        del kwargs
        return [tf.nonzero(self.x)]


class AclnnThirdPartyImpl:
    """aclnn 三方：C 形参序里第一个张量为 self（类形式按名绑定不可靠，用 *args）。"""

    def __init__(self, *args, **kwargs):
        import torch

        del kwargs
        self.x = next((a for a in args if isinstance(a, torch.Tensor)), None)
        if self.x is None:
            tensors = [a for a in args if torch.is_tensor(a)]
            self.x = tensors[0]

    def __call__(self, **kwargs):
        del kwargs
        return [self.x.nonzero()]


# ---------------------------------------------------------------------------
# TestSpec
# ---------------------------------------------------------------------------
class NonZeroKernelTestSpec:
    """Kernel/GEIR：transpose 控制输出方向，dtype 属性（3/9）控制输出 dtype。"""

    golden = staticmethod(non_zero_golden)
    third_party = {"torch": TorchNonZeroImpl}
    tolerance = _TOLERANCE


class NonZeroAclnnTestSpec:
    """ACLNN V1：out 恒 int64、恒 [N,D]。"""

    golden = staticmethod(aclnn_nonzero_golden)
    third_party = {"torch": AclnnThirdPartyImpl}
    tolerance = _TOLERANCE


class NonZeroTfTestSpec:
    """E2E TF：tf.nonzero → [N,D]，dtype 随 output_type（3/9）。"""

    golden = staticmethod(tf_nonzero_golden)
    third_party = {"tf": TfNonZeroImpl}
    tolerance = _TOLERANCE


class NonZeroOnnxTestSpec:
    """E2E ONNX：NonZero → [D,N]、int64；onnx 域不支持三方 XPU。"""

    golden = staticmethod(onnx_nonzero_golden)
    tolerance = _TOLERANCE
