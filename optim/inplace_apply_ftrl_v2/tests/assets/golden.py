# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""
InplaceApplyFtrlV2 TestSpec (Kernel/GEIR pathway).

FTRL-Proximal V2 就地更新（含 l2_shrinkage），对标 tf.raw_ops.ApplyFtrlV2。

注册说明：
  本参考实现同时服务两个同构算子（同一 FTRL V2 计算，golden 均返回
  [var, accum, linear] 三输出）：
    - apply_ftrl_v2：查找 key 来自 def.cpp 的 opInterface.value；
    - inplace_apply_ftrl_v2：无 opInterface.value，key 默认为算子名。
  历史上仅注册了 inplace_apply_ftrl_v2，导致 ApplyFtrlV2 验证时
  golden/tolerance/third_party/customize_inputs 全部无法命中
  （验证报告 GOLDEN.01/1），现多 key 注册并补齐两个类名约定。
  另注册 E2E/TF 通路 api_name key（tf.raw_ops.*，下划线形式，与
  ttk_e2e CSV 的 api_name 一致），命中 InplaceApplyFtrlV2TfSpec。

精度策略：
  - TestSpec golden：全部输入以 FP64 计算并保留 FP64 输出，避免 FP16/BF16
    比较时先舍入到 FP32 中点、再降精度造成双重舍入。直接调用旧 golden
    函数仍保留其原有返回 dtype 约定。
  - ThirdPartyImpl：调用 TF ApplyFtrlV2 在原生 dtype 下计算，不做升精度操作。

超大输入：TF 图 proto 有 2GiB 硬限，超过时按 512MiB 分块逐段计算后拼接
（保留自远端 f31c267 "golden分块计算修复超大输入2GB限制"）。

输入说明：
  输入由 TTK 按 CSV 标准机制生成；仅以下两类用例通过 customize_inputs
  做定向注入（TTK 标准生成的盲区）：
  1. inf_nan_* 用例：注入固定非有限值梯度（NaN/INF 传播覆盖）
  2. data_range 第 3+ 元素：must-contain 边界值注入（TTK 只消费前两元素）
"""

import numpy as np

try:
    import tensorflow as tf

    # 不得在模块级调用 tf.compat.v1.disable_eager_execution()：TTK e2e worker 是
    # 长驻进程，golden 插件被惰性 exec 后进程级关闭 eager 会连带毒化后续输入
    # 生成（tf.Variable 变 RefVariable、EagerTensor 语义失效）。_compute 使用
    # 独立 v1 Graph + Session，eager 开启状态下同样可运行，无需全局关闭。
except ImportError:
    tf = None

__spec__ = {
    # CSV op_name 的三种历史写法都注册：
    #  - "ApplyFtrlV2"（CamelCase，CSV 原样 op_name，TTK>=2.8 直接用它查 key）
    #  - "apply_ftrl_v2"（snake，老版本 TTK 会归一化后再查）
    #  - "inplace_apply_ftrl_v2"（InplaceApplyFtrlV2 验证，key 默认为算子名）
    "ApplyFtrlV2": "ApplyFtrlV2TestSpec",
    "apply_ftrl_v2": "ApplyFtrlV2TestSpec",
    "inplace_apply_ftrl_v2": "InplaceApplyFtrlV2TestSpec",
    # E2E/TF 通路按 api_name 原样查 key（ttk_e2e CSV 中的 api_name 为
    # 下划线形式 tf.raw_ops.*，点分形式无法命中）：
    "tf.raw_ops.ApplyFtrlV2": "InplaceApplyFtrlV2TfSpec",
    "tf.raw_ops.ResourceApplyFtrlV2": "InplaceApplyFtrlV2TfSpec",
}

_TF_PROTO_LIMIT_BYTES = 2**31 - 1
_GOLDEN_CHUNK_BYTES = 512 * 1024 * 1024
# Bound TensorFlow graph/initializer copies when promoting large cases to FP64.
_HIGH_PRECISION_CHUNK_ELEMS = 1 << 20


def _to_scalar(x):
    arr = np.asarray(x)
    return float(arr.item()) if arr.size == 1 else float(arr.flat[0])


def _as_numpy(x):
    """输入统一转 numpy：kernel 通路收到 numpy；e2e/tf 通路收到
    tf.Tensor / tf.Variable（testcase.tensors 是框架张量），经 .numpy()
    / np.asarray 归一后复用同一套 numpy 计算。"""
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "numpy"):
        try:
            return x.numpy()
        except (TypeError, RuntimeError):
            pass
    return np.asarray(x)


def _np_to_tf_dtype(np_dtype):
    if np_dtype == np.dtype(np.float64):
        return tf.float64
    if np_dtype == np.dtype(np.float32):
        return tf.float32
    if np_dtype == np.dtype(np.float16):
        return tf.float16
    from ml_dtypes import bfloat16

    if np_dtype == np.dtype(bfloat16):
        return tf.bfloat16
    return tf.float32


def _is_low_precision(np_dtype):
    if np_dtype == np.dtype(np.float16):
        return True
    try:
        from ml_dtypes import bfloat16 as _bf16

        if np_dtype == np.dtype(_bf16):
            return True
    except ImportError:
        pass
    return np_dtype.kind == "V" and np_dtype.itemsize == 2


def _compute(var, accum, linear, grad, lr, l1, l2, l2_shrinkage, lr_power, tf_dtype):
    """Run tf.raw_ops.ApplyFtrlV2 in-process, return (var_new, accum_new, linear_new)."""
    g = tf.compat.v1.Graph()
    with g.as_default():
        v = tf.compat.v1.Variable(var, dtype=tf_dtype, use_resource=False)
        a = tf.compat.v1.Variable(accum, dtype=tf_dtype, use_resource=False)
        lin = tf.compat.v1.Variable(linear, dtype=tf_dtype, use_resource=False)
        gd = tf.compat.v1.constant(grad, dtype=tf_dtype)
        var_op = tf.raw_ops.ApplyFtrlV2(
            var=v,
            accum=a,
            linear=lin,
            grad=gd,
            lr=tf.constant(_to_scalar(lr), dtype=tf_dtype),
            l1=tf.constant(_to_scalar(l1), dtype=tf_dtype),
            l2=tf.constant(_to_scalar(l2), dtype=tf_dtype),
            l2_shrinkage=tf.constant(_to_scalar(l2_shrinkage), dtype=tf_dtype),
            lr_power=tf.constant(_to_scalar(lr_power), dtype=tf_dtype),
            use_locking=False,
            multiply_linear_by_lr=False,
        )
        init = tf.compat.v1.global_variables_initializer()
        with tf.compat.v1.Session() as sess:
            sess.run(init)
            var_val = sess.run(var_op)
            accum_val = sess.run(a)
            linear_val = sess.run(lin)
    return (np.asarray(var_val), np.asarray(accum_val), np.asarray(linear_val))


def apply_ftrl_v2_golden(
    var, accum, linear, grad, lr, l1, l2, l2_shrinkage, lr_power, **kwargs
):
    """FTRL-Proximal V2 就地更新 golden.

    FP16/BF16 输入在计算前统一升精度到 FP32；其余 dtype（含 TTK Promote
    升上来的 FP64/FP32）按传入精度直接计算，不做降级。计算完成后降回
    调用方期望的输出 dtype。超过 TF 图 proto 2GiB 限制时自动分块。
    返回 [var_new, accum_new, linear_new].
    """
    if tf is None:
        raise RuntimeError("tensorflow is required for ApplyFtrlV2 golden")

    # e2e/tf 通路入参是 tf.Tensor/tf.Variable，先归一为 numpy（kernel 通路
    # 原本就是 numpy，_as_numpy 原样透传）
    var = _as_numpy(var)
    accum = _as_numpy(accum)
    linear = _as_numpy(linear)
    grad = _as_numpy(grad)
    lr = _as_numpy(lr)
    l1 = _as_numpy(l1)
    l2 = _as_numpy(l2)
    l2_shrinkage = _as_numpy(l2_shrinkage)
    lr_power = _as_numpy(lr_power)

    out_dtype = var.dtype
    calc_dtype = var.dtype

    if _is_low_precision(calc_dtype):
        calc_dtype = np.dtype(np.float32)

    if calc_dtype != var.dtype:
        var = var.astype(calc_dtype)
        accum = accum.astype(calc_dtype)
        linear = linear.astype(calc_dtype)
        grad = grad.astype(calc_dtype)
        lr = np.asarray(lr).astype(calc_dtype)
        l1 = np.asarray(l1).astype(calc_dtype)
        l2 = np.asarray(l2).astype(calc_dtype)
        l2_shrinkage = np.asarray(l2_shrinkage).astype(calc_dtype)
        lr_power = np.asarray(lr_power).astype(calc_dtype)

    tf_dtype = _np_to_tf_dtype(calc_dtype)

    arrays = (np.asarray(var), np.asarray(accum), np.asarray(linear), np.asarray(grad))
    scalars = tuple(np.asarray(x) for x in (lr, l1, l2, l2_shrinkage, lr_power))

    total = arrays[0].size * arrays[0].dtype.itemsize
    if total > _TF_PROTO_LIMIT_BYTES:
        # 按扁平元素边界分块：arr[start:end] 对多维数组是首轴切片而非
        # 元素切片，必须先展平再分块，逐段计算后 reshape 回原 shape
        # （验证报告 GOLDEN.03/1：维度 ≥ 2 的超大输入曾在此 ValueError）。
        flat_arrays = tuple(np.asarray(arr).reshape(-1) for arr in arrays)
        chunk_elems = max(1, _GOLDEN_CHUNK_BYTES // arrays[0].dtype.itemsize)
        n = flat_arrays[0].size
        var_new = accum_new = linear_new = None
        for start in range(0, n, chunk_elems):
            end = min(start + chunk_elems, n)
            v3, a3, l3 = _compute(
                *(tuple(arr[start:end] for arr in flat_arrays) + scalars), tf_dtype
            )
            if var_new is None:
                var_new = np.empty(n, dtype=v3.dtype)
                accum_new = np.empty(n, dtype=a3.dtype)
                linear_new = np.empty(n, dtype=l3.dtype)
            var_new[start:end] = v3
            accum_new[start:end] = a3
            linear_new[start:end] = l3
        var_new = var_new.reshape(arrays[0].shape)
        accum_new = accum_new.reshape(arrays[1].shape)
        linear_new = linear_new.reshape(arrays[2].shape)
    else:
        var_new, accum_new, linear_new = _compute(*arrays + scalars, tf_dtype)

    return [
        var_new.astype(out_dtype),
        accum_new.astype(out_dtype),
        linear_new.astype(out_dtype),
    ]


def apply_ftrl_v2_high_precision_golden(
    var, accum, linear, grad, lr, l1, l2, l2_shrinkage, lr_power, **kwargs
):
    """Keep the reference in FP64 until the comparison applies output semantics.

    FP32 is insufficient at some FP16 rounding midpoints. In particular, the
    correct var value 5.513671404459223 can first round to 5.513671875 in FP32,
    then select the wrong FP16 neighbor when the native third party overflows.
    """
    inputs = tuple(
        _as_numpy(value)
        for value in (var, accum, linear, grad, lr, l1, l2, l2_shrinkage, lr_power)
    )
    if inputs[0].size <= _HIGH_PRECISION_CHUNK_ELEMS:
        promoted = tuple(np.asarray(value, dtype=np.float64) for value in inputs)
        return apply_ftrl_v2_golden(*promoted, **kwargs)

    # This update is elementwise. Chunk before promotion so graph constants,
    # initializers, and their serialized copies do not scale with the full input.
    arrays = tuple(value.reshape(-1) for value in inputs[:4])
    scalars = tuple(np.asarray(value, dtype=np.float64) for value in inputs[4:])
    results = [np.empty(value.size, dtype=np.float64) for value in inputs[:3]]
    for start in range(0, arrays[0].size, _HIGH_PRECISION_CHUNK_ELEMS):
        end = min(start + _HIGH_PRECISION_CHUNK_ELEMS, arrays[0].size)
        chunk = tuple(
            np.asarray(value[start:end], dtype=np.float64) for value in arrays
        )
        outputs = apply_ftrl_v2_golden(*chunk, *scalars, **kwargs)
        for result, output in zip(results, outputs):
            result[start:end] = output.reshape(-1)
    return [result.reshape(value.shape) for result, value in zip(results, inputs[:3])]


class _TfApplyFtrlV2:
    """TF ApplyFtrlV2 reference — computes in native dtype, no FP32 promotion."""

    def __init__(self, *, use_locking=False, **kwargs):
        self.use_locking = bool(use_locking)

    def __call__(
        self, var, accum, linear, grad, lr, l1, l2, l2_shrinkage, lr_power, **kwargs
    ):
        if tf is None:
            raise RuntimeError("tensorflow is required for ApplyFtrlV2 ThirdPartyImpl")

        def to_np(t):
            if hasattr(t, "numpy"):
                try:
                    return t.numpy()
                except (TypeError, RuntimeError):
                    pass
            if hasattr(t, "detach"):
                t = t.detach().cpu()
            if hasattr(t, "float") and str(getattr(t, "dtype", "")) == "torch.bfloat16":
                return t.float().numpy()
            return np.asarray(t)

        var_np = to_np(var)
        accum_np = to_np(accum)
        linear_np = to_np(linear)
        grad_np = to_np(grad)
        lr_np = to_np(lr)
        l1_np = to_np(l1)
        l2_np = to_np(l2)
        l2_shrinkage_np = to_np(l2_shrinkage)
        lr_power_np = to_np(lr_power)

        tf_dtype = _np_to_tf_dtype(var_np.dtype)

        return _compute(
            var_np,
            accum_np,
            linear_np,
            grad_np,
            lr_np,
            l1_np,
            l2_np,
            l2_shrinkage_np,
            lr_power_np,
            tf_dtype,
        )


class ApplyFtrlV2TestSpec:
    """ApplyFtrlV2 kernel TestSpec (Kernel/GEIR pathway)."""

    @staticmethod
    def customize_inputs(
        var, accum, linear, grad, lr, l1, l2, l2_shrinkage, lr_power, **kwargs
    ):
        """TTK 标准生成之外的两类定向注入：
        1. inf_nan_* 用例：固定非有限值梯度（NaN/INF 传播覆盖）
        2. data_range 第 3+ 元素：must-contain 边界值注入
        其余输入原样透传。"""
        inputs = [var, accum, linear, grad, lr, l1, l2, l2_shrinkage, lr_power]
        testcase_name = kwargs.get("testcase_name", "")
        ranges = kwargs.get("input_ranges") or ((None, None),) * len(inputs)

        if testcase_name.startswith("inf_nan_"):
            inputs[1] = np.zeros_like(np.asarray(inputs[1]))
            inputs[3] = np.array(inputs[3], copy=True)
            inputs[3].flat[0] = np.nan
            if inputs[3].size > 1:
                inputs[3].flat[1] = np.inf
            return tuple(inputs)

        for idx, value in enumerate(inputs):
            rg = ranges[idx] if idx < len(ranges) else None
            if (
                rg
                and len(rg) > 2
                and hasattr(value, "flat")
                and getattr(value, "size", 0) > 0
            ):
                arr = np.array(value, copy=True)
                for must_idx, must_val in enumerate(rg[2:]):
                    if arr.size > must_idx:
                        arr.flat[must_idx] = must_val
                inputs[idx] = arr

        return tuple(inputs)

    golden = staticmethod(apply_ftrl_v2_high_precision_golden)
    third_party = {"tf": _TfApplyFtrlV2}
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"},
        "bfloat16": {"standard": "cross_check", "level": "L1"},
    }


def tf_golden(
    var,
    accum,
    linear,
    grad,
    lr,
    l1,
    l2,
    l2_shrinkage,
    lr_power,
    use_locking=False,
    **kwargs,
):
    """TF 通路参考真值——复用 kernel golden 的数学。"""
    del use_locking, kwargs
    return apply_ftrl_v2_golden(
        var, accum, linear, grad, lr, l1, l2, l2_shrinkage, lr_power
    )


class InplaceApplyFtrlV2TfSpec:
    golden = staticmethod(tf_golden)
    # 三方标杆须用类形式：xpu server 直接以张量调用字符串 API，而
    # ResourceApplyFtrlV2 是 resource op（var/accum/linear 须包 tf.Variable
    # 传 .handle 并回读更新值），_TfApplyFtrlV2 类内自行完成 Variable 包装。
    third_party = {"tf": _TfApplyFtrlV2}
    tolerance = {
        "float32": {"standard": "cross_check", "level": "L1"},
        "float16": {"standard": "cross_check", "level": "L1"},
    }


# 类名约定查找的别名：inplace_apply_ftrl_v2（3 输出原地变体）按约定
# 类名 InplaceApplyFtrlV2TestSpec 查找时命中同一 Spec。
InplaceApplyFtrlV2TestSpec = ApplyFtrlV2TestSpec


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    v = rng.standard_normal(8).astype(np.float32)
    a = np.abs(rng.standard_normal(8)).astype(np.float32) + 0.1
    ln = rng.standard_normal(8).astype(np.float32)
    g = rng.standard_normal(8).astype(np.float32)
    vo, ao, lo = ApplyFtrlV2TestSpec.golden(v, a, ln, g, 0.1, 0.01, 0.001, 0.0, -0.5)
    assert vo.shape == v.shape and vo.dtype == np.float64
    g0 = np.zeros_like(g)
    _, ao0, _ = ApplyFtrlV2TestSpec.golden(v, a, ln, g0, 0.1, 0.01, 0.001, 0.0, -0.5)
    assert np.array_equal(ao0, a), "accum invariant violated"
    print("golden self-smoke OK")
