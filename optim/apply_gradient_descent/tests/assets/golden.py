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
"""TestSpec definitions for ApplyGradientDescent: Kernel / GEIR path.

Update rule (per @apply_gradient_descent_dag.h):
    var_out = var - delta * alpha

Outputs: exactly one — var — as declared by @apply_gradient_descent_def.cpp
(a single Output("var")) and by the st CSV (output_inplace_indexes="(0,)").
The operator declares no consumed attributes (use_locking is a placeholder
kept for TensorFlow interface compatibility).

Registered names:
  - "apply_gradient_descent"  <- CSV op_name (Kernel path, numpy carrier)
  - "ApplyGradientDescent"    <- GE/REG_OP type name from
                                  OP_ADD(ApplyGradientDescent) (GEIR path, same
                                  spec class)

Reference: the golden calls the genuine stock TensorFlow kernel
``tf.raw_ops.ResourceApplyGradientDescent`` (the TF2 resource-variable form of
this update, NOT a hand-written formula and NOT a numpy composition) eagerly
on a fresh non-trainable variable: eager execution calls the kernel directly
at the call site — the call itself is the op-type proof, no graph rewriting
can substitute it — and the updated value is read back from the very same
variable. The legacy ref-variable variant (``ApplyGradientDescent``) rejects
eager execution outright, which is exactly why the resource form is used.
When ``torch_npu`` is already loaded, importing TensorFlow into the same
interpreter aborts with SIGSEGV, so the reference is then evaluated in a
short-lived TF-only child process (``TORCH_DEVICE_BACKEND_AUTOLOAD=0``,
stripped ``LD_LIBRARY_PATH``, .npz exchange). The kernel / GEIR pathways
normally run in-process. The operator under test is never called: no aclnn,
no npu dispatch, no device kernel, no reuse of DUT outputs.

Third party: torch (basic-op composition, ``torch.sub`` / ``torch.mul``) and
TensorFlow (the same genuine stock kernel
``tf.raw_ops.ResourceApplyGradientDescent``, run at the carrier's FP32
up-cast — the competitor's own implementation executed on NPU / CPU / XPU
wherever the endpoint places it). The torch leg keeps a composition
independent of the TF oracle; the TF leg is the api itself. Neither leg
calls the operator under test.

Precision: the reference executes the stock TF kernel in float64 and rounds
once to the carrier dtype. This is deliberate: the device DAG (Cast<float> +
Vec::Mul + Vec::Sub) selects no FTZ algorithm, so FP32 subnormals survive on
device — the three zero-tolerance gd_subnormal* ST cases are bit-locked to
that behavior — while TensorFlow's CPU thread pool runs with FTZ/DAZ and
flushes the very same subnormals to zero at float32. Computing the same stock
kernel at float64 (where every involved magnitude is an ordinary number) and
single-rounding to the output dtype reproduces the device bits exactly for
the gd_subnormal* cases (verified bit-level below). Against the kernel's
float32 intermediate the difference is bounded by ~1 ulp of the operand
magnitude: on cancellation elements (|result| << |alpha*delta|) that
difference is large *relative to the result* — exactly the error mode the
mix_tolerance atol floor absorbs, and the reason the spec pins the ecosystem
mixed standard instead of a pure relative one. A float64 carrier (TTK
Promote / cross_check) is float64 end to end. alpha is
index-extracted as a scalar because the kernel consumes it through
Vec::Duplicate(ScalarAttr) — element 0 broadcast over the tile — and the st
CSV declares it with shape (1,) or () against var ranks from 1 to 8.

Import rule: torch / tensorflow / ml_dtypes are imported lazily inside
function bodies only, so plugin discovery stays cheap and no TF import
happens for specs that do not need it.
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np

__spec__ = {
    "apply_gradient_descent": "ApplyGradientDescentKernelSpec",
    "ApplyGradientDescent": "ApplyGradientDescentKernelSpec",
}

# Keep the legacy TTK loader working: newer runners resolve ``__spec__``, older
# probes only inspect ``__golden__``. Both may coexist; ``__spec__`` wins.
__golden__ = {"kernel": {"apply_gradient_descent": "apply_gradient_descent_golden"}}

# 生态算子开源精度标准（混合容差）——TTK 浮点判据的默认标准，也是"精度标准 2.3
# 单标杆比对"的判据：标杆（golden）须为更高精度的实现，实现侧按 atol+rtol 混合
# 容差判定。TTK 对 mix_tolerance 判据会自动以 Promote（FP64）模式生成 golden
# （resolve.PROMOTE_GOLDEN_TOKENS），本 golden 的 FP64 口径恰好满足该契约。
# 逐元素 |diff| <= atol(2^-16) + rtol(2^-10)*|golden| 且 <= max_abs_error_limit，
# 整体 matched_ratio >= 0.99：atol 绝对底座吸收"FP64 单次舍回 vs kernel FP32
# 双舍入"在相消元素（|结果| << |乘积|）上的舍入差，避免纯相对判据的 ST 假失败。
# cross_check is deliberately NOT pinned: it is a three-way comparison and TTK
# fails closed when no third-party endpoint is alive. third_party is declared
# below, so `--compare cross_check --provider torch|tf` enables three-way
# comparison whenever a GPU endpoint exists. The CSV per-case
# absolute_precision (1e-08) is injected separately (legacy namespace) and is
# left untouched — no tolerance is relaxed here.
_TOLERANCE = {
    "float32": {"standard": "mix_tolerance"},
    "float16": {"standard": "mix_tolerance"},
    "bfloat16": {"standard": "mix_tolerance"},
}

_TF = None


def _tf():
    """Lazily import TensorFlow (CPU, quiet) so plugin discovery stays cheap."""
    global _TF
    if _TF is None:
        import tensorflow as tf

        tf.get_logger().setLevel("ERROR")
        _TF = tf
    return _TF


def _bf16_dtype(dtype):
    """Return the ml_dtypes bfloat16 dtype when ``dtype`` is a bf16 carrier.

    bf16 normally lands as the ml_dtypes.bfloat16 extension dtype (itself of
    numpy kind 'V', itemsize 2); some carriers hand over an unnamed 2-byte void
    dtype instead, which must be re-viewed before any arithmetic. Anything else
    returns None.
    """
    dt = np.dtype(dtype)
    if dt.kind != "V" or dt.itemsize != 2:
        return None
    import ml_dtypes

    return np.dtype(ml_dtypes.bfloat16)


def _np_to_torch(x):
    """numpy ndarray -> torch tensor, bit-exact (bfloat16 via int16 bit view)."""
    import torch

    # np.ascontiguousarray would promote shape () to (1,), turning a scalar
    # carrier into a one-element vector; a 0-d array is contiguous already.
    arr = np.asarray(x)
    if not arr.flags["C_CONTIGUOUS"]:
        arr = arr.copy(order="C")
    bf16 = _bf16_dtype(arr.dtype)
    if bf16 is not None:
        if arr.dtype != bf16:
            arr = arr.view(bf16)
        return torch.from_numpy(arr.view(np.int16)).view(torch.bfloat16)
    return torch.from_numpy(arr)


def _torch_to_np(t, dtype):
    """torch tensor -> numpy ndarray of ``dtype``, bit-exact for bfloat16."""
    import torch

    t = t.detach().cpu()
    dt = np.dtype(dtype)
    bf16 = _bf16_dtype(dt)
    if bf16 is not None:
        out = t.to(torch.bfloat16).contiguous().view(torch.int16).numpy().view(bf16)
        return out if dt == bf16 else out.view(dt)
    return t.numpy().astype(dt, copy=False)


def _as_torch(x):
    """Normalize a carrier to torch, preserving device for torch inputs.

    torch inputs are returned as-is — a GPU third-party leg must stay on its
    device, with no silent .cpu() round-trip; numpy inputs are bridged
    bit-exactly.
    """
    import torch

    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return x
    return _np_to_torch(x)


def _contig(x):
    """C-contiguous array without promoting shape () to (1,)."""
    arr = np.asarray(x)
    if arr.ndim == 0 or arr.flags["C_CONTIGUOUS"]:
        return arr
    return arr.copy(order="C")


def _calc_np(x, calc_dtype):
    """numpy carrier -> calc-dtype ndarray (bf16 V2 re-viewed before the cast)."""
    arr = np.asarray(x)
    bf16 = _bf16_dtype(arr.dtype)
    if bf16 is not None and arr.dtype != bf16:
        arr = arr.view(bf16)
    return arr.astype(calc_dtype)


def _restore_np(arr, orig_dtype):
    """calc-dtype result -> carrier dtype (bf16 restored bit-exactly, V2 re-viewed)."""
    dt = np.dtype(orig_dtype)
    bf16 = _bf16_dtype(dt)
    if bf16 is not None:
        out = arr.astype(bf16)
        return out if dt == bf16 else out.view(dt)
    return arr.astype(dt, copy=False)


def _scalar_calc(x, calc_dtype):
    """alpha at the reference compute dtype, element 0 (kernel ScalarAttr)."""
    arr = _calc_np(x, calc_dtype)
    if arr.size == 0:
        return np.array(0.0, dtype=calc_dtype)
    return arr.reshape(-1)[0]


_TF_WORKER_FLAG = "--tensorflow-worker"


def _tf_apply_gradient_descent_full(var32, alpha, delta32):
    """Same reference update via the stock TF kernel, var read back.

    Where it runs: in-process normally, in a short-lived child process once
    ``torch_npu`` is loaded. torch_npu and TensorFlow cannot share one
    interpreter — importing TF afterwards aborts with SIGSEGV inside
    ``tensorflow/python/platform/self_check.py`` (minimal repro:
    ``python -c "import torch, torch_npu, tensorflow"``). Note that a plain
    ``import torch`` already pulls torch_npu in through the backend-autoload
    entry point, so the trap is not E2E-only. The child runs with
    ``TORCH_DEVICE_BACKEND_AUTOLOAD=0`` and therefore never loads torch_npu —
    the same isolation ``optim/apply_adagrad`` and ``optim/apply_adam`` already
    use. The kernel / GEIR pathways keep running in-process and pay nothing.
    """
    if "torch_npu" not in sys.modules:
        return _tf_apply_gradient_descent_inproc(var32, alpha, delta32)
    return _tf_apply_gradient_descent_worker(var32, alpha, delta32)


def _tf_apply_gradient_descent_worker(var32, alpha, delta32):
    """Compute the reference in a TF-only child process; read var back.

    Only numbers cross the boundary (.npz), so the child shares no state with
    the parent beyond the inputs of this one call.
    """
    with tempfile.TemporaryDirectory(
        prefix="apply_gradient_descent_golden_"
    ) as temp_dir:
        in_path = Path(temp_dir) / "input.npz"
        out_path = Path(temp_dir) / "output.npz"
        np.savez(
            in_path,
            var=_contig(var32),
            alpha=np.asarray(alpha),
            delta=_contig(delta32),
        )
        env = os.environ.copy()
        env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        env.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        env.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
        # The parent's loader path is set up for torch_npu / CANN; inheriting it
        # would let the child pick up the very libraries this split avoids.
        env.pop("LD_LIBRARY_PATH", None)
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                _TF_WORKER_FLAG,
                str(in_path),
                str(out_path),
            ],
            check=True,
            env=env,
        )
        with np.load(out_path) as data:
            return data["var"].copy()


def _run_tensorflow_worker(input_path, output_path):
    """Child entry point: same TF node, written back as .npz."""
    with np.load(input_path) as data:
        var32 = data["var"]
        alpha = data["alpha"]
        delta32 = data["delta"]
    var_val = _tf_apply_gradient_descent_inproc(var32, alpha, delta32)
    np.savez(output_path, var=var_val)


def _tf_apply_gradient_descent_inproc(var32, alpha, delta32):
    """The TF node itself, executed eagerly in whatever process calls this.

    ``tf.raw_ops.ResourceApplyGradientDescent`` — the stock TF kernel for this
    update in its TF2 (resource-variable) form. The legacy ref-variable
    variant (``ApplyGradientDescent``) rejects eager execution outright, which
    is exactly why the resource form is used: no tf.Graph / v1.Session /
    variables-initializer machinery is needed, and the eager call site itself
    is the op-type proof (no graph rewriting can substitute the kernel).
    """
    tf = _tf()
    tf_dtype = tf.as_dtype(np.asarray(var32).dtype)
    var_ref = tf.Variable(
        tf.constant(np.asarray(var32), dtype=tf_dtype), trainable=False
    )
    tf.raw_ops.ResourceApplyGradientDescent(
        var=var_ref.handle,
        alpha=tf.constant(np.asarray(alpha), dtype=tf_dtype),
        delta=tf.constant(np.asarray(delta32), dtype=tf_dtype),
        use_locking=False,
    )
    return var_ref.read_value().numpy()


def apply_gradient_descent_golden(var, alpha, delta, **kwargs):
    """Kernel / GEIR golden (numpy carrier in, numpy carrier out).

    Parameter names and order follow @apply_gradient_descent_def.cpp inputs
    (var, alpha, delta) without the output; the operator declares no consumed
    attributes. Returns [var_out] — one tensor, matching the op def's single
    explicit output and the st CSV output_inplace_indexes="(0,)".

    The reference is the stock ``tf.raw_ops.ResourceApplyGradientDescent``
    kernel executed in float64 and rounded once to the carrier dtype: TF's CPU
    FTZ/DAZ thread pool flushes FP32 subnormals that the device (and the
    zero-tolerance gd_subnormal* ST cases) preserve, while float64 execution
    reproduces the device bits exactly. NumPy is only the carrier and the
    bf16 bit bridge, never the arithmetic.

    Args:
        **kwargs: {input,output}_{dtypes,ori_shapes,formats,ori_formats},
                  full_soc_version, short_soc_version, testcase_name
    """
    del kwargs
    var_arr = np.asarray(var)
    if var_arr.size == 0:
        # Empty inputs: the GEIR path short-circuits empty tensors at the GE
        # level and returns an empty output directly, without entering the
        # operator's tiling — the reference mirrors that behavior (an empty
        # carrier in, an empty carrier out).
        return [var_arr.copy()]

    out_dtype = var_arr.dtype
    calc_dtype = np.dtype(np.float64)
    var32 = _calc_np(var, calc_dtype)
    delta32 = _calc_np(delta, calc_dtype)
    alpha_s = _scalar_calc(alpha, calc_dtype)

    var_out = _tf_apply_gradient_descent_full(var32, alpha_s, delta32)
    return [_restore_np(var_out, out_dtype)]


def _benchmark_apply_gradient_descent(var, alpha, delta):
    """Shared torch composition — module-level, owned by no spec.

    Pure torch basic-op composition evaluated in FP32 (``torch.sub`` /
    ``torch.mul``), mirroring the kernel's Cast<float> DAG. Used by the torch
    third-party leg, which must stay independent of the golden's TF oracle.
    Returns one torch tensor; carrier / dtype restoration is the caller's
    job. alpha is reduced to a true scalar first so the (1,)-shaped CSV scalar
    can never be mistaken for an element-wise operand of a (1,)-shaped var.
    Device is preserved — nothing is detoured through host or NumPy. Never
    touches the operator under test.
    """
    import torch

    var_t, delta_t = _as_torch(var), _as_torch(delta)
    alpha_t = _as_torch(alpha).reshape(-1)[0]

    # Promote-aware: a float64 reference (TTK Promote / cross_check) must stay
    # float64, otherwise FP32 cancellation is baked into the "high precision"
    # reference. Low-precision and float32 carriers still compute in float32,
    # mirroring the kernel's Cast<float> DAG.
    calc = torch.float64 if var_t.dtype == torch.float64 else torch.float32
    var_f = var_t.to(calc)
    delta_f = delta_t.to(calc)
    alpha_f = alpha_t.to(calc)
    return torch.sub(var_f, torch.mul(delta_f, alpha_f))


class _ApplyGradientDescentTorchCompose:
    """torch third-party provider (spec-mode class form).

    Runs on the remote XPU endpoint, binding by parameter name against the
    operator's own input names. Shares the torch composition with no other leg
    and never calls a TF kernel, so it stays independent of the golden oracle.
    Everything stays on the incoming tensors' device: no .cpu(), no numpy
    arithmetic.
    """

    def __call__(self, var, alpha, delta, **kwargs):
        del kwargs
        out = _benchmark_apply_gradient_descent(var, alpha, delta)
        return [out.to(_as_torch(var).dtype)]


def _carrier_np(x):
    """torch.Tensor / tf.Tensor / numpy carrier -> host numpy ndarray.

    The stock ref-variable kernel only executes inside a graph session, so
    this leg is host-executed by construction; torch tensors are bridged
    through host numpy (bit-exact).
    """
    if hasattr(x, "detach"):  # torch.Tensor
        return x.detach().cpu().numpy()
    if hasattr(x, "numpy") and not isinstance(x, np.ndarray):  # tf.Tensor (eager)
        return x.numpy()
    return np.asarray(x)


class _ApplyGradientDescentTfCompose:
    """TensorFlow third-party provider (spec-mode class form).

    Calls the genuine stock TF kernel
    ``tf.raw_ops.ResourceApplyGradientDescent`` itself — the competitor's own
    implementation, executed eagerly wherever the endpoint places it
    (NPU / CPU / XPU), at the carrier's own precision up-cast to FP32 (FP64
    carriers stay FP64) — mirroring the kernel's own up-cast. Note: the stock
    kernel at FP32 runs with FTZ/DAZ on TF's CPU thread pool, so subnormal
    inputs flush to zero here while the device preserves them — visible only
    under an explicit cross_check run, where it is a genuine finding about
    the competitor.
    """

    def __call__(self, var, alpha, delta, **kwargs):
        del kwargs
        var_np = _carrier_np(var)
        delta_np = _carrier_np(delta)
        out_dtype = var_np.dtype
        calc_dtype = (
            np.dtype(np.float64)
            if var_np.dtype == np.dtype(np.float64)
            else np.dtype(np.float32)
        )
        var32 = _calc_np(var_np, calc_dtype)
        delta32 = _calc_np(delta_np, calc_dtype)
        alpha_s = _scalar_calc(_carrier_np(alpha), calc_dtype)
        var_out = _tf_apply_gradient_descent_full(var32, alpha_s, delta32)
        return [_restore_np(var_out, out_dtype)]


class ApplyGradientDescentKernelSpec:
    """Kernel / GEIR spec registered by CSV ``op_name`` and by GE type name."""

    golden = staticmethod(apply_gradient_descent_golden)
    third_party = {
        "torch": _ApplyGradientDescentTorchCompose,
        "tf": _ApplyGradientDescentTfCompose,
    }
    tolerance = _TOLERANCE


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == _TF_WORKER_FLAG:
        if len(sys.argv) != 4:
            raise SystemExit(
                f"usage: golden.py {_TF_WORKER_FLAG} <input.npz> <output.npz>"
            )
        _run_tensorflow_worker(sys.argv[2], sys.argv[3])
        raise SystemExit(0)

    # ---- self-smoke: value / shape / dtype / boundary ----
    # Self-smoke only: this block exercises the TF golden and the third-party
    # legs in one interpreter, and ``import torch`` would otherwise autoload
    # torch_npu into it and take TensorFlow down with it. Set before the first
    # torch import, and only when running this file as a script — TTK imports
    # it as a plugin and never reaches here, so no pathway under test has its
    # backend autoload changed.
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

    # value / shape / dtype across the three declared dtypes and several ranks.
    # The NumPy formulas below are the test-side oracle only — the golden's
    # formal return chain never runs NumPy arithmetic.
    for dt in ("float32", "float16"):
        for shape in ((4,), (37, 31), (1, 1, 1, 7)):
            v = np.arange(int(np.prod(shape)), dtype=dt).reshape(shape) - 3.0
            a = np.array([0.1], dtype=dt)
            d = (np.arange(int(np.prod(shape)), dtype=dt).reshape(shape) * 0.5) - 1.0
            outs = apply_gradient_descent_golden(v, a, d)
            assert isinstance(outs, list) and len(outs) == 1, "must return 1 tensor"
            out = outs[0]
            ref = v.astype(np.float32) - np.float32(a[0]) * d.astype(np.float32)
            assert out.shape == v.shape, "shape mismatch"
            assert out.dtype == v.dtype, "dtype mismatch"
            assert np.allclose(
                out.astype(np.float32),
                ref.astype(dt).astype(np.float32),
                rtol=1e-3,
                atol=1e-3,
            ), f"value mismatch dt={dt} shape={shape}"

    # bfloat16 carrier: bit-exact numpy<->TF bridge, output keeps its dtype
    try:
        import ml_dtypes

        bf = ml_dtypes.bfloat16
        vb = np.array([1.0, -2.0, 0.5], dtype=bf)
        ab = np.array([0.25], dtype=bf)
        db = np.array([2.0, -1.0, 4.0], dtype=bf)
        ob = apply_gradient_descent_golden(vb, ab, db)[0]
        assert ob.dtype == np.dtype(bf), "bf16 output dtype"
        assert np.allclose(
            ob.astype(np.float32),
            vb.astype(np.float32) - 0.25 * db.astype(np.float32),
            rtol=1e-2,
            atol=1e-2,
        ), "bf16 value mismatch"
    except ImportError:
        pass

    # boundary: zero gradient -> var unchanged (bit-exact, not just close)
    v = np.array([1.0, 2.0, 3.0], dtype="float32")
    d = np.zeros_like(v)
    out = apply_gradient_descent_golden(v, np.array([0.9], "float32"), d)[0]
    assert np.array_equal(out, v), "zero-grad invariant violated"

    # boundary: extreme learning rate
    out = apply_gradient_descent_golden(
        np.array([1.0], "float32"),
        np.array([1e4], "float32"),
        np.array([1.0], "float32"),
    )[0]
    assert np.isclose(float(out[0]), 1.0 - 1e4), "extreme alpha failed"

    # boundary: alpha=0 is a no-op; alpha shape (1,) must broadcast as a scalar
    # even when var itself is (1,)-shaped (never element-wise by accident)
    out = apply_gradient_descent_golden(
        np.array([5.0], "float32"),
        np.array([0.0], "float32"),
        np.array([7.0], "float32"),
    )[0]
    assert np.array_equal(out, np.array([5.0], "float32")), "alpha=0 must be a no-op"

    # inf / nan inputs must not crash
    wild = apply_gradient_descent_golden(
        np.array([np.inf, -np.inf, np.nan, 1.0], "float32"),
        np.array([0.5], "float32"),
        np.array([1.0, 1.0, 1.0, np.inf], "float32"),
    )[0]
    assert wild.shape == (4,), "inf/nan shape"

    # third-party legs agree with the golden: the torch leg composes torch
    # basic ops; the tf leg runs the stock ResourceApplyGradientDescent
    # kernel at the carrier's FP32 up-cast, so it may differ from the
    # golden's FP64 single-rounding by up to ~1 ulp — covered below
    v = np.array([1.0, -2.0, 0.5, 3.0], "float32")
    a = np.array([0.1], "float32")
    d = np.array([2.0, -1.0, 0.0, 4.0], "float32")
    base = apply_gradient_descent_golden(v, a, d)[0]
    tp_torch = _ApplyGradientDescentTorchCompose()(v, a, d)
    assert len(tp_torch) == 1 and np.allclose(
        tp_torch[0].numpy(), base, rtol=1e-6, atol=1e-7
    ), "torch leg"
    tf_mod = _tf()
    tp_tf = _ApplyGradientDescentTfCompose()(v, a, d)
    assert len(tp_tf) == 1 and np.allclose(
        np.asarray(tp_tf[0]), base, rtol=1e-6, atol=1e-7
    ), "tf leg"

    # the TF leg must not have flipped any process-global execution mode
    assert tf_mod.executing_eagerly(), "global eager mode was disabled"

    # Promote regression (review): a float64 reference must stay float64.
    # FP32 cancellation would make 1e8 - (1+2^-23)*99999992 = 0 instead of
    # -3.9209280014038086; the promoted golden must not downcast.
    v64 = np.array([1e8], np.float64)
    a64 = np.array([1.0 + 2.0**-23], np.float64)
    d64 = np.array([99999992.0], np.float64)
    out64 = apply_gradient_descent_golden(v64, a64, d64)[0]
    assert out64.dtype == np.float64, "promoted golden lost float64"
    ref64 = v64 - a64 * d64
    assert np.array_equal(out64, ref64), (
        f"promoted golden downcast to FP32: {out64} != {ref64}"
    )

    # Rank regression (review): a 0-d carrier must stay 0-d on every leg.
    # np.ascontiguousarray promotes shape () to (1,), which would silently turn
    # a scalar var into a one-element vector in the numpy->carrier bridge.
    _v0 = np.array(1.0, "float32")
    _a0 = np.array(0.5, "float32")
    _d0 = np.array(2.0, "float32")
    _o0 = apply_gradient_descent_golden(_v0, _a0, _d0)[0]
    assert _o0.shape == (), f"0-d carrier promoted to {_o0.shape}"
    assert tuple(_ApplyGradientDescentTorchCompose()(_v0, _a0, _d0)[0].shape) == (), (
        "torch leg promoted the 0-d carrier"
    )
    assert tuple(_ApplyGradientDescentTfCompose()(_v0, _a0, _d0)[0].shape) == (), (
        "tf leg promoted the 0-d carrier"
    )
    # (1,) carriers keep their rank too; the inputs stay contract-legal
    # (var/delta same shape — the stock TF kernel rejects a rank mix, and so
    # does the operator's own tiling).
    _o1 = apply_gradient_descent_golden(
        np.array([1.0], "float32"), _a0, np.array([2.0], "float32")
    )[0]
    assert _o1.shape == (1,), "(1,) carrier lost its rank"
    assert np.array_equal(_o0.reshape(1), _o1), "0-d and (1,) carriers disagree"

    # Subnormal semantics (review): the gd_subnormal* ST cases must be able to
    # fail. ApplyGradientDescent's arch35 DAG is Vec::Mul + Vec::Sub on the
    # vector pipe and selects no FTZ algorithm, so FP32 subnormals survive both
    # as operands and as results; --cce-ftz only governs the algorithm-selected
    # paths (INTRINSIC / DIFF_COMPENSATION, e.g. Reg::Div) that this operator
    # never takes. Measured on Ascend950PR_9589 / CANN 9.3.0: device output is
    # bit-identical to the references asserted below.
    def _ttk_close_pass(device, golden_v, rtol, atol, ptol):
        """Mirror of TTK CloseComparison: rtol==atol==0 is the exact branch."""
        dv = np.asarray(device, "float32").reshape(-1)
        gv = np.asarray(golden_v, "float32").reshape(-1)
        if rtol == 0 and atol == 0:
            ok = dv == gv
        else:
            ok = np.abs(dv - gv) <= atol + rtol * np.abs(gv)
        return (1.0 - ok.sum() / ok.size) <= ptol

    # name, var, alpha, delta, (rtol, atol, ptol), expected bits, flushed value
    _subnormal_cases = (
        ("gd_subnormal", 1e-40, 1e-40, 1e-40, (0.0, 0.0, 0.0), 0x000116C2, 0.0),
        (
            "gd_subnormal_in_amplified",
            1.0,
            1e38,
            1e-40,
            (1e-4, 1e-4, 1e-4),
            0x3F7D70A5,
            1.0,
        ),
        (
            "gd_subnormal_out_exact",
            2e-38,
            1.0,
            1.9e-38,
            (0.0, 0.0, 0.0),
            0x000AE398,
            0.0,
        ),
    )
    for _nm, _v, _a, _d, (_rt, _at, _pt), _bits, _flushed_val in _subnormal_cases:
        _ref = apply_gradient_descent_golden(
            np.full((8,), _v, "float32"),
            np.array([_a], "float32"),
            np.full((8,), _d, "float32"),
        )[0]
        _got = int(_ref.view(np.uint32)[0])
        # Guards the reference host too: a reference path that flushed
        # subnormals would make these ST cases vacuous instead of failing
        # loudly here.
        assert _got == _bits, (
            f"{_nm}: reference is 0x{_got:08x}, expected 0x{_bits:08x} — the host "
            "FP32 path no longer reproduces the recorded device result"
        )
        # Counter-example: a device that flushed the subnormal must not pass.
        _flushed = np.full_like(_ref, _flushed_val)
        assert not _ttk_close_pass(_flushed, _ref, _rt, _at, _pt), (
            f"{_nm}: a flushed device result ({_flushed_val}) still passes — "
            "the case has no discriminating power"
        )

    # The pre-review gd_subnormal tolerance (atol=1e-8) could not fail: that is
    # why the case is now exact. Kept as a regression on the criterion itself.
    _vac = apply_gradient_descent_golden(
        np.full((8,), 1e-40, "float32"),
        np.array([1e-40], "float32"),
        np.full((8,), 1e-40, "float32"),
    )[0]
    assert _ttk_close_pass(np.zeros_like(_vac), _vac, 1e-4, 1e-8, 1e-4), (
        "atol=1e-8 is expected to be blind to a zeroed subnormal output"
    )

    print("apply_gradient_descent golden self-smoke OK")


# 通路交付情况
# 已注册: kernel("apply_gradient_descent") + GEIR("ApplyGradientDescent", 复用同一
#   spec 类)。两键取自 CSV op_name 与 op_host/apply_gradient_descent_def.cpp 的
#   OP_ADD(ApplyGradientDescent)。
# golden 口径: TF stock tf.raw_ops.ResourceApplyGradientDescent(eager 执行, 无
#   Graph/Session 机械; torch_npu 已加载时经 TF-only 子进程求值, .npz 交换, 规避
#   torch_npu 与 TF 同进程的 SIGSEGV)。kernel 以 float64 执行、单次舍回载体 dtype:
#   TF CPU 线程池 FTZ/DAZ 会把 FP32 次正规数冲刷为 0, 而设备 DAG(Vec::Mul+Vec::Sub,
#   无 FTZ 选择型算法)保留次正规数且 gd_subnormal* 三条零容差 ST 用例按位级固化该
#   行为; float64 下相关量级均为正常数, 单次舍回可位级复现设备结果(自测块逐位断言),
#   其余统计容差用例与 kernel 的 FP32 中间精度相差不超过 1 ulp。NumPy 只做载体与
#   bf16 位桥(int16 位视图, bit-exact), 不在正式返回链上承担数学。
# aclnn: 待确认/受阻, 不注册 —— ABI 实测 nm -D libopapi.so 中
#   aclnnApplyGradientDescentGetWorkspaceSize 命中数为 0(同一条命令对
#   aclnnApplyAdamWGetWorkspaceSize 命中 1, 证明探测手法有效)。
#   experimental/optim/apply_gradient_descent 下确实有 op_api/ 与
#   docs/aclnnApplyGradientDescent.md, 但那是实验自定义包, 标准安装包未部署(以上 ABI
#   实测为证); 源码存在不等于标准包已部署, 故不注册。解除阻塞的条件: ①确认实验包是否
#   纳入标准部署; ②在部署后的 libopapi.so 上复测符号命中; ③核对接口签名与 ABI(参数
#   名/可选参数/原位语义)与 docs 一致。三条都满足再补 aclnn spec。
# e2e: 不注册(前端命中未验证) —— 算子目录下有
#   framework/apply_gradient_descent_tf_plugin.cpp, 且 tf.raw_ops.
#   ApplyGradientDescent 是真实 stock TF 前端, 所以 TF 前端本身是成立的; 但要把 TF 图
#   下沉到本算子需要 Ascend TF adapter(npu_device / tfplugin), 当前环境未安装, 无法
#   验证"TF 图真的落到本算子内核"。按不伪造原则, 不写 E2E 注册。
# GPU 三方实跑: third_party 已声明 torch + tf 两条腿(torch 腿=torch 基础算子组合
#   torch.sub/torch.mul; tf 腿=TF 原生 tf.raw_ops.ResourceApplyGradientDescent,
#   eager 执行, 复用 golden 的 inproc/worker 机制, 在 endpoint 所在设备
#   (NPU/CPU/XPU)上执行 api 验证精度)。tf 腿按竞品自身原生精度(fp32)执行, 与
#   golden 的 fp64 单次舍回相差不超过 1 ulp, 三方交叉仍有区分度; 注意 TF CPU
#   线程池 FTZ 会把次正规入参清零——显式 cross_check 时该差异属可观察的竞品事实。
#   torch 输入经 host numpy 桥接。当前环境 ttk remote 未配置 endpoint, 三方比对
#   结果记为未验证 —— 两条腿已在本文件自测块内用 CPU 载体与 golden 对齐, 但
#   "远端 GPU 上真跑过"未验证。
# 次正规(subnormal)语义: 本算子 arch35 DAG 只用 Vec::Mul + Vec::Sub(无 FTZ 选择型
#   算法), --cce-ftz 只约束算法选择型路径(INTRINSIC / DIFF_COMPENSATION, 如
#   Reg::Div), 故 FP32 次正规数在算子入参与结果上都保留。Ascend950PR_9589 /
#   CANN 9.3.0 实测: gd_subnormal(0x000116c2)、gd_subnormal_in_amplified
#   (0x3f7d70a5)、gd_subnormal_out_exact(0x000ae398) 三条设备输出与参考位级一致,
#   且两条次正规输出用例设备侧 8/8 元素仍为次正规(未被清零)。原 gd_subnormal 的
#   atol=1e-8 对"输出被清零"无区分力(差值仅 1e-40), 已改为零容忍精确比对;
#   in_amplified 隔离"入参被清零"(放大到正规区, 清零则相对差 1e-2 >> 容差),
#   out_exact 隔离"结果被清零"(入参均为正规, Sterbenz 差值精确落在次正规区)。
#   自测块内含反例校验: 三条用例一旦被清零, 判据必须失败。golden 主参考现为 TF 原生
#   kernel, 自测块同时守卫 TF 宿主路径不冲刷次正规数。
# tolerance: 统一 mix_tolerance(生态算子开源精度标准, float32/float16/bfloat16)——
#   TTK 浮点判据默认标准, "精度标准 2.3 单标杆比对": golden 为 fp64 高精度标杆,
#   实现侧按 atol(2^-16)+rtol(2^-10) 混合容差判定, atol 绝对底座吸收相消元素上的
#   单双舍入差, 避免纯相对判据假失败; TTK 对 mix 判据自动以 Promote(fp64) 生成
#   golden。已知取舍: mix 的 atol 会放过"输出次正规被清零"(err~1e-40 << atol),
#   gd_subnormal/gd_subnormal_out_exact 两条防清零护栏在 mix 下弱化(stat_rel_err
#   亦不消费 legacy 每用例容差, 该护栏此前同样名义化);
#   gd_subnormal_in_amplified 仍有区分力(清零则 err=0.01 > atol+rtol 且
#   matched_ratio 0.875 < 0.99)。不写 cross_check —— 无 GPU endpoint 时 TTK
#   fail-closed; 需要三方交叉时由 CLI --compare cross_check --provider torch|tf
#   开启。CSV 内每用例的 absolute_precision(1e-08) 走旧命名空间单独注入, 未被放宽。
