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

"""Golden and third-party implementation of lrn_grad for the kernel/geir test paths.

The Kernel/GEIR golden receives numpy.ndarray (NCHW layout, window along dim1=C); the third party runs on a
remote XPU and takes tf.Tensor inputs. Both paths share the same routing rule (_use_native_tf) so that the
golden and the third party of the same case go through the same reference path:

1. Inside the TF native reference domain: tf.raw_ops.LRNGrad (executed by cuDNN on GPU, measured to agree with
   the NPU bit for bit).
   NCHW --transpose(0,2,3,1)--> NHWC --tf.raw_ops.LRNGrad--> NHWC --transpose(0,3,1,2)--> NCHW
   (the window of the native TF LRNGrad slides along the last axis; feeding NCHW directly would cut the window
   along the W dimension instead -- measured to be semantically wrong.)
   Both the golden and the third party promote to float32 for the computation and narrow the output back to the
   input dtype (the kernel specification is "intermediate computation of fp16 input uses FP32, narrowed back to
   FP16 at the exit"). If the third party passed fp16 straight to the native interface, TF would fall back to
   the CPU half implementation instead of cuDNN and would not give the GPU result.
   attr T of the native interface does not accept double: float64 input is normalized to float32 as well.

2. Outside the reference domain: the NPU computation is the reference, and both the golden and the third party
   switch to a chain of small f32 ops (_lrn_grad_tf_composed, whose arithmetic chain follows the four phases
   of the kernel step by step). The third party is then an independent execution of the same arithmetic chain
   on the GPU and no longer the reference of an independent algorithm. Any of the following means outside the
   domain:
     a. cuDNN parameter constraints not met (beta>=0.01, depth_radius in [1,7], bias>=1e-5) -- the native GPU
        interface raises InvalidArgument for such parameters;
     b. extreme values: parameters or data push f32 intermediates out of the representable range. The TF CPU
        reference then produces its own IEEE artifacts because of a different multiply/add order (for example
        multiply-then-divide overflowing into inf/inf=nan) and cannot be aligned with the kernel.
        - parameters: |2*alpha*beta| overflows or is subnormal; |beta|>=1e30 (D^(-beta) necessarily underflows
          to 0 or overflows to inf); alpha*sum(x^2) would overflow;
        - data: any input contains inf/nan, |value|>=2^63 (the square or a product of that magnitude overflows)
          or f32 subnormals.

IEEE special-value semantics: the multiplication of TF CPU treats subnormal operands as 0 through FTZ/DAZ
(measured: 1.0 x subnormal = 0, inf x subnormal = nan), and so do equality comparison and sign; the NPU
vector multiplication handles subnormal operands per IEEE (inf x subnormal = +/-inf) and vf.eq does not treat
them as 0. Therefore, when the data contains special values, the composed implementation restores IEEE
semantics with _mul_ieee and bit-level zero checks so that the golden matches the NPU; with ordinary data
these corrections are no-ops.

LRNGrad is the backward gradient operator of LRN:
    D_j = bias + alpha * sum_{k in W(j)} x_k^2
    z_j = grads_j * D_j^(-beta) - 2*alpha*beta * x_j * sum_{k in W(j)} y_k*grads_k/D_k
"""

__spec__ = {
    "LRNGrad": "LrnGradKernelSpec",
    "lrn_grad": "LrnGradKernelSpec",
}

import numpy as np
import tensorflow as tf

# Layout conversion: this operator is NCHW (C=dim1) <-> native TF NHWC (C=last axis)
_NCHW_TO_NHWC = (0, 2, 3, 1)
_NHWC_TO_NCHW = (0, 3, 1, 2)

_F32 = np.float32
_FLT_MIN = float(np.finfo(_F32).tiny)  # smallest normal f32
_FLT_MAX = float(np.finfo(_F32).max)
_HUGE = float(
    2.0**63
)  # with |value| >= 2^63 the square and products of that magnitude overflow f32
_BETA_HUGE = (
    1e30  # at this magnitude of |beta|, D^(-beta) can only be 0 / inf / 1 in f32
)
_SUBNORM_SCALE = (
    2.0**64
)  # a subnormal f32 x 2^64 is always normal, and the product with any finite f32 does not overflow
_F32_PROD_UNDERFLOW = (
    2.0**-150
)  # an f32 product |y*g| no larger than this (half of the smallest subnormal) rounds to 0
_EXP_MASK = 0x7F800000
_SIGN_ZERO_MASK = 0x7FFFFFFF
_MANT_MASK = 0x007FFFFF


def _as_tf_tensor(value, compute_f32=True):
    """numpy.ndarray / tf.Tensor -> tf.Tensor.

    compute_f32=True: promote to float32 (the fp16 intermediate computation of the kernel is FP32; f64 is
    normalized to f32 because attr T does not accept double); the caller narrows the output.
    compute_f32=False: pass the input dtype through unchanged (f64 is still normalized to f32)."""
    if isinstance(value, tf.Tensor):
        if value.dtype == tf.float64:
            return tf.cast(value, tf.float32)
        return (
            tf.cast(value, tf.float32)
            if compute_f32 and value.dtype == tf.float16
            else value
        )
    arr = np.asarray(value)
    if arr.dtype == np.float16:
        if compute_f32:
            return tf.constant(arr.astype(np.float32), dtype=tf.float32)
        return tf.constant(arr, dtype=tf.float16)
    if arr.dtype != np.float32:
        arr = arr.astype(np.float32)
    return tf.constant(arr, dtype=tf.float32)


def _static_shape(t):
    return tuple(int(dim) for dim in t.shape)


def _tf_dtype_of(t):
    return t.dtype if isinstance(t, tf.Tensor) else tf.as_dtype(np.asarray(t).dtype)


def _lrn_grad_tf(grads, x, y, depth_radius, bias, alpha, beta):
    return tf.raw_ops.LRNGrad(
        input_grads=grads,
        input_image=x,
        output_image=y,
        depth_radius=depth_radius,
        bias=bias,
        alpha=alpha,
        beta=beta,
    )


def _cudnn_domain(depth_radius, bias, alpha, beta):
    """Parameter constraint domain of the TF GPU (cuDNN) LRNGrad: beta>=0.01, depth_radius in [1,7], bias>=1e-5
    (OP_REQUIRES of the GPU branch of LaunchLRNGrad in tf/core/kernels/lrn_op.cc)."""
    return beta >= 0.01 and 1 <= depth_radius <= 7 and bias >= 1e-5


def _attr_hazard(depth_radius, bias, alpha, beta, xmax):
    """Whether the parameters (together with the data magnitude xmax=max|x|) push f32 intermediates out of range."""
    c = -2.0 * float(alpha) * float(beta)
    if not np.isfinite(c) or abs(c) > _FLT_MAX:
        return True  # negTwoAb overflows to +/-inf in tiling
    c32 = float(np.float32(c))
    if 0 < abs(c32) < _FLT_MIN:
        return True  # subnormal scalar: TF CPU multiplication treats it as 0
    if abs(float(beta)) >= _BETA_HUGE:
        return True
    window = 2 * int(depth_radius) + 1
    sq = (
        abs(float(alpha)) * window * float(xmax) ** 2
    )  # upper bound of alpha * sum(x^2)
    return (not np.isfinite(sq)) or sq > _FLT_MAX


def _data_hazard_np(arrs):
    """Hazard scan of numpy inputs -> (special, huge, xmax).

    special: contains inf/nan or f32 subnormals (IEEE special-value semantics apply); huge: some |value| >= 2^63."""
    special = huge = False
    xmax = 0.0
    for a in arrs:
        v = np.asarray(a, _F32)
        ab = np.abs(v)
        fin = np.isfinite(ab)
        if fin.all():
            m = float(ab.max()) if ab.size else 0.0
        else:
            special = True
            m = float(ab[fin].max(initial=0.0))
        xmax = max(xmax, m)
        huge = huge or m >= _HUGE
        if not special:
            b = v.view(np.int32)
            # subnormal: exponent field all 0 and mantissa non-zero (the bit patterns of +/-0 are 0x80000000/0
            # and must not count)
            special = bool((((b & _EXP_MASK) == 0) & ((b & _MANT_MASK) != 0)).any())
    return special, huge, xmax


def _data_hazard_tf(arrs):
    """Hazard scan of tf tensor inputs (remote third-party path), same criteria as _data_hazard_np."""
    special = huge = False
    xmax = 0.0
    for t in arrs:
        v = tf.cast(
            t, tf.float32
        )  # decided on f32 uniformly (fp16 input promoted to f32 has no subnormals)
        if not special:
            b = tf.bitcast(v, tf.int32)
            is_sub = tf.math.logical_and(
                tf.bitwise.bitwise_and(b, _EXP_MASK) == 0,
                tf.bitwise.bitwise_and(b, _MANT_MASK) != 0,
            )
            special = bool(tf.reduce_any(is_sub).numpy())
            special = special or bool(tf.reduce_any(tf.math.is_inf(v)).numpy())
            special = special or bool(tf.reduce_any(tf.math.is_nan(v)).numpy())
        m = float(tf.reduce_max(tf.abs(v)).numpy())
        if np.isfinite(m):
            xmax = max(xmax, m)
            huge = huge or m >= _HUGE
        else:
            special = True  # max of abs is not finite: the input contains inf/nan
    return special, huge, xmax


def _use_native_tf(depth_radius, bias, alpha, beta, arrs):
    """Routing decision shared by golden and third party -> (use the TF native reference, data has special values).

    Rules are described in the module docstring."""
    if isinstance(arrs[0], tf.Tensor):
        special, huge, xmax = _data_hazard_tf(arrs)
    else:
        special, huge, xmax = _data_hazard_np(arrs)
    in_cudnn_domain = _cudnn_domain(depth_radius, bias, alpha, beta)
    if (
        not in_cudnn_domain
        or special
        or huge
        or _attr_hazard(depth_radius, bias, alpha, beta, xmax)
    ):
        return (
            False,
            special,
        )  # composed path: IEEE semantics must be restored when the data has special values
    return True, False


def _window_sum_c(v, radius):
    """Windowed sum along dim1 (C): out[:, j, :] = sum_{k=max(0,j-r)}^{min(C-1,j+r)} v[:, k, :].

    The accumulation is bit-for-bit in the same order as `_d_rows` / `_s_rows` of the kernel: starting from
    +0.0 and adding one by one in ascending k. It is implemented as 2r+1 shifted slice additions after zero
    padding both ends -- the zero padding only lands at the two ends of the window and `acc + 0.0` does not
    change the accumulated value, so it is equivalent to the truncated window of the kernel. A masked matrix
    multiplication is not used: +/-inf/nan of elements outside the window would produce 0*inf=nan in the masked
    product and pollute the whole row sum, while the kernel only accumulates elements inside the window.
    """
    c = _static_shape(v)[1]
    padded = tf.pad(v, [[0, 0], [radius, radius], [0, 0]])
    acc = tf.zeros_like(v)
    for d in range(2 * radius + 1):
        acc = acc + padded[:, d : d + c, :]
    return acc


def _is_subnormal_f32(t):
    """Bit-level test, since arithmetic/comparison is unreliable under DAZ; +/-0 excluded."""
    b = tf.bitcast(t, tf.int32)
    return tf.math.logical_and(
        tf.bitwise.bitwise_and(b, _EXP_MASK) == 0,
        tf.bitwise.bitwise_and(b, _MANT_MASK) != 0,
    )


def _is_zero_f32(t):
    """Bit-level test for +/-0, unaffected by FTZ/DAZ."""
    return tf.bitwise.bitwise_and(tf.bitcast(t, tf.int32), _SIGN_ZERO_MASK) == 0


def _mul_ieee(a, b):
    """a*b with the IEEE special-value semantics restored where TF CPU FTZ/DAZ breaks them.

    TF CPU treats a subnormal operand as 0: inf x subnormal gives nan; IEEE (and the NPU) require +/-inf.
    A genuine inf x 0 is still nan and is not corrected. Both the sign and the subnormal test are bit-level --
    tf.math.sign returns 0 for subnormals under DAZ."""
    p = tf.math.multiply(a, b)
    a_inf, b_inf = tf.math.is_inf(a), tf.math.is_inf(b)
    bad = tf.math.is_nan(p)
    bad = tf.math.logical_and(
        bad,
        tf.math.logical_or(
            tf.math.logical_and(a_inf, _is_subnormal_f32(b)),
            tf.math.logical_and(b_inf, _is_subnormal_f32(a)),
        ),
    )
    neg = tf.math.logical_xor(tf.bitcast(a, tf.int32) < 0, tf.bitcast(b, tf.int32) < 0)
    fixed = tf.where(neg, tf.fill(tf.shape(p), -np.inf), tf.fill(tf.shape(p), np.inf))
    return tf.where(bad, fixed, p)


def _f32_to_f64_exact(t):
    """Exact f32 -> f64 conversion with subnormals decoded by bits.

    TF CPU runs with DAZ/FTZ: tf.cast turns a subnormal f32 into 0, and arithmetic involving subnormals also
    clears them, while the NPU keeps subnormals per IEEE. Bit operations bypass the floating-point unit:
    subnormal = mantissa integer x 2^-149."""
    bits = tf.bitcast(t, tf.int32)
    mant = tf.bitwise.bitwise_and(bits, _MANT_MASK)
    signed_mant = tf.cast(
        tf.where(tf.math.less(bits, tf.zeros_like(bits)), tf.negative(mant), mant),
        tf.float64,
    )
    return tf.where(
        _is_subnormal_f32(t), signed_mant * 2.0**-149, tf.cast(t, tf.float64)
    )


def _lrn_grad_tf_composed(grads, x, y, depth_radius, bias, alpha, beta, special=False):
    """LRNGrad composed of small f32 ops (NCHW, window along dim1=C), reproducing the NPU kernel arithmetic chain.

    Outside the reference domain (see the module docstring) the NPU computation is the reference: everything is
    built from basic TF ops with an explicit float32 chain, corresponding step by step to the kernel
    (_d_rows/_inner_rows/_s_rows/_final_rows):
        sq_sum_k = sum_{n in W(k)} x_n*x_n          (starting from +0.0, n ascending)
        D_k      = sq_sum_k*alpha + bias
        inner_k  = ((y_k*g_k) | g_k==0 -> 0)*(-2*alpha*beta) / D_k
        S_j      = sum_{k in W(j)} inner_k          (starting from +0.0, k ascending)
        term1    = g_j*exp(ln(D_j)*(-beta)), set to 0 when g_j==0
        term2    = x_j*S_j (pure IEEE, no select)
        z_j      = term1 + term2
    Scalars are given as float32 following the host -> f32 narrowing rule: alpha/bias/-beta are f32(value),
    -2*alpha*beta is computed in f64 on the host and then narrowed (aligned with the negTwoAb field of the
    tiling). Scalars are passed as Python floats directly as op parameters: TF converts them according to the
    dtype/device of the input tensors, so on the third-party path (tensors on a remote GPU) a constant never
    ends up on a device different from the data.
    special=True (data contains inf/nan/subnormals) enables the IEEE semantics restoration (_mul_ieee, bit-level
    zero test, subnormal scalar scaling); False is bit-identical to the implementation without the corrections.
    Inputs and output are NCHW; the inputs must already be normalized to float32 tensors (numpy or tf.Tensor).
    """
    shp = _static_shape(x)  # NCHW
    c = shp[1]
    hw = 1
    for dim in shp[2:]:
        hw *= dim
    g3 = tf.reshape(grads, [-1, c, hw])
    x3 = tf.reshape(x, [-1, c, hw])
    y3 = tf.reshape(y, [-1, c, hw])
    mul = _mul_ieee if special else tf.math.multiply

    def f32_of(v):
        return float(np.float32(v))

    alpha_, beta_, bias_ = f32_of(alpha), f32_of(beta), f32_of(bias)

    # Phase 1: D_k = (sum_{n in W(k)} x_n*x_n)*alpha + bias
    sq_sum = _window_sum_c(tf.math.square(x3), depth_radius)
    d = tf.math.add(tf.math.multiply(sq_sum, alpha_), bias_)

    # Phase 2: inner_k = ((y_k*g_k) | g_k==0 -> 0)*(-2*alpha*beta) / D_k
    # y*g is set to 0 when g==0: with +/-inf in y, IEEE gives 0*inf=nan while the true value is 0
    prod = mul(y3, g3)
    g_is_zero = _is_zero_f32(g3) if special else tf.equal(g3, tf.zeros_like(g3))
    prod = tf.where(g_is_zero, tf.zeros_like(prod), prod)
    neg_two_ab = f32_of(
        -2.0 * alpha_ * beta_
    )  # host f64 -> f32, aligned with tiling.negTwoAb
    if not np.isfinite(neg_two_ab):
        # The coefficient narrows to +/-inf: inner_k = (y_k*g_k)*c/D_k can only be +/-inf / nan, and computing in
        # f64 then narrowing is exactly consistent with IEEE f32. The f32 chain must not be used: FTZ of TF clears
        # a subnormal product y*g to +/-0, after which 0*(+/-inf)=nan pollutes the whole window sum (the NPU gets
        # +/-inf per IEEE for a non-zero product); and since the value has already become +/-0, the bit-level
        # subnormal test of _mul_ieee cannot restore it. Terms whose f32 product underflows to 0 are treated as 0
        # like the kernel (0*inf=nan). Subnormal inputs cannot go through tf.cast either (DAZ clears them) and
        # are decoded by bits into f64
        prod64 = tf.math.multiply(_f32_to_f64_exact(y3), _f32_to_f64_exact(g3))
        prod64 = tf.where(g_is_zero, tf.zeros_like(prod64), prod64)
        prod64 = tf.where(
            tf.math.less_equal(tf.math.abs(prod64), _F32_PROD_UNDERFLOW),
            tf.zeros_like(prod64),
            prod64,
        )
        inner = tf.cast(
            tf.math.divide(tf.math.multiply(prod64, neg_two_ab), _f32_to_f64_exact(d)),
            tf.float32,
        )
    elif 0 < abs(neg_two_ab) < _FLT_MIN:
        # Subnormal scalar: TF CPU treats it as 0 (inf x subnormal gives nan, the NPU gives +/-inf). Scale it up
        # to a normal first and scale the product back -- scaling by a power of 2 is exact, products of finite
        # values stay bit-identical and inf keeps +/-inf
        prod_scaled = tf.math.multiply(
            tf.math.multiply(prod, f32_of(neg_two_ab * _SUBNORM_SCALE)),
            f32_of(1.0 / _SUBNORM_SCALE),
        )
        inner = tf.math.divide(prod_scaled, d)
    else:
        prod_scaled = tf.math.multiply(prod, neg_two_ab)
        inner = tf.math.divide(prod_scaled, d)

    # Phase 3: S_j = sum_{k in W(j)} inner_k
    s = _window_sum_c(inner, depth_radius)

    # Phase 4: term1 / term2 / z
    d_mb = tf.math.exp(tf.math.multiply(tf.math.log(d), f32_of(-beta_)))
    term1 = mul(g3, d_mb)
    term1 = tf.where(g_is_zero, tf.zeros_like(term1), term1)  # g==0 -> 0
    z = tf.math.add(term1, mul(x3, s))
    return tf.reshape(z, shp)


class LrnGradKernelSpec:
    """Kernel / GEIR flow -- the golden receives numpy.ndarray (NCHW); the third party receives tf tensors remotely"""

    def golden(grads, x, y, *, depth_radius=5, bias=1.0, alpha=1.0, beta=0.5, **kwargs):
        orig = np.asarray(grads).dtype
        use_native, special = _use_native_tf(
            depth_radius, bias, alpha, beta, (grads, x, y)
        )
        if use_native:
            out = _lrn_grad_tf(
                tf.transpose(_as_tf_tensor(grads), _NCHW_TO_NHWC),
                tf.transpose(_as_tf_tensor(x), _NCHW_TO_NHWC),
                tf.transpose(_as_tf_tensor(y), _NCHW_TO_NHWC),
                depth_radius,
                bias,
                alpha,
                beta,
            )
            out = tf.transpose(out, _NHWC_TO_NCHW)
        else:
            # Outside the reference domain (NPU convention): inputs and output are NCHW, no transpose needed
            out = _lrn_grad_tf_composed(
                _as_tf_tensor(grads),
                _as_tf_tensor(x),
                _as_tf_tensor(y),
                depth_radius,
                bias,
                alpha,
                beta,
                special,
            )
        return [out.numpy().astype(orig)]

    def _third_party(
        grads, x, y, *, depth_radius=5, bias=1.0, alpha=1.0, beta=0.5, **kwargs
    ):
        """Third-party baseline (runs on a remote XPU, inputs are tf tensors). Same routing rule as the golden.

        Inside the domain the TF native interface (cuDNN) is called first. The float kernel of cuDNN fails to
        launch for some shapes (InternalError: NormalizeBackwardWithDimensions launch failed; measured to depend
        on the batch size and the window width: it fails once N*H*W*(2r+1) exceeds about 2^20, while the half
        kernel works for the same shape, e.g. (329552,1,5,2) r=2). The third party then falls back to the same
        chain of small f32 ops as the golden, still executed independently on the GPU; any other native
        interface exception falls back as well."""
        out_dtype = _tf_dtype_of(grads)
        use_native, special = _use_native_tf(
            depth_radius, bias, alpha, beta, (grads, x, y)
        )
        if use_native:
            try:
                out = _lrn_grad_tf(
                    tf.transpose(_as_tf_tensor(grads), _NCHW_TO_NHWC),
                    tf.transpose(_as_tf_tensor(x), _NCHW_TO_NHWC),
                    tf.transpose(_as_tf_tensor(y), _NCHW_TO_NHWC),
                    depth_radius,
                    bias,
                    alpha,
                    beta,
                )
                return [tf.cast(tf.transpose(out, _NHWC_TO_NCHW), out_dtype)]
            except Exception:  # noqa: BLE001 -- cuDNN launch failure etc.: fall back to the composed implementation
                pass
        # Outside the reference domain (NPU convention) or when the native interface is unavailable: the third
        # party uses the same chain of small f32 ops as the golden, and TF places it on the GPU automatically
        out = _lrn_grad_tf_composed(
            _as_tf_tensor(grads),
            _as_tf_tensor(x),
            _as_tf_tensor(y),
            depth_radius,
            bias,
            alpha,
            beta,
            special,
        )
        return [tf.cast(out, out_dtype)]

    third_party = {"tf": _third_party}
    # Output z has the same shape and dtype as the inputs: covers the full DT_FLOAT16/DT_FLOAT set of def.cpp.
    # cross_check: the third party routes through _use_native_tf -- inside the domain tf.raw_ops.LRNGrad (cuDNN),
    # outside the domain the same chain of small f32 ops as the golden; on a machine without an XPU the run side
    # is covered by `--compare mixed` (mix_tolerance: atol+rtol point-wise + matched_ratio).
    tolerance = {
        "float16": {"standard": "cross_check", "level": "L1"},
        "float32": {"standard": "cross_check", "level": "L1"},
    }
