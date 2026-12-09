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
"""WtsARQ test assets: golden + third_party + tolerance (TTK TestSpec).

Framework choice (TTK three-leg golden spec): the operator ships a TensorFlow
frontend plugin (framework/wts_arq_tf_plugin.cpp maps OriginOpType "WtsARQ"),
but TF is used only for the graph-mode e2e route (see Delivery note below); the
CPU golden is implemented with Torch, which also supplies the independent
reference for cross_check. numpy is used only for I/O conversion.

Delivery note: the operator is GE IR graph mode only. TensorFlow does NOT
register a callable `tf.compat.v1.WtsARQ` interface, so no TF e2e route is
registered here (TTK e2e would fail to resolve such an api_name with
inspect.signature — "接口无法调用"); the callable pathway is graph mode
(TF graph node -> aclgrphParseTensorFlow -> GE), covered by the kernel/GEIR
TestSpec below.

Semantics (README.md formula, kernel.h and DESIGN.md §3.5/§3.6):
    range fix:  w_min = min(w_min, 0), w_max = max(w_max, 0)
    scale:      offset_flag=true  -> w_max/255 - w_min/255
                offset_flag=false -> max(|w_min|/128, w_max/127)
    eps guard:  scale < float32 eps -> scale = 1.0
    quant:      q = clamp(rint(w/scale) [+ offset], -128, 127) [- offset],
                offset = -rint(w_min/scale) - 128
    dequant:    y = q * scale

Cast rule (float only, no integer outputs in @wts_arq_def.cpp):
    - float16 and float32 use cross_check by default. In Promote mode, the
      golden computes and returns its result in the dtype supplied by TTK.
    - Outside Promote mode, the golden widens float16 inputs to float32
      for computation and casts the result back to the input dtype.
"""

import numpy as np
import torch

__golden__ = {
    "kernel": {"wts_arq": "wts_arq_golden"},
}

__spec__ = {
    "wts_arq": "WtsArqTestSpec",
    "WtsARQ": "WtsArqTestSpec",
}

SCALE_EPS = 1.1920929e-07

# The Torch third_party registered below supplies the reference for cross_check.
_TOL_KERNEL = {
    "float32": {"standard": "cross_check", "level": "L1"},
    "float16": {"standard": "cross_check", "level": "L1"},
}


def wts_arq_golden(w, w_min, w_max, num_bits=8, offset_flag=False, **kwargs):
    """CPU golden for wts_arq (kernel/GEIR route, numpy.ndarray in/out).

    Inputs follow @wts_arq_def.cpp without outputs: w, w_min, w_max; attrs:
    num_bits (only 8 supported), offset_flag. w_min/w_max use restricted
    broadcast (each dim == 1 or == the w dim).

    All arithmetic runs on Torch tensors (the former TensorFlow reference used
    ``tf.broadcast_to`` for the restricted broadcast, which raised
    UnimplementedError on rank 6-8; ``expand_as`` handles every rank); numpy
    only converts the inbound arrays and hands the outbound array back.
    """
    del (
        num_bits
    )  # the operator only supports 8 bits; other values are rejected upstream

    promoted = kwargs.get("golden_mode") == "Promote"
    out_dtype = np.asarray(w).dtype

    def _work(a):
        t = torch.as_tensor(np.asarray(a))
        # non-Promote: reproduce the kernel LoadWiden (fp16 -> fp32). Promote
        # keeps TTK's lifted dtype untouched (zero cast at the entry).
        if not promoted and t.dtype in (torch.float16, torch.bfloat16):
            t = t.to(torch.float32)
        return t

    w_t = _work(w)
    mn_t = _work(w_min).expand_as(w_t)
    mx_t = _work(w_max).expand_as(w_t)

    # range fix must run before the scale formula
    mn_t = torch.minimum(mn_t, torch.zeros_like(mn_t))
    mx_t = torch.maximum(mx_t, torch.zeros_like(mx_t))

    dtype = w_t.dtype
    eps = torch.tensor(SCALE_EPS, dtype=dtype)
    if offset_flag:
        scale = mx_t / torch.tensor(255.0, dtype=dtype) - mn_t / torch.tensor(
            255.0, dtype=dtype
        )
    else:
        scale = torch.maximum(
            torch.abs(mn_t) / torch.tensor(128.0, dtype=dtype),
            mx_t / torch.tensor(127.0, dtype=dtype),
        )
    # scale < eps -> 1.0; NaN keeps NaN (comparison is False)
    scale = torch.where(scale < eps, torch.ones_like(scale), scale)

    q = torch.round(w_t / scale)
    if offset_flag:
        offset = -torch.round(mn_t / scale) - torch.tensor(128.0, dtype=dtype)
        q = torch.clamp(q + offset, -128.0, 127.0) - offset
    else:
        q = torch.clamp(q, -128.0, 127.0)

    y = q * scale
    y_np = y.detach().cpu().numpy()
    if not promoted:
        # Reproduce NarrowStore / CAST_RINT; promoted runs return the lifted
        # dtype unchanged (TTK restores the declared dtypes itself).
        y_np = y_np.astype(out_dtype, copy=False)
    return [y_np]


def _torch_compute(w, w_min, w_max, offset_flag):
    """Independent torch implementation used as the cross_check third_party."""
    w32 = torch.as_tensor(w).detach().cpu().to(torch.float32)
    mn32 = torch.as_tensor(w_min).detach().cpu().to(torch.float32).expand_as(w32)
    mx32 = torch.as_tensor(w_max).detach().cpu().to(torch.float32).expand_as(w32)

    mn32 = torch.minimum(mn32, torch.zeros_like(mn32))
    mx32 = torch.maximum(mx32, torch.zeros_like(mx32))

    if offset_flag:
        scale = mx32 / 255.0 - mn32 / 255.0
    else:
        scale = torch.maximum(torch.abs(mn32) / 128.0, mx32 / 127.0)
    scale = torch.where(scale < float(SCALE_EPS), torch.ones_like(scale), scale)

    q = torch.round(w32 / scale)
    if offset_flag:
        offset = -torch.round(mn32 / scale) - 128.0
        q = torch.clamp(q + offset, -128.0, 127.0) - offset
    else:
        q = torch.clamp(q, -128.0, 127.0)

    y32 = (q.to(torch.float64) * scale.to(torch.float64)).to(torch.float32)
    return y32


class _WtsArqCompose:
    """third_party entry: framework passes inputs positionally, attrs as kwargs."""

    def __init__(self, num_bits=8, offset_flag=False, **kwargs):
        del num_bits
        self.offset_flag = bool(offset_flag)

    def __call__(self, w, w_min, w_max, **kwargs):
        out_dtype = torch.as_tensor(w).dtype
        return [_torch_compute(w, w_min, w_max, self.offset_flag).to(out_dtype)]


class WtsArqTestSpec:
    """wts_arq kernel/GEIR TestSpec (GEIR reuses the kernel registration)."""

    golden = wts_arq_golden
    third_party = {"torch": _WtsArqCompose}
    tolerance = _TOL_KERNEL


# Delivery scope:
#   registered: kernel + GEIR (GEIR reuses the kernel TestSpec)
#   not registered: aclnn/torch/e2e(TF frontend) — the operator declares GE IR
#   graph mode only (README.md "仅 GE IR 图模式"); the TensorFlow frontend is
#   mapped through framework/wts_arq_tf_plugin.cpp (OriginOpType "WtsARQ"),
#   but TensorFlow itself does NOT register a callable `tf.compat.v1.WtsARQ`
#   interface, so TTK's e2e(TF) cannot resolve it (inspect.signature fails),
#   i.e. "接口无法调用". No e2e route is therefore registered here; the correct
#   invocation is the graph-mode route (TF graph node -> aclgrphParseTensorFlow
#   -> GE), which the kernel/GEIR TestSpec above covers.
