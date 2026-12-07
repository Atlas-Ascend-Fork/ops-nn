#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software: you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""TestSpec for the fused_bias_leaky_relu operator (kernel/GEIR pathway).

Formula:
    y = LeakyReLU(x + bias, negative_slope) * scale

torch has no fused equivalent of this operator, so the reference
computation decomposes it into the primitive chain ``torch.add`` ->
``torch.where(z >= 0, z, z * slope)`` -> ``torch.mul``. The piecewise
middle primitive follows the README piecewise formula (z >= 0 -> z,
z < 0 -> z * slope) so the z == 0 corner with a non-finite slope yields
0 * scale = 0 rather than 0 * inf = NaN (F.leaky_relu's eager form);
for all finite slopes the two formulations are numerically identical.
The registered reference oracle remains torch.nn.functional.leaky_relu
(semantics identical except that corner, where the operator contract
follows the README formula).

The third-party reference applies the same branch selection as the golden
and the AscendC implementation, so z == 0 bypasses multiplication by the
slope. PyTorch and TensorFlow LeakyReLU implementations instead produce
NaN at z == 0 when the slope is +/-Inf. The canndev TBE and AscendC
interfaces share the operator's corner semantics, as verified on NPU.

Precision contract: the golden computes at the precision of the arrays
it receives. Input precision is owned by the test framework (low
precision inputs are upcast by the framework before the golden is
invoked in promoted comparison modes), so the golden performs no
upcast of its own and never casts the result back -- the returned
value is the reference result at the received precision.

The third-party reference computes the fp16 face at the operator's
declared numerics contract (fp32 compute + CAST_ROUND store, mirroring
the kernel pipeline), providing the independent torch party for
cross-check; the fp32 face stays at delivered precision.

Registered names (CSV ``op_name`` dialects):
  - "fused_bias_leaky_relu" : kernel/GEIR op name (snake_case)
  - "FusedBiasLeakyRelu"    : GE operator type name (CamelCase)

Supported dtype face: float16 / float32, with x, bias and y sharing
one dtype. Golden computes element-wise by size (no shape interception).
"""

import numpy

__spec__ = {
    "fused_bias_leaky_relu": "FusedBiasLeakyReluTestSpec",
    "FusedBiasLeakyRelu": "FusedBiasLeakyReluTestSpec",
}

# Comparison contract per output dtype: cross-check (three-party: golden vs
# NPU vs third-party). Under cross_check the executor consumes the
# level/ratio-metric keys only and has NO two-party fallback: when the
# third-party reference is unavailable the case fails as GOLDEN_FAILURE
# outright. Key surface is restricted to {standard, level} per the key
# blacklist: defensive rtol/atol/metric keys are NOT consumed by the
# cross_check standard and must not be carried (the per-dtype numeric
# baseline lives in spec.yaml numerical_tolerance.per_dtype).
_TOLERANCE = {
    "float16": {"standard": "cross_check", "level": "L1"},
    "float32": {"standard": "cross_check", "level": "L1"},
}


class FusedBiasLeakyReluTestSpec:
    """fused_bias_leaky_relu test spec (kernel/GEIR pathway, numpy inputs)."""

    def golden(x, bias, *, negative_slope=0.2, scale=1.414213562373, **kwargs):
        """Numpy golden: decomposed add / piecewise leaky / mul reference."""
        import torch

        xt = torch.from_numpy(numpy.asarray(x))
        bt = torch.from_numpy(numpy.asarray(bias))

        tmp = torch.add(xt, bt)
        # README piecewise contract: z >= 0 -> z (strict), z < 0 -> z * slope.
        # ``torch.where`` selects the branch before multiplication, so the
        # z == 0 corner with a non-finite slope (e.g. negative_slope=inf)
        # yields z * scale = 0 instead of the 0 * inf = NaN produced by
        # ``F.leaky_relu``'s eager ``z * slope`` evaluation (the operator
        # contract follows the README formula, NPU returns 0 at that corner).
        res = torch.where(tmp >= 0, tmp, tmp * float(negative_slope))
        y = torch.mul(res, float(scale))
        return [y.cpu().numpy()]

    class ThirdPartyImpl:
        """Third-party torch reference for cross-check.

        Numerics contract of the delivered operator (fp16 face): compute in
        fp32, store back with CAST_ROUND (away-from-zero) -- mirroring the
        kernel pipeline (fp32 internal compute + Cast(..., RoundMode::
        CAST_ROUND) store, the repo-wide convention). This unifies the
        overflow-boundary reference caliber with the kernel/golden: a naive
        delivered-precision fp16 chain overflows to -inf on ``x + bias`` at
        the boundary, while golden (promoted) and NPU (fp32 compute) stay
        finite there, and the resulting special-bit positions demand exact
        NPU==golden-folded equality, which conflicts with CAST_ROUND vs RNE
        tie-breaking at exact half-ulp midpoints. Modeling the declared store
        rounding keeps the third party's quantization noise anchored to the
        same half-ulp scale as NPU, so the cross-check Path-B ratios stay
        ~1 instead of degenerating against a clone of the golden.
        """

        def __init__(self, *, negative_slope=0.2, scale=1.414213562373, **kwargs):
            self.negative_slope = float(negative_slope)
            self.scale = float(scale)

        @staticmethod
        def _cast_round_store_fp16(y):
            """Quantize fp32 -> fp16 with CAST_ROUND (ties away from zero).

            Identical to RNE except at exact half-ulp midpoints, where the
            away-from-zero neighbor is selected (kernel store semantics).
            """
            import torch

            q = y.to(torch.float16)  # RNE neighbor
            inf = torch.full_like(q, float("inf"))
            away = torch.nextafter(
                q, torch.copysign(inf, q)
            )  # neighbor with larger |.|
            mid = (q.float() + away.float()) * 0.5  # exact in fp32 (12-bit mantissa)
            return torch.where(y == mid, away, q)

        def __call__(self, x, bias, **kwargs):
            import torch

            isFp16 = isinstance(x, torch.Tensor) and x.dtype == torch.float16
            if isFp16:
                x = x.float()
                if isinstance(bias, torch.Tensor) and bias.dtype == torch.float16:
                    bias = bias.float()
            tmp = torch.add(x, bias)
            res = torch.where(tmp >= 0, tmp, tmp * self.negative_slope)
            y = torch.mul(res, self.scale)
            if isFp16:
                y = self._cast_round_store_fp16(y)
            return [y]

    third_party = {"torch": ThirdPartyImpl}

    tolerance = _TOLERANCE
