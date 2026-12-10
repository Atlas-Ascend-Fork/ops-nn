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
"""E2E-level golden for cann_ops_nn.transpose_quant_batch_mat_mul.

Delegates core computation to the ACLNN-level golden; this layer only performs
torch API parameter mapping:

- dtype   : ACL enum (1 = float16, 27 = bfloat16, 34 = hifloat8) -> output dtype string
- group_sizes : [gm, gn, gk] packed into the group_size attr
- x1_dtype / x2_dtype : optional "carrier dtype" declarations - when a tensor
  is passed as a uint8 carrier, reinterpret its bit pattern as the declared
  NPU dtype (ge.Bitcast semantics, e.g. enum 290 = hifloat8); float4_e2m1fn_x2
  (enum 40 / ACL+256 override 296) carriers are nibble-unpacked to logical
  float4 values (two values per stored byte, last axis doubled).

All quantization semantics live in the kernel-level golden.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(
    0, os.path.join(os.path.dirname(__file__), "../../../common/tests/st/arch35")
)

import matmul_golden_util as _util
import tqbmm_aclnn_golden as _aclnn

# ACL output dtype enum -> golden output dtype string.
_ACL_DTYPE_TO_STR = {
    1: "float16",
    27: "bfloat16",
    34: "hifloat8",
}

# ACL+256 dtype overrides -> numpy view targets for uint8 carriers.
_NPU_DTYPE_TO_NP_VIEW = {
    291: _util.np_fp8_e5m2,
    292: _util.np_fp8_e4m3,
    290: _util.np_hif8,
}

# float4_e2m1fn_x2 packed-carrier override (ACL code 40, normalized to the
# ACL+256 override 296 below). Unlike the 1-byte carriers above, two fp4
# values share one uint8 byte, so these need nibble unpacking instead of a
# plain bitcast view.
_FP4_E2M1_X2_ENUM = 296


def _unpack_fp4_x2_carrier(tensor):
    """Reinterpret a float4_e2m1fn_x2 carrier as unpacked float4 values.

    Packed storage holds two fp4 values per uint8 byte (low nibble first);
    the result doubles the last axis. Numpy inputs that are already
    unpacked float4_e2m1 (TTK's 4-bit numpy dtype stores one value per
    element) are passed through unchanged.
    """
    if isinstance(tensor, np.ndarray):
        if _util.dtype_to_str(tensor.dtype) == "float4_e2m1":
            return tensor
        carrier = np.ascontiguousarray(tensor)
    else:
        import torch

        raw = tensor.detach().cpu().contiguous()
        if _util.dtype_to_str(raw.dtype) != "uint8":
            raw = raw.view(torch.uint8)
        carrier = raw.numpy()
    if carrier.dtype != np.uint8:
        carrier = carrier.view(np.uint8)
    flat = carrier.reshape(-1)
    logical = np.empty(flat.size * 2, dtype=np.uint8)
    logical[0::2] = flat & 0x0F
    logical[1::2] = flat >> 4
    return (
        logical.view(_util.np_fp4_e2m1)
        .astype(np.float32)
        .reshape(carrier.shape[:-1] + (carrier.shape[-1] * 2,))
    )


def _apply_npu_dtype_view(tensor, npu_dtype, arg_name):
    """Reinterpret a uint8 carrier tensor as its declared NPU dtype.

    The repository interface accepts raw ACL codes and ACL+256 overrides.
    The tensor is bit-cast to the declared dtype (ge.Bitcast semantics).
    """
    if npu_dtype is None or tensor is None:
        return tensor
    npu_dtype = int(npu_dtype)
    if npu_dtype < 256:
        npu_dtype += 256
    if npu_dtype == _FP4_E2M1_X2_ENUM:
        return _unpack_fp4_x2_carrier(tensor)
    np_dtype = _NPU_DTYPE_TO_NP_VIEW.get(npu_dtype)
    if np_dtype is None:
        raise NotImplementedError(
            f"Unsupported {arg_name} npu dtype enum: {npu_dtype} "
            f"(supported: {sorted(_NPU_DTYPE_TO_NP_VIEW)})"
        )
    if isinstance(tensor, np.ndarray):
        carrier = tensor
    else:
        carrier = _util.torch_to_numpy(tensor)
    if carrier.dtype != np.uint8:
        raise ValueError(
            f"{arg_name} is declared as npu dtype {npu_dtype}, the tensor must be "
            f"a uint8 carrier, got {carrier.dtype}"
        )
    return np.ascontiguousarray(carrier).view(np_dtype)


class CannOpsNnTransposeQuantBatchMatMulTestSpec:
    compare = _util.isclose_compare

    @staticmethod
    def golden(
        x1,
        x2,
        dtype,
        *,
        bias=None,
        x1_scale=None,
        x2_scale=None,
        group_sizes=None,
        perm_x1=None,
        perm_x2=None,
        perm_y=None,
        batch_split_factor=1,
        x1_dtype=None,
        x2_dtype=None,
        x1_scale_dtype=None,
        x2_scale_dtype=None,
        **kwargs,
    ):
        out_dtype = _ACL_DTYPE_TO_STR.get(int(dtype) if dtype is not None else None)
        if out_dtype is None:
            raise NotImplementedError(
                f"Unsupported output dtype enum: {dtype} "
                f"(supported: {sorted(_ACL_DTYPE_TO_STR)})"
            )

        if x1_scale_dtype is not None or x2_scale_dtype is not None:
            raise NotImplementedError(
                "Scale dtype overrides are not supported by this golden"
            )

        x1 = _apply_npu_dtype_view(x1, x1_dtype, "x1_dtype")
        x2 = _apply_npu_dtype_view(x2, x2_dtype, "x2_dtype")

        temp_kwargs = dict(kwargs)
        # The e2e plugin receives CPU-side pre-cast ND tensors. The TTK framework
        # injects tensor_formats into kwargs; passing it through to the aclnn
        # golden would trigger nz_input_to_nd on the contiguous ND data and
        # corrupt the golden computation (DEFECT-003).
        temp_kwargs.pop("tensor_formats", None)
        temp_kwargs["output_dtypes"] = [out_dtype]

        result = _aclnn.AclnnTransposeQuantBatchMatMulTestSpec.golden(
            x1,
            x2,
            bias=bias,
            x1Scale=x1_scale,
            x2Scale=x2_scale,
            dtype=0,
            groupSize=_util.pack_group_sizes(group_sizes),
            permX1=perm_x1,
            permX2=perm_x2,
            permY=perm_y,
            batchSplitFactor=batch_split_factor,
            out=None,
            **temp_kwargs,
        )

        # The op csrc carries dtype=34 (HIFP8) output as at::ScalarType::Byte
        # (uint8). The kernel golden's cast_output_dtype produces the en_dtypes
        # hifloat8 custom dtype; re-interpret it as uint8 bytes so the TTK
        # comparator sees the same carrier dtype as the device output.
        if out_dtype == "hifloat8" and result is not None:
            converted = []
            for r in result:
                if r is not None and hasattr(r, "dtype") and "hifloat8" in str(r.dtype):
                    converted.append(np.ascontiguousarray(r).view(np.uint8))
                else:
                    converted.append(r)
            return converted
        return result


__spec__ = {
    "cann_ops_nn.transpose_quant_batch_mat_mul": "CannOpsNnTransposeQuantBatchMatMulTestSpec",
}
