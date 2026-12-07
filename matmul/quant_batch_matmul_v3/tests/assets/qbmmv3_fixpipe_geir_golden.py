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

import importlib.util
from pathlib import Path

import numpy as np

_shared_path = Path(__file__).with_name("spec.py")
_shared_spec = importlib.util.spec_from_file_location(
    "_qbmmv3_fixpipe_shared_spec", _shared_path
)
if _shared_spec is None or _shared_spec.loader is None:
    raise ImportError(f"cannot load shared QBMMV3 spec: {_shared_path}")
_shared = importlib.util.module_from_spec(_shared_spec)
_shared_spec.loader.exec_module(_shared)

_DT_INT8 = 2

__spec__ = {"quant_batch_matmul_v3_fixpipe_geir": "Qbmmv3FixpipeGraphTestSpec"}


class Qbmmv3FixpipeGraphTestSpec:
    compare = staticmethod(_shared.compare_qbmm_output)
    tolerance = _shared.CLOSE_STANDARD

    @staticmethod
    def golden(x1, x2, scale, offset=None, bias=None, **kwargs):
        node0 = kwargs.get("o0") or {}
        transpose_x1 = bool(node0.get("adj_x1", False))
        transpose_x2 = bool(node0.get("adj_x2", False))

        packed_scale = _shared.pack_u64_scale(
            np.ascontiguousarray(np.asarray(scale, dtype=np.float32)),
            None
            if offset is None
            else np.ascontiguousarray(np.asarray(offset, dtype=np.float32)),
        )
        deq_scale = _shared.u64_to_deq_scale(packed_scale)
        deq_offset = _shared.u64_to_offset(packed_scale) if offset is not None else None

        call_kwargs = dict(kwargs)
        for key in (
            "dtype",
            "transpose_x1",
            "transpose_x2",
            "group_size",
            "output_dtypes",
        ):
            call_kwargs.pop(key, None)
        call_kwargs["output_dtypes"] = kwargs.get("output_dtypes", ("int8",))
        return _shared.qbmmv3_kernel_compute(
            x1,
            x2,
            deq_scale,
            deq_offset,
            bias,
            None,
            dtype=_DT_INT8,
            transpose_x1=transpose_x1,
            transpose_x2=transpose_x2,
            group_size=0,
            **call_kwargs,
        )
