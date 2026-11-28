#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ----------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------

from atk.configs.dataset_config import InputDataset
from atk.tasks.api_execute import register
from atk.tasks.api_execute.base_api import BaseApi
from atk.tasks.api_execute.aclnn_base_api import AclnnBaseApi


# Load by file path so ATK and TTK need no shared import-path setup.
import importlib.util
from pathlib import Path

_REFERENCE_PATH = (
    Path(__file__).resolve().parents[2] / "assets" / "add_layer_norm_quant_reference.py"
)
_REFERENCE_SPEC = importlib.util.spec_from_file_location(
    "_add_lnq_reference_atk", _REFERENCE_PATH
)
_REFERENCE = importlib.util.module_from_spec(_REFERENCE_SPEC)
_REFERENCE_SPEC.loader.exec_module(_REFERENCE)
_kernel_dtype = _REFERENCE._kernel_dtype
_round_i8 = _REFERENCE._round_i8
_add_inputs = _REFERENCE._add_inputs
_layernorm_y = _REFERENCE._layernorm_y
_quant_static = _REFERENCE._quant_static
_quant_dynamic = _REFERENCE._quant_dynamic
add_layer_norm_quant_golden = _REFERENCE.add_layer_norm_quant_golden


def _normalize_kwargs(input_data: InputDataset):
    """Normalize optional inputs by the optMode bitmask and record which
    outputs the kernel leaves undefined (zeroed on both paths)."""
    kwargs = input_data.kwargs
    opt_raw = kwargs.get("optMode")
    if opt_raw is not None:
        opt = int(opt_raw)
        kwargs["bias"] = kwargs.get("bias") if (opt & 1) else None
        kwargs["scales1"] = kwargs.get("scales1") if (opt & 2) else None
        kwargs["scales2"] = kwargs.get("scales2") if (opt & 4) else None
        kwargs["zeroPoints1"] = kwargs.get("zeroPoints1") if (opt & 8) else None
        kwargs["zeroPoints2"] = kwargs.get("zeroPoints2") if (opt & 16) else None
    quant_mode = str(kwargs.get("quantMode", "static")).strip().strip('"').strip("'")
    kwargs["quantMode"] = quant_mode
    if quant_mode != "static":
        kwargs["zeroPoints1"] = None
        kwargs["zeroPoints2"] = None
    flags = {
        "static": quant_mode == "static",
        "s2_on": kwargs["scales2"] is not None,
        "y2_zero": kwargs["scales2"] is None,
    }
    return flags


@register("aclnn_add_layer_norm_quant")
class FunctionAddLayerNormQuantApi(BaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        self._flags = _normalize_kwargs(input_data)

    def __call__(self, input_data: InputDataset, with_output: bool = False):
        kwargs = input_data.kwargs
        if self.device == "cpu":
            y1, y2, x, os1, os2 = add_layer_norm_quant_golden(
                kwargs["x1"],
                kwargs["x2"],
                kwargs["gamma"],
                kwargs["beta"],
                kwargs["bias"],
                kwargs["scales1"],
                kwargs["scales2"],
                kwargs["zeroPoints1"],
                kwargs["zeroPoints2"],
                kwargs["quantMode"],
                float(kwargs["epsilon"]),
                bool(kwargs["divMode"]),
                int(kwargs.get("kernelType") or 3),
            )
            return y1, y2, x, os1, os2
        return None


@register("sample_aclnn_api")
class SampleAddLayerNormQuantApi(AclnnBaseApi):
    def init_by_input_data(self, input_data: InputDataset):
        self._flags = _normalize_kwargs(input_data)
        del input_data.kwargs["kernelType"]
        del input_data.kwargs["optMode"]
        input_args, output_packages = super().init_by_input_data(input_data)
        return input_args, output_packages

    def after_call(self, output_packages):
        outputs = super().after_call(output_packages)
        flags = getattr(self, "_flags", {})
        if outputs is None:
            return outputs
        if flags.get("y2_zero"):
            outputs[1].zero_()
        if flags.get("static"):
            outputs[3].zero_()
            outputs[4].zero_()
        elif flags.get("y2_zero"):
            outputs[4].zero_()
        return outputs
