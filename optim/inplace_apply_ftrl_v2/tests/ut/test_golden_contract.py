# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""High-precision reference regression from issue 75's full FP16 case 414."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def golden_module():
    path = Path(__file__).resolve().parents[1] / "assets" / "golden.py"
    spec = importlib.util.spec_from_file_location("ftrl_v2_precision_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _inputs(dtype):
    values = [
        7.07421875,
        6.1640625,
        -48.0625,
        9.921875,
        0.0010004043579101562,
        0.29638671875,
        0.61669921875,
        0.0,
        -0.533203125,
    ]
    return [np.array([v] if i < 4 else v, dtype=dtype) for i, v in enumerate(values)]


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_reference_avoids_fp16_midpoint_double_rounding(golden_module, dtype):
    # Decimal at 90 digits gives 5.51367140445922292782315..., below the midpoint.
    result = golden_module.ApplyFtrlV2TestSpec.golden(*_inputs(dtype))
    assert all(x.dtype == np.float64 for x in result)
    assert abs(result[0].item() - 5.513671404459223) < 1e-12
    assert np.float16(result[0].item()) == np.float16(5.51171875)


def test_direct_golden_function_keeps_legacy_return_dtype(golden_module):
    result = golden_module.apply_ftrl_v2_golden(*_inputs(np.float32))
    assert all(x.dtype == np.float32 for x in result)


def test_chunked_reference_keeps_multidimensional_shape_and_fp64_values(
    golden_module, monkeypatch
):
    inputs = _inputs(np.float16)
    for index in range(4):
        inputs[index] = np.full((2, 3), inputs[index].item(), dtype=np.float16)
    inputs[3].reshape(-1)[1:] = np.arange(1, 6, dtype=np.float16)
    promoted = [value.astype(np.float64) for value in inputs]
    expected = golden_module.apply_ftrl_v2_golden(*promoted)
    monkeypatch.setattr(golden_module, "_HIGH_PRECISION_CHUNK_ELEMS", 2)
    actual = golden_module.ApplyFtrlV2TestSpec.golden(*inputs)
    for value, reference in zip(actual, expected):
        assert value.shape == (2, 3)
        assert value.dtype == np.float64
        # Eigen scalar/vector pow paths can differ in the last FP64 bits.
        np.testing.assert_array_max_ulp(value, reference, maxulp=4)


def test_inplace_registration_retains_native_tf_provider_and_l1_criteria(golden_module):
    spec = golden_module.InplaceApplyFtrlV2TestSpec
    assert (
        golden_module.__spec__["inplace_apply_ftrl_v2"] == "InplaceApplyFtrlV2TestSpec"
    )
    assert spec is golden_module.ApplyFtrlV2TestSpec
    assert callable(spec.third_party["tf"])
    for dtype in ("float16", "bfloat16", "float32"):
        assert spec.tolerance[dtype] == {"standard": "cross_check", "level": "L1"}
