# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.

"""CPU regression tests for the direct IndexPutV2 input contract."""

import importlib.util
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

_PATH = Path(__file__).parents[1] / "assets" / "golden.py"
_SPEC = importlib.util.spec_from_file_location("index_put_v2_golden", _PATH)
_GOLDEN = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_GOLDEN)


@pytest.fixture(params=["kernel", "geir_dl0", "geir_dl1"])
def golden(request):
    if request.param == "kernel":
        return _GOLDEN.kernel_golden
    return partial(_GOLDEN.geir_golden, deterministic_level=int(request.param[-1]))


@pytest.mark.parametrize("dtype", [np.int8, np.uint8])
def test_byte_accumulation_rejected(golden, dtype):
    x = np.arange(9, dtype=dtype).reshape(3, 3)
    value = np.array([12], dtype=dtype)
    indices = [np.array([1]), np.array([0])]
    with pytest.raises(ValueError, match="accumulate=true"):
        golden(x, value, [1, 1], [3, 1], indices, True)
    expected = x.copy()
    expected[1, 0] = 12
    result = golden(x, value, [1, 1], [3, 1], indices, False)[0]
    np.testing.assert_array_equal(result, expected)


def test_updates_require_expanded_inputs(golden):
    x = np.arange(12, dtype=np.float32).reshape(3, 4)
    value = np.ones(2, dtype=x.dtype)
    with pytest.raises(ValueError, match="common shape"):
        golden(x, value, [1, 1], [4, 1], [np.array([0]), np.arange(2)])
    with pytest.raises(ValueError, match="indexed shape"):
        golden(x, value, [0, 1], [4, 1], [np.arange(2)])


@pytest.mark.parametrize("accumulate", [False, True])
def test_middle_axis_keeps_leading_dimensions(golden, accumulate):
    x = np.arange(24, dtype=np.float32).reshape(3, 4, 2)
    index = np.array([2, 2] if accumulate else [2, 1], dtype=np.int64)
    value = np.arange(1, 13, dtype=x.dtype).reshape(3, 2, 2)
    expected = x.copy()
    if accumulate:
        np.add.at(expected, (slice(None), index, slice(None)), value)
    else:
        expected[:, index, :] = value
    result = golden(x, value, [0, 1, 0], [8, 2, 1], [index], accumulate)[0]
    np.testing.assert_array_equal(result, expected)


def test_separated_axes_with_expanded_indices(golden):
    x = np.arange(24, dtype=np.float32).reshape(3, 4, 2)
    i, j = np.indices((2, 2), dtype=np.int32)
    value = np.arange(32, 48, dtype=x.dtype).reshape(2, 2, 4)
    expected = x.copy()
    expected[i, :, j] = value
    result = golden(x, value, [1, 0, 1], [8, 2, 1], [i, j])[0]
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("dtype", [torch.int8, torch.uint8])
def test_aclnn_keeps_byte_accumulation(dtype):
    x = torch.tensor([3], dtype=dtype)
    result = _GOLDEN.aclnn_reference(
        x,
        [torch.tensor([0])],
        torch.tensor([12], dtype=dtype),
        True,
        deterministic_level=0,
    )[0]
    assert result.item() == 15
    assert x.item() == 3


@pytest.mark.parametrize("dtype,base", [(torch.float16, 2048), (torch.bfloat16, 256)])
@pytest.mark.parametrize(
    "level, use_sort, increment", [(0, True, 0), (1, False, 0), (1, True, 2)]
)
def test_geir_duplicate_rounding(dtype, base, level, use_sort, increment):
    # Each individual increment is half a unit in the last place.
    x = torch.tensor([base], dtype=dtype)
    result = _GOLDEN.geir_reference(
        x,
        torch.ones(2, dtype=dtype),
        [1],
        [1],
        [torch.tensor([0, 0])],
        accumulate=True,
        deterministic_level=level,
        golden_use_sort=use_sort,
    )[0]
    assert result.dtype == dtype
    assert result.item() == base + increment
    assert x.item() == base


@pytest.mark.parametrize("key", ["selfRef", "self_ref"])
def test_aclnn_named_input(key):
    x = torch.tensor([3])
    inputs = {key: x, "indices": [torch.tensor([0])], "values": torch.tensor([12])}
    result = _GOLDEN.aclnn_reference(**inputs, deterministic_level=0)[0]
    assert result.item() == 12
    assert x.item() == 3


def test_legacy_kernel_golden_returns_one_array():
    x = np.array([3], dtype=np.float32)
    result = _GOLDEN.index_put_v2_golden(
        x, np.array([12], dtype=x.dtype), [1], [1], [np.array([0])]
    )
    assert isinstance(result, np.ndarray)
    np.testing.assert_array_equal(result, [12])


@pytest.mark.parametrize(
    "mode, name, expected",
    [
        ("kernel", "IndexPutV2TestSpec", "KernelIndexPutV2TestSpec"),
        ("kernel", "IndexPutV2AptTestSpec", "KernelIndexPutV2TestSpec"),
        ("geir", "Indexputv2TestSpec", "GeirIndexPutV2TestSpecDL1"),
        ("geir", "IndexPutV2TestSpec", "GeirIndexPutV2TestSpecDL1"),
        ("aclnn", "AclnnindexputimplTestSpec", "AclnnIndexPutImplTestSpecDL1"),
        ("framework-api", "Torch.indexPutTestSpec", "TorchIndexPutTestSpecDL1"),
        ("framework-api", "Torch.tensor.indexPutTestSpec", "TorchIndexPutTestSpecDL1"),
        ("framework-api", "Torch.IndexPutImplTestSpec", "TorchIndexPutTestSpecDL1"),
        (
            "framework-api",
            "Torch.ops.aten.indexPutTestSpec",
            "TorchIndexPutTestSpecDL1",
        ),
        (
            "framework-api",
            "Torch.ops.aten.IndexPutImplTestSpec",
            "TorchIndexPutTestSpecDL1",
        ),
    ],
)
def test_ttk_discovery_names(monkeypatch, mode, name, expected):
    # These are the class names requested by TTK after capitalizing each part.
    options = SimpleNamespace(test_mode=mode, deterministic_level=1)
    switches = SimpleNamespace(SWITCHES=SimpleNamespace(active=lambda: options))
    monkeypatch.setitem(sys.modules, "ttk.switches", switches)
    assert getattr(_GOLDEN, name) is getattr(_GOLDEN, expected)
